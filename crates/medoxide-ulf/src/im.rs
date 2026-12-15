//! Information mutuelle (IM) locale entre les deux images corrigées, coût des termes B0 avec `--cout im` (docs/ULF.md,
//! « Information mutuelle dans medoxide »). Portage de l'IM de Robin, fmi `main` (f14429b,
//! `fmi.methods.inr_joint_b0.utils`) : `intensity_range`, `gaussian_windows`, `soft_histogram_weights`,
//! `weighted_mutual_information` et `local_mutual_information`.
//!
//! - **Bornes** (fixes, préparées une fois) : centiles 1 et 99, interpolation linéaire comme `torch.quantile`, de
//!   |F⁻¹k| dans le masque de support, pour reg et pour inv.
//! - **Fenêtres** (fixes) : gaussiennes de σ (mm, ramené en voxels par axe), centres espacés de 1,5 σ et centrés sur la
//!   boîte englobante du masque, boîte coupée à ± 2 σ, poids gaussienne × masque ; une fenêtre de masse inférieure à la
//!   masse minimale est écartée. Grille en `f64` (Robin : `float32` en dur ; l'écart est sous 1e-7 relatif).
//! - **IM** : chaque image est ramenée à [0, 1] par ses bornes, puis écrêtée ; histogramme doux à B classes (centres
//!   (k + ½)/B, poids exp(−½((x − c)·B)²) normalisés par voxel) ; dans chaque fenêtre, p = (wa · m)ᵀ wb / Σm et
//!   IM = H(a) + H(b) − H(a, b), avec q log max(q, 1e-12) ; moyenne des fenêtres pondérée par leur masse.
//!
//! Le calcul est en Burn, opérations existantes seulement : le gradient par rapport aux deux images vient de l'autodiff.

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use ndarray::Array3;

use crate::produit::produit;

/// Fenêtre gaussienne de l'IM (mm), `make_pair_loss(mi_sigma_mm=25.0)`.
pub const SIGMA_IM_MM: f64 = 25.0;
/// Classes de l'histogramme par image, `make_pair_loss(n_bins=16)`.
pub const CLASSES_IM: usize = 16;
/// Masse minimale d'une fenêtre (voxels), `gaussian_windows(min_mass=2000.0)`.
pub const MASSE_MIN_IM: f64 = 2000.0;
/// Plancher de q dans q log q (`clamp(min=1e-12)`).
const PLANCHER_ENTROPIE: f64 = 1e-12;

/// Réglages de l'IM locale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReglagesIm {
    /// σ des fenêtres gaussiennes (mm).
    pub sigma_mm: f64,
    /// Classes de l'histogramme par image.
    pub classes: usize,
    /// Masse minimale d'une fenêtre (voxels).
    pub masse_min: f64,
}

impl Default for ReglagesIm {
    fn default() -> Self {
        Self {
            sigma_mm: SIGMA_IM_MM,
            classes: CLASSES_IM,
            masse_min: MASSE_MIN_IM,
        }
    }
}

/// Coût des termes B0 (méthode B et terme `b0` de la jointe).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Cout {
    /// −LNCC, σ = 4 mm (défaut).
    #[default]
    Lncc,
    /// −IM locale.
    Im(ReglagesIm),
}

impl Cout {
    /// Nom court (`lncc`, `im`), pour la provenance et les journaux.
    pub fn nom(&self) -> &'static str {
        match self {
            Cout::Lncc => "lncc",
            Cout::Im(_) => "im",
        }
    }
}

/// Centile `q` ∈ [0, 1] de `v`, interpolation linéaire entre les deux valeurs voisines (`torch.quantile`, défaut).
pub fn centile(v: &[f64], q: f64) -> f64 {
    assert!(!v.is_empty(), "centile d'un ensemble vide");
    let mut x = v.to_vec();
    x.sort_by(|a, b| a.total_cmp(b));
    let pos = q * (x.len() - 1) as f64;
    let (bas, haut) = (pos.floor() as usize, pos.ceil() as usize);
    x[bas] + (x[haut] - x[bas]) * (pos - bas as f64)
}

/// Bornes (centiles 1 et 99) de `img` dans `masque` (`intensity_range`).
pub fn bornes(img: &Array3<f64>, masque: &Array3<bool>) -> (f64, f64) {
    let v: Vec<f64> = img.iter().zip(masque).filter(|(_, &m)| m).map(|(&x, _)| x).collect();
    (centile(&v, 0.01), centile(&v, 0.99))
}

/// Fenêtre de l'IM : boîte [debut, fin) par axe et poids (gaussienne × masque) dans la boîte, ordre C.
#[derive(Clone, Debug)]
pub struct Fenetre {
    pub debut: [usize; 3],
    pub fin: [usize; 3],
    pub poids: Vec<f64>,
    pub masse: f64,
}

/// Fenêtres gaussiennes sur le masque (`gaussian_windows`), dans l'ordre de Robin (produit des centres, axe 2 le plus
/// rapide).
pub fn fenetres(masque: &Array3<bool>, espacement_mm: [f64; 3], sigma_mm: f64, masse_min: f64) -> Vec<Fenetre> {
    let dims: [usize; 3] = masque.dim().into();
    let sigma = espacement_mm.map(|h| sigma_mm / h);
    let (mut bas, mut haut) = ([usize::MAX; 3], [0usize; 3]);
    for ((i0, i1, i2), &m) in masque.indexed_iter() {
        if m {
            for (a, i) in [i0, i1, i2].into_iter().enumerate() {
                bas[a] = bas[a].min(i);
                haut[a] = haut[a].max(i);
            }
        }
    }
    assert!(bas[0] != usize::MAX, "masque vide");
    let centres: [Vec<f64>; 3] = std::array::from_fn(|a| {
        let (l, h, s) = (bas[a] as f64, haut[a] as f64, sigma[a]);
        let n = ((h - l) / (1.5 * s)).floor() as usize + 1;
        let premier = l + (h - l - (n - 1) as f64 * 1.5 * s) / 2.0;
        (0..n).map(|i| premier + i as f64 * 1.5 * s).collect()
    });
    let mut sortie = Vec::new();
    for &c0 in &centres[0] {
        for &c1 in &centres[1] {
            for &c2 in &centres[2] {
                let c = [c0, c1, c2];
                // int() de Python : troncature vers zéro
                let debut: [usize; 3] =
                    std::array::from_fn(|a| ((c[a] - 2.0 * sigma[a]).trunc() as i64).max(0) as usize);
                let fin: [usize; 3] = std::array::from_fn(|a| {
                    (((c[a] + 2.0 * sigma[a]).trunc() as i64 + 1).max(0) as usize).min(dims[a])
                });
                let mut poids = Vec::with_capacity((0..3).map(|a| fin[a] - debut[a]).product());
                for i0 in debut[0]..fin[0] {
                    for i1 in debut[1]..fin[1] {
                        for i2 in debut[2]..fin[2] {
                            let i = [i0, i1, i2];
                            let d2: f64 = (0..3).map(|a| ((i[a] as f64 - c[a]) / sigma[a]).powi(2)).sum();
                            poids.push(if masque[i] { (-0.5 * d2).exp() } else { 0.0 });
                        }
                    }
                }
                let masse: f64 = poids.iter().sum();
                if masse >= masse_min {
                    sortie.push(Fenetre {
                        debut,
                        fin,
                        poids,
                        masse,
                    });
                }
            }
        }
    }
    assert!(
        !sortie.is_empty(),
        "aucune fenêtre de l'IM n'atteint la masse minimale ({masse_min} voxels) : σ plus grand ou masse plus petite"
    );
    sortie
}

/// IM locale préparée pour une paire : bornes, fenêtres sur le dispositif, centres des classes.
pub struct ImLocale {
    pub bornes: [(f64, f64); 2],
    pub classes: usize,
    pub fenetres: Vec<Fenetre>,
    /// Poids de chaque fenêtre, (n, 1), et sa part de la masse totale.
    poids: Vec<(Tensor<2>, f64)>,
    centres: Tensor<2>,
}

impl ImLocale {
    /// `img_reg`, `img_inv` : |F⁻¹k| aux k-space normalisés (ceux que voit la perte), en `f64`.
    pub fn nouveau(
        img_reg: &Array3<f64>,
        img_inv: &Array3<f64>,
        masque: &Array3<bool>,
        espacement_mm: [f64; 3],
        reglages: ReglagesIm,
        device: &Device,
        dtype: DType,
    ) -> Self {
        let ReglagesIm {
            sigma_mm,
            classes,
            masse_min,
        } = reglages;
        assert!(classes >= 2, "au moins deux classes");
        let bornes = [bornes(img_reg, masque), bornes(img_inv, masque)];
        let fenetres = fenetres(masque, espacement_mm, sigma_mm, masse_min);
        let masse: f64 = fenetres.iter().map(|f| f.masse).sum();
        let poids = fenetres
            .iter()
            .map(|f| {
                let n = f.poids.len();
                (
                    Tensor::from_data(TensorData::new(f.poids.clone(), [n, 1]), (device, dtype)),
                    f.masse / masse,
                )
            })
            .collect();
        let c: Vec<f64> = (0..classes).map(|k| (k as f64 + 0.5) / classes as f64).collect();
        let centres = Tensor::from_data(TensorData::new(c, [1, classes]), (device, dtype));
        Self {
            bornes,
            classes,
            fenetres,
            poids,
            centres,
        }
    }

    /// Poids doux des classes (`soft_histogram_weights`) de l'image ramenée à [0, 1] par `bornes`, (X, Y, Z, B).
    fn histogramme(&self, x: Tensor<3>, (bas, haut): (f64, f64)) -> Tensor<4> {
        let [n0, n1, n2] = x.dims();
        let (n, b) = (n0 * n1 * n2, self.classes);
        let x = x
            .sub_scalar(bas)
            .mul_scalar(1.0 / (haut - bas))
            .clamp(0.0, 1.0)
            .reshape([n, 1])
            .expand([n, b]);
        let w = (x - self.centres.clone().expand([n, b]))
            .mul_scalar(b as f64)
            .powi_scalar(2)
            .mul_scalar(-0.5)
            .exp();
        let somme = w.clone().sum_dim(1).expand([n, b]);
        (w / somme).reshape([n0, n1, n2, b])
    }

    /// IM locale (nats) de deux images réelles de même forme, forme (1).
    pub fn im(&self, a: Tensor<3>, b: Tensor<3>) -> Tensor<1> {
        let nb = self.classes;
        let (wa, wb) = (self.histogramme(a, self.bornes[0]), self.histogramme(b, self.bornes[1]));
        let entropie = |q: Tensor<2>| (q.clone() * q.clamp_min(PLANCHER_ENTROPIE).log()).sum().neg();
        let mut total: Option<Tensor<1>> = None;
        for (f, (m, part)) in self.fenetres.iter().zip(&self.poids) {
            let boite = |w: &Tensor<4>| {
                let n = f.poids.len();
                w.clone()
                    .slice([f.debut[0]..f.fin[0], f.debut[1]..f.fin[1], f.debut[2]..f.fin[2], 0..nb])
                    .reshape([n, nb])
            };
            let n = f.poids.len();
            let p = produit((boite(&wa) * m.clone().expand([n, nb])).transpose(), boite(&wb)).mul_scalar(1.0 / f.masse);
            let im = entropie(p.clone().sum_dim(1)) + entropie(p.clone().sum_dim(0)) - entropie(p);
            let terme = im.mul_scalar(*part);
            total = Some(match total {
                None => terme,
                Some(t) => t + terme,
            });
        }
        total.expect("au moins une fenêtre")
    }
}
