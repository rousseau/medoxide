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

/// Fenêtre de l'IM : boîte [debut, fin) par axe et poids (gaussienne × masque) dans la boîte, ordre C ; `indice` : rang
/// de son centre le long de chaque axe dans [`GrilleFenetres`].
#[derive(Clone, Debug)]
pub struct Fenetre {
    pub indice: [usize; 3],
    pub debut: [usize; 3],
    pub fin: [usize; 3],
    pub poids: Vec<f64>,
    pub masse: f64,
}

/// Centres et boîtes des fenêtres le long de chaque axe : les fenêtres sont leur produit (`gaussian_windows`), et leur
/// poids, avant le masque, le produit de trois gaussiennes 1D tronquées.
#[derive(Clone, Debug)]
pub struct GrilleFenetres {
    pub sigma_vox: [f64; 3],
    pub centres: [Vec<f64>; 3],
    /// [debut, fin) de la boîte de chaque centre.
    pub boites: [Vec<(usize, usize)>; 3],
}

impl GrilleFenetres {
    pub fn nouvelle(masque: &Array3<bool>, espacement_mm: [f64; 3], sigma_mm: f64) -> Self {
        let dims: [usize; 3] = masque.dim().into();
        let sigma_vox = espacement_mm.map(|h| sigma_mm / h);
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
            let (l, h, s) = (bas[a] as f64, haut[a] as f64, sigma_vox[a]);
            let n = ((h - l) / (1.5 * s)).floor() as usize + 1;
            let premier = l + (h - l - (n - 1) as f64 * 1.5 * s) / 2.0;
            (0..n).map(|i| premier + i as f64 * 1.5 * s).collect()
        });
        // int() de Python : troncature vers zéro
        let boites = std::array::from_fn(|a| {
            centres[a]
                .iter()
                .map(|&c| {
                    let s = sigma_vox[a];
                    (
                        ((c - 2.0 * s).trunc() as i64).max(0) as usize,
                        (((c + 2.0 * s).trunc() as i64 + 1).max(0) as usize).min(dims[a]),
                    )
                })
                .collect()
        });
        Self {
            sigma_vox,
            centres,
            boites,
        }
    }

    /// Gaussienne 1D tronquée du centre `w` de l'axe `a`, sur 0..n (nulle hors de sa boîte).
    pub fn profil(&self, a: usize, w: usize, n: usize) -> Vec<f64> {
        let (c, s, (d, f)) = (self.centres[a][w], self.sigma_vox[a], self.boites[a][w]);
        (0..n)
            .map(|i| {
                if (d..f).contains(&i) {
                    (-0.5 * ((i as f64 - c) / s).powi(2)).exp()
                } else {
                    0.0
                }
            })
            .collect()
    }
}

/// Fenêtres gaussiennes sur le masque (`gaussian_windows`), dans l'ordre de Robin (produit des centres, axe 2 le plus
/// rapide). Poids calculés comme chez Robin (exponentielle de la somme des trois carrés), en `f64`.
pub fn fenetres(masque: &Array3<bool>, espacement_mm: [f64; 3], sigma_mm: f64, masse_min: f64) -> Vec<Fenetre> {
    let g = GrilleFenetres::nouvelle(masque, espacement_mm, sigma_mm);
    let sigma = g.sigma_vox;
    let mut sortie = Vec::new();
    for w0 in 0..g.centres[0].len() {
        for w1 in 0..g.centres[1].len() {
            for w2 in 0..g.centres[2].len() {
                let indice = [w0, w1, w2];
                let c: [f64; 3] = std::array::from_fn(|a| g.centres[a][indice[a]]);
                let debut: [usize; 3] = std::array::from_fn(|a| g.boites[a][indice[a]].0);
                let fin: [usize; 3] = std::array::from_fn(|a| g.boites[a][indice[a]].1);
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
                        indice,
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

/// IM locale préparée pour une paire : bornes, fenêtres, et sur le dispositif les profils gaussiens par axe, le masque,
/// les fenêtres gardées, leurs masses et les centres des classes.
///
/// **Calcul séparable.** Pour toutes les fenêtres à la fois, p_w(k, l) = Σₙ G₀(w₀, n₀) G₁(w₁, n₁) G₂(w₂, n₂) mₙ
/// wa(n, k) wb(n, l) / masse_w : trois contractions par axe (produits matriciels), au lieu d'une boucle sur les fenêtres
/// (des centaines d'opérations par évaluation, lente sur GPU). Les fenêtres de masse trop faible sont ensuite écartées.
pub struct ImLocale {
    pub bornes: [(f64, f64); 2],
    pub classes: usize,
    pub fenetres: Vec<Fenetre>,
    /// Profils G_a, (W_a, n_a).
    profils: [Tensor<2>; 3],
    /// Masque de support, (n0, n1, n2, 1).
    masque: Tensor<4>,
    /// Rang des fenêtres gardées dans le produit des centres rangé (w2, w1, w0).
    gardees: Tensor<1, Int>,
    /// 1 / masse de chaque fenêtre gardée, (K, 1, 1), et sa part de la masse totale, (K).
    inverse_masse: Tensor<3>,
    parts: Tensor<1>,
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
        let dims: [usize; 3] = masque.dim().into();
        let bornes = [bornes(img_reg, masque), bornes(img_inv, masque)];
        let grille = GrilleFenetres::nouvelle(masque, espacement_mm, sigma_mm);
        let fenetres = fenetres(masque, espacement_mm, sigma_mm, masse_min);
        let nw = grille.centres.each_ref().map(Vec::len);
        let profils = std::array::from_fn(|a| {
            let v: Vec<f64> = (0..nw[a]).flat_map(|w| grille.profil(a, w, dims[a])).collect();
            Tensor::from_data(TensorData::new(v, [nw[a], dims[a]]), (device, dtype))
        });
        let m: Vec<f64> = masque.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
        let masque_d = Tensor::from_data(TensorData::new(m, [dims[0], dims[1], dims[2], 1]), (device, dtype));
        let total: f64 = fenetres.iter().map(|f| f.masse).sum();
        let k = fenetres.len();
        let rangs: Vec<i64> = fenetres
            .iter()
            .map(|f| ((f.indice[2] * nw[1] + f.indice[1]) * nw[0] + f.indice[0]) as i64)
            .collect();
        let gardees = Tensor::from_data(TensorData::new(rangs, [k]), device);
        let inv: Vec<f64> = fenetres.iter().map(|f| 1.0 / f.masse).collect();
        let parts: Vec<f64> = fenetres.iter().map(|f| f.masse / total).collect();
        let c: Vec<f64> = (0..classes).map(|k| (k as f64 + 0.5) / classes as f64).collect();
        Self {
            bornes,
            classes,
            fenetres,
            profils,
            masque: masque_d,
            gardees,
            inverse_masse: Tensor::from_data(TensorData::new(inv, [k, 1, 1]), (device, dtype)),
            parts: Tensor::from_data(TensorData::new(parts, [k]), (device, dtype)),
            centres: Tensor::from_data(TensorData::new(c, [1, classes]), (device, dtype)),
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

    /// Histogrammes joints non normalisés de toutes les fenêtres du produit des centres, (W2·W1·W0, B, B).
    fn histogrammes_joints(&self, wa: Tensor<4>, wb: Tensor<4>) -> Tensor<3> {
        let [n0, n1, n2, b] = wa.dims();
        let [w0, w1, w2] = self.profils.each_ref().map(|g| g.dims()[0]);
        let lot = n1 * n2;
        let wa = (wa * self.masque.clone().expand([n0, n1, n2, b])).permute([1, 2, 0, 3]); // (n1, n2, n0, B)
        let wb = wb.permute([1, 2, 0, 3]).reshape([lot, n0, b]);
        // axe 0 : C(n, i0, (w0, k)) = G0(w0, i0) wa(i0, k), puis T = Cᵀ wb, (lot, W0·B, B)
        let g0 = self.profils[0]
            .clone()
            .transpose()
            .reshape([1, n0, w0, 1])
            .expand([lot, n0, w0, b]);
        let c = (wa.reshape([lot, n0, 1, b]).expand([lot, n0, w0, b]) * g0).reshape([lot, n0, w0 * b]);
        let t = produit(c.swap_dims(1, 2), wb); // (lot, W0·B, B)
                                                // axe 1
        let q = w0 * b * b;
        let t = produit(self.profils[1].clone(), t.reshape([n1, n2 * q])); // (W1, n2·q)
                                                                           // axe 2
        let t = t.reshape([w1, n2, q]).swap_dims(0, 1).reshape([n2, w1 * q]);
        let t = produit(self.profils[2].clone(), t); // (W2, W1·W0·B·B)
        t.reshape([w2 * w1 * w0, b, b])
    }

    /// IM locale (nats) de deux images réelles de même forme, forme (1).
    pub fn im(&self, a: Tensor<3>, b: Tensor<3>) -> Tensor<1> {
        let (wa, wb) = (self.histogramme(a, self.bornes[0]), self.histogramme(b, self.bornes[1]));
        let k = self.parts.dims()[0];
        let nb = self.classes;
        let p = self.histogrammes_joints(wa, wb).select(0, self.gardees.clone())
            * self.inverse_masse.clone().expand([k, nb, nb]);
        // −Σ q log q par fenêtre, sur les deux derniers axes
        let entropie = |q: Tensor<3>| {
            let [k, i, j] = q.dims();
            (q.clone() * q.clamp_min(PLANCHER_ENTROPIE).log())
                .reshape([k, i * j])
                .sum_dim(1)
                .reshape([k])
                .neg()
        };
        let im = entropie(p.clone().sum_dim(2)) + entropie(p.clone().sum_dim(1)) - entropie(p);
        (im * self.parts.clone()).sum()
    }
}
