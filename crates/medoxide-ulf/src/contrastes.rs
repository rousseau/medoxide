//! Reconstruction jointe T1w + T2w (docs/ULF.md, section J), J1.2 : information mutuelle (IM) globale entre deux
//! contrastes et recalage du T2w sur le T1w (rigide + une échelle par axe).
//!
//! **IM par histogramme joint doux** (Mattes et al., IEEE TMI 22 (2003) 120-128). Les intensités de la référence a et
//! du volume mobile b sont ramenées sur [2, B − 3] (B classes) par leurs centiles 1 et 99 dans le masque ; chaque voxel
//! vote dans les classes voisines avec le poids d'une B-spline cubique β₃, qui somme à 1 sur les classes (partition de
//! l'unité) :
//!
//! ```text
//! p(k, l) = (1/Z) Σₙ mₙ β₃(aₙ − k) β₃(bₙ − l),   IM = Σ_kl p log(p / (p_a(k) p_b(l))),
//! ∂IM/∂bₙ = (mₙ / Z) Σ_kl log(p(k, l) / p_b(l)) β₃(aₙ − k) β₃′(bₙ − l) · (échelle de b).
//! ```
//!
//! p_a ne dépend pas de b (partition de l'unité), d'où un gradient à deux produits matriciels (N × B), sans autodiff,
//! comme [`crate::recalage::ncc_gradient`]. Les bornes (centiles) sont des constantes pendant un palier.
//!
//! **Recalage T2w → T1w.** x_ref = R S x_mobile + t, S = diag(s₀, s₁, s₂) : l'échelle porte l'écart de géométrie propre
//! à chaque séquence (le fantôme montre des échelles résiduelles différentes en T1w et en T2w). Les deux tours d'une
//! séance sont joués sans repositionner la tête : départ à l'identité, sans recherche de retournement. Perte −IM, Adam
//! sur l'hôte, paliers de flou (4 mm puis 2 mm), grille isotrope de [`crate::recalage::PAS`] mm, comme G6.

use std::f64::consts::PI;

use burn::prelude::*;
use burn::tensor::TensorData;
use ndarray::Array3;

use crate::recalage::{
    echantillonner_colonnes, flou_f32, gradient_transformation, masque_seuil, mul, positions, produit_scalaire,
    rotation, sommes, transposee, vecteur, AdamHote, Grille, Volume, M3, PAS,
};

/// Bornes (centiles 1 et 99) des intensités d'un volume, pour la mise à l'échelle des classes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bornes {
    pub bas: f64,
    pub haut: f64,
}

impl Bornes {
    /// Centiles 1 et 99 des valeurs de `v` là où `masque` > 0,5 (lus sur l'hôte).
    pub fn centiles(v: &Tensor<1>, masque: &Tensor<1>) -> Self {
        let (v, m) = (vecteur(v.clone()), vecteur(masque.clone()));
        let mut x: Vec<f64> = v.iter().zip(&m).filter(|(_, &m)| m > 0.5).map(|(&v, _)| v).collect();
        assert!(!x.is_empty(), "masque vide");
        x.sort_by(|a, b| a.total_cmp(b));
        let q = |f: f64| x[((x.len() - 1) as f64 * f).round() as usize];
        let (bas, haut) = (q(0.01), q(0.99));
        Self {
            bas,
            haut: if haut > bas { haut } else { bas + 1.0 },
        }
    }
}

/// Valeurs ramenées sur [2, B − 3] (classes 0..B), et l'indicatrice « dans les bornes » (le gradient est nul dehors).
fn classer(v: &Tensor<1>, bornes: Bornes, classes: usize) -> (Tensor<1>, Tensor<1>, f64) {
    let dt = v.dtype();
    let echelle = (classes as f64 - 5.0) / (bornes.haut - bornes.bas);
    let x = v.clone().sub_scalar(bornes.bas).mul_scalar(echelle).add_scalar(2.0);
    let haut = classes as f64 - 3.0;
    let dedans = x.clone().greater_equal_elem(2.0).float().cast(dt) * x.clone().lower_equal_elem(haut).float().cast(dt);
    (x.clamp(2.0, haut), dedans, echelle)
}

/// β₃(x − k) pour chaque classe k, forme (N, B), et, si demandé, sa dérivée par rapport à x.
fn bspline(x: &Tensor<1>, classes: usize, derivee: bool) -> (Tensor<2>, Option<Tensor<2>>) {
    let dt = x.dtype();
    let n = x.dims()[0];
    let centres: Vec<f64> = (0..classes).map(|k| k as f64).collect();
    let c = Tensor::<1>::from_data(TensorData::new(centres, [classes]), (&x.device(), x.dtype()));
    let u = x.clone().reshape([n, 1]) - c.reshape([1, classes]);
    let v = u.clone().abs();
    let dans1 = v.clone().lower_elem(1.0).float().cast(dt);
    let dans2 = v.clone().greater_equal_elem(1.0).float().cast(dt) * v.clone().lower_elem(2.0).float().cast(dt);
    let deux_moins = v.clone().neg().add_scalar(2.0);
    let v2 = v.clone().powi_scalar(2);
    let w = dans1.clone() * (v2.clone().neg().add_scalar(2.0 / 3.0) + v2.clone() * v.clone() * 0.5)
        + dans2.clone() * deux_moins.clone().powi_scalar(3) * (1.0 / 6.0);
    let dw = derivee.then(|| {
        let signe = u.greater_elem(0.0).float().cast(dt) * 2.0 - 1.0;
        signe * (dans1 * (v.clone() * -2.0 + v2 * 1.5) + dans2 * deux_moins.powi_scalar(2) * -0.5)
    });
    (w, dw)
}

/// IM de `a` (référence) et `b` dans le masque, et ∂IM/∂b (forme de `b`). `bornes_a`, `bornes_b` : voir [`Bornes`].
pub fn im_gradient(
    a: &Tensor<1>,
    b: &Tensor<1>,
    masque: &Tensor<1>,
    classes: usize,
    bornes_a: Bornes,
    bornes_b: Bornes,
) -> (f64, Tensor<1>) {
    assert!(classes >= 6, "au moins 6 classes");
    let n = a.dims()[0];
    let z = sommes(vec![masque.clone()])[0];
    let (xa, _, _) = classer(a, bornes_a, classes);
    let (xb, dedans_b, echelle_b) = classer(b, bornes_b, classes);
    let (wa, _) = bspline(&xa, classes, false);
    let (wb, dwb) = bspline(&xb, classes, true);
    let wa = wa * masque.clone().reshape([n, 1]);
    // histogramme joint (B × B), lu sur l'hôte
    let p: Vec<f64> = wa
        .clone()
        .transpose()
        .matmul(wb)
        .reshape([classes * classes])
        .into_data()
        .iter::<f64>()
        .map(|x| x / z)
        .collect();
    let pa: Vec<f64> = (0..classes)
        .map(|k| (0..classes).map(|l| p[k * classes + l]).sum())
        .collect();
    let pb: Vec<f64> = (0..classes)
        .map(|l| (0..classes).map(|k| p[k * classes + l]).sum())
        .collect();
    let mut im = 0.0;
    let mut g = vec![0.0; classes * classes];
    for k in 0..classes {
        for l in 0..classes {
            let pkl = p[k * classes + l];
            if pkl > 0.0 {
                im += pkl * (pkl / (pa[k] * pb[l])).ln();
                g[k * classes + l] = (pkl / pb[l]).ln();
            }
        }
    }
    let g = Tensor::<1>::from_data(TensorData::new(g, [classes * classes]), (&a.device(), a.dtype()))
        .reshape([classes, classes]);
    // Σ_l (Wa G)[n, l] β₃′(bₙ − l)
    let t = wa.matmul(g) * dwb.expect("dérivée demandée");
    let gb = t.sum_dim(1).reshape([n]) * dedans_b * (echelle_b / z);
    (im, gb)
}

/// IM seule, bornes prises sur chaque volume dans le masque.
pub fn im(a: &Tensor<1>, b: &Tensor<1>, masque: &Tensor<1>, classes: usize) -> f64 {
    im_gradient(
        a,
        b,
        masque,
        classes,
        Bornes::centiles(a, masque),
        Bornes::centiles(b, masque),
    )
    .0
}

/// M⁻¹ = S⁻¹ Rᵀ pour M = R S, et ses dérivées par rapport aux angles et aux log sⱼ.
fn inverse(angles: &[f64], log_s: &[f64]) -> (M3, [M3; 3], [M3; 3]) {
    let (r, dr) = rotation(angles);
    let sinv: M3 = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { (-log_s[i]).exp() } else { 0.0 }));
    let mi = mul(&sinv, &transposee(&r));
    let d_angles = dr.map(|d| mul(&sinv, &transposee(&d)));
    // d(S⁻¹)/d log sⱼ = −Eⱼⱼ S⁻¹ : la ligne j de M⁻¹, changée de signe
    let d_s = std::array::from_fn(|j| std::array::from_fn(|i| if i == j { mi[i].map(|x| -x) } else { [0.0; 3] }));
    (mi, d_angles, d_s)
}

/// Gradient de la perte −IM du recalage : (perte, d/d angles, d/d t, d/d log s).
type PerteContrastes = (f64, [f64; 3], [f64; 3], [f64; 3]);

/// Ce que le recalage garde fixe pendant un palier : référence et mobile floutés, grille, masque, bornes, classes.
pub struct Palier {
    pub reference: Volume,
    pub mobile: Volume,
    pub grille: Grille,
    pub masque: Tensor<1>,
    pub bornes_reference: Bornes,
    pub bornes_mobile: Bornes,
    pub classes: usize,
}

impl Palier {
    /// Palier de flou `sigma_mm` (0 : sans flou). L'IM est calculée sur **toute la grille** de la référence, fond
    /// compris : restreinte à la tête de la référence (masque de G6.1), elle préférait un mobile rétréci de 2 à 4 %
    /// (le bord flou de la tête apparié au fond du mobile ; essai du 2026-12-08 sur le fantôme synthétique de
    /// `tests/contrastes.rs`). Les bornes des classes restent prises dans la tête de chaque volume (flou 2 voxels, 10 %
    /// du maximum).
    pub fn nouveau(
        reference: &Array3<f32>,
        mobile: &Array3<f32>,
        sigma_mm: f64,
        classes: usize,
        device: &Device,
    ) -> Self {
        let flou = |v: &Array3<f32>| {
            if sigma_mm > 0.0 {
                flou_f32(v, sigma_mm / PAS)
            } else {
                v.clone()
            }
        };
        let tete = masque_seuil(&flou_f32(reference, 2.0), device);
        let masque = tete.ones_like();
        let r = Volume::depuis(&flou(reference), device);
        let mv = Volume::depuis(&flou(mobile), device);
        let masque_mobile = masque_seuil(&flou_f32(mobile, 2.0), device);
        Self {
            bornes_reference: Bornes::centiles(&r.valeurs, &tete),
            bornes_mobile: Bornes::centiles(&mv.valeurs, &masque_mobile),
            grille: Grille::nouvelle(reference.dim().into(), device),
            reference: r,
            mobile: mv,
            masque,
            classes,
        }
    }

    /// −IM et son gradient en (angles en radians, t en mm, log s).
    pub fn perte_gradient(&self, angles: &[f64], t: &[f64], log_s: &[f64]) -> PerteContrastes {
        let (mi, da, ds) = inverse(angles, log_s);
        let (pos, d) = positions(&self.grille, &mi, t, self.mobile.dims);
        let (w, dw) = echantillonner_colonnes(&self.mobile, &pos, true);
        let (im, gb) = im_gradient(
            &self.reference.valeurs,
            &w,
            &self.masque,
            self.classes,
            self.bornes_reference,
            self.bornes_mobile,
        );
        let (g_mi, g_t) = gradient_transformation(&gb.neg(), &dw.unwrap(), &d, &mi);
        (
            -im,
            std::array::from_fn(|k| produit_scalaire(&g_mi, &da[k])),
            g_t,
            std::array::from_fn(|j| produit_scalaire(&g_mi, &ds[j])),
        )
    }
}

/// Réglages du recalage entre contrastes.
#[derive(Clone, Debug)]
pub struct ReglagesContrastes {
    /// Nombre de classes de l'histogramme joint.
    pub classes: usize,
    /// Paliers : (σ du flou en mm, nombre de pas).
    pub paliers: Vec<(f64, usize)>,
    pub lr_angles: f64,
    pub lr_translation: f64,
    pub lr_log_echelles: f64,
}

impl Default for ReglagesContrastes {
    fn default() -> Self {
        Self {
            classes: 32,
            paliers: vec![(4.0, 200), (2.0, 200)],
            lr_angles: 2e-3,
            lr_translation: 0.2,
            lr_log_echelles: 1e-3,
        }
    }
}

/// Sortie du recalage T2w → T1w : x_ref = m x_mobile + t (mm, grilles isotropes de pas [`PAS`]).
#[derive(Clone, Debug)]
pub struct RecalageContrastes {
    pub m: M3,
    pub t: [f64; 3],
    pub angles_deg: [f64; 3],
    pub echelles: [f64; 3],
    /// IM au départ (premier palier) et à la fin (dernier palier).
    pub im_depart: f64,
    pub im: f64,
    /// IM de l'identité au dernier palier, et si l'identité a été gardée (IM finale pas meilleure).
    pub im_identite: f64,
    pub identite_gardee: bool,
}

/// Recale `mobile` (|u| du T2w) sur `reference` (|u| du T1w), deux volumes sur une grille isotrope de pas [`PAS`], dans le
/// même repère de la machine (même séance), départ à l'identité.
pub fn recaler_contrastes(
    reference: &Array3<f32>,
    mobile: &Array3<f32>,
    reglages: &ReglagesContrastes,
    device: &Device,
) -> RecalageContrastes {
    let (mut angles, mut t, mut log_s) = (vec![0.0; 3], vec![0.0; 3], vec![0.0; 3]);
    let mut im_depart = None;
    let mut im_fin = f64::NAN;
    let mut im_identite = f64::NAN;
    for &(sigma_mm, n_pas) in &reglages.paliers {
        let palier = Palier::nouveau(reference, mobile, sigma_mm, reglages.classes, device);
        im_identite = -palier.perte_gradient(&[0.0; 3], &[0.0; 3], &[0.0; 3]).0;
        let (mut adam_a, mut adam_t, mut adam_s) = (AdamHote::nouveau(3), AdamHote::nouveau(3), AdamHote::nouveau(3));
        for _ in 0..n_pas {
            let (perte, ga, gt, gs) = palier.perte_gradient(&angles, &t, &log_s);
            im_depart.get_or_insert(-perte);
            adam_a.pas(&mut angles, &ga, reglages.lr_angles);
            adam_t.pas(&mut t, &gt, reglages.lr_translation);
            adam_s.pas(&mut log_s, &gs, reglages.lr_log_echelles);
        }
        im_fin = -palier.perte_gradient(&angles, &t, &log_s).0;
    }
    // garde-fou : au dernier palier, l'identité (même séance, tête non déplacée) l'emporte si elle a une IM au moins égale
    let identite_gardee = im_fin.partial_cmp(&im_identite) != Some(std::cmp::Ordering::Greater);
    if identite_gardee {
        (angles, t, log_s) = (vec![0.0; 3], vec![0.0; 3], vec![0.0; 3]);
        im_fin = im_identite;
    }
    let (r, _) = rotation(&angles);
    let s: [f64; 3] = std::array::from_fn(|i| log_s[i].exp());
    RecalageContrastes {
        m: std::array::from_fn(|i| std::array::from_fn(|j| r[i][j] * s[j])),
        t: [t[0], t[1], t[2]],
        angles_deg: std::array::from_fn(|i| angles[i] * 180.0 / PI),
        echelles: s,
        im_depart: im_depart.unwrap_or(0.0),
        im: im_fin,
        im_identite,
        identite_gardee,
    }
}
