//! Recalage des plans (docs/ULF.md, G6), étages rigide (G6.1) et échelle de lecture κ (G6.2) : portage de
//! `mo_register.py` (`register`, `register_readout_scale`) de fmi @ 904827d.
//!
//! Les images |u| de l'étape 1 des trois plans sont ramenées sur une grille isotrope de pas 2 mm ([`iso2mm`]). Le plan
//! yz sert de référence.
//!
//! **Rigide** (plans xy et zx) : permutation des axes fixée par le plan ([`permutation_plan`]) ; les huit retournements
//! sont essayés sur les volumes floutés (σ = 2 voxels), chacun avec la translation entière qui maximise la corrélation
//! croisée circulaire ([`meilleur_decalage`]) ; puis trois angles et trois translations par Adam sur l'opposé de la NCC
//! dans le masque de la référence (paliers de flou 4 mm puis 2 mm, 150 pas chacun, lr 2e-3 pour les angles et 0,2 mm
//! pour les translations, Adam remis à zéro à chaque palier).
//!
//! **Échelle κ** : un facteur de lecture commun (axe natif 0), x_ref = R P diag(κ, 1, 1) x_natif + t, estimé avec les
//! transformations rigides des plans xy et zx (yz : identité, rééchantillonné lui aussi par κ), en maximisant la somme
//! des NCC contre yz (masque recalculé à chaque pas sur la référence rééchantillonnée ; flou 4 puis 2 mm, 200 pas
//! chacun ; départ κ = 0,9).
//!
//! Rééchantillonnage ([`echantillonner`]) : interpolation trilinéaire, voisins hors du volume nuls, comme `grid_sample`
//! (`align_corners=True`, `padding_mode="zeros"`) ; le gradient passe par les poids (les indices des coins sont
//! constants par morceaux), comme celui de `grid_sample` par rapport à la grille. Les volumes floutés sont calculés sur
//! l'hôte en `f64` puis passés en `f32`, comme fmi (`gaussian_blur_3d` en `double`, puis `.float()`). L'Adam des sept
//! paramètres (au plus) tourne sur l'hôte en `f64`.

use std::f64::consts::PI;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use ndarray::{Array3, Axis};
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

use crate::produit::produit;

/// Pas (mm) de la grille isotrope du recalage.
pub const PAS: f64 = 2.0;

/// Permutation des axes du plan : l'axe de référence i est l'axe natif `perm[i]` (`mo_register.PERMS`).
pub fn permutation_plan(nom: &str) -> Option<[usize; 3]> {
    match nom {
        "yz" => Some([0, 1, 2]),
        "xy" => Some([1, 2, 0]),
        "zx" => Some([2, 0, 1]),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Hôte : TF, zéro-remplissage, flou, corrélation croisée

fn tf_axe(a: &mut Array3<Complex64>, axe: usize, inverse: bool, centree: bool) {
    let n = a.len_of(Axis(axe));
    let mut planner = FftPlanner::new();
    let f = if inverse {
        planner.plan_fft_inverse(n)
    } else {
        planner.plan_fft_forward(n)
    };
    let mut tampon = vec![Complex64::new(0.0, 0.0); n];
    for mut ligne in a.lanes_mut(Axis(axe)) {
        for i in 0..n {
            // ifftshift : sortie[i] = entrée[(i + n/2) mod n]
            tampon[i] = if centree { ligne[(i + n / 2) % n] } else { ligne[i] };
        }
        f.process(&mut tampon);
        for i in 0..n {
            // fftshift : sortie[i] = entrée[(i + n − n/2) mod n]
            ligne[i] = if centree {
                tampon[(i + n - n / 2) % n]
            } else {
                tampon[i]
            };
        }
    }
}

/// |u| sur la grille isotrope (`mo_register.iso2mm`) : u natif (n, n, n₂) → (n, n, n) par zéro-remplissage centré de
/// l'axe 2 dans l'espace de Fourier (TF centrée non normalisée, inverse divisée par n³), en `f64`, puis `f32`.
pub fn iso2mm(u: &Array3<Complex64>) -> Array3<f32> {
    let (n, n1, n2) = u.dim();
    assert_eq!(n, n1, "plan non carré : {:?}", u.dim());
    assert!(n2 <= n);
    let mut k = u.clone();
    for axe in 0..3 {
        tf_axe(&mut k, axe, false, true);
    }
    let mut kh = Array3::from_elem((n, n, n), Complex64::new(0.0, 0.0));
    let debut = n / 2 - n2 / 2;
    kh.slice_mut(ndarray::s![.., .., debut..debut + n2]).assign(&k);
    for axe in 0..3 {
        tf_axe(&mut kh, axe, true, true);
    }
    let echelle = 1.0 / (n * n * n) as f64;
    kh.mapv(|z| (z.norm() * echelle) as f32)
}

/// Flou gaussien (`utils_cpr.gaussian_blur_3d`) d'écart-type `sigma` voxels sur les trois axes, en `f64` : noyau
/// tronqué à max(1, arrondi(3σ)) voxels, normalisé, bords à zéro (comme [`crate::separable::matrice_flou`]).
pub fn flou_hote(v: &Array3<f64>, sigma: f64) -> Array3<f64> {
    if sigma <= 0.0 {
        return v.clone();
    }
    let r = ((3.0 * sigma).round_ties_even() as i64).max(1);
    let noyau: Vec<f64> = (-r..=r).map(|t| (-0.5 * (t as f64 / sigma).powi(2)).exp()).collect();
    let somme: f64 = noyau.iter().sum();
    let noyau: Vec<f64> = noyau.iter().map(|k| k / somme).collect();
    let mut x = v.clone();
    for axe in 0..3 {
        let n = x.len_of(Axis(axe)) as i64;
        let mut y = Array3::<f64>::zeros(x.dim());
        for (entree, mut sortie) in x.lanes(Axis(axe)).into_iter().zip(y.lanes_mut(Axis(axe))) {
            for i in 0..n {
                let mut s = 0.0;
                for t in -r..=r {
                    let j = i + t;
                    if (0..n).contains(&j) {
                        s += noyau[(t + r) as usize] * entree[j as usize];
                    }
                }
                sortie[i as usize] = s;
            }
        }
        x = y;
    }
    x
}

/// Flou de [`flou_hote`] d'un volume `f32`, rendu en `f32` (`blur(v.double(), σ).float()`).
pub fn flou_f32(v: &Array3<f32>, sigma: f64) -> Array3<f32> {
    flou_hote(&v.mapv(f64::from), sigma).mapv(|x| x as f32)
}

/// Volume permuté puis retourné (`mo_orientation.apply`) : v_ref = v.permute(perm).flip(axes retournés).
pub fn orienter(v: &Array3<f32>, perm: [usize; 3], retournements: [bool; 3]) -> Array3<f32> {
    let mut w = v.clone().permuted_axes(perm);
    for (a, &r) in retournements.iter().enumerate() {
        if r {
            w.invert_axis(Axis(a));
        }
    }
    w.as_standard_layout().to_owned()
}

/// Translation entière circulaire maximisant la corrélation de `reference` et `mobile` (centrés), et NCC
/// correspondante (`mo_orientation.best_shift`) ; composantes ramenées dans (−n/2, n/2].
pub fn meilleur_decalage(reference: &Array3<f32>, mobile: &Array3<f32>) -> ([i64; 3], f64) {
    let centrer = |v: &Array3<f32>| {
        let m = v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
        v.mapv(|x| f64::from(x) - m)
    };
    let (a, b) = (centrer(reference), centrer(mobile));
    let tf = |v: &Array3<f64>| {
        let mut c = v.mapv(|x| Complex64::new(x, 0.0));
        for axe in 0..3 {
            tf_axe(&mut c, axe, false, false);
        }
        c
    };
    let (fa, fb) = (tf(&a), tf(&b));
    let mut xc = ndarray::Zip::from(&fa).and(&fb).map_collect(|x, y| x * y.conj());
    for axe in 0..3 {
        tf_axe(&mut xc, axe, true, false);
    }
    let n_tot = xc.len() as f64;
    let (mut meilleur, mut idx) = (f64::NEG_INFINITY, (0, 0, 0));
    for (i, z) in xc.indexed_iter() {
        if z.re > meilleur {
            meilleur = z.re;
            idx = i;
        }
    }
    let dims = xc.dim();
    let n = [dims.0, dims.1, dims.2];
    let i = [idx.0, idx.1, idx.2];
    let decalage = std::array::from_fn(|k| {
        let s = i[k] as i64;
        if s <= n[k] as i64 / 2 {
            s
        } else {
            s - n[k] as i64
        }
    });
    let norme = |v: &Array3<f64>| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    (decalage, meilleur / n_tot / (norme(&a) * norme(&b)))
}

// ---------------------------------------------------------------------------------------------------------------------
// Dispositif : rééchantillonnage dérivable, NCC

/// Volume sur le dispositif, aplati.
#[derive(Clone, Debug)]
pub struct Volume {
    pub valeurs: Tensor<1>,
    pub dims: [usize; 3],
}

impl Volume {
    pub fn depuis(v: &Array3<f32>, device: &Device) -> Self {
        let (a, b, c) = v.dim();
        let valeurs: Vec<f32> = v.iter().copied().collect();
        Self {
            valeurs: Tensor::from_data(TensorData::new(valeurs, [a * b * c]), (device, DType::F32)),
            dims: [a, b, c],
        }
    }

    pub fn vers_hote(&self) -> Array3<f32> {
        let v = self
            .valeurs
            .clone()
            .try_into_data_dtype(DType::F32)
            .unwrap()
            .try_to_vec::<f32>()
            .unwrap();
        Array3::from_shape_vec((self.dims[0], self.dims[1], self.dims[2]), v).unwrap()
    }
}

/// Interpolation trilinéaire de `v` aux positions `p` ((M, 3), indices fractionnaires), voisins hors du volume nuls.
pub fn echantillonner(v: &Volume, p: Tensor<2>) -> Tensor<1> {
    let [m, _] = p.dims();
    let n = v.dims;
    let bas = p.clone().detach().floor();
    let frac = p - bas.clone();
    let bas = bas.int();
    let colonne = |t: &Tensor<2>, a: usize| t.clone().slice([0..m, a..a + 1]).reshape([m]);
    let colonne_i = |t: &Tensor<2, Int>, a: usize| t.clone().slice([0..m, a..a + 1]).reshape([m]);
    let mut somme: Option<Tensor<1>> = None;
    for coin in 0..8usize {
        let d = [(coin >> 2) & 1, (coin >> 1) & 1, coin & 1];
        let mut indice: Option<Tensor<1, Int>> = None;
        let mut poids: Option<Tensor<1>> = None;
        for a in 0..3 {
            let i = colonne_i(&bas, a) + d[a] as i64;
            let dedans = i.clone().greater_equal_elem(0).float() * i.clone().lower_equal_elem(n[a] as i64 - 1).float();
            let f = colonne(&frac, a);
            let w = if d[a] == 0 { f.neg() + 1.0 } else { f } * dedans;
            let pas: usize = n[a + 1..].iter().product();
            let i = i.clamp(0, n[a] as i64 - 1) * pas as i64;
            indice = Some(match indice {
                Some(s) => s + i,
                None => i,
            });
            poids = Some(match poids {
                Some(s) => s * w,
                None => w,
            });
        }
        let terme = v.valeurs.clone().gather(0, indice.unwrap()) * poids.unwrap();
        somme = Some(match somme {
            Some(s) => s + terme,
            None => terme,
        });
    }
    somme.unwrap()
}

/// Coordonnées (mm, (M, 3)) des voxels d'une grille de `dims` voxels de pas [`PAS`], origine au voxel n/2.
pub fn grille_mm(dims: [usize; 3], device: &Device) -> Tensor<2> {
    let m: usize = dims.iter().product();
    let mut v = Vec::with_capacity(3 * m);
    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                for (a, i) in [i0, i1, i2].into_iter().enumerate() {
                    v.push(((i as i64 - (dims[a] / 2) as i64) as f64 * PAS) as f32);
                }
            }
        }
    }
    Tensor::from_data(TensorData::new(v, [m, 3]), (device, DType::F32))
}

/// Volume natif `v` vu dans le repère de référence (grille `g`, mm) par x_ref = M x_natif + t, avec `mi` = M⁻¹ :
/// x_natif = M⁻¹ (x_ref − t), puis indices x_natif / pas + n/2 (`mo_register.warp_to_ref`, `resample_to_ref`).
pub fn vers_reference(v: &Volume, g: &Tensor<2>, mi: Tensor<2>, t: Tensor<1>) -> Tensor<1> {
    let [m, _] = g.dims();
    let x = produit(g.clone() - t.reshape([1, 3]), mi.transpose());
    let centre: Vec<f32> = v.dims.iter().map(|&n| (n / 2) as f32).collect();
    let centre = Tensor::<1>::from_data(TensorData::new(centre, [3]), (&x.device(), DType::F32)).reshape([1, 3]);
    let _ = m;
    echantillonner(v, x / PAS + centre)
}

/// NCC de `a` et `b` dans le masque `masque` (0 ou 1) : `mo_register.ncc` (a[masque] centré, etc.).
pub fn ncc(a: Tensor<1>, b: Tensor<1>, masque: &Tensor<1>) -> Tensor<1> {
    let n = masque.clone().sum();
    let ma = (a.clone() * masque.clone()).sum() / n.clone();
    let mb = (b.clone() * masque.clone()).sum() / n;
    let a = (a - ma) * masque.clone();
    let b = (b - mb) * masque.clone();
    let num = (a.clone() * b.clone()).sum();
    let den = a.powi_scalar(2).sum().sqrt() * b.powi_scalar(2).sum().sqrt() + 1e-12;
    num / den
}

fn scalaire(t: Tensor<1>) -> f64 {
    t.try_into_data_dtype(DType::F64).unwrap().try_to_vec::<f64>().unwrap()[0]
}

fn vecteur(t: Tensor<1>) -> Vec<f64> {
    t.try_into_data_dtype(DType::F64).unwrap().try_to_vec::<f64>().unwrap()
}

/// Feuille dérivable (f32) depuis des valeurs de l'hôte.
fn feuille(v: &[f64], device: &Device) -> Tensor<1> {
    let v: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let n = v.len();
    Tensor::<1>::from_data(TensorData::new(v, [n]), (device, DType::F32)).require_grad()
}

fn constante(v: &[f64], device: &Device) -> Tensor<1> {
    let v: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let n = v.len();
    Tensor::<1>::from_data(TensorData::new(v, [n]), (device, DType::F32))
}

fn matrice3(e: Vec<Tensor<1>>) -> Tensor<2> {
    Tensor::cat(e, 0).reshape([3, 3])
}

/// Rotation (angles d'Euler autour des axes 0, 1, 2 ; `mo_operators.rotation_matrix`) : R = R₂ R₁ R₀.
pub fn rotation(angles: &Tensor<1>) -> Tensor<2> {
    let a = |i: usize| angles.clone().slice(i..i + 1);
    let (c, s) = (|i| a(i).cos(), |i| a(i).sin());
    let un = a(0).ones_like();
    let zero = a(0).zeros_like();
    let r0 = matrice3(vec![
        un.clone(),
        zero.clone(),
        zero.clone(),
        zero.clone(),
        c(0),
        s(0).neg(),
        zero.clone(),
        s(0),
        c(0),
    ]);
    let r1 = matrice3(vec![
        c(1),
        zero.clone(),
        s(1),
        zero.clone(),
        un.clone(),
        zero.clone(),
        s(1).neg(),
        zero.clone(),
        c(1),
    ]);
    let r2 = matrice3(vec![
        c(2),
        s(2).neg(),
        zero.clone(),
        s(2),
        c(2),
        zero.clone(),
        zero.clone(),
        zero,
        un,
    ]);
    produit(produit(r2, r1), r0)
}

/// Permutation signée P (x_ref = P x_natif ; `mo_operators.signed_permutation`), en `f64`.
pub fn permutation_signee(perm: [usize; 3], retournements: [bool; 3]) -> [[f64; 3]; 3] {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        m[i][perm[i]] = if retournements[i] { -1.0 } else { 1.0 };
    }
    m
}

fn tenseur_matrice(m: [[f64; 3]; 3], device: &Device) -> Tensor<2> {
    let v: Vec<f32> = m.iter().flatten().map(|&x| x as f32).collect();
    Tensor::from_data(TensorData::new(v, [3, 3]), (device, DType::F32))
}

/// Adam de `torch.optim.Adam` (β = (0,9 ; 0,999), ε = 1e-8) sur un vecteur de l'hôte, en `f64`.
#[derive(Clone, Debug)]
struct AdamHote {
    m: Vec<f64>,
    v: Vec<f64>,
    pas: i32,
}

impl AdamHote {
    fn nouveau(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            pas: 0,
        }
    }

    fn pas(&mut self, x: &mut [f64], g: &[f64], lr: f64) {
        self.pas += 1;
        let bc1 = 1.0 - 0.9f64.powi(self.pas);
        let bc2 = 1.0 - 0.999f64.powi(self.pas);
        for i in 0..x.len() {
            self.m[i] += (g[i] - self.m[i]) * (1.0 - 0.9);
            self.v[i] = self.v[i] * 0.999 + (1.0 - 0.999) * g[i] * g[i];
            let denom = (self.v[i].sqrt() / bc2.sqrt()) + 1e-8;
            x[i] -= lr / bc1 * self.m[i] / denom;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// G6.1 : rigide

/// Réglages des paliers : (σ du flou en mm, nombre de pas).
#[derive(Clone, Debug)]
pub struct ReglagesRecalage {
    pub paliers_rigide: Vec<(f64, usize)>,
    pub paliers_kappa: Vec<(f64, usize)>,
    pub lr_angles: f64,
    pub lr_translation: f64,
    pub lr_log_kappa: f64,
    pub kappa_depart: f64,
}

impl Default for ReglagesRecalage {
    fn default() -> Self {
        Self {
            paliers_rigide: vec![(4.0, 150), (2.0, 150)],
            paliers_kappa: vec![(4.0, 200), (2.0, 200)],
            lr_angles: 2e-3,
            lr_translation: 0.2,
            lr_log_kappa: 2e-3,
            kappa_depart: 0.9,
        }
    }
}

/// Sortie du recalage rigide d'un plan sur yz.
#[derive(Clone, Debug)]
pub struct Rigide {
    pub perm: [usize; 3],
    pub retournements: [bool; 3],
    /// Translation entière (voxels) du retournement choisi.
    pub decalage: [i64; 3],
    /// NCC des huit retournements (ordre de `itertools.product((False, True), repeat=3)`).
    pub scores: Vec<f64>,
    pub angles_deg: [f64; 3],
    pub translation_mm: [f64; 3],
    /// NCC finale (flou 1 voxel) et NCC du meilleur retournement.
    pub ncc: f64,
    pub ncc_retournements: f64,
    /// Perte et gradient (angles en radians, translation en mm) au départ du premier palier.
    pub perte0: f64,
    pub grad0_angles: [f64; 3],
    pub grad0_translation: [f64; 3],
}

fn masque_seuil(v: &Array3<f32>, device: &Device) -> Tensor<1> {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let m: Vec<f32> = v.iter().map(|&x| if x > 0.1 * max { 1.0 } else { 0.0 }).collect();
    let n = m.len();
    Tensor::from_data(TensorData::new(m, [n]), (device, DType::F32))
}

fn tableau3(v: &[f64]) -> [f64; 3] {
    [v[0], v[1], v[2]]
}

/// Recalage rigide de `mobile` (grille isotrope, repère natif du plan) sur `reference` (yz), `mo_register.register`.
/// `device` doit porter l'autodiff.
pub fn rigide(
    reference: &Array3<f32>,
    mobile: &Array3<f32>,
    perm: [usize; 3],
    reglages: &ReglagesRecalage,
    device: &Device,
) -> Rigide {
    let (ref4, mob4) = (flou_f32(reference, 2.0), flou_f32(mobile, 2.0));
    let mut scores = Vec::with_capacity(8);
    let mut meilleur: Option<(f64, [bool; 3], [i64; 3])> = None;
    for code in 0..8usize {
        let r = [(code >> 2) & 1 == 1, (code >> 1) & 1 == 1, code & 1 == 1];
        let (d, s) = meilleur_decalage(&ref4, &orienter(&mob4, perm, r));
        scores.push(s);
        if meilleur.is_none_or(|b| s > b.0) {
            meilleur = Some((s, r, d));
        }
    }
    let (ncc_retournements, retournements, decalage) = meilleur.unwrap();
    let p = permutation_signee(perm, retournements);
    // M = R P, M⁻¹ = Pᵀ Rᵀ
    let pt = tenseur_matrice(p, device).transpose();
    let masque = masque_seuil(&ref4, device);
    let g = grille_mm(reference.dim().into(), device);
    let mut angles = vec![0.0; 3];
    let mut t: Vec<f64> = decalage.iter().map(|&d| (d as f64 * PAS) as f32 as f64).collect();
    let mut depart = None;
    for &(sigma_mm, n_pas) in &reglages.paliers_rigide {
        let r = Volume::depuis(&flou_f32(reference, sigma_mm / PAS), device);
        let mv = Volume::depuis(&flou_f32(mobile, sigma_mm / PAS), device);
        let (mut adam_a, mut adam_t) = (AdamHote::nouveau(3), AdamHote::nouveau(3));
        for _ in 0..n_pas {
            let (fa, ft) = (feuille(&angles, device), feuille(&t, device));
            let mi = produit(pt.clone(), rotation(&fa).transpose());
            let w = vers_reference(&mv, &g, mi, ft.clone());
            let perte = ncc(r.valeurs.clone(), w, &masque).neg();
            let grads = perte.backward();
            let ga = vecteur(Tensor::from_inner(fa.grad(&grads).unwrap()));
            let gt = vecteur(Tensor::from_inner(ft.grad(&grads).unwrap()));
            if depart.is_none() {
                depart = Some((scalaire(perte), tableau3(&ga), tableau3(&gt)));
            }
            adam_a.pas(&mut angles, &ga, reglages.lr_angles);
            adam_t.pas(&mut t, &gt, reglages.lr_translation);
        }
    }
    // NCC finale, flou 1 voxel des deux côtés
    let mi = produit(pt, rotation(&constante(&angles, device)).transpose());
    let w = vers_reference(&Volume::depuis(mobile, device), &g, mi, constante(&t, device));
    let w = Volume {
        valeurs: w,
        dims: reference.dim().into(),
    }
    .vers_hote();
    let ncc_finale = scalaire(ncc(
        Volume::depuis(&flou_f32(reference, 1.0), device).valeurs,
        Volume::depuis(&flou_f32(&w, 1.0), device).valeurs,
        &masque,
    ));
    let (perte0, grad0_angles, grad0_translation) = depart.unwrap_or((0.0, [0.0; 3], [0.0; 3]));
    Rigide {
        perm,
        retournements,
        decalage,
        scores,
        angles_deg: std::array::from_fn(|i| angles[i] * 180.0 / PI),
        translation_mm: tableau3(&t),
        ncc: ncc_finale,
        ncc_retournements,
        perte0,
        grad0_angles,
        grad0_translation,
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// G6.2 : échelle de lecture κ

/// Transformation d'un plan après G6.2 : x_ref = m x_natif + t (mm, grille isotrope).
#[derive(Clone, Debug)]
pub struct PlanKappa {
    pub m: [[f64; 3]; 3],
    pub t: [f64; 3],
    pub angles_deg: [f64; 3],
    pub ncc: f64,
    /// Gradient au départ du premier palier (absent pour yz).
    pub grad0_angles: Option<[f64; 3]>,
    pub grad0_translation: Option<[f64; 3]>,
}

/// Sortie de G6.2.
#[derive(Clone, Debug)]
pub struct Kappa {
    pub kappa: f64,
    pub plans: Vec<(String, PlanKappa)>,
    pub perte0: f64,
    pub grad0_log_kappa: f64,
}

/// État de départ d'un plan pour G6.2 : orientation et transformation rigide de G6.1 (yz : identité).
#[derive(Clone, Debug)]
pub struct DepartKappa {
    pub perm: [usize; 3],
    pub retournements: [bool; 3],
    pub angles_deg: [f64; 3],
    pub translation_mm: [f64; 3],
}

impl From<&Rigide> for DepartKappa {
    fn from(r: &Rigide) -> Self {
        Self {
            perm: r.perm,
            retournements: r.retournements,
            angles_deg: r.angles_deg,
            translation_mm: r.translation_mm,
        }
    }
}

/// Perte, gradient en log κ et gradients (angles, translation) des plans autres que yz, au départ.
type DepartGradient = (f64, f64, Vec<([f64; 3], [f64; 3])>);

/// κ commun et transformations rigides (`mo_register.register_readout_scale`). `volumes` : (nom, |u| isotrope), yz
/// compris ; `departs` : même ordre. `device` doit porter l'autodiff.
pub fn echelle_lecture(
    volumes: &[(String, Array3<f32>)],
    departs: &[DepartKappa],
    reglages: &ReglagesRecalage,
    device: &Device,
) -> Kappa {
    let iyz = volumes.iter().position(|(n, _)| n == "yz").expect("plan yz");
    let dims: [usize; 3] = volumes[iyz].1.dim().into();
    let g = grille_mm(dims, device);
    let pts: Vec<Tensor<2>> = departs
        .iter()
        .map(|d| tenseur_matrice(permutation_signee(d.perm, d.retournements), device).transpose())
        .collect();
    let mut log_k = vec![reglages.kappa_depart.ln()];
    let mut angles: Vec<Vec<f64>> = departs
        .iter()
        .map(|d| d.angles_deg.iter().map(|a| a.to_radians()).collect())
        .collect();
    let mut t: Vec<Vec<f64>> = departs.iter().map(|d| d.translation_mm.to_vec()).collect();
    // M⁻¹ = D⁻¹ Pᵀ Rᵀ, D = diag(κ, 1, 1)
    let inverse = |lk: &Tensor<1>, a: &Tensor<1>, p: usize| {
        let un = lk.ones_like();
        let dinv = matrice3(vec![
            lk.clone().neg().exp(),
            un.zeros_like(),
            un.zeros_like(),
            un.zeros_like(),
            un.clone(),
            un.zeros_like(),
            un.zeros_like(),
            un.zeros_like(),
            un,
        ]);
        produit(dinv, produit(pts[p].clone(), rotation(a).transpose()))
    };
    let autres: Vec<usize> = (0..volumes.len()).filter(|&p| p != iyz).collect();
    let mut depart: Option<DepartGradient> = None;
    for &(sigma_mm, n_pas) in &reglages.paliers_kappa {
        let bl: Vec<Volume> = volumes
            .iter()
            .map(|(_, v)| Volume::depuis(&flou_f32(v, sigma_mm / PAS), device))
            .collect();
        let mut adam_k = AdamHote::nouveau(1);
        let mut adam_a: Vec<AdamHote> = (0..volumes.len()).map(|_| AdamHote::nouveau(3)).collect();
        let mut adam_t: Vec<AdamHote> = (0..volumes.len()).map(|_| AdamHote::nouveau(3)).collect();
        for _ in 0..n_pas {
            let lk = feuille(&log_k, device);
            let fa: Vec<Tensor<1>> = (0..volumes.len())
                .map(|p| {
                    if p == iyz {
                        constante(&angles[p], device)
                    } else {
                        feuille(&angles[p], device)
                    }
                })
                .collect();
            let ft: Vec<Tensor<1>> = (0..volumes.len())
                .map(|p| {
                    if p == iyz {
                        constante(&t[p], device)
                    } else {
                        feuille(&t[p], device)
                    }
                })
                .collect();
            let r = vers_reference(&bl[iyz], &g, inverse(&lk, &fa[iyz], iyz), ft[iyz].clone());
            let max = r.clone().detach().max();
            let masque = r.clone().detach().greater(max * 0.1).float();
            let mut perte: Option<Tensor<1>> = None;
            for &p in &autres {
                let w = vers_reference(&bl[p], &g, inverse(&lk, &fa[p], p), ft[p].clone());
                let terme = ncc(r.clone(), w, &masque).neg();
                perte = Some(match perte {
                    Some(s) => s + terme,
                    None => terme,
                });
            }
            let perte = perte.unwrap();
            let grads = perte.backward();
            let gk = vecteur(Tensor::from_inner(lk.grad(&grads).unwrap()));
            let mut gp = Vec::new();
            for &p in &autres {
                let ga = vecteur(Tensor::from_inner(fa[p].grad(&grads).unwrap()));
                let gt = vecteur(Tensor::from_inner(ft[p].grad(&grads).unwrap()));
                gp.push((p, ga, gt));
            }
            if depart.is_none() {
                depart = Some((
                    scalaire(perte),
                    gk[0],
                    gp.iter().map(|(_, a, b)| (tableau3(a), tableau3(b))).collect(),
                ));
            }
            adam_k.pas(&mut log_k, &gk, reglages.lr_log_kappa);
            for (p, ga, gt) in gp {
                adam_a[p].pas(&mut angles[p], &ga, reglages.lr_angles);
                adam_t[p].pas(&mut t[p], &gt, reglages.lr_translation);
            }
        }
    }
    // sorties : M = R P D, NCC finale à flou 0,5 voxel
    let kappa = log_k[0].exp();
    let (perte0, grad0_log_kappa, grads0) = depart.unwrap_or((0.0, 0.0, Vec::new()));
    let lk = constante(&log_k, device);
    let bl: Vec<Volume> = volumes
        .iter()
        .map(|(_, v)| Volume::depuis(&flou_f32(v, 0.5), device))
        .collect();
    let r = vers_reference(
        &bl[iyz],
        &g,
        inverse(&lk, &constante(&angles[iyz], device), iyz),
        constante(&t[iyz], device),
    );
    let max = r.clone().max();
    let masque = r.clone().greater(max * 0.1).float();
    let mut plans = Vec::new();
    for (p, (nom, _)) in volumes.iter().enumerate() {
        let a = constante(&angles[p], device);
        let w = vers_reference(&bl[p], &g, inverse(&lk, &a, p), constante(&t[p], device));
        let ncc_p = scalaire(ncc(r.clone(), w, &masque));
        let rot = vecteur(rotation(&a).reshape([9]));
        let pm = permutation_signee(departs[p].perm, departs[p].retournements);
        let d = [kappa, 1.0, 1.0];
        let m = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| rot[3 * i + k] * pm[k][j]).sum::<f64>() * d[j])
        });
        let k = autres.iter().position(|&q| q == p);
        plans.push((
            nom.clone(),
            PlanKappa {
                m,
                t: tableau3(&t[p]),
                angles_deg: std::array::from_fn(|i| angles[p][i].to_degrees()),
                ncc: ncc_p,
                grad0_angles: k.map(|k| grads0[k].0),
                grad0_translation: k.map(|k| grads0[k].1),
            },
        ));
    }
    Kappa {
        kappa,
        plans,
        perte0,
        grad0_log_kappa,
    }
}
