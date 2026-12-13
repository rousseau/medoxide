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
//! Rééchantillonnage ([`echantillonner_colonnes`]) : interpolation trilinéaire, voisins hors du volume nuls, comme
//! `grid_sample` (`align_corners=True`, `padding_mode="zeros"`). Le gradient est analytique, sans autodiff : dérivées
//! de l'interpolation (constantes par morceaux, comme le gradient de `grid_sample` par rapport à la grille), gradient
//! de la NCC, réductions sur le dispositif, puis règle de chaîne vers les angles, t et log κ sur l'hôte en `f64`. Avec
//! l'autodiff de Burn, la rétropropagation de l'interpolation prenait 0,8 s par pas (Metal, 115³), contre environ
//! 15 ms ainsi. Les volumes floutés sont calculés sur l'hôte en `f64` puis passés en `f32`, comme fmi
//! (`gaussian_blur_3d` en `double`, puis `.float()`). L'Adam des sept paramètres (au plus) tourne sur l'hôte en `f64`.

use std::f64::consts::PI;

use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp, TensorData};
use ndarray::{Array3, Axis};
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

use std::collections::BTreeMap;

use crate::bruit::ModeleBruit;
use crate::drunet::Drunet;
use crate::hqs::mettre_a_jour_sensibilites;
use crate::operateur::Complexe;
use crate::operateur_sr::OperateurSr;
use crate::poids::PonderationK;
use crate::reechantillonnage::{dims_etendues, indices_replies, Recalage};
use crate::reechantillonnage::{exposants_deformation, ECHELLE_DEFORMATION};
use crate::sr::{assembler, reconstruire, replis_du_plan, ErreurSr, PlanEntree, ReglagesSr};

/// Pas (mm) de la grille isotrope du recalage.
pub const PAS: f64 = 2.0;

/// Permutation des axes du plan : l'axe de référence i est l'axe natif `perm[i]` (`mo_register.PERMS` pour les plans
/// de fmi). La référence est rangée comme le plan yz, (y, z, x) : `perm[i]` est la place, dans les axes du plan
/// ([`crate::sr::axes_du_plan`]), de la i-ème lettre de « yzx ».
pub fn permutation_plan(nom: &str) -> Option<[usize; 3]> {
    let axes = crate::sr::axes_du_plan(nom)?;
    let mut perm = [0; 3];
    for (i, a) in ['y', 'z', 'x'].into_iter().enumerate() {
        perm[i] = axes.iter().position(|b| *b == a)?;
    }
    Some(perm)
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

/// |u| sur la grille isotrope (`mo_register.iso2mm`) : u natif (n, n₁, n₂) → (n, n, n) par zéro-remplissage centré
/// des axes 1 et 2 dans l'espace de Fourier (TF centrée non normalisée, inverse divisée par n³), en `f64`, puis `f32`.
/// Les trois axes ont le même champ de vue (matrice réduite sur les axes 1 et 2, n₁, n₂ ≤ n : une T2w en 115 × 97 × 45
/// par exemple).
pub fn iso2mm(u: &Array3<Complex64>) -> Array3<f32> {
    let (n, n1, n2) = u.dim();
    assert!(
        n1 <= n && n2 <= n,
        "plan {:?} : axes 1 et 2 plus fins que la lecture",
        u.dim()
    );
    let mut k = u.clone();
    for axe in 0..3 {
        tf_axe(&mut k, axe, false, true);
    }
    let mut kh = Array3::from_elem((n, n, n), Complex64::new(0.0, 0.0));
    let (d1, d2) = (n / 2 - n1 / 2, n / 2 - n2 / 2);
    kh.slice_mut(ndarray::s![.., d1..d1 + n1, d2..d2 + n2]).assign(&k);
    for axe in 0..3 {
        tf_axe(&mut kh, axe, true, true);
    }
    let echelle = 1.0 / (n * n * n) as f64;
    kh.mapv(|z| (z.norm() * echelle) as f32)
}

/// |u| sur une grille isotrope de pas `pas_iso` mm ([`PAS`]) quand les axes ont des champs de vue différents : le long
/// de chaque axe a, l'espace k centré est complété de zéros (ou réduit) à m_a = arrondi(n_a pas_a / pas_iso)
/// points (même champ de vue n_a pas_a), puis l'image (TF inverse divisée par ∏ m_a) est placée au
/// centre d'une boîte de `boite[a]` voxels (complétée de zéros ou réduite ; l'origine reste au voxel n/2). Avec des
/// champs de vue égaux, une lecture au pas `pas_iso` (m = (n, n, n)) et `boite` = m, c'est [`iso2mm`].
pub fn iso2mm_champs(u: &Array3<Complex64>, pas_mm: [f64; 3], pas_iso: f64, boite: [usize; 3]) -> Array3<f32> {
    let d: [usize; 3] = u.dim().into();
    let m: [usize; 3] = std::array::from_fn(|a| ((d[a] as f64 * pas_mm[a] / pas_iso).round() as usize).max(1));
    let mut k = u.clone();
    for axe in 0..3 {
        tf_axe(&mut k, axe, false, true);
    }
    // espace k centré : l'indice n/2 est la fréquence nulle ; on garde le centre commun aux deux tailles
    let mut kh = Array3::from_elem((m[0], m[1], m[2]), Complex64::new(0.0, 0.0));
    let commun: [usize; 3] = std::array::from_fn(|a| d[a].min(m[a]));
    let (src, dst): ([usize; 3], [usize; 3]) = (
        std::array::from_fn(|a| d[a] / 2 - commun[a] / 2),
        std::array::from_fn(|a| m[a] / 2 - commun[a] / 2),
    );
    kh.slice_mut(ndarray::s![
        dst[0]..dst[0] + commun[0],
        dst[1]..dst[1] + commun[1],
        dst[2]..dst[2] + commun[2]
    ])
    .assign(&k.slice(ndarray::s![
        src[0]..src[0] + commun[0],
        src[1]..src[1] + commun[1],
        src[2]..src[2] + commun[2]
    ]));
    for axe in 0..3 {
        tf_axe(&mut kh, axe, true, true);
    }
    let echelle = 1.0 / m.iter().product::<usize>() as f64;
    let image = kh.mapv(|z| (z.norm() * echelle) as f32);
    let mut out = Array3::<f32>::zeros((boite[0], boite[1], boite[2]));
    let commun: [usize; 3] = std::array::from_fn(|a| m[a].min(boite[a]));
    let (src, dst): ([usize; 3], [usize; 3]) = (
        std::array::from_fn(|a| m[a] / 2 - commun[a] / 2),
        std::array::from_fn(|a| boite[a] / 2 - commun[a] / 2),
    );
    out.slice_mut(ndarray::s![
        dst[0]..dst[0] + commun[0],
        dst[1]..dst[1] + commun[1],
        dst[2]..dst[2] + commun[2]
    ])
    .assign(&image.slice(ndarray::s![
        src[0]..src[0] + commun[0],
        src[1]..src[1] + commun[1],
        src[2]..src[2] + commun[2]
    ]));
    out
}

/// Boîtes isotropes communes de [`iso2mm_champs`] pour des plans `(nom, matrice, pas mm)` : le long de chaque axe de la
/// machine, le plus grand champ de vue des plans au pas `pas` (mm) ; rendues par plan, dans l'ordre de
/// ses axes natifs. Avec des champs de vue égaux, (n, n, n) pour chacun.
pub fn boites_iso(plans: &[(&str, [usize; 3], [f64; 3])], pas: f64) -> Vec<[usize; 3]> {
    let mut par_axe = std::collections::HashMap::new();
    for (nom, d, p) in plans {
        let axes = crate::sr::axes_du_plan(nom).expect("plan connu");
        for a in 0..3 {
            let n = (d[a] as f64 * p[a] / pas).round() as usize;
            let e = par_axe.entry(axes[a]).or_insert(0usize);
            *e = (*e).max(n);
        }
    }
    plans
        .iter()
        .map(|(nom, _, _)| {
            let axes = crate::sr::axes_du_plan(nom).expect("plan connu");
            std::array::from_fn(|a| par_axe[&axes[a]])
        })
        .collect()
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
// Dispositif : rééchantillonnage, dérivées, NCC et son gradient (sans autodiff)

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
        let v: Vec<f32> = self.valeurs.clone().into_data().iter::<f32>().collect();
        Array3::from_shape_vec((self.dims[0], self.dims[1], self.dims[2]), v).unwrap()
    }
}

/// Lecture sur l'hôte dans le type du tenseur, convertie en `f64` sur l'hôte (la conversion en `f64` sur le dispositif
/// est lente sur Metal).
pub(crate) fn vecteur(t: Tensor<1>) -> Vec<f64> {
    t.into_data().iter::<f64>().collect()
}

/// Sommes de plusieurs tenseurs, lues en une fois.
pub(crate) fn sommes(t: Vec<Tensor<1>>) -> Vec<f64> {
    let f64_possible = t.first().is_some_and(|x| somme_f64_possible(&x.device()));
    vecteur(Tensor::cat(
        t.into_iter()
            .map(|x| {
                if f64_possible {
                    x.cast(DType::F64).sum()
                } else {
                    x.sum()
                }
            })
            .collect(),
        0,
    ))
}

/// Réductions accumulées en `f64` sur CPU seulement. Sur CUDA, essayé (G6.1, RTX) : écarts à fmi inchangés à 1e-7 près
/// (ils viennent de l'arrondi des positions près des nœuds, pas des sommes), donc pas de calcul `f64` sur les GPU
/// grand public, où il est lent ; Metal n'a pas de `f64`.
fn somme_f64_possible(device: &Device) -> bool {
    device.identity().is_none()
}

/// Interpolation trilinéaire de `v` aux positions `p` (indices fractionnaires, une colonne par axe), voisins hors du
/// volume nuls ; avec `derivees`, aussi ∂w/∂p par axe (dérivée de l'interpolation, constante par morceaux, comme le
/// gradient de `grid_sample` par rapport à la grille : à un nœud, la dérivée à droite).
pub fn echantillonner_colonnes(v: &Volume, p: &[Tensor<1>; 3], derivees: bool) -> (Tensor<1>, Option<[Tensor<1>; 3]>) {
    let n = v.dims;
    let mut poids = Vec::with_capacity(3); // (bas, haut, d bas, d haut) par axe
    let mut indices = Vec::with_capacity(3); // (bas, haut) aplatis, entiers (plus de 2²⁴ voxels possibles)
    for a in 0..3 {
        let b = p[a].clone().floor();
        let f = p[a].clone() - b.clone();
        let n1 = n[a] as f32 - 1.0;
        let v0 = b.clone().greater_equal_elem(0.0).float() * b.clone().lower_equal_elem(n1).float();
        let v1 = b.clone().greater_equal_elem(-1.0).float() * b.clone().lower_equal_elem(n1 - 1.0).float();
        let pas: usize = n[a + 1..].iter().product();
        let bi = b.int();
        indices.push((
            bi.clone().clamp(0, n[a] as i64 - 1) * pas as i64,
            (bi + 1).clamp(0, n[a] as i64 - 1) * pas as i64,
        ));
        poids.push((
            f.clone().neg().add_scalar(1.0) * v0.clone(),
            f * v1.clone(),
            v0.neg(),
            v1,
        ));
    }
    let mut w: Option<Tensor<1>> = None;
    let mut dw: [Option<Tensor<1>>; 3] = [None, None, None];
    let ajouter = |s: &mut Option<Tensor<1>>, t: Tensor<1>| {
        *s = Some(match s.take() {
            Some(x) => x + t,
            None => t,
        })
    };
    for coin in 0..8usize {
        let d = [(coin >> 2) & 1, (coin >> 1) & 1, coin & 1];
        let ch = |a: usize| {
            if d[a] == 0 {
                indices[a].0.clone()
            } else {
                indices[a].1.clone()
            }
        };
        let wt = |a: usize| {
            if d[a] == 0 {
                poids[a].0.clone()
            } else {
                poids[a].1.clone()
            }
        };
        let dwt = |a: usize| {
            if d[a] == 0 {
                poids[a].2.clone()
            } else {
                poids[a].3.clone()
            }
        };
        let indice = ch(0) + ch(1) + ch(2);
        let val = v.valeurs.clone().gather(0, indice);
        ajouter(&mut w, val.clone() * wt(0) * wt(1) * wt(2));
        if derivees {
            ajouter(&mut dw[0], val.clone() * dwt(0) * wt(1) * wt(2));
            ajouter(&mut dw[1], val.clone() * wt(0) * dwt(1) * wt(2));
            ajouter(&mut dw[2], val * wt(0) * wt(1) * dwt(2));
        }
    }
    let dw = derivees.then(|| dw.map(|x| x.unwrap()));
    (w.unwrap(), dw)
}

/// Interpolation trilinéaire aux positions `p` ((M, 3), indices fractionnaires).
pub fn echantillonner(v: &Volume, p: Tensor<2>) -> Tensor<1> {
    let [m, _] = p.dims();
    let col = |a: usize| p.clone().slice([0..m, a..a + 1]).reshape([m]);
    echantillonner_colonnes(v, &[col(0), col(1), col(2)], false).0
}

/// Coordonnées (mm) des voxels d'une grille de `dims` voxels de pas [`PAS`], origine au voxel n/2 : une colonne par axe.
#[derive(Clone, Debug)]
pub struct Grille {
    pub colonnes: [Tensor<1>; 3],
    pub dims: [usize; 3],
}

impl Grille {
    pub fn nouvelle(dims: [usize; 3], device: &Device) -> Self {
        let m: usize = dims.iter().product();
        let mut c: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(m));
        for i0 in 0..dims[0] {
            for i1 in 0..dims[1] {
                for i2 in 0..dims[2] {
                    for (a, i) in [i0, i1, i2].into_iter().enumerate() {
                        c[a].push(((i as i64 - (dims[a] / 2) as i64) as f64 * PAS) as f32);
                    }
                }
            }
        }
        Self {
            colonnes: c.map(|v| Tensor::from_data(TensorData::new(v, [m]), (device, DType::F32))),
            dims,
        }
    }
}

/// Positions (indices de `dims_in`) des points de la grille de référence dans le volume natif : x_natif = M⁻¹ (x_ref − t),
/// indice x_natif / pas + n/2 (`mo_operators._grid` puis `grid_sample` avec `align_corners=True`). Rend aussi
/// d = x_ref − t, qui sert au gradient par rapport à M⁻¹.
pub(crate) fn positions(
    g: &Grille,
    mi: &[[f64; 3]; 3],
    t: &[f64],
    dims_in: [usize; 3],
) -> ([Tensor<1>; 3], [Tensor<1>; 3]) {
    let d: [Tensor<1>; 3] = std::array::from_fn(|k| g.colonnes[k].clone().sub_scalar(t[k] as f32));
    let p = std::array::from_fn(|j| {
        let x = d[0].clone() * (mi[j][0] / PAS) as f32
            + d[1].clone() * (mi[j][1] / PAS) as f32
            + d[2].clone() * (mi[j][2] / PAS) as f32;
        x.add_scalar((dims_in[j] / 2) as f32)
    });
    (p, d)
}

/// Volume natif `v` vu dans le repère de référence (x_ref = M x_natif + t, `mi` = M⁻¹ ; `mo_register.warp_to_ref`).
pub fn vers_reference(v: &Volume, g: &Grille, mi: &[[f64; 3]; 3], t: &[f64]) -> Tensor<1> {
    echantillonner_colonnes(v, &positions(g, mi, t, v.dims).0, false).0
}

/// NCC de `a` et `b` dans le masque (0 ou 1), `mo_register.ncc`, et ses gradients par rapport à `a` (si `grad_a`) et à
/// `b`. Le dénominateur garde le 1e-12 de fmi.
pub fn ncc_gradient(
    a: &Tensor<1>,
    b: &Tensor<1>,
    masque: &Tensor<1>,
    grad_a: bool,
) -> (f64, Option<Tensor<1>>, Tensor<1>) {
    let s = sommes(vec![
        masque.clone(),
        a.clone() * masque.clone(),
        b.clone() * masque.clone(),
    ]);
    let (ma, mb) = (s[1] / s[0], s[2] / s[0]);
    let ac = a.clone().sub_scalar(ma as f32) * masque.clone();
    let bc = b.clone().sub_scalar(mb as f32) * masque.clone();
    let s = sommes(vec![
        ac.clone() * bc.clone(),
        ac.clone().powi_scalar(2),
        bc.clone().powi_scalar(2),
    ]);
    let (na, nb) = (s[1].sqrt(), s[2].sqrt());
    let den = na * nb + 1e-12;
    let c = s[0] / den;
    // Σ ac = Σ bc = 0 dans le masque : le centrage ne change pas le gradient
    let db = ac.clone() * (1.0 / den) as f32 - bc.clone() * (c * na / (nb * den)) as f32;
    let da = grad_a.then(|| bc * (1.0 / den) as f32 - ac * (c * nb / (na * den)) as f32);
    (c, da, db)
}

/// NCC seule.
pub fn ncc(a: &Tensor<1>, b: &Tensor<1>, masque: &Tensor<1>) -> f64 {
    ncc_gradient(a, b, masque, false).0
}

/// Gradient de la perte par rapport à M⁻¹ (3 × 3) et à t, depuis dL/dw aux points de la grille : dL/dx = dL/dw ∂w/∂p / pas,
/// dL/dM⁻¹ = Σ dL/dx dᵀ, dL/dt = −M⁻ᵀ Σ dL/dx.
pub(crate) fn gradient_transformation(
    dl_dw: &Tensor<1>,
    dw: &[Tensor<1>; 3],
    d: &[Tensor<1>; 3],
    mi: &[[f64; 3]; 3],
) -> ([[f64; 3]; 3], [f64; 3]) {
    let e: Vec<Tensor<1>> = (0..3).map(|j| dl_dw.clone() * dw[j].clone()).collect();
    let mut termes = Vec::with_capacity(12);
    for ej in &e {
        termes.push(ej.clone());
        termes.extend(d.iter().map(|dk| ej.clone() * dk.clone()));
    }
    let s = sommes(termes);
    let somme: [f64; 3] = std::array::from_fn(|j| s[4 * j] / PAS);
    let g_mi = std::array::from_fn(|j| std::array::from_fn(|k| s[4 * j + 1 + k] / PAS));
    let g_t = std::array::from_fn(|k| -(0..3).map(|j| mi[j][k] * somme[j]).sum::<f64>());
    (g_mi, g_t)
}

// ---------------------------------------------------------------------------------------------------------------------
// Matrices de l'hôte

pub(crate) type M3 = [[f64; 3]; 3];

pub(crate) fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

pub(crate) fn transposee(a: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[j][i]))
}

pub(crate) fn produit_scalaire(a: &M3, b: &M3) -> f64 {
    (0..3)
        .flat_map(|i| (0..3).map(move |j| (i, j)))
        .map(|(i, j)| a[i][j] * b[i][j])
        .sum()
}

/// Rotation (angles d'Euler autour des axes 0, 1, 2 ; `mo_operators.rotation_matrix`) : R = R₂ R₁ R₀, et ses dérivées
/// par rapport à chaque angle.
pub fn rotation(a: &[f64]) -> (M3, [M3; 3]) {
    let (c, s) = (
        [a[0].cos(), a[1].cos(), a[2].cos()],
        [a[0].sin(), a[1].sin(), a[2].sin()],
    );
    let r0 = [[1.0, 0.0, 0.0], [0.0, c[0], -s[0]], [0.0, s[0], c[0]]];
    let d0 = [[0.0, 0.0, 0.0], [0.0, -s[0], -c[0]], [0.0, c[0], -s[0]]];
    let r1 = [[c[1], 0.0, s[1]], [0.0, 1.0, 0.0], [-s[1], 0.0, c[1]]];
    let d1 = [[-s[1], 0.0, c[1]], [0.0, 0.0, 0.0], [-c[1], 0.0, -s[1]]];
    let r2 = [[c[2], -s[2], 0.0], [s[2], c[2], 0.0], [0.0, 0.0, 1.0]];
    let d2 = [[-s[2], -c[2], 0.0], [c[2], -s[2], 0.0], [0.0, 0.0, 0.0]];
    let r = mul(&mul(&r2, &r1), &r0);
    (
        r,
        [
            mul(&mul(&r2, &r1), &d0),
            mul(&mul(&r2, &d1), &r0),
            mul(&mul(&d2, &r1), &r0),
        ],
    )
}

/// Permutation signée P (x_ref = P x_natif ; `mo_operators.signed_permutation`).
pub fn permutation_signee(perm: [usize; 3], retournements: [bool; 3]) -> M3 {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        m[i][perm[i]] = if retournements[i] { -1.0 } else { 1.0 };
    }
    m
}

/// M⁻¹ = D⁻¹ Pᵀ Rᵀ pour M = R P D, D = diag(κ, 1, 1), et ses dérivées par rapport aux angles et à log κ.
fn inverse(p: &M3, angles: &[f64], log_k: f64) -> (M3, [M3; 3], M3) {
    let (r, dr) = rotation(angles);
    let dinv = [[(-log_k).exp(), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let ddinv = [[-(-log_k).exp(), 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let ptrt = mul(&transposee(p), &transposee(&r));
    let mi = mul(&dinv, &ptrt);
    let d_angles = dr.map(|d| mul(&dinv, &mul(&transposee(p), &transposee(&d))));
    (mi, d_angles, mul(&ddinv, &ptrt))
}

/// Adam de `torch.optim.Adam` (β = (0,9 ; 0,999), ε = 1e-8) sur un vecteur de l'hôte, en `f64`.
#[derive(Clone, Debug)]
pub(crate) struct AdamHote {
    m: Vec<f64>,
    v: Vec<f64>,
    pas: i32,
}

impl AdamHote {
    pub(crate) fn nouveau(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
            pas: 0,
        }
    }

    pub(crate) fn pas(&mut self, x: &mut [f64], g: &[f64], lr: f64) {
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
}

pub(crate) fn masque_seuil(v: &Array3<f32>, device: &Device) -> Tensor<1> {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let m: Vec<f32> = v.iter().map(|&x| if x > 0.1 * max { 1.0 } else { 0.0 }).collect();
    let n = m.len();
    Tensor::from_data(TensorData::new(m, [n]), (device, DType::F32))
}

/// Perte −NCC du recalage rigide et son gradient (angles en radians, translation en mm), `r` et `mv` floutés.
fn perte_rigide(
    r: &Volume,
    mv: &Volume,
    g: &Grille,
    p: &M3,
    masque: &Tensor<1>,
    angles: &[f64],
    t: &[f64],
) -> (f64, [f64; 3], [f64; 3]) {
    let (mi, d_angles, _) = inverse(p, angles, 0.0);
    let (pos, d) = positions(g, &mi, t, mv.dims);
    let (w, dw) = echantillonner_colonnes(mv, &pos, true);
    let (c, _, db) = ncc_gradient(&r.valeurs, &w, masque, false);
    let (g_mi, g_t) = gradient_transformation(&db.neg(), &dw.unwrap(), &d, &mi);
    let g_a = std::array::from_fn(|k| produit_scalaire(&g_mi, &d_angles[k]));
    (-c, g_a, g_t)
}

/// Perte et gradient du recalage rigide en un point donné (critère G6.1 amendé : point hors des nœuds), au palier de flou
/// `sigma_mm`, masque de la référence floutée à 2 voxels comme [`rigide`].
#[allow(clippy::too_many_arguments)]
pub fn perte_gradient_rigide(
    reference: &Array3<f32>,
    mobile: &Array3<f32>,
    perm: [usize; 3],
    retournements: [bool; 3],
    angles: [f64; 3],
    t: [f64; 3],
    sigma_mm: f64,
    device: &Device,
) -> (f64, [f64; 3], [f64; 3]) {
    let masque = masque_seuil(&flou_f32(reference, 2.0), device);
    let r = Volume::depuis(&flou_f32(reference, sigma_mm / PAS), device);
    let mv = Volume::depuis(&flou_f32(mobile, sigma_mm / PAS), device);
    let g = Grille::nouvelle(reference.dim().into(), device);
    perte_rigide(
        &r,
        &mv,
        &g,
        &permutation_signee(perm, retournements),
        &masque,
        &angles,
        &t,
    )
}

/// Recalage rigide de `mobile` (grille isotrope, repère natif du plan) sur `reference` (yz), `mo_register.register`.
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
    let masque = masque_seuil(&ref4, device);
    let g = Grille::nouvelle(reference.dim().into(), device);
    let mut angles = vec![0.0; 3];
    let mut t: Vec<f64> = decalage.iter().map(|&d| (d as f64 * PAS) as f32 as f64).collect();
    for &(sigma_mm, n_pas) in &reglages.paliers_rigide {
        let r = Volume::depuis(&flou_f32(reference, sigma_mm / PAS), device);
        let mv = Volume::depuis(&flou_f32(mobile, sigma_mm / PAS), device);
        let (mut adam_a, mut adam_t) = (AdamHote::nouveau(3), AdamHote::nouveau(3));
        for _ in 0..n_pas {
            let (_, ga, gt) = perte_rigide(&r, &mv, &g, &p, &masque, &angles, &t);
            adam_a.pas(&mut angles, &ga, reglages.lr_angles);
            adam_t.pas(&mut t, &gt, reglages.lr_translation);
        }
    }
    // NCC finale, flou 1 voxel des deux côtés
    let (mi, _, _) = inverse(&p, &angles, 0.0);
    let w = Volume {
        valeurs: vers_reference(&Volume::depuis(mobile, device), &g, &mi, &t),
        dims: reference.dim().into(),
    }
    .vers_hote();
    let ncc_finale = ncc(
        &Volume::depuis(&flou_f32(reference, 1.0), device).valeurs,
        &Volume::depuis(&flou_f32(&w, 1.0), device).valeurs,
        &masque,
    );
    Rigide {
        perm,
        retournements,
        decalage,
        scores,
        angles_deg: std::array::from_fn(|i| angles[i] * 180.0 / PI),
        translation_mm: [t[0], t[1], t[2]],
        ncc: ncc_finale,
        ncc_retournements,
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// G6.2 : échelle de lecture κ

/// Transformation d'un plan après G6.2 : x_ref = m x_natif + t (mm, grille isotrope).
#[derive(Clone, Debug)]
pub struct PlanKappa {
    pub m: M3,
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

/// Perte, gradient en log κ et gradients (angles, translation) des plans autres que yz.
type PerteKappa = (f64, f64, Vec<([f64; 3], [f64; 3])>);

/// Perte −Σ NCC de G6.2 et gradients : (perte, d/d log κ, [(d/d angles, d/d t)] des plans autres que yz, dans l'ordre).
fn perte_kappa(
    bl: &[Volume],
    g: &Grille,
    ps: &[M3],
    iyz: usize,
    log_k: f64,
    angles: &[Vec<f64>],
    t: &[Vec<f64>],
) -> PerteKappa {
    let (mi_r, _, dk_r) = inverse(&ps[iyz], &angles[iyz], log_k);
    let (pos_r, d_r) = positions(g, &mi_r, &t[iyz], bl[iyz].dims);
    let (r, dw_r) = echantillonner_colonnes(&bl[iyz], &pos_r, true);
    let max = vecteur(r.clone().max())[0];
    let masque = r.clone().greater_elem((0.1 * max) as f32).float();
    let mut perte = 0.0;
    let mut dl_dr: Option<Tensor<1>> = None;
    let mut g_k = 0.0;
    let mut grads = Vec::new();
    for p in (0..bl.len()).filter(|&p| p != iyz) {
        let (mi, da, dk) = inverse(&ps[p], &angles[p], log_k);
        let (pos, d) = positions(g, &mi, &t[p], bl[p].dims);
        let (w, dw) = echantillonner_colonnes(&bl[p], &pos, true);
        let (c, gr, gw) = ncc_gradient(&r, &w, &masque, true);
        perte -= c;
        let gr = gr.unwrap().neg();
        dl_dr = Some(match dl_dr {
            Some(s) => s + gr,
            None => gr,
        });
        let (g_mi, g_t) = gradient_transformation(&gw.neg(), &dw.unwrap(), &d, &mi);
        g_k += produit_scalaire(&g_mi, &dk);
        grads.push((std::array::from_fn(|k| produit_scalaire(&g_mi, &da[k])), g_t));
    }
    let (g_mi_r, _) = gradient_transformation(&dl_dr.unwrap(), &dw_r.unwrap(), &d_r, &mi_r);
    g_k += produit_scalaire(&g_mi_r, &dk_r);
    (perte, g_k, grads)
}

/// κ commun et transformations rigides (`mo_register.register_readout_scale`). `volumes` : (nom, |u| isotrope), yz
/// compris ; `departs` : même ordre.
pub fn echelle_lecture(
    volumes: &[(String, Array3<f32>)],
    departs: &[DepartKappa],
    reglages: &ReglagesRecalage,
    device: &Device,
) -> Kappa {
    let iyz = volumes.iter().position(|(n, _)| n == "yz").expect("plan yz");
    let g = Grille::nouvelle(volumes[iyz].1.dim().into(), device);
    let ps: Vec<M3> = departs
        .iter()
        .map(|d| permutation_signee(d.perm, d.retournements))
        .collect();
    let mut log_k = vec![reglages.kappa_depart.ln()];
    let mut angles: Vec<Vec<f64>> = departs
        .iter()
        .map(|d| d.angles_deg.iter().map(|a| a.to_radians()).collect())
        .collect();
    let mut t: Vec<Vec<f64>> = departs.iter().map(|d| d.translation_mm.to_vec()).collect();
    let autres: Vec<usize> = (0..volumes.len()).filter(|&p| p != iyz).collect();
    let mut depart: Option<PerteKappa> = None;
    for &(sigma_mm, n_pas) in &reglages.paliers_kappa {
        let bl: Vec<Volume> = volumes
            .iter()
            .map(|(_, v)| Volume::depuis(&flou_f32(v, sigma_mm / PAS), device))
            .collect();
        let mut adam_k = AdamHote::nouveau(1);
        let mut adam_a: Vec<AdamHote> = (0..volumes.len()).map(|_| AdamHote::nouveau(3)).collect();
        let mut adam_t: Vec<AdamHote> = (0..volumes.len()).map(|_| AdamHote::nouveau(3)).collect();
        for _ in 0..n_pas {
            let (perte, gk, gp) = perte_kappa(&bl, &g, &ps, iyz, log_k[0], &angles, &t);
            if depart.is_none() {
                depart = Some((perte, gk, gp.clone()));
            }
            adam_k.pas(&mut log_k, &[gk], reglages.lr_log_kappa);
            for (&p, (ga, gt)) in autres.iter().zip(gp) {
                adam_a[p].pas(&mut angles[p], &ga, reglages.lr_angles);
                adam_t[p].pas(&mut t[p], &gt, reglages.lr_translation);
            }
        }
    }
    // sorties : M = R P D, NCC finale à flou 0,5 voxel
    let kappa = log_k[0].exp();
    let (perte0, grad0_log_kappa, grads0) = depart.unwrap_or((0.0, 0.0, Vec::new()));
    let bl: Vec<Volume> = volumes
        .iter()
        .map(|(_, v)| Volume::depuis(&flou_f32(v, 0.5), device))
        .collect();
    let (mi_r, _, _) = inverse(&ps[iyz], &angles[iyz], log_k[0]);
    let r = vers_reference(&bl[iyz], &g, &mi_r, &t[iyz]);
    let max = vecteur(r.clone().max())[0];
    let masque = r.clone().greater_elem((0.1 * max) as f32).float();
    let mut plans = Vec::new();
    for (p, (nom, _)) in volumes.iter().enumerate() {
        let (mi, _, _) = inverse(&ps[p], &angles[p], log_k[0]);
        let w = vers_reference(&bl[p], &g, &mi, &t[p]);
        let (rot, _) = rotation(&angles[p]);
        let d = [[kappa, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let k = autres.iter().position(|&q| q == p);
        plans.push((
            nom.clone(),
            PlanKappa {
                m: mul(&mul(&rot, &ps[p]), &d),
                t: [t[p][0], t[p][1], t[p][2]],
                angles_deg: std::array::from_fn(|i| angles[p][i].to_degrees()),
                ncc: ncc(&r, &w, &masque),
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

// ---------------------------------------------------------------------------------------------------------------------
// G6.3 et G6.4 : recalage sur l'attache aux données à 1 mm

/// Un plan pour le recalage sur l'attache : son modèle A_{p,a} (sensibilités fixées), ses mesures, son recalage de
/// départ (x_ref = m0 x_natif + t0, mm, pas de 1 mm des deux côtés), son repliement et la norme du bruit.
pub struct PlanAttache {
    pub op: OperateurSr,
    pub y: [Complexe<3>; 2],
    pub m0: M3,
    pub t0: [f64; 3],
    /// (axe natif, n_ext) de chaque axe replié du plan (grille native étendue le long de ces axes,
    /// [`crate::sr::replis_du_plan`]) ; vide : aucun.
    pub replis: Vec<(usize, usize)>,
    /// K_p = F W² Fᴴ (G6.4) ; absent : attache non pondérée (G6.3).
    pub ponderation: Option<PonderationK>,
    /// ‖bruit‖² de normalisation de l'attache.
    pub n2: f64,
}

/// Réglages de G6.3 (`mo_register_fine`) et G6.4 (`mo_register_warp`).
#[derive(Clone, Debug)]
pub struct ReglagesAttache {
    pub n_pas: usize,
    /// Correction rigide et d'échelle de lecture estimée (G6.3 ; G6.4 sauf yz).
    pub rigide: bool,
    /// Déformation polynomiale de la lecture estimée (G6.4).
    pub deformation: bool,
    pub lr_rotation: f64,
    pub lr_translation: f64,
    pub lr_log_echelle: f64,
    pub lr_deformation: f64,
    /// Pénalité β ‖c‖² sur les coefficients de la déformation.
    pub beta: f64,
    /// Plans de lecture (axe natif 0) traités ensemble.
    pub tranche: usize,
}

impl ReglagesAttache {
    /// G6.3 : 40 pas, rotation, translation et échelle de lecture.
    pub fn fin() -> Self {
        Self {
            n_pas: 40,
            rigide: true,
            deformation: false,
            lr_rotation: 1e-3,
            lr_translation: 0.1,
            lr_log_echelle: 1e-3,
            lr_deformation: 0.05,
            beta: 1e-3,
            tranche: 16,
        }
    }

    /// G6.4 : 60 pas, déformation, et correction rigide sauf pour yz.
    pub fn deformation(rigide: bool) -> Self {
        Self {
            n_pas: 60,
            rigide,
            deformation: true,
            ..Self::fin()
        }
    }
}

/// Sortie de G6.3 ou G6.4 pour un plan.
#[derive(Clone, Debug)]
pub struct Attache {
    pub m: M3,
    pub t: [f64; 3],
    pub deformation: Vec<f64>,
    pub rotation_deg: [f64; 3],
    pub translation_mm: [f64; 3],
    pub echelle_lecture: f64,
    /// Perte au départ et gradient (rotation, translation, log échelle, coefficients de la déformation).
    pub perte0: f64,
    pub grad0: Vec<f64>,
}

/// Paramètres courants : rotation δθ (rad), translation δt (mm), log échelle, coefficients.
#[derive(Clone, Debug)]
struct Corrections {
    rotation: Vec<f64>,
    translation: Vec<f64>,
    log_echelle: Vec<f64>,
    deformation: Vec<f64>,
}

impl Corrections {
    /// m = R(δθ) m0 D, t = R(δθ) t0 + δt.
    fn transformation(&self, plan: &PlanAttache) -> (M3, [f64; 3]) {
        let (r, _) = rotation(&self.rotation);
        let d = [[self.log_echelle[0].exp(), 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let m = mul(&mul(&r, &plan.m0), &d);
        let t = std::array::from_fn(|i| (0..3).map(|k| r[i][k] * plan.t0[k]).sum::<f64>() + self.translation[i]);
        (m, t)
    }
}

/// Grille native d'un plan (étendue le long de l'axe replié), par tranches de plans de lecture : coordonnées (mm,
/// origine au voxel n/2, pas 1 mm), une colonne par axe.
struct GrilleNative {
    tranches: Vec<[Tensor<1>; 3]>,
    /// Indice replié (aplati dans le champ de vue) de chaque point de la grille étendue.
    repli: Option<Tensor<1, Int>>,
}

impl GrilleNative {
    fn nouvelle(dims_fov: [usize; 3], replis: &[(usize, usize)], tranche: usize, device: &Device) -> Self {
        let dims = dims_etendues(dims_fov, replis);
        let mut tranches = Vec::new();
        let mut i0 = 0;
        while i0 < dims[0] {
            let fin = (i0 + tranche).min(dims[0]);
            let m = (fin - i0) * dims[1] * dims[2];
            let mut c: [Vec<f32>; 3] = std::array::from_fn(|_| Vec::with_capacity(m));
            for i in i0..fin {
                for j in 0..dims[1] {
                    for k in 0..dims[2] {
                        for (a, x) in [i, j, k].into_iter().enumerate() {
                            c[a].push((x as i64 - (dims[a] / 2) as i64) as f32);
                        }
                    }
                }
            }
            tranches.push(c.map(|v| Tensor::from_data(TensorData::new(v, [m]), (device, DType::F32))));
            i0 = fin;
        }
        let repli = (!replis.is_empty()).then(|| {
            let r = indices_replies(dims_fov, replis);
            let l = r.len();
            Tensor::from_data(TensorData::new(r, [l]), device)
        });
        Self { tranches, repli }
    }
}

/// Monômes s₀ᵃ s₁ᵇ s₂ᶜ de la déformation (s = g / [`ECHELLE_DEFORMATION`]) aux points `g`.
fn monomes(g: &[Tensor<1>; 3]) -> Vec<Tensor<1>> {
    let s: Vec<Tensor<1>> = g.iter().map(|x| x.clone() / ECHELLE_DEFORMATION as f32).collect();
    exposants_deformation()
        .iter()
        .map(|e| {
            let mut m: Option<Tensor<1>> = None;
            for a in 0..3 {
                for _ in 0..e[a] {
                    m = Some(match m {
                        Some(x) => x * s[a].clone(),
                        None => s[a].clone(),
                    });
                }
            }
            m.expect("monôme de degré ≥ 1")
        })
        .collect()
}

/// Positions (indices de la référence) des points `g` : g' = g + d(g) e₀, x = m g' + t, indice x + n/2.
fn positions_attache(
    g: &[Tensor<1>; 3],
    m: &M3,
    t: &[f64; 3],
    deformation: &[f64],
    dims_ref: [usize; 3],
) -> ([Tensor<1>; 3], [Tensor<1>; 3], Option<Vec<Tensor<1>>>) {
    let (gp, mono) = if !deformation.is_empty() {
        let mono = monomes(g);
        let mut d: Option<Tensor<1>> = None;
        for (c, x) in deformation.iter().zip(&mono) {
            let terme = x.clone() * *c as f32;
            d = Some(match d {
                Some(s) => s + terme,
                None => terme,
            });
        }
        let g0 = match d {
            Some(d) => g[0].clone() + d,
            None => g[0].clone(),
        };
        ([g0, g[1].clone(), g[2].clone()], Some(mono))
    } else {
        (g.clone(), None)
    };
    let p = std::array::from_fn(|j| {
        (gp[0].clone() * m[j][0] as f32 + gp[1].clone() * m[j][1] as f32 + gp[2].clone() * m[j][2] as f32)
            .add_scalar((t[j] + (dims_ref[j] / 2) as f64) as f32)
    });
    (p, gp, mono)
}

/// Perte de l'attache (pondérée si K_p) et gradients par rapport à m, t (et aux coefficients de la déformation).
fn perte_attache(
    u: &Volume,
    plan: &PlanAttache,
    grille: &GrilleNative,
    m: &M3,
    t: &[f64; 3],
    deformation: &[f64],
) -> (f64, M3, [f64; 3], Vec<f64>) {
    let dims_fov = plan.op.dims_hr();
    // direct : R_p (tranches) puis repli
    let v: Vec<Tensor<1>> = grille
        .tranches
        .iter()
        .map(|g| echantillonner_colonnes(u, &positions_attache(g, m, t, deformation, u.dims).0, false).0)
        .collect();
    let v = Tensor::cat(v, 0);
    let n_fov: usize = dims_fov.iter().product();
    let v = match &grille.repli {
        Some(r) => Tensor::zeros([n_fov], (&v.device(), DType::F32)).scatter(0, r.clone(), v, IndexingUpdateOp::Add),
        None => v,
    };
    let pred = plan.op.direct_reel(&v.reshape(dims_fov));
    let mut perte = 0.0;
    let mut g_res: Vec<Complexe<3>> = Vec::with_capacity(2);
    for (p, y) in pred.iter().zip(&plan.y) {
        let r = p.sub(y);
        let g = match &plan.ponderation {
            Some(k) => k.appliquer(&r),
            None => r.clone(),
        };
        let s = sommes(vec![
            (r.re.clone() * g.re.clone()).reshape([n_elements(&r.re)]),
            (r.im.clone() * g.im.clone()).reshape([n_elements(&r.im)]),
        ]);
        perte += (s[0] + s[1]) / plan.n2;
        g_res.push(g);
    }
    // dL/dv = 2 Re(Aᴴ g) / n2, déplié
    let dl_dv = plan.op.adjoint(&[g_res[0].clone(), g_res[1].clone()]).re * (2.0 / plan.n2) as f32;
    let dl_dv = dl_dv.reshape([n_fov]);
    let dl_dv = match &grille.repli {
        Some(r) => dl_dv.gather(0, r.clone()),
        None => dl_dv,
    };
    // réductions par tranche : S_j = Σ dL/dx_j, Q_jk = Σ dL/dx_j g'_k, C_l = Σ (Σ_j dL/dx_j m_j0) monôme_l
    let (mut q, mut s) = ([[0.0; 3]; 3], [0.0; 3]);
    let mut c = vec![0.0; deformation.len()];
    let mut debut = 0;
    for g in &grille.tranches {
        let n = g[0].dims()[0];
        let gv = dl_dv.clone().slice(debut..debut + n);
        debut += n;
        let (p, gp, mono) = positions_attache(g, m, t, deformation, u.dims);
        let (_, dw) = echantillonner_colonnes(u, &p, true);
        let e: Vec<Tensor<1>> = dw.unwrap().into_iter().map(|d| d * gv.clone()).collect();
        let mut termes = Vec::new();
        for ej in &e {
            termes.push(ej.clone());
            termes.extend(gp.iter().map(|gk| ej.clone() * gk.clone()));
        }
        if let Some(mono) = &mono {
            let h = e[0].clone() * m[0][0] as f32 + e[1].clone() * m[1][0] as f32 + e[2].clone() * m[2][0] as f32;
            termes.extend(mono.iter().map(|x| h.clone() * x.clone()));
        }
        let v = sommes(termes);
        for j in 0..3 {
            s[j] += v[4 * j];
            for k in 0..3 {
                q[j][k] += v[4 * j + 1 + k];
            }
        }
        for (l, cl) in c.iter_mut().enumerate() {
            *cl += v[12 + l];
        }
    }
    (perte, q, s, c)
}

fn n_elements<const D: usize>(t: &Tensor<D>) -> usize {
    t.dims().iter().product()
}

/// Perte et gradient complet (rotation, translation, log échelle, coefficients) en un point.
fn perte_gradient_attache(
    u: &Volume,
    plan: &PlanAttache,
    grille: &GrilleNative,
    x: &Corrections,
    beta: f64,
) -> (f64, Vec<f64>, Vec<f64>, f64, Vec<f64>) {
    let (m, t) = x.transformation(plan);
    let (perte, q, s, c) = perte_attache(u, plan, grille, &m, &t, &x.deformation);
    let (r, dr) = rotation(&x.rotation);
    let k = x.log_echelle[0].exp();
    let d = [[k, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let dd = [[k, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]];
    let g_rot = dr
        .iter()
        .map(|dri| {
            let dt: f64 = (0..3)
                .map(|i| s[i] * (0..3).map(|k| dri[i][k] * plan.t0[k]).sum::<f64>())
                .sum();
            produit_scalaire(&q, &mul(&mul(dri, &plan.m0), &d)) + dt
        })
        .collect();
    let g_k = produit_scalaire(&q, &mul(&mul(&r, &plan.m0), &dd));
    let pen: f64 = x.deformation.iter().map(|c| c * c).sum::<f64>() * beta;
    let g_c = c
        .iter()
        .zip(&x.deformation)
        .map(|(g, ci)| g + 2.0 * beta * ci)
        .collect();
    (perte + pen, g_rot, s.to_vec(), g_k, g_c)
}

/// Perte de l'attache et son gradient (rotation, translation, log échelle, coefficients de la déformation) en un point
/// donné : critères G6.3 et G6.4 (perte et gradient au départ) et tests.
#[allow(clippy::too_many_arguments)]
pub fn perte_gradient_sur_attache(
    u: &Volume,
    plan: &PlanAttache,
    rotation_rad: [f64; 3],
    translation_mm: [f64; 3],
    log_echelle: f64,
    deformation: &[f64],
    beta: f64,
    tranche: usize,
) -> (f64, Vec<f64>) {
    let grille = GrilleNative::nouvelle(plan.op.dims_hr(), &plan.replis, tranche, &u.valeurs.device());
    let x = Corrections {
        rotation: rotation_rad.to_vec(),
        translation: translation_mm.to_vec(),
        log_echelle: vec![log_echelle],
        deformation: deformation.to_vec(),
    };
    let (perte, mut g, g_t, g_k, g_c) = perte_gradient_attache(u, plan, &grille, &x, beta);
    g.extend(g_t);
    g.push(g_k);
    g.extend(g_c);
    (perte, g)
}

/// Recalage d'un plan sur l'attache aux données à u fixé (`mo_register_fine.refine_plane`, ou
/// `mo_register_warp.refine_plane` avec `reglages.deformation`), `u` : référence étendue (pas 1 mm).
pub fn recaler_sur_attache(u: &Volume, plan: &PlanAttache, reglages: &ReglagesAttache) -> Attache {
    let device = u.valeurs.device();
    let grille = GrilleNative::nouvelle(plan.op.dims_hr(), &plan.replis, reglages.tranche, &device);
    let n_c = if reglages.deformation {
        exposants_deformation().len()
    } else {
        0
    };
    let mut x = Corrections {
        rotation: vec![0.0; 3],
        translation: vec![0.0; 3],
        log_echelle: vec![0.0],
        deformation: vec![0.0; n_c],
    };
    let mut adam = [
        AdamHote::nouveau(3),
        AdamHote::nouveau(3),
        AdamHote::nouveau(1),
        AdamHote::nouveau(n_c),
    ];
    let mut depart = None;
    for _ in 0..reglages.n_pas {
        let (perte, g_rot, g_t, g_k, g_c) = perte_gradient_attache(u, plan, &grille, &x, reglages.beta);
        if depart.is_none() {
            let mut g = g_rot.clone();
            g.extend(&g_t);
            g.push(g_k);
            g.extend(&g_c);
            depart = Some((perte, g));
        }
        if reglages.rigide {
            adam[0].pas(&mut x.rotation, &g_rot, reglages.lr_rotation);
            adam[1].pas(&mut x.translation, &g_t, reglages.lr_translation);
            adam[2].pas(&mut x.log_echelle, &[g_k], reglages.lr_log_echelle);
        }
        if reglages.deformation {
            adam[3].pas(&mut x.deformation, &g_c, reglages.lr_deformation);
        }
    }
    let (m, t) = x.transformation(plan);
    let (perte0, grad0) = depart.unwrap_or((0.0, Vec::new()));
    Attache {
        m,
        t,
        deformation: x.deformation.clone(),
        rotation_deg: std::array::from_fn(|i| x.rotation[i].to_degrees()),
        translation_mm: [x.translation[0], x.translation[1], x.translation[2]],
        echelle_lecture: x.log_echelle[0].exp(),
        perte0,
        grad0,
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// G6.5 : chaîne complète

/// Réglages de la chaîne du recalage ; `Default` : ceux de fmi @ 904827d (référence de P1).
#[derive(Clone, Debug)]
pub struct ReglagesChaine {
    pub recalage: ReglagesRecalage,
    /// Réglages de la SR ; les deux SR intermédiaires en dérivent (α = 1 ; la première sans K_p, la seconde avec
    /// plancher 0,1 et λ = 0,05, comme `sr1mm_…_k_f320i_p_a1` et `sr1mm_…_kr_f320i_p_w0.1_l0.05_a1`).
    pub sr: ReglagesSr,
    /// Déformation de lecture (G6.4) ; sans elle, la chaîne s'arrête au recalage fin (référence de sub000).
    pub deformation: bool,
}

impl Default for ReglagesChaine {
    fn default() -> Self {
        Self {
            recalage: ReglagesRecalage::default(),
            sr: ReglagesSr::default(),
            deformation: true,
        }
    }
}

/// SR intermédiaire à α = 1, rendue sur le dispositif (référence étendue).
fn sr_intermediaire<J: FnMut(String)>(
    plans: &[PlanEntree],
    a_priori: Option<&Drunet>,
    reglages: &ReglagesSr,
    device: &Device,
    journal: &mut J,
) -> Result<Volume, ErreurSr> {
    let r = reconstruire(plans, a_priori, reglages, device, |it| {
        journal(format!("  SR, itération {} : σ_k {:.4e}", it.k, it.sigma_k))
    })?;
    let (_, v) = r.volumes.into_iter().find(|(a, _)| *a == 1.0).expect("α = 1");
    Ok(Volume::depuis(&v, device))
}

/// Plans d'attache (sensibilités mises à jour sur `u`, `mo_sr1mm.update_sensitivities`) pour G6.3 et G6.4.
fn plans_attache(
    plans: &[PlanEntree],
    u: &Volume,
    reglages: &ReglagesSr,
    device: &Device,
) -> Result<Vec<(String, PlanAttache)>, ErreurSr> {
    let mut pb = assembler(plans, reglages, device)?;
    let z = u.valeurs.clone().reshape(u.dims);
    mettre_a_jour_sensibilites(&mut pb.plans, &z, reglages.hqs.lissage_phase_mm, reglages.hqs.gain);
    let mut out = Vec::new();
    for (nom, p) in pb.noms.iter().zip(pb.plans) {
        let e = plans.iter().find(|q| &q.nom == nom).expect("plan assemblé");
        let bruit = ModeleBruit::depuis_entrees(&e.entrees).map_err(|m| ErreurSr(format!("plan {nom} : {m}")))?;
        let replis = replis_du_plan(nom, p.op.dims_hr(), p.r.dims_ref());
        out.push((
            nom.clone(),
            PlanAttache {
                op: p.op,
                y: p.y,
                m0: e.recalage.m,
                t0: e.recalage.t,
                replis,
                ponderation: p.k,
                n2: bruit.norme2_attendue(),
            },
        ));
    }
    Ok(out)
}

/// Recalage des plans depuis l'étape 1 (docs/ULF.md, G6) : rigide (G6.1) et échelle de lecture (G6.2) sur les |u|,
/// SR intermédiaire, recalage fin sur l'attache (G6.3), puis, avec `reglages.deformation`, seconde SR intermédiaire et
/// déformation de lecture (G6.4). Le recalage de `plans` est ignoré. Rend un recalage par plan, pour
/// [`crate::sr::reconstruire`] ; `journal` reçoit les lignes de suivi.
pub fn recaler<J: FnMut(String)>(
    plans: &[PlanEntree],
    a_priori: Option<&Drunet>,
    reglages: &ReglagesChaine,
    device: &Device,
    mut journal: J,
) -> Result<BTreeMap<String, Recalage>, ErreurSr> {
    let iyz = plans
        .iter()
        .position(|p| p.nom == "yz")
        .ok_or_else(|| ErreurSr("le plan yz (référence) manque".into()))?;
    // grilles isotropes : la même boîte pour tous (champs de vue par plan) ; à champs égaux, iso2mm
    let formes: Vec<(&str, [usize; 3], [f64; 3])> = plans
        .iter()
        .map(|p| (p.nom.as_str(), p.u.dim().into(), p.entrees.espacement_mm))
        .collect();
    let pas_iso = PAS;
    let boites = boites_iso(&formes, pas_iso);
    let iso: Vec<(String, Array3<f32>)> = plans
        .iter()
        .zip(&boites)
        .map(|(p, &b)| (p.nom.clone(), iso2mm_champs(&p.u, p.entrees.espacement_mm, pas_iso, b)))
        .collect();
    // G6.1
    let mut departs = Vec::new();
    for (i, p) in plans.iter().enumerate() {
        let perm = permutation_plan(&p.nom).ok_or_else(|| ErreurSr(format!("plan inconnu : {}", p.nom)))?;
        if i == iyz {
            departs.push(DepartKappa {
                perm,
                retournements: [false; 3],
                angles_deg: [0.0; 3],
                translation_mm: [0.0; 3],
            });
            continue;
        }
        let r = rigide(&iso[iyz].1, &iso[i].1, perm, &reglages.recalage, device);
        journal(format!(
            "G6.1 {} : retournements {:?}, angles {:?} °, translation {:?} mm, NCC {:.4}",
            p.nom, r.retournements, r.angles_deg, r.translation_mm, r.ncc
        ));
        departs.push(DepartKappa::from(&r));
    }
    // G6.2
    let k = echelle_lecture(&iso, &departs, &reglages.recalage, device);
    journal(format!("G6.2 : κ = {:.5}", k.kappa));
    let mut courant: Vec<PlanEntree> = plans.to_vec();
    for (p, (_, pk)) in courant.iter_mut().zip(&k.plans) {
        p.recalage = Recalage {
            m: pk.m,
            t: pk.t,
            deformation: Vec::new(),
        };
    }
    // SR intermédiaire 1, puis G6.3
    let sr1 = ReglagesSr {
        plancher_poids: None,
        alphas: vec![1.0],
        ..reglages.sr.clone()
    };
    journal("SR intermédiaire 1 (sans K_p, α = 1)".into());
    let u1 = sr_intermediaire(&courant, a_priori, &sr1, device, &mut journal)?;
    for (nom, plan) in plans_attache(&courant, &u1, &sr1, device)? {
        if nom == "yz" {
            continue;
        }
        let r = recaler_sur_attache(&u1, &plan, &ReglagesAttache::fin());
        journal(format!(
            "G6.3 {nom} : rotation {:?} °, translation {:?} mm, échelle × {:.5}",
            r.rotation_deg, r.translation_mm, r.echelle_lecture
        ));
        let p = courant.iter_mut().find(|p| p.nom == nom).unwrap();
        p.recalage = Recalage {
            m: r.m,
            t: r.t,
            deformation: Vec::new(),
        };
    }
    if reglages.deformation {
        // SR intermédiaire 2, puis G6.4
        let mut hqs = reglages.sr.hqs.clone();
        hqs.lam = 0.05;
        let sr2 = ReglagesSr {
            plancher_poids: Some(0.1),
            alphas: vec![1.0],
            hqs,
            ..reglages.sr.clone()
        };
        journal("SR intermédiaire 2 (plancher 0,1, λ = 0,05, α = 1)".into());
        let u2 = sr_intermediaire(&courant, a_priori, &sr2, device, &mut journal)?;
        let mut nouveaux = Vec::new();
        for (nom, plan) in plans_attache(&courant, &u2, &sr2, device)? {
            let r = recaler_sur_attache(&u2, &plan, &ReglagesAttache::deformation(nom != "yz"));
            journal(format!(
                "G6.4 {nom} : rotation {:?} °, translation {:?} mm, échelle × {:.5}, Σ|c| {:.2} mm",
                r.rotation_deg,
                r.translation_mm,
                r.echelle_lecture,
                r.deformation.iter().map(|c| c.abs()).sum::<f64>()
            ));
            nouveaux.push((
                nom,
                Recalage {
                    m: r.m,
                    t: r.t,
                    deformation: r.deformation,
                },
            ));
        }
        for (nom, rec) in nouveaux {
            courant.iter_mut().find(|p| p.nom == nom).unwrap().recalage = rec;
        }
    }
    Ok(courant.into_iter().map(|p| (p.nom, p.recalage)).collect())
}
