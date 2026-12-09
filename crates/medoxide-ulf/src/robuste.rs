//! Attache aux données robuste de la super-résolution (étape 2) : poids de Cauchy des résidus, par acquisition.
//!
//! Pourquoi. Un signal présent dans une seule acquisition et que le modèle direct ne sait pas produire (par exemple du
//! tissu replié depuis l'extérieur du champ de vue, déplacé le long de la lecture par un champ B0 bien plus fort que
//! celui de l'étape 1, et en sens opposé pour les deux polarités) laisse un résidu fort à un endroit de la grille
//! mesurée, dans une acquisition seulement. Les autres acquisitions (l'autre polarité, les autres orientations) ne
//! l'expliquent pas : un poids faible à cet endroit l'empêche de passer dans le volume.
//!
//! Comment (moindres carrés repondérés, IRLS). Pour chaque acquisition a d'un plan, le résidu est ramené dans l'espace
//! image de la grille mesurée, e_a = Fᴴ (A_a v − y_a) (F : TF 3D centrée unitaire, v : R_p z, z : estimation courante).
//! Son énergie est lissée (noyau gaussien de `lissage_vox` voxels) pour regrouper l'évidence le long d'un trait fin,
//! puis rapportée à sa médiane sur la grille (≈ le bruit, la plupart des voxels étant bien expliqués) :
//! t = G(|e_a|²) / médiane(G(|e_a|²)). Le facteur de poids est celui de Cauchy, ρ'(r)/r = 1 / (1 + t / c²), qui
//! multiplie W² dans K_a(k) = F (W² f_a Fᴴ k) ([`crate::poids::PonderationK`]). Un voxel de bruit (t ≈ 1) garde
//! f ≈ 1 / (1 + 1/c²) ; un voxel dont l'énergie résiduelle est c² fois celle du bruit tombe à 1/2.

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use ndarray::Array3;

use crate::operateur::Complexe;
use crate::operateur_sr::OperateurSr;
use crate::separable::tf_centree;

/// Réglages de l'attache robuste.
#[derive(Clone, Debug)]
pub struct ReglagesRobustes {
    /// Échelle c de Cauchy, en racine du rapport à l'énergie médiane (défaut 2 : un voxel de bruit garde 0,8).
    pub c: f64,
    /// Première itération de PnP-HQS où les poids sont calculés puis tenus à jour (défaut 4 : z est déjà proche).
    pub debut: usize,
    /// Écart-type (voxels de la grille mesurée) du lissage de l'énergie résiduelle (défaut 0,5 : plus large, un trait
    /// d'un voxel se dilue dans les deux directions qui le traversent).
    pub lissage_vox: f64,
}

impl Default for ReglagesRobustes {
    fn default() -> Self {
        Self {
            c: 2.0,
            debut: 4,
            lissage_vox: 0.5,
        }
    }
}

/// Lissage gaussien séparable (bords : valeurs répétées), sur l'hôte. Le volume est petit (grille mesurée).
pub fn lisser(v: &Array3<f64>, sigma: f64) -> Array3<f64> {
    if sigma <= 0.0 {
        return v.clone();
    }
    let r = (3.0 * sigma).ceil() as isize;
    let noyau: Vec<f64> = (-r..=r)
        .map(|i| (-(i * i) as f64 / (2.0 * sigma * sigma)).exp())
        .collect();
    let somme: f64 = noyau.iter().sum();
    let noyau: Vec<f64> = noyau.iter().map(|x| x / somme).collect();
    let mut out = v.clone();
    for axe in 0..3 {
        let src = out.clone();
        let n = src.shape()[axe] as isize;
        for ((i0, i1, i2), x) in out.indexed_iter_mut() {
            let mut acc = 0.0;
            for (j, w) in noyau.iter().enumerate() {
                let mut idx = [i0 as isize, i1 as isize, i2 as isize];
                idx[axe] = (idx[axe] + j as isize - r).clamp(0, n - 1);
                acc += w * src[[idx[0] as usize, idx[1] as usize, idx[2] as usize]];
            }
            *x = acc;
        }
    }
    out
}

/// Médiane (copie triée).
fn mediane(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    s[s.len() / 2]
}

/// Facteurs de Cauchy d'une énergie résiduelle |e|² (grille mesurée) : 1 / (1 + t / c²), t = G(|e|²) / médiane.
pub fn facteurs_cauchy(energie: &Array3<f64>, reglages: &ReglagesRobustes) -> Array3<f64> {
    let g = lisser(energie, reglages.lissage_vox);
    let m = mediane(g.as_slice().expect("tableau contigu")).max(f64::MIN_POSITIVE);
    let c2 = reglages.c * reglages.c;
    g.mapv(|x| 1.0 / (1.0 + x / m / c2))
}

fn vers_hote(t: Tensor<3>) -> Array3<f64> {
    let [n0, n1, n2] = t.dims();
    let v = t
        .try_into_data_dtype(DType::F64)
        .expect("conversion f64")
        .try_to_vec::<f64>()
        .expect("lecture f64");
    Array3::from_shape_vec((n0, n1, n2), v).expect("forme")
}

/// Facteurs (reg, inv) d'un plan, sur le dispositif : `v` est R_p z (grille fine du plan), `y` les mesures.
pub fn facteurs_plan(
    op: &OperateurSr,
    v: &Tensor<3>,
    y: &[Complexe<3>; 2],
    reglages: &ReglagesRobustes,
) -> [Tensor<3>; 2] {
    let pred = op.direct_reel(v);
    std::array::from_fn(|a| {
        let e: Complexe<3> = tf_centree(&pred[a].sub(&y[a]), true);
        let f = facteurs_cauchy(&vers_hote(e.norme2()), reglages);
        let (device, dtype) = (y[a].re.device(), y[a].re.dtype());
        let dims: [usize; 3] = f.dim().into();
        Tensor::from_data(TensorData::new(f.into_raw_vec_and_offset().0, dims), (&device, dtype))
    })
}

/// Part des voxels dont le facteur est sous 1/2, pour le suivi.
pub fn part_attenuee(f: &Tensor<3>) -> f64 {
    let n = f.dims().iter().product::<usize>() as f64;
    f.clone().lower_elem(0.5).float().sum().into_scalar::<f64>() / n
}
