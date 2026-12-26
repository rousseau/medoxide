//! Sensibilités complexes lisses c_{p,a} de la super-résolution (étape 2, docs/ULF.md, G3). Portage de fmi @ 904827d :
//! - initiales (`sr1mm_methods.phases_1mm`, `pnp_joint.smooth_phases`) : images de l'étape 1 corrigées par ±b0 (CPR),
//!   floutées (8 mm), phase, puis cos et sin interpolés sur la grille fine ;
//! - profil du récepteur le long de la lecture (`mo_sr1mm.Plane`) : écart-type du bruit par position de lecture,
//!   normalisé à 1, interpolé sur la grille fine ;
//! - mise à jour à u fixé (`sr1mm_methods.update_phases`) : un pas de gradient sur x_a = u c_a, phase de G(x_a) (flou de
//!   4 mm), gains reg / inv bornés ;
//! - gains globaux par plan (`mo_sr1mm.update_sensitivities`) : moindres carrés, moyenne géométrique 1.
//!
//! Une phase exp(i arg z) est calculée comme z / |z| (exp(i · 0) = 1 si z = 0, comme `angle` de PyTorch).

use burn::prelude::*;
use burn::tensor::{DType, TensorData};

use crate::bruit::{profil_miroir, Acq};
use crate::operateur::{Complexe, OperateurCpr};
use crate::operateur_sr::OperateurSr;
use crate::separable::{flou, interpoler};

/// Lissage (mm) des images complexes pour les phases initiales (`pnp_joint.PHASE_SMOOTH_MM`).
pub const LISSAGE_INITIAL_MM: f64 = 8.0;
/// Rapport maximal des gains reg / inv (`sr1mm_methods.GAIN_CLAMP`).
pub const GAIN_MAX: f64 = 4.0;

/// exp(i arg z), 1 où z = 0.
pub fn phase_unitaire(z: &Complexe<3>) -> Complexe<3> {
    let m = z.norme2().sqrt();
    let nul = m.clone().equal_elem(0.0);
    let m = m.mask_fill(nul.clone(), 1.0);
    Complexe::new(
        (z.re.clone() / m.clone()).mask_fill(nul.clone(), 1.0),
        (z.im.clone() / m).mask_fill(nul, 0.0),
    )
}

fn flou_c(z: &Complexe<3>, sigma: [f64; 3]) -> Complexe<3> {
    Complexe::new(flou(z.re.clone(), sigma), flou(z.im.clone(), sigma))
}

/// Sensibilités initiales (reg, inv) sur la grille `dims_hr`. `k` : k-spaces (reg, inv) fenêtrés de l'étape 1 (grille
/// BR, lecture le long de l'axe 0), `temps` (s), `b0` (Hz, grille BR), `pas_br` (mm). La partie BR (CPR, flou, phase)
/// est calculée sur le dispositif et dans la précision de `k` ; cos et sin sont interpolés puis normalisés sur
/// `device_hr` en `dtype_hr`.
pub fn sensibilites_initiales(
    k: &[Complexe<3>; 2],
    temps: &[f64],
    b0: &Tensor<3>,
    pas_br: [f64; 3],
    dims_hr: [usize; 3],
    device_hr: &Device,
    dtype_hr: DType,
) -> [Complexe<3>; 2] {
    let dims = k[0].re.dims();
    let cpr = OperateurCpr::new(dims, temps, &k[0].re.device(), k[0].re.dtype());
    let sigma = pas_br.map(|h| LISSAGE_INITIAL_MM / h);
    [(0usize, 1.0f64), (1, -1.0)].map(|(a, signe)| {
        let c = flou_c(&cpr.adjoint(&k[a], &(b0.clone() * signe)), sigma);
        let p = phase_unitaire(&c);
        let vers_hr = |t: Tensor<3>| {
            let d = t.try_into_data_dtype(dtype_hr).expect("conversion de précision");
            interpoler(Tensor::from_data(d, device_hr), dims_hr)
        };
        phase_unitaire(&Complexe::new(vers_hr(p.re), vers_hr(p.im)))
    })
}

/// Profil du récepteur sur `n_hr` positions de lecture de la grille fine, à partir de l'écart-type du bruit par
/// position de lecture BR (`profil`, n_br valeurs) : normalisé par son maximum, interpolé linéairement
/// (position BR = (j − n_hr/2) · n_br/n_hr + n_br/2, bornée).
pub fn profil_lecture(profil: &[f64], n_hr: usize) -> Vec<f64> {
    let n = profil.len();
    let max = profil.iter().copied().fold(f64::MIN, f64::max);
    (0..n_hr)
        .map(|j| {
            let p = (j as f64 - (n_hr / 2) as f64) * (n as f64 / n_hr as f64) + (n / 2) as f64;
            let i0 = (p.floor().max(0.0) as usize).min(n - 2);
            let w = (p - i0 as f64).clamp(0.0, 1.0);
            ((1.0 - w) * profil[i0] + w * profil[i0 + 1]) / max
        })
        .collect()
}

/// Nouvelles sensibilités (reg, inv) à u fixé (`update_phases`, sans le profil ni le gain global) : `u` réelle sur la
/// grille fine, `y` (reg, inv) mesurés, `lissage_mm` (pas de 1 mm), `gain` : gains reg / inv estimés aussi.
pub fn mettre_a_jour(
    op: &OperateurSr,
    u: &Tensor<3>,
    y: &[Complexe<3>; 2],
    lissage_mm: f64,
    gain: bool,
) -> [Complexe<3>; 2] {
    let c = op.sensibilites().expect("sensibilités à mettre à jour").clone();
    let s2 = op.echelle().powi(2);
    let sigma = [lissage_mm; 3];
    let flouter = |z: &Complexe<3>| if lissage_mm > 0.0 { flou_c(z, sigma) } else { z.clone() };
    let mut phases = Vec::with_capacity(2);
    let mut ajust = Vec::with_capacity(2);
    for a in 0..2 {
        let x = c[a].mul_reel(u);
        let r = op.encoder_mesure(&x, a).sub(&y[a]);
        let g = op.encoder_mesure_adjoint(&r, a);
        let x = x.sub(&Complexe::new(g.re / s2, g.im / s2));
        phases.push(phase_unitaire(&flouter(&x)));
        if gain {
            ajust.push(flouter(&x.mul_reel(u)).norme2().sqrt());
        }
    }
    if !gain {
        return [phases[0].clone(), phases[1].clone()];
    }
    let max = |t: &Tensor<3>| t.clone().max().into_scalar::<f64>();
    let delta = 1e-2 * max(&ajust[0]).max(max(&ajust[1]));
    let g = ((ajust[0].clone() + delta) / (ajust[1].clone() + delta))
        .clamp(1.0 / GAIN_MAX, GAIN_MAX)
        .sqrt();
    [phases[0].mul_reel(&g), phases[1].mul_reel(&g.recip())]
}

/// Profils du récepteur de reg et de inv sur la grille fine (`Plane.readout_profiles`) : celui de inv est retourné sur
/// la grille BR avant l'interpolation (qui n'est pas symétrique sur la grille fine) ; tous deux normalisés par le
/// maximum du profil (le même pour les deux).
pub fn profils_lecture(profil: &[f64], n_hr: usize) -> [Vec<f64>; 2] {
    [Acq::Reg, Acq::Inv].map(|a| profil_lecture(&profil_miroir(profil, a), n_hr))
}

/// Profil commun aux deux acquisitions, √(p_reg p_inv) : à utiliser quand [`mettre_a_jour`] estime les gains reg / inv.
/// Ces gains portent déjà le rapport p_reg / p_inv mesuré sur les données ; multiplier ensuite chaque acquisition par son
/// propre profil compterait ce rapport deux fois. La moyenne géométrique ne garde que la part commune, que les gains
/// (de produit 1) ne portent pas.
pub fn profils_paire(profils: &[Vec<f64>; 2]) -> [Vec<f64>; 2] {
    let p: Vec<f64> = profils[0]
        .iter()
        .zip(&profils[1])
        .map(|(a, b)| (a * b).sqrt())
        .collect();
    [p.clone(), p]
}

/// Multiplie les sensibilités (reg, inv) par le profil de lecture de chaque acquisition (`profils` : n_hr valeurs
/// chacun, axe 0 de la grille fine ; [`profils_lecture`]).
pub fn appliquer_profil(c: &[Complexe<3>; 2], profils: &[Vec<f64>; 2]) -> [Complexe<3>; 2] {
    let (device, dtype) = (c[0].re.device(), c[0].re.dtype());
    let t = |p: &Vec<f64>| Tensor::<3>::from_data(TensorData::new(p.clone(), [p.len(), 1, 1]), (&device, dtype));
    [c[0].mul_reel(&t(&profils[0])), c[1].mul_reel(&t(&profils[1]))]
}

/// Échelle de moindres carrés d'un plan : Re⟨A v, y⟩ / ‖A v‖², bornée à 1e-3 (`v` : R_p u).
pub fn echelle_plan(op: &OperateurSr, v: &Tensor<3>, y: &[Complexe<3>; 2]) -> f64 {
    let somme = |t: Tensor<3>| t.sum().into_scalar::<f64>();
    let pred = op.direct_reel(v);
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for a in 0..2 {
        num += somme(pred[a].re.clone() * y[a].re.clone() + pred[a].im.clone() * y[a].im.clone());
        den += somme(pred[a].norme2());
    }
    (num / den).max(1e-3)
}

/// Échelles normalisées à une moyenne géométrique de 1.
pub fn normaliser_echelles(echelles: &[f64]) -> Vec<f64> {
    let g = (echelles.iter().map(|s| s.ln()).sum::<f64>() / echelles.len() as f64).exp();
    echelles.iter().map(|s| s / g).collect()
}

/// Multiplie les sensibilités d'un opérateur par `f`.
pub fn mettre_a_l_echelle(op: &mut OperateurSr, f: f64) {
    let c = op.sensibilites().expect("sensibilités").clone();
    op.fixer_sensibilites(c.map(|z| Complexe::new(z.re * f, z.im * f)));
}

/// Gains globaux des plans ([`echelle_plan`], normalisés par [`normaliser_echelles`]), appliqués aux sensibilités de
/// chaque opérateur ; `v` : R_p u de chaque plan. Retourne les gains appliqués.
pub fn gains_globaux(ops: &mut [OperateurSr], v: &[Tensor<3>], y: &[[Complexe<3>; 2]]) -> Vec<f64> {
    let echelles: Vec<f64> = ops
        .iter()
        .zip(v)
        .zip(y)
        .map(|((op, v), y)| echelle_plan(op, v, y))
        .collect();
    let gains = normaliser_echelles(&echelles);
    for (op, g) in ops.iter_mut().zip(&gains) {
        mettre_a_l_echelle(op, *g);
    }
    gains
}
