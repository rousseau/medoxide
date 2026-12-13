//! Modèle multi-plans de la super-résolution (étape 2, docs/ULF.md, G4) et gradient conjugué de l'étape « données » de
//! PnP-HQS. Portage de `mo_operators.MultiPlaneOperator` et `pnp_joint.conjugate_gradient` (fmi @ 904827d).
//!
//! Pour u réelle sur la grille de référence et chaque plan p (deux acquisitions a) :
//! - second membre : Σ_p R_pᵀ (w_p · Re A_pᴴ (K_p y_{p,reg}, K_p y_{p,inv})) ;
//! - opérateur normal : Σ_p R_pᵀ (w_p² · Re A_pᴴ K_p A_p R_p u).

use burn::prelude::*;

use crate::operateur::Complexe;
use crate::operateur_sr::OperateurSr;
use crate::poids::PonderationK;
use crate::reechantillonnage::Reechantillonneur;

/// Un plan : rééchantillonnage, modèle direct (sensibilités comprises), pondération de l'attache, poids w_p, mesures.
#[derive(Clone, Debug)]
pub struct PlanSr {
    pub r: Reechantillonneur,
    pub op: OperateurSr,
    /// Pondération K_{p,a} (W² commun, facteurs robustes par acquisition) ; absente : attache non pondérée.
    pub k: Option<PonderationK>,
    /// w_p = σ_ref / σ_p.
    pub poids: f64,
    /// Mesures (reg, inv), grille BR.
    pub y: [Complexe<3>; 2],
    /// Profils du récepteur le long de la lecture (reg, inv ; grille fine), appliqués aux sensibilités à chaque mise à
    /// jour ; absents : pas de profil.
    pub profil: Option<[Vec<f64>; 2]>,
}

impl PlanSr {
    fn ponderer(&self, y: &[Complexe<3>; 2]) -> [Complexe<3>; 2] {
        match &self.k {
            Some(k) => [k.appliquer_acq(0, &y[0]), k.appliquer_acq(1, &y[1])],
            None => y.clone(),
        }
    }
}

/// Second membre Σ_p R_pᵀ (w_p Re A_pᴴ K_p y_p).
pub fn second_membre(plans: &[PlanSr]) -> Tensor<3> {
    plans
        .iter()
        .map(|p| p.r.adjoint(&(p.op.adjoint(&p.ponderer(&p.y)).re * p.poids)))
        .reduce(|a, b| a + b)
        .expect("au moins un plan")
}

/// Opérateur normal Σ_p R_pᵀ (w_p² Re A_pᴴ K_p A_p R_p u).
pub fn normal(plans: &[PlanSr], u: &Tensor<3>) -> Tensor<3> {
    plans
        .iter()
        .map(|p| {
            let au = p.op.direct_reel(&p.r.direct(u));
            p.r.adjoint(&(p.op.adjoint(&p.ponderer(&au)).re * p.poids.powi(2)))
        })
        .reduce(|a, b| a + b)
        .expect("au moins un plan")
}

/// Gradient conjugué, `n_iter` itérations fixes depuis `x0`, pour `appliquer(x) = b` (opérateur symétrique défini
/// positif, x réel), comme `pnp_joint.conjugate_gradient`.
pub fn gradient_conjugue<F: Fn(&Tensor<3>) -> Tensor<3>>(
    appliquer: F,
    b: &Tensor<3>,
    x0: &Tensor<3>,
    n_iter: usize,
) -> Tensor<3> {
    let ps = |a: &Tensor<3>, c: &Tensor<3>| (a.clone() * c.clone()).sum();
    let mut x = x0.clone();
    let mut r = b.clone() - appliquer(&x);
    let mut p = r.clone();
    let mut rr = ps(&r, &r);
    for _ in 0..n_iter {
        let ap = appliquer(&p);
        // α et β restent des tenseurs à un élément sur le dispositif : pas d'aller-retour vers l'hôte
        let alpha = rr.clone() / ps(&p, &ap);
        x = x + p.clone() * alpha.clone().reshape([1, 1, 1]);
        r = r - ap * alpha.reshape([1, 1, 1]);
        let rr_nouveau = ps(&r, &r);
        let beta = rr_nouveau.clone() / rr;
        p = r.clone() + p * beta.reshape([1, 1, 1]);
        rr = rr_nouveau;
    }
    x
}
