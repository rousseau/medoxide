//! Boucle PnP-HQS de la super-résolution multi-plans (étape 2, docs/ULF.md, G4.3 et G4.4). Portage de
//! `mo_sr1mm.pnp_multi` et `mo_sr1mm.update_sensitivities` (fmi @ 904827d).
//!
//! À chaque itération k (z₀ = M · init, M : support) :
//! 1. sensibilités mises à jour à z fixé (phases et gains reg / inv, profil de lecture, gains globaux des plans) ;
//! 2. σ_k = σ_HR · σ_fin · (σ_début / σ_fin)^(1 − k / (N − 1)), α_k = λ (σ_y / σ_k)² ;
//! 3. étape « données » : (M Aᴴ A M + α_k) u = M Aᴴ y + α_k z, gradient conjugué depuis z ;
//! 4. étape « a priori » : z = M · D(u, σ_k) (sans a priori : z = M u).
//!
//! Attache robuste (facultative, [`crate::robuste`]) : à partir de l'itération `debut`, avant l'étape « données », les
//! facteurs de Cauchy de chaque acquisition sont recalculés sur les résidus de z (moindres carrés repondérés).
//!
//! Sorties : z et u de la dernière itération ; le volume final est u + α (z − u), α = 1 ou 0,5 ([`melange`]).

use burn::prelude::*;

use crate::multiplan::{gradient_conjugue, normal, second_membre, PlanSr};
use crate::poids::PonderationK;
use crate::robuste::{facteurs_plan, part_attenuee, ReglagesRobustes};
use crate::sensibilites::{appliquer_profil, echelle_plan, mettre_a_jour, mettre_a_l_echelle, normaliser_echelles};

/// Réglages de PnP-HQS (`mo_sr1mm` : `N_ITER`, `CG_ITER`, `LAM`, `SIGMA_START`, `SIGMA_END`, `PHASE_MM`).
#[derive(Clone, Debug)]
pub struct ReglagesHqs {
    pub n_iter: usize,
    pub n_cg: usize,
    /// λ.
    pub lam: f64,
    /// σ_début et σ_fin, en multiples de σ_HR.
    pub sigma_debut: f64,
    pub sigma_fin: f64,
    /// Lissage (mm) des phases mises à jour.
    pub lissage_phase_mm: f64,
    /// Gains reg / inv estimés avec les phases.
    pub gain: bool,
    /// Sensibilités figées (pas de mise à jour).
    pub sensibilites_figees: bool,
    /// Attache robuste aux résidus ; `None` (défaut) : moindres carrés.
    pub robuste: Option<ReglagesRobustes>,
}

impl Default for ReglagesHqs {
    /// Réglages de P1 (docs/ULF.md) : 12 itérations, 6 de gradient conjugué, λ = 0,1, σ de 6 à 2 σ_HR, phases à 4 mm.
    fn default() -> Self {
        Self {
            n_iter: 12,
            n_cg: 6,
            lam: 0.1,
            sigma_debut: 6.0,
            sigma_fin: 2.0,
            lissage_phase_mm: 4.0,
            gain: true,
            sensibilites_figees: false,
            robuste: None,
        }
    }
}

impl ReglagesHqs {
    /// σ_k de l'itération `k`.
    pub fn sigma(&self, k: usize, sigma_hr: f64) -> f64 {
        let t = 1.0 - k as f64 / (self.n_iter.saturating_sub(1)).max(1) as f64;
        sigma_hr * self.sigma_fin * (self.sigma_debut / self.sigma_fin).powf(t)
    }
}

/// Met à jour les sensibilités de chaque plan à z fixé (`update_sensitivities`) ; retourne les gains globaux.
pub fn mettre_a_jour_sensibilites(plans: &mut [PlanSr], z: &Tensor<3>, lissage_mm: f64, gain: bool) -> Vec<f64> {
    let mut echelles = Vec::with_capacity(plans.len());
    for p in plans.iter_mut() {
        let v = p.r.direct(z);
        let c = mettre_a_jour(&p.op, &v, &p.y, lissage_mm, gain);
        let c = match &p.profil {
            Some(profil) => appliquer_profil(&c, profil),
            None => c,
        };
        p.op.fixer_sensibilites(c);
        echelles.push(echelle_plan(&p.op, &v, &p.y));
    }
    let gains = normaliser_echelles(&echelles);
    for (p, g) in plans.iter_mut().zip(&gains) {
        mettre_a_l_echelle(&mut p.op, *g);
    }
    gains
}

/// État après une itération, pour le suivi.
#[derive(Clone, Debug)]
pub struct Iteration {
    pub k: usize,
    pub sigma_k: f64,
    pub gains: Vec<f64>,
    /// Attache robuste : part des voxels de la grille mesurée dont le facteur est sous 1/2, (reg, inv) par plan ; vide
    /// avant `debut` ou sans attache robuste.
    pub attenues: Vec<[f64; 2]>,
}

/// Recalcule les facteurs robustes de chaque plan sur les résidus de `z` ; retourne la part atténuée par acquisition.
pub fn mettre_a_jour_robustes(plans: &mut [PlanSr], z: &Tensor<3>, reglages: &ReglagesRobustes) -> Vec<[f64; 2]> {
    plans
        .iter_mut()
        .map(|p| {
            let f = facteurs_plan(&p.op, &p.r.direct(z), &p.y, reglages);
            let parts = [part_attenuee(&f[0]), part_attenuee(&f[1])];
            let base = p.k.take().unwrap_or_else(|| {
                let (device, dtype) = (p.y[0].re.device(), p.y[0].re.dtype());
                PonderationK::uniforme(p.y[0].re.dims(), &device, dtype)
            });
            p.k = Some(base.avec_facteurs(f));
            parts
        })
        .collect()
}

/// PnP-HQS : `init` (grille de référence), `masque` (support), σ_HR et σ_y (bruit des données sur la grille fine et
/// dans le k-space), `debruiteur(u, σ_k)` (sans a priori : `u.clone()` ; avec le DRUNet : débruitage 2,5D de
/// max(u, 0)), `suivi` appelé après chaque itération. Retourne (z, u).
#[allow(clippy::too_many_arguments)]
pub fn pnp_hqs<D, S>(
    plans: &mut [PlanSr],
    init: &Tensor<3>,
    masque: &Tensor<3>,
    sigma_hr: f64,
    sigma_y: f64,
    reglages: &ReglagesHqs,
    mut debruiteur: D,
    mut suivi: S,
) -> (Tensor<3>, Tensor<3>)
where
    D: FnMut(&Tensor<3>, f64) -> Tensor<3>,
    S: FnMut(&Iteration),
{
    let mut z = init.clone() * masque.clone();
    let mut u = z.clone();
    for k in 0..reglages.n_iter {
        let gains = if reglages.sensibilites_figees {
            vec![1.0; plans.len()]
        } else {
            mettre_a_jour_sensibilites(plans, &z, reglages.lissage_phase_mm, reglages.gain)
        };
        let attenues = match &reglages.robuste {
            Some(r) if k >= r.debut => mettre_a_jour_robustes(plans, &z, r),
            _ => Vec::new(),
        };
        let b = second_membre(plans) * masque.clone();
        let sigma_k = reglages.sigma(k, sigma_hr);
        let alpha = reglages.lam * (sigma_y / sigma_k).powi(2);
        let plans_ref: &[PlanSr] = plans;
        u = gradient_conjugue(
            |v| normal(plans_ref, &(v.clone() * masque.clone())) * masque.clone() + v.clone() * alpha,
            &(b + z.clone() * alpha),
            &z,
            reglages.n_cg,
        );
        z = debruiteur(&u, sigma_k) * masque.clone();
        suivi(&Iteration {
            k,
            sigma_k,
            gains,
            attenues,
        });
    }
    (z, u)
}

/// Volume final u + α (z − u).
pub fn melange(z: &Tensor<3>, u: &Tensor<3>, alpha: f64) -> Tensor<3> {
    u.clone() + (z.clone() - u.clone()) * alpha
}

/// Écart aux données d'un plan, ‖A v − y‖ / ‖bruit‖ sur les deux acquisitions et tout le k-space
/// (`sr1mm_phase.discrepancy_zones`, zone « tout ») ; `v` : R_p u. Le dénominateur est l'espérance de l'énergie du
/// bruit (fmi la tire de quatre réalisations) : bruit complexe d'écart-type `profil_bruit` par partie et par position
/// de lecture, ramené au k-space acquis par 1 / moyenne(lignes acquises), puis multiplié par `acq` (masque × fenêtre,
/// sans le facteur S), soit 2 · moyenne(profil²) / moyenne(lignes acquises) · Σ acq² par acquisition.
pub fn ecart_aux_donnees(
    op: &crate::operateur_sr::OperateurSr,
    v: &Tensor<3>,
    y: &[crate::operateur::Complexe<3>; 2],
    profil_bruit: &[f64],
    acq: &Tensor<3>,
) -> f64 {
    let pred = op.direct_reel(v);
    let r: f64 = (0..2)
        .map(|a| pred[a].sub(&y[a]).norme2().sum().into_scalar::<f64>())
        .sum();
    let [_, ly, lz] = acq.dims();
    // lignes acquises : (ky, kz) où acq est non nul pour au moins une position de lecture
    let lignes = acq
        .clone()
        .abs()
        .sum_dim(0)
        .greater_elem(0.0)
        .float()
        .sum()
        .into_scalar::<f64>()
        / (ly * lz) as f64;
    let p2 = profil_bruit.iter().map(|p| p * p).sum::<f64>() / profil_bruit.len() as f64;
    let somme_acq2 = acq.clone().powi_scalar(2).sum().into_scalar::<f64>();
    let n = 2.0 * (2.0 * p2 / lignes * somme_acq2);
    (r / n).sqrt()
}
