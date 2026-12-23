//! Modèle de bruit des acquisitions ULF (étape 2, docs/ULF.md, G5.1). Portage de `utils_denoise.estimate_noise_profile`,
//! `NoiseModel.from_data`, `estimate_sigma` et, en espérance, de `sr1mm_sim.sigma_hr_ratio` (fmi @ 904827d).
//!
//! - Profil : écart-type du bruit (par partie réelle et imaginaire, images de la TF inverse centrée unitaire) en fonction
//!   de la position de lecture, estimé dans le fond (complément du support de l'objet érodé d'un voxel) par
//!   1,4826 × MAD coupe par coupe, coupes manquantes remplies par la plus proche, puis lissage gaussien.
//! - Miroir (M1, fmi `ae6d2e7`) : inv est acquise avec la lecture inversée, son profil est celui de reg retourné
//!   (x ↔ N−1−x). L'estimation regroupe reg[x] et inv[N−1−x] et rend le profil dans l'orientation de reg ;
//!   [`profil_miroir`] donne celui de chaque acquisition ou de la paire.
//! - σ_p : moyenne quadratique du profil de la paire ([`Acq::Paire`]), estimé sur la paire fenêtrée, sur le masque de
//!   l'objet.
//! - ρ : rapport des écarts-types du bruit après et avant zéro-remplissage à 1 mm, au centre de la lecture ; fmi le
//!   tire de quatre réalisations, on en calcule ici l'espérance exacte.
//!
//! Tout est calculé en `f64` sur l'hôte, lecture le long de l'axe 0.

use ndarray::{Array2, Array3, Axis, Zip};
use rustfft::num_complex::Complex64;

use crate::pertes::masque_support;
use crate::ModeleCpr;

/// Constante de la MAD (écart-type d'une gaussienne).
const MAD_GAUSS: f64 = 1.4826;
/// Nombre minimal de voxels de fond dans une coupe de lecture.
pub const VOXELS_FOND_MIN: usize = 200;
/// Écart-type (échantillons) du lissage du profil.
pub const LISSAGE_PROFIL: f64 = 3.0;

/// Acquisition dont on veut le profil (`mirror_profile` de fmi).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Acq {
    /// reg : le profil tel qu'estimé.
    Reg,
    /// inv (lecture inversée) : le profil retourné.
    Inv,
    /// Grandeur commune à la paire : moyenne quadratique des deux, √((p² + p̃²) / 2).
    Paire,
}

/// Profil de lecture de l'acquisition `acq`, à partir du profil dans l'orientation de reg ([`profil_bruit`]).
pub fn profil_miroir(profil: &[f64], acq: Acq) -> Vec<f64> {
    let n = profil.len();
    match acq {
        Acq::Reg => profil.to_vec(),
        Acq::Inv => profil.iter().rev().copied().collect(),
        Acq::Paire => (0..n)
            .map(|i| ((profil[i] * profil[i] + profil[n - 1 - i] * profil[n - 1 - i]) / 2.0).sqrt())
            .collect(),
    }
}

/// Modèle de bruit d'un plan.
#[derive(Clone, Debug)]
pub struct ModeleBruit {
    /// Profil le long de la lecture (paire non fenêtrée, orientation de reg), N₀ valeurs ; celui de chaque acquisition :
    /// [`ModeleBruit::profil_de`].
    pub profil: Vec<f64>,
    /// Lignes acquises (ky, kz) : k-space brut non nul pour au moins une position de lecture.
    pub lignes: Array2<bool>,
    /// Fenêtre de lecture (centrée sur l'écho de reg), N₀ valeurs.
    pub fenetre: Vec<f64>,
    /// σ_p : bruit dans l'objet (paire fenêtrée, profil de la paire).
    pub sigma: f64,
}

impl ModeleBruit {
    /// `k_*_brut` : k-spaces non fenêtrés ; `k_reg`, `k_inv` : fenêtrés ; `masque` : masque de l'objet
    /// ([`crate::entrees::masque_objet`]).
    pub fn depuis_donnees(
        k_reg_brut: &Array3<Complex64>,
        k_inv_brut: &Array3<Complex64>,
        k_reg: &Array3<Complex64>,
        k_inv: &Array3<Complex64>,
        temps: &[f64],
        fenetre: Vec<f64>,
        masque: &Array3<bool>,
    ) -> Result<Self, String> {
        let dims: [usize; 3] = k_reg.dim().into();
        let modele = ModeleCpr::<f64>::new(dims, temps);
        let zero = Array3::<f64>::zeros(dims);
        let image = |k: &Array3<Complex64>| modele.adjoint(k, &zero);
        let (img_reg, img_inv) = (image(k_reg), image(k_inv));
        let support = masque_support(&img_reg.mapv(|z| z.norm()), &img_inv.mapv(|z| z.norm()));
        let profil = profil_bruit(&image(k_reg_brut), &image(k_inv_brut), &support)?;
        let profil_fenetre = profil_bruit(&img_reg, &img_inv, &support)?;
        let sigma = sigma_objet(&profil_miroir(&profil_fenetre, Acq::Paire), masque);
        let lignes = k_reg_brut.map_axis(Axis(0), |l| l.iter().any(|z| z.re != 0.0 || z.im != 0.0));
        Ok(Self {
            profil,
            lignes,
            fenetre,
            sigma,
        })
    }

    /// Profil de lecture de l'acquisition `acq` (`NoiseModel.profile_of`).
    pub fn profil_de(&self, acq: Acq) -> Vec<f64> {
        profil_miroir(&self.profil, acq)
    }

    /// Modèle de bruit d'une paire d'entrées (P6).
    pub fn depuis_entrees(e: &crate::entrees::Entrees) -> Result<Self, String> {
        Self::depuis_donnees(
            &e.k_reg_brut,
            &e.k_inv_brut,
            &e.k_reg,
            &e.k_inv,
            &e.temps,
            e.fenetre.clone(),
            &e.masque,
        )
    }

    /// Espérance de la norme² de deux réalisations du bruit dans le k-space mesuré (`NoiseModel.sample_kspace`, tirée
    /// deux fois par `mo_register_fine` et `mo_register_warp` pour normaliser l'attache) : 2 × Σ acq² × E|k|², avec
    /// E|k|² = 2 · moyenne(profil²) / fraction des lignes acquises (bruit blanc complexe modulé par le profil, TF
    /// unitaire). Le profil de reg et celui de inv ont la même moyenne de p² : le miroir n'y change rien.
    pub fn norme2_attendue(&self) -> f64 {
        let fraction = self.lignes.iter().filter(|&&l| l).count() as f64 / self.lignes.len() as f64;
        let p2 = self.profil.iter().map(|p| p * p).sum::<f64>() / self.profil.len() as f64;
        let s_acq: f64 = self.acq().iter().map(|a| a * a).sum();
        2.0 * s_acq * 2.0 * p2 / fraction
    }

    /// acq = lignes × fenêtre (grille BR).
    pub fn acq(&self) -> Array3<f64> {
        let (n1, n2) = self.lignes.dim();
        Array3::from_shape_fn((self.fenetre.len(), n1, n2), |(i, j, k)| {
            if self.lignes[[j, k]] {
                self.fenetre[i]
            } else {
                0.0
            }
        })
    }
}

/// Fond : voxels dont aucun voisin (cube 3 × 3 × 3, dans le volume) n'est dans le support (`erode(~support, 1)`).
pub fn fond(support: &Array3<bool>) -> Array3<bool> {
    let (n0, n1, n2) = support.dim();
    Array3::from_shape_fn((n0, n1, n2), |(i, j, k)| {
        for a in i.saturating_sub(1)..=(i + 1).min(n0 - 1) {
            for b in j.saturating_sub(1)..=(j + 1).min(n1 - 1) {
                for c in k.saturating_sub(1)..=(k + 1).min(n2 - 1) {
                    if support[[a, b, c]] {
                        return false;
                    }
                }
            }
        }
        true
    })
}

/// Médiane comme `torch.median` : pour un nombre pair de valeurs, la plus petite des deux du milieu.
pub fn mediane_basse(v: &mut [f64]) -> f64 {
    let m = (v.len() - 1) / 2;
    *v.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
}

/// Écart-type robuste 1,4826 × MAD (`_mad_std`).
pub fn ecart_type_mad(v: &mut [f64]) -> f64 {
    let med = mediane_basse(v);
    for x in v.iter_mut() {
        *x = (*x - med).abs();
    }
    MAD_GAUSS * mediane_basse(v)
}

/// Profil du bruit le long de la lecture (`estimate_noise_profile`) à partir des deux images complexes, dans
/// l'orientation de reg : la coupe i regroupe le fond de reg en i et celui de inv en N−1−i (miroir, M1) ; chaque
/// acquisition n'y contribue que si son fond y a au moins [`VOXELS_FOND_MIN`] voxels.
pub fn profil_bruit(
    img_reg: &Array3<Complex64>,
    img_inv: &Array3<Complex64>,
    support: &Array3<bool>,
) -> Result<Vec<f64>, String> {
    let bg = fond(support);
    let n = bg.len_of(Axis(0));
    let mut prof: Vec<Option<f64>> = vec![None; n];
    for (i, p) in prof.iter_mut().enumerate() {
        // ordre de `torch.cat` : reg (réel, imaginaire), inv (réel, imaginaire) ; sans effet sur la médiane
        let mut vals = Vec::new();
        for (img, j) in [(img_reg, i), (img_inv, n - 1 - i)] {
            let m = bg.index_axis(Axis(0), j);
            if m.iter().filter(|&&b| b).count() < VOXELS_FOND_MIN {
                continue;
            }
            let coupe = img.index_axis(Axis(0), j);
            for part in [|z: &Complex64| z.re, |z: &Complex64| z.im] {
                Zip::from(&coupe).and(&m).for_each(|z, &b| {
                    if b {
                        vals.push(part(z));
                    }
                });
            }
        }
        if !vals.is_empty() {
            *p = Some(ecart_type_mad(&mut vals));
        }
    }
    let valides: Vec<usize> = (0..n).filter(|&i| prof[i].is_some()).collect();
    if valides.is_empty() {
        return Err("pas assez de fond pour estimer le profil de bruit".into());
    }
    // plus proche coupe valide ; en cas d'égalité, la première (`argmin`), donc la plus basse
    let rempli: Vec<f64> = (0..n)
        .map(|i| {
            let j = *valides
                .iter()
                .min_by_key(|&&j| (i as i64 - j as i64).unsigned_abs())
                .unwrap();
            prof[j].unwrap()
        })
        .collect();
    Ok(lisser_repete(&rempli, LISSAGE_PROFIL))
}

/// Lissage gaussien 1D, rayon max(1, ⌊3σ⌋), bords répétés (`F.pad(..., mode="replicate")` puis `conv1d`).
pub fn lisser_repete(v: &[f64], sigma: f64) -> Vec<f64> {
    let r = ((3.0 * sigma) as i64).max(1);
    let noyau: Vec<f64> = (-r..=r).map(|t| (-0.5 * (t as f64 / sigma).powi(2)).exp()).collect();
    let s: f64 = noyau.iter().sum();
    let n = v.len() as i64;
    (0..n)
        .map(|i| {
            noyau
                .iter()
                .enumerate()
                .map(|(k, w)| w / s * v[(i + k as i64 - r).clamp(0, n - 1) as usize])
                .sum()
        })
        .collect()
}

/// Moyenne quadratique du profil sur les voxels du masque (`estimate_sigma` ; profil de la paire pour σ_p).
pub fn sigma_objet(profil: &[f64], masque: &Array3<bool>) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for (i, coupe) in masque.axis_iter(Axis(0)).enumerate() {
        let c = coupe.iter().filter(|&&b| b).count();
        s += c as f64 * profil[i] * profil[i];
        n += c;
    }
    (s / n as f64).sqrt()
}

/// Ligne `k` de la TF 1D centrée unitaire de taille `n` au point `x` : exp(−2iπ (k − h)(x − h) / n) / √n, h = n / 2.
fn tf(n: usize, k: usize, x: usize) -> Complex64 {
    let h = (n / 2) as i64;
    let m = ((k as i64 - h) * (x as i64 - h)).rem_euclid(n as i64) as f64;
    Complex64::from_polar(1.0 / (n as f64).sqrt(), -std::f64::consts::TAU * m / n as f64)
}

/// Variance (à un facteur près commun aux deux grilles) du bruit image le long de la lecture, après fenêtrage dans le
/// k-space et passage sur une grille de `n_sortie` points : R(x) = Σ_j |G(x, j)|² p_j², G = Fᴴ_sortie P diag(fenêtre) F.
fn variance_lecture(profil: &[f64], fenetre: &[f64], n_sortie: usize) -> Vec<f64> {
    let n = profil.len();
    let decalage = n_sortie / 2 - n / 2;
    (0..n_sortie)
        .map(|x| {
            (0..n)
                .map(|j| {
                    let g: Complex64 = (0..n)
                        .map(|k| tf(n_sortie, k + decalage, x).conj() * fenetre[k] * tf(n, k, j))
                        .sum();
                    g.norm_sqr() * profil[j] * profil[j]
                })
                .sum()
        })
        .collect()
}

/// Espérance de ρ (`sigma_hr_ratio`, bruit tiré pour reg : profil de reg) : écart-type de la partie réelle du bruit après zéro-remplissage vers `n_hr`
/// positions de lecture (moitié centrale), sur celui avant (moitié centrale). Les axes de phase, stationnaires,
/// donnent un facteur Σ lignes / N₁₂ de chaque côté ; avec le facteur 1 / S² du zéro-remplissage, il reste n_hr / n.
pub fn rapport_sigma_hr(profil: &[f64], fenetre: &[f64], n_hr: usize) -> f64 {
    let n = profil.len();
    let moyenne_centre = |r: &[f64]| {
        let m = r.len();
        let c = &r[m / 4..3 * m / 4];
        c.iter().sum::<f64>() / c.len() as f64
    };
    let lr = moyenne_centre(&variance_lecture(profil, fenetre, n));
    let hr = moyenne_centre(&variance_lecture(profil, fenetre, n_hr));
    (n_hr as f64 / n as f64 * hr / lr).sqrt()
}
