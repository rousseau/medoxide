//! Étape 1 d'un plan de bout en bout (P6, docs/ULF.md) : méthode B (champ de départ), puis estimation jointe B0 +
//! image, avec les réglages de P1. Sortie de l'exemple `ulf_paire`, appelable par la chaîne de l'étape 2 ([`crate::sr`])
//! et par spinloop.
//!
//! Le dispositif doit porter l'autodiff (`device.autodiff()`) ; la graine se fixe avant l'appel (`device.seed`), les
//! tirages suivant l'ordre de `ulf_paire` depuis P6.

use std::time::Instant;

use burn::prelude::*;
use burn::tensor::DType;
use ndarray::{Array3, Zip};
use rustfft::num_complex::Complex64;

use crate::entrees::Entrees;
use crate::im::Cout;
use crate::inr::{ChampB0, ConfigGrille, Encodage, ImageInr, InrHachage};
use crate::jointe::{estimer, Reglages};
use crate::methode_b::{estimer_b, ReglagesB};
use crate::pertes::Donnees;
use crate::Reel;

/// Sortie de l'étape 1.
#[derive(Clone, Debug)]
pub struct ResultatEtape1 {
    /// B0 (Hz) et image complexe (à l'échelle des données), grille BR.
    pub b0_hz: Array3<f64>,
    pub u: Array3<Complex64>,
    /// Champ de départ de la méthode B.
    pub b0_methode_b: Array3<f64>,
    pub secondes_methode_b: f64,
    pub secondes_jointe: f64,
}

/// Méthode B puis estimation jointe (réglages de P1, champ joint 2 → 32 : `finest32`, celui de la SR de référence de
/// fmi) ; `journal` reçoit les lignes de suivi.
pub fn etape1<T: Reel>(e: &Entrees, device: &Device, dtype: DType, journal: impl FnMut(String)) -> ResultatEtape1 {
    etape1_grille::<T>(e, ConfigGrille::champ_p1(), device, dtype, journal)
}

/// Comme [`etape1`], avec la grille du champ de l'estimation jointe : `ConfigGrille::champ_p1()` (2 → 32, SR de
/// référence) ou `ConfigGrille::champ_b()` (2 → 16, fmi `estimate_b0_pair`, défaut de `ulf_paire`).
pub fn etape1_grille<T: Reel>(
    e: &Entrees,
    cfg_champ: ConfigGrille,
    device: &Device,
    dtype: DType,
    journal: impl FnMut(String),
) -> ResultatEtape1 {
    etape1_cout::<T>(e, cfg_champ, Cout::Lncc, device, dtype, journal)
}

/// Comme [`etape1_grille`], avec le coût des termes B0 de la méthode B et de la jointe : LNCC (défaut) ou IM locale
/// (docs/ULF.md, « Information mutuelle dans medoxide »). Le terme `image` de la jointe reste en LNCC.
pub fn etape1_cout<T: Reel>(
    e: &Entrees,
    cfg_champ: ConfigGrille,
    cout: Cout,
    device: &Device,
    dtype: DType,
    mut journal: impl FnMut(String),
) -> ResultatEtape1 {
    let t_prep = Instant::now();
    let d = Donnees::<T>::nouveau_cout(&e.k_reg, &e.k_inv, &e.temps, e.espacement_mm, cout, device);
    if let Some(im) = &d.im {
        journal(format!(
            "coût des termes B0 : IM locale, {} fenêtres, {} classes, bornes reg [{:.4}, {:.4}], inv [{:.4}, {:.4}] ({:.1} s)",
            im.fenetres.len(),
            im.classes,
            im.bornes[0].0,
            im.bornes[0].1,
            im.bornes[1].0,
            im.bornes[1].1,
            t_prep.elapsed().as_secs_f64()
        ));
    }
    let dims = d.dims;

    // méthode B : champ de départ
    let t_b = Instant::now();
    let cfg_b = ConfigGrille::champ_b();
    let enc_b = Encodage::nouveau(&cfg_b, dims, device, dtype);
    let champ_b = ChampB0::nouveau(
        InrHachage::nouveau(&cfg_b, 1, 64, 2, device, dtype),
        e.bornes_b0[0],
        e.bornes_b0[1],
    );
    let reglages_b = ReglagesB::default();
    let (b0_init, _) = estimer_b(&d, champ_b, &enc_b, &reglages_b, |it, b| {
        if it % 100 == 0 || it + 1 == reglages_b.n_iter {
            journal(format!(
                "méthode B, pas {it:>3} : perte {:+.5e} (b0 {:+.5}, lissage {:.3e})",
                b.totale, b.b0, b.lissage
            ));
        }
    });
    let secondes_methode_b = t_b.elapsed().as_secs_f64();

    // estimation jointe
    let t_j = Instant::now();
    let cfg_image = ConfigGrille::image_p1();
    let enc_champ = Encodage::nouveau(&cfg_champ, dims, device, dtype);
    let enc_image = Encodage::nouveau(&cfg_image, dims, device, dtype);
    let champ = ChampB0::nouveau(
        InrHachage::nouveau(&cfg_champ, 1, 64, 2, device, dtype),
        e.bornes_b0[0],
        e.bornes_b0[1],
    );
    let image = ImageInr {
        reseau: InrHachage::nouveau(&cfg_image, 2, 64, 2, device, dtype),
    };
    let reglages = Reglages::default();
    let r = estimer(
        &d,
        champ,
        image,
        &enc_champ,
        &enc_image,
        &b0_init,
        &reglages,
        |it, b| {
            if it % 50 == 0 || it + 1 == reglages.n_iter {
                journal(format!(
                    "jointe, pas {it:>3} : perte {:+.4e} (fidélité {:.3e}, image {:+.4}, b0 {:+.4})",
                    b.totale, b.fidelite, b.image, b.b0
                ));
            }
        },
    );
    let secondes_jointe = t_j.elapsed().as_secs_f64();
    let u = Zip::from(&r.u_re)
        .and(&r.u_im)
        .map_collect(|a, b| Complex64::new(*a, *b));
    ResultatEtape1 {
        b0_hz: r.b0,
        u,
        b0_methode_b: b0_init,
        secondes_methode_b,
        secondes_jointe,
    }
}
