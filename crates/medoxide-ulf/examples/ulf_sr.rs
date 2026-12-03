//! Super-résolution multi-plans de bout en bout (étape 2, docs/ULF.md, G5) : six fichiers ISMRMRD (trois plans, reg et
//! inv), un fichier de recalage, l'étape 1 (calculée, ou lue), PnP-HQS avec l'a priori DRUNet → volumes à 1 mm.
//!
//!     cargo run --release -p medoxide-ulf --example ulf_sr [--features cuda] -- \
//!         <dossier ISMRMRD> <recalage.h5 | calcul> <dossier de sortie> [--etape1 <dossier>] [--sans-a-priori] \
//!         [--dispositif cpu|wgpu|cuda] [--graine n] [--iterations n] [--sans-deformation]
//!
//! - `<dossier ISMRMRD>` : une acquisition normale et une inversée par plan (plan et polarité lus dans les fichiers) ;
//! - `<recalage.h5>` : `scripts/recalage_h5.py` ; les plans retenus sont ceux du recalage ; `calcul` : recalage
//!   calculé depuis l'étape 1 (`recalage::recaler`, G6 : rigide, κ, SR intermédiaire, recalage fin, puis, sauf avec
//!   `--sans-deformation`, seconde SR et déformation de lecture), écrit dans `<sortie>/recalage.h5` ; tous les plans du
//!   dossier ;
//! - `--etape1` : dossier de `<plan>.h5` (`b0_hz`, `u`), sorties de `ulf_paire` ou `scripts/etape1_h5.py` ; sans lui,
//!   l'étape 1 est calculée (graine `--graine`, fixée une fois avant le premier plan) et écrite dans
//!   `<sortie>/etape1/` ;
//! - a priori : poids de `MEDOXIDE_ULF_A_PRIORI` (vérifiés par SHA-256) ; `--sans-a-priori` : débruiteur identité.
//!
//! Sorties : `sr_a<α>.nii.gz` (α = 1 et 0,5 ; grille de référence 230 × 230 × 320, pas de 1 mm, affine diagonale comme
//! dans fmi), `sr.tsv` (écart aux données par plan et par α ; gains, σ, w_p, durées), `recalage.h5`, `etape1/<plan>.h5`,
//! `provenance.json`. La chaîne est celle de `medx ulf` ([`medoxide_ulf::chaine::executer`]), dont cet exemple garde
//! les options d'avant (S1.1, docs/ULF.md).

use std::path::{Path, PathBuf};

use burn::prelude::*;
use medoxide_ulf::chaine::{executer, APriori, Lancement, OptionsChaine};
use medoxide_ulf::drunet::VAR_A_PRIORI;

struct Options {
    ismrmrd: PathBuf,
    recalage: PathBuf,
    sortie: PathBuf,
    etape1: Option<PathBuf>,
    sans_a_priori: bool,
    dispositif: String,
    graine: u64,
    iterations: Option<usize>,
    deformation: bool,
}

fn options() -> Options {
    let mut args = std::env::args().skip(1);
    let mut o = Options {
        ismrmrd: args.next().expect("dossier ISMRMRD").into(),
        recalage: args.next().expect("recalage.h5").into(),
        sortie: args.next().expect("dossier de sortie").into(),
        etape1: None,
        sans_a_priori: false,
        dispositif: "cpu".into(),
        graine: 0,
        iterations: None,
        deformation: true,
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--etape1" => o.etape1 = Some(args.next().expect("dossier").into()),
            "--sans-a-priori" => o.sans_a_priori = true,
            "--dispositif" => o.dispositif = args.next().expect("cpu, wgpu ou cuda"),
            "--graine" => o.graine = args.next().expect("graine").parse().expect("entier"),
            "--iterations" => o.iterations = Some(args.next().expect("n").parse().expect("entier")),
            "--sans-deformation" => o.deformation = false,
            _ => panic!("option inconnue : {a}"),
        }
    }
    o
}

fn dispositif(nom: &str) -> Device {
    match nom {
        "cpu" => Device::flex(),
        "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        _ => panic!("dispositif {nom} indisponible (cuda : compiler avec --features cuda)"),
    }
}

fn main() {
    let o = options();
    let device = dispositif(&o.dispositif);
    let a_priori = (!o.sans_a_priori).then(|| {
        let chemin = std::env::var(VAR_A_PRIORI).unwrap_or_else(|_| panic!("{VAR_A_PRIORI} non définie"));
        APriori::charger(Path::new(&chemin), &device).unwrap_or_else(|e| panic!("{e}"))
    });
    let mut options = OptionsChaine {
        graine: o.graine,
        deformation: o.deformation,
        etape1: o.etape1.clone(),
        recalage: (o.recalage.as_os_str() != "calcul").then(|| o.recalage.clone()),
        ..OptionsChaine::default()
    };
    if let Some(n) = o.iterations {
        options.sr.hqs.n_iter = n;
    }
    let lancement = Lancement {
        outil: "ulf_sr".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        commit: None,
        ligne_de_commande: std::env::args().collect(),
        dispositif: o.dispositif.clone(),
    };
    executer(
        &o.ismrmrd,
        &o.sortie,
        &options,
        a_priori.as_ref(),
        &device,
        &lancement,
        |l| println!("{l}"),
    )
    .unwrap_or_else(|e| panic!("{e}"));
}
