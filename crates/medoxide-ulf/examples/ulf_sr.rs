//! Super-résolution multi-plans de bout en bout (étape 2, docs/ULF.md, G5) : six fichiers ISMRMRD (trois plans, reg et
//! inv), un fichier de recalage, l'étape 1 (calculée, ou lue), PnP-HQS avec l'a priori DRUNet → volumes à 1 mm.
//!
//!     cargo run --release -p medoxide-ulf --example ulf_sr [--features cuda] -- \
//!         <dossier ISMRMRD> <recalage.h5> <dossier de sortie> [--etape1 <dossier>] [--sans-a-priori] \
//!         [--dispositif cpu|wgpu|cuda] [--graine n] [--iterations n]
//!
//! - `<dossier ISMRMRD>` : une acquisition normale et une inversée par plan (plan et polarité lus dans les fichiers) ;
//! - `<recalage.h5>` : `scripts/recalage_h5.py` ; les plans retenus sont ceux du recalage ;
//! - `--etape1` : dossier de `<plan>.h5` (`b0_hz`, `u`), sorties de `ulf_paire` ou `scripts/etape1_h5.py` ; sans lui,
//!   l'étape 1 est calculée (graine `--graine`, fixée une fois avant le premier plan) et écrite dans
//!   `<sortie>/etape1/` ;
//! - a priori : poids de `MEDOXIDE_ULF_A_PRIORI` (vérifiés par SHA-256) ; `--sans-a-priori` : débruiteur identité.
//!
//! Sorties : `sr_a<α>.nii.gz` (α = 1 et 0,5 ; grille de référence 230 × 230 × 320, pas de 1 mm, affine diagonale comme
//! dans fmi), `sr.tsv` (écart aux données par plan et par α ; gains, σ, w_p, durées).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::DType;
use medoxide_ulf::drunet::Drunet;
use medoxide_ulf::entrees::depuis_fichiers;
use medoxide_ulf::etape1::etape1;
use medoxide_ulf::sr::{lire_recalage, paires_du_dossier, plans_depuis_fichiers, reconstruire, PlanEntree, ReglagesSr};

struct Options {
    ismrmrd: PathBuf,
    recalage: PathBuf,
    sortie: PathBuf,
    etape1: Option<PathBuf>,
    sans_a_priori: bool,
    dispositif: String,
    graine: u64,
    iterations: Option<usize>,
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
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--etape1" => o.etape1 = Some(args.next().expect("dossier").into()),
            "--sans-a-priori" => o.sans_a_priori = true,
            "--dispositif" => o.dispositif = args.next().expect("cpu, wgpu ou cuda"),
            "--graine" => o.graine = args.next().expect("graine").parse().expect("entier"),
            "--iterations" => o.iterations = Some(args.next().expect("n").parse().expect("entier")),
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

/// Étape 1 de chaque plan du recalage, écrite dans `dossier` (`<plan>.h5`, format de `ulf_paire`).
fn calculer_etape1(o: &Options, dossier: &Path) {
    std::fs::create_dir_all(dossier).unwrap();
    let paires = paires_du_dossier(&o.ismrmrd).unwrap_or_else(|e| panic!("{e}"));
    let recalages = lire_recalage(&o.recalage).unwrap_or_else(|e| panic!("{e}"));
    let device = dispositif(&o.dispositif).autodiff();
    device.seed(o.graine);
    for nom in recalages.keys() {
        let (reg, inv) = &paires[nom];
        let e = depuis_fichiers(reg, inv).unwrap_or_else(|err| panic!("{err}"));
        let t = Instant::now();
        let r = etape1::<f32>(&e, &device, DType::F32, |l| println!("  {nom} : {l}"));
        println!("étape 1, plan {nom} : {:.1} s", t.elapsed().as_secs_f64());
        let s = hdf5::File::create(dossier.join(format!("{nom}.h5"))).unwrap();
        s.new_dataset_builder().with_data(&r.b0_hz).create("b0_hz").unwrap();
        s.new_dataset_builder().with_data(&r.u).create("u").unwrap();
        s.new_attr::<f64>()
            .create("graine")
            .unwrap()
            .write_scalar(&(o.graine as f64))
            .unwrap();
    }
}

fn ecrire_nifti(chemin: &Path, v: &ndarray::Array3<f32>) {
    let mut en_tete = nifti::NiftiHeader::default();
    let affine = std::array::from_fn(|l| std::array::from_fn(|c| if l == c { 1.0 } else { 0.0 }));
    medoxide_core::definir_affine(&mut en_tete, affine);
    nifti::writer::WriterOptions::new(chemin)
        .reference_header(&en_tete)
        .write_nifti(v)
        .unwrap_or_else(|e| panic!("{} : {e}", chemin.display()));
}

fn main() {
    let o = options();
    std::fs::create_dir_all(&o.sortie).unwrap();
    let t0 = Instant::now();
    let dossier_etape1 = match &o.etape1 {
        Some(d) => d.clone(),
        None => {
            let d = o.sortie.join("etape1");
            calculer_etape1(&o, &d);
            d
        }
    };
    let plans: Vec<PlanEntree> =
        plans_depuis_fichiers(&o.ismrmrd, &o.recalage, &dossier_etape1).unwrap_or_else(|e| panic!("{e}"));
    let device = dispositif(&o.dispositif);
    let a_priori = (!o.sans_a_priori).then(|| Drunet::a_priori(&device).unwrap_or_else(|e| panic!("{e}")));
    let mut reglages = ReglagesSr::default();
    if let Some(n) = o.iterations {
        reglages.hqs.n_iter = n;
    }
    let t_sr = Instant::now();
    let r = reconstruire(&plans, a_priori.as_ref(), &reglages, &device, |it| {
        println!(
            "itération {:2} : σ_k {:.3}, gains {:?} ({:.0} s)",
            it.k,
            it.sigma_k,
            it.gains.iter().map(|g| (g * 1e3).round() / 1e3).collect::<Vec<_>>(),
            t_sr.elapsed().as_secs_f64()
        )
    })
    .unwrap_or_else(|e| panic!("{e}"));
    for (alpha, v) in &r.volumes {
        ecrire_nifti(&o.sortie.join(format!("sr_a{alpha}.nii.gz")), v);
    }
    let mut t = std::fs::File::create(o.sortie.join("sr.tsv")).unwrap();
    writeln!(t, "grandeur\tplan\talpha\tvaleur").unwrap();
    for (alpha, plan, e) in &r.ecarts {
        writeln!(t, "ecart_aux_donnees\t{plan}\t{alpha}\t{e}").unwrap();
        println!("écart aux données {plan}, α = {alpha} : {e:.4}");
    }
    for ((plan, s, w), g) in r.poids.iter().zip(&r.gains) {
        writeln!(t, "sigma\t{plan}\t\t{s}\nw\t{plan}\t\t{w}\ngain\t{plan}\t\t{g}").unwrap();
    }
    for (n, v) in [
        ("rho", r.rapport_hr),
        ("sigma_hr", r.sigma_hr),
        ("sigma_y", r.sigma_y),
        ("secondes_assemblage", r.secondes_assemblage),
        ("secondes_hqs", r.secondes_hqs),
        ("secondes_totales", t0.elapsed().as_secs_f64()),
    ] {
        writeln!(t, "{n}\t\t\t{v}").unwrap();
    }
    println!(
        "ρ {:.6}, σ_HR {:.5}, σ_y {:.5} ; assemblage {:.0} s, PnP-HQS {:.0} s, total {:.0} s",
        r.rapport_hr,
        r.sigma_hr,
        r.sigma_y,
        r.secondes_assemblage,
        r.secondes_hqs,
        t0.elapsed().as_secs_f64()
    );
}
