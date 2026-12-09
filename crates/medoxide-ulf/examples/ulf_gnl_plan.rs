//! Validation par plan de la GNL (G1, docs/ULF.md, critère 6) : une paire reg/inv ISMRMRD → étape 1 (ou reprise) →
//! contrôle « two-step » ; écrit, dans l'ordre (x, y, z) du repère des gradients et aux pas natifs, le module de l'étape 1
//! (B0 retiré, GNL présente) et celui de l'étape 1 corrigée de la GNL, pour la comparaison au CT du fantôme.
//!
//!     cargo run --release -p medoxide-ulf --example ulf_gnl_plan [--features cuda] -- \
//!         <reg.h5> <inv.h5> <sortie> --gnl <modele.json> [--lmin 2] [--etape1 <plan.h5>] [--dispositif cpu|wgpu|cuda]
//!         [--graine n]
//!
//! Sorties : `etape1.h5` (`b0_hz`, `u`), `u.nii.gz`, `u_gnl.nii.gz`, `info.txt` (plan, pas, durées).

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::DType;
use medoxide_ulf::entrees::depuis_fichiers;
use medoxide_ulf::etape1::etape1;
use medoxide_ulf::gnl::ModeleGnl;
use medoxide_ulf::gnl_rp::{corriger_two_step, modele_l_min, natif_vers_scanner};
use medoxide_ulf::sr::lire_etape1;

fn dispositif(nom: &str) -> Device {
    match nom {
        "cpu" => Device::flex(),
        "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        _ => panic!("dispositif {nom} indisponible (cuda : compiler avec --features cuda)"),
    }
}

fn ecrire(chemin: &Path, v: &ndarray::Array3<f32>, pas: [f64; 3]) {
    let mut en_tete = nifti::NiftiHeader::default();
    let affine = std::array::from_fn(|l| {
        std::array::from_fn(|c| {
            if l != c {
                0.0
            } else if l < 3 {
                pas[l]
            } else {
                1.0
            }
        })
    });
    medoxide_core::definir_affine(&mut en_tete, affine);
    nifti::writer::WriterOptions::new(chemin)
        .reference_header(&en_tete)
        .write_nifti(v)
        .unwrap_or_else(|e| panic!("{} : {e}", chemin.display()));
}

fn main() {
    let mut args = std::env::args().skip(1);
    let reg: PathBuf = args.next().expect("reg.h5").into();
    let inv: PathBuf = args.next().expect("inv.h5").into();
    let sortie: PathBuf = args.next().expect("sortie").into();
    let (mut gnl, mut lmin, mut reprise, mut disp, mut graine) = (None, 2usize, None, "cpu".to_string(), 0u64);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gnl" => gnl = Some(PathBuf::from(args.next().expect("modèle"))),
            "--lmin" => lmin = args.next().expect("l").parse().expect("entier"),
            "--etape1" => reprise = Some(PathBuf::from(args.next().expect("plan.h5"))),
            "--dispositif" => disp = args.next().expect("dispositif"),
            "--graine" => graine = args.next().expect("graine").parse().expect("entier"),
            _ => panic!("option inconnue : {a}"),
        }
    }
    let modele = ModeleGnl::lire(&gnl.expect("--gnl <modele.json>"), [1.0; 3], None)
        .map_err(|e| e.to_string())
        .and_then(|m| modele_l_min(m, lmin))
        .unwrap_or_else(|e| panic!("{e}"));
    std::fs::create_dir_all(&sortie).unwrap();
    let e = depuis_fichiers(&reg, &inv).unwrap_or_else(|err| panic!("{err}"));
    let plan = e.plan.clone().expect("plan de l'acquisition");
    let t = Instant::now();
    let (u, b0) = match reprise {
        Some(f) => {
            let (b0, u) = lire_etape1(&f).unwrap_or_else(|err| panic!("{err}"));
            (u, b0)
        }
        None => {
            let device = dispositif(&disp).autodiff();
            device.seed(graine);
            let r = etape1::<f32>(&e, &device, DType::F32, |l| println!("  {l}"));
            (r.u, r.b0_hz)
        }
    };
    let s_etape1 = t.elapsed().as_secs_f64();
    let f = hdf5::File::create(sortie.join("etape1.h5")).unwrap();
    f.new_dataset_builder().with_data(&b0).create("b0_hz").unwrap();
    f.new_dataset_builder().with_data(&u).create("u").unwrap();
    let (us, pas) = natif_vers_scanner(&u, e.espacement_mm, &plan).unwrap();
    let t = Instant::now();
    let (corrige, _) = corriger_two_step(&us, pas, &modele);
    let s_gnl = t.elapsed().as_secs_f64();
    ecrire(&sortie.join("u.nii.gz"), &us.mapv(|z| z.norm() as f32), pas);
    ecrire(&sortie.join("u_gnl.nii.gz"), &corrige.mapv(|z| z.norm() as f32), pas);
    let info = format!(
        "plan\t{plan}\npas_xyz_mm\t{pas:?}\nforme_xyz\t{:?}\nl_min\t{lmin}\necho_reg\t{}\necho_inv\t{}\n\
         voxels_masque\t{}\nsecondes_etape1\t{s_etape1}\nsecondes_gnl\t{s_gnl}\n",
        us.dim(),
        e.echo_reg,
        e.echo_inv,
        e.masque.iter().filter(|m| **m).count()
    );
    std::fs::write(sortie.join("info.txt"), &info).unwrap();
    print!("{info}");
}
