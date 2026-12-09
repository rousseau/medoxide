//! Super-résolution multi-plans de bout en bout (étape 2, docs/ULF.md, G5) : six fichiers ISMRMRD (trois plans, reg et
//! inv), un fichier de recalage, l'étape 1 (calculée, ou lue), PnP-HQS avec l'a priori DRUNet → volumes à 1 mm.
//!
//!     cargo run --release -p medoxide-ulf --example ulf_sr [--features cuda] -- \
//!         <dossier ISMRMRD> <recalage.h5 | calcul> <dossier de sortie> [--etape1 <dossier>] [--sans-a-priori] \
//!         [--dispositif cpu|wgpu|cuda] [--graine n] [--iterations n] [--sans-deformation] \
//!         [--gnl <modèle.json> [--gnl-sha256 h] [--gnl-signes sx,sy,sz] [--gnl-centre x,y,z] [--gnl-limite-x mm]
//!          [--gnl-sans-lineaire]] [--robuste c [--robuste-debut k]] [--exclure plan:reg|inv]
//!
//! - `<dossier ISMRMRD>` : une acquisition normale et une inversée par plan (plan et polarité lus dans les fichiers) ;
//! - `<recalage.h5>` : `scripts/recalage_h5.py` ; les plans retenus sont ceux du recalage ; `calcul` : recalage
//!   calculé depuis l'étape 1 (`recalage::recaler`, G6 : rigide, κ, SR intermédiaire, recalage fin, puis, sauf avec
//!   `--sans-deformation`, seconde SR et déformation de lecture), écrit dans `<sortie>/recalage.h5` ; tous les plans du
//!   dossier ;
//! - `--etape1` : dossier de `<plan>.h5` (`b0_hz`, `u`), sorties de `ulf_paire` ou `scripts/etape1_h5.py` ; sans lui,
//!   l'étape 1 est calculée (graine `--graine`, fixée une fois avant le premier plan) et écrite dans
//!   `<sortie>/etape1/` ;
//! - a priori : poids de `MEDOXIDE_ULF_A_PRIORI` (vérifiés par SHA-256) ; `--sans-a-priori` : débruiteur identité ;
//! - `--gnl` : modèle de non-linéarité des gradients (G1, `medoxide_ulf::gnl`), appliqué au volume super-résolu ;
//!   `--gnl-sha256` refuse un autre fichier que celui désigné ; signes des axes du modèle contre ceux joués (défaut
//!   1,1,1), centre du champ de vue dans la machine (mm, défaut l'isocentre), limite de confiance le long du tunnel
//!   (mm, valeur de la machine : jamais dans le dépôt), `--gnl-sans-lineaire` retire les termes l = 1.
//! - `--robuste c` : attache robuste aux résidus (Cauchy d'échelle c, [`medoxide_ulf::robuste`]), dès l'itération
//!   `--robuste-debut` (défaut 4) ; facteurs finaux dans `facteurs_robustes.h5`.
//! - `--exclure plan:reg|inv` (répétable) : écarte cette acquisition de l'attache (poids nul ; elle sert encore aux
//!   sensibilités), par exemple un volume abîmé par un repliement.
//!
//! Sorties : `sr_a<α>.nii.gz` (α = 1 et 0,5 ; grille de référence 230 × 230 × 320 pour des plans de 230 mm, sinon le
//! plus grand champ de vue des plans le long de chaque axe, x au moins 320 ; pas de 1 mm, affine diagonale comme
//! dans fmi), avec `--gnl` aussi `sr_a<α>_gnl.nii.gz` (même grille, corrigée), `sr.tsv` (écart aux données par plan et
//! par α ; gains, σ, w_p, durées ; bilan de la GNL).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::DType;
use medoxide_ulf::drunet::Drunet;
use medoxide_ulf::entrees::depuis_fichiers;
use medoxide_ulf::etape1::etape1;
use medoxide_ulf::gnl::{corriger_volume, GeometrieReference, ModeleGnl};
use std::collections::BTreeMap;

use medoxide_ulf::recalage::{recaler, ReglagesChaine};
use medoxide_ulf::reechantillonnage::Recalage;
use medoxide_ulf::sr::{
    ecrire_recalage, lire_recalage, paires_du_dossier, plans_depuis_dossiers, plans_depuis_fichiers, reconstruire,
    PlanEntree, ReglagesSr, PLANS,
};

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
    gnl: Option<PathBuf>,
    gnl_sha256: Option<String>,
    gnl_signes: [f64; 3],
    gnl_centre: [f64; 3],
    gnl_limite_x: Option<f64>,
    gnl_sans_lineaire: bool,
    robuste: Option<medoxide_ulf::robuste::ReglagesRobustes>,
    exclues: Vec<(String, usize)>,
}

fn trois(texte: &str) -> [f64; 3] {
    let v: Vec<f64> = texte.split(',').map(|x| x.trim().parse().expect("nombre")).collect();
    assert_eq!(v.len(), 3, "trois valeurs séparées par des virgules : {texte}");
    [v[0], v[1], v[2]]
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
        gnl: None,
        gnl_sha256: None,
        gnl_signes: [1.0; 3],
        gnl_centre: [0.0; 3],
        gnl_limite_x: None,
        gnl_sans_lineaire: false,
        robuste: None,
        exclues: Vec::new(),
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--etape1" => o.etape1 = Some(args.next().expect("dossier").into()),
            "--sans-a-priori" => o.sans_a_priori = true,
            "--dispositif" => o.dispositif = args.next().expect("cpu, wgpu ou cuda"),
            "--graine" => o.graine = args.next().expect("graine").parse().expect("entier"),
            "--iterations" => o.iterations = Some(args.next().expect("n").parse().expect("entier")),
            "--sans-deformation" => o.deformation = false,
            "--gnl" => o.gnl = Some(args.next().expect("modèle GNL").into()),
            "--gnl-sha256" => o.gnl_sha256 = Some(args.next().expect("empreinte")),
            "--gnl-signes" => o.gnl_signes = trois(&args.next().expect("sx,sy,sz")),
            "--gnl-centre" => o.gnl_centre = trois(&args.next().expect("x,y,z")),
            "--gnl-limite-x" => o.gnl_limite_x = Some(args.next().expect("mm").parse().expect("nombre")),
            "--gnl-sans-lineaire" => o.gnl_sans_lineaire = true,
            "--robuste" => {
                let r = o.robuste.get_or_insert_with(Default::default);
                r.c = args.next().expect("c (Cauchy)").parse().expect("nombre");
            }
            "--exclure" => {
                let t = args.next().expect("plan:reg ou plan:inv");
                let (plan, a) = t.split_once(':').expect("plan:reg ou plan:inv");
                let a = match a {
                    "reg" => 0,
                    "inv" => 1,
                    _ => panic!("--exclure {t} : reg ou inv"),
                };
                o.exclues.push((plan.to_string(), a));
            }
            "--robuste-debut" => {
                let r = o.robuste.get_or_insert_with(Default::default);
                r.debut = args.next().expect("itération").parse().expect("entier");
            }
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
    let device = dispositif(&o.dispositif).autodiff();
    device.seed(o.graine);
    for nom in noms_des_plans(o).iter() {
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

/// Le recalage est-il à calculer (G6) ?
fn recalage_calcule(o: &Options) -> bool {
    o.recalage.as_os_str() == "calcul"
}

/// Plans traités : ceux du recalage, ou tous ceux du dossier s'il est calculé.
fn noms_des_plans(o: &Options) -> Vec<String> {
    if recalage_calcule(o) {
        let paires = paires_du_dossier(&o.ismrmrd).unwrap_or_else(|e| panic!("{e}"));
        PLANS
            .iter()
            .filter(|p| paires.contains_key(**p))
            .map(|p| p.to_string())
            .collect()
    } else {
        lire_recalage(&o.recalage)
            .unwrap_or_else(|e| panic!("{e}"))
            .into_keys()
            .collect()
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

/// Fichier des facteurs de l'attache robuste (un groupe par plan, jeux `reg` et `inv`, grille mesurée).
const FACTEURS_ROBUSTES: &str = "facteurs_robustes.h5";

/// Écrit les facteurs de l'attache robuste ([`FACTEURS_ROBUSTES`]).
fn ecrire_facteurs_robustes(chemin: &Path, facteurs: &[(String, [ndarray::Array3<f32>; 2])]) {
    let ecrire = || -> hdf5::Result<()> {
        let f = hdf5::File::create(chemin)?;
        for (plan, [reg, inv]) in facteurs {
            let g = f.create_group(plan)?;
            g.new_dataset_builder().with_data(reg).create("reg")?;
            g.new_dataset_builder().with_data(inv).create("inv")?;
        }
        Ok(())
    };
    ecrire().unwrap_or_else(|e| panic!("{} : {e}", chemin.display()));
}

fn main() {
    let o = options();
    std::fs::create_dir_all(&o.sortie).unwrap();
    // le modèle GNL est lu avant tout calcul : un fichier absent ou d'une autre empreinte arrête tout de suite
    let gnl = o.gnl.as_ref().map(|f| {
        let m = ModeleGnl::lire(f, o.gnl_signes, o.gnl_sha256.as_deref()).unwrap_or_else(|e| panic!("{e}"));
        if o.gnl_sans_lineaire {
            m.sans_lineaire()
        } else {
            m
        }
    });
    let t0 = Instant::now();
    let dossier_etape1 = match &o.etape1 {
        Some(d) => d.clone(),
        None => {
            let d = o.sortie.join("etape1");
            calculer_etape1(&o, &d);
            d
        }
    };
    let device = dispositif(&o.dispositif);
    let a_priori = (!o.sans_a_priori).then(|| Drunet::a_priori(&device).unwrap_or_else(|e| panic!("{e}")));
    let mut reglages = ReglagesSr::default();
    if let Some(n) = o.iterations {
        reglages.hqs.n_iter = n;
    }
    reglages.hqs.robuste = o.robuste.clone();
    reglages.exclues = o.exclues.clone();
    let plans: Vec<PlanEntree> = if recalage_calcule(&o) {
        let provisoire: BTreeMap<String, Recalage> = noms_des_plans(&o)
            .into_iter()
            .map(|n| {
                (
                    n,
                    Recalage {
                        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                        t: [0.0; 3],
                        deformation: Vec::new(),
                    },
                )
            })
            .collect();
        let plans = plans_depuis_dossiers(&o.ismrmrd, provisoire, &dossier_etape1).unwrap_or_else(|e| panic!("{e}"));
        let t = Instant::now();
        let chaine = ReglagesChaine {
            sr: reglages.clone(),
            deformation: o.deformation,
            ..ReglagesChaine::default()
        };
        let recalages = recaler(&plans, a_priori.as_ref(), &chaine, &device, |l| {
            println!("recalage : {l}")
        })
        .unwrap_or_else(|e| panic!("{e}"));
        println!("recalage : {:.0} s", t.elapsed().as_secs_f64());
        ecrire_recalage(&o.sortie.join("recalage.h5"), &recalages).unwrap_or_else(|e| panic!("{e}"));
        plans
            .into_iter()
            .map(|mut p| {
                p.recalage = recalages[&p.nom].clone();
                p
            })
            .collect()
    } else {
        plans_depuis_fichiers(&o.ismrmrd, &o.recalage, &dossier_etape1).unwrap_or_else(|e| panic!("{e}"))
    };
    for (p, a) in &reglages.exclues {
        println!(
            "acquisition écartée de l'attache : {p} {}",
            if *a == 0 { "reg" } else { "inv" }
        );
    }
    if let Some(rr) = &reglages.hqs.robuste {
        println!(
            "attache robuste : Cauchy c = {}, dès l'itération {}, lissage {} voxel(s)",
            rr.c, rr.debut, rr.lissage_vox
        );
    }
    let t_sr = Instant::now();
    let r = reconstruire(&plans, a_priori.as_ref(), &reglages, &device, |it| {
        let robuste = if it.attenues.is_empty() {
            String::new()
        } else {
            format!(
                ", part < 1/2 (reg, inv) {:?}",
                it.attenues
                    .iter()
                    .map(|[a, b]| [(a * 1e4).round() / 1e4, (b * 1e4).round() / 1e4])
                    .collect::<Vec<_>>()
            )
        };
        println!(
            "itération {:2} : σ_k {:.3}, gains {:?}{robuste} ({:.0} s)",
            it.k,
            it.sigma_k,
            it.gains.iter().map(|g| (g * 1e3).round() / 1e3).collect::<Vec<_>>(),
            t_sr.elapsed().as_secs_f64()
        )
    })
    .unwrap_or_else(|e| panic!("{e}"));
    if !r.facteurs_robustes.is_empty() {
        ecrire_facteurs_robustes(&o.sortie.join(FACTEURS_ROBUSTES), &r.facteurs_robustes);
    }
    let mut bilans = Vec::new();
    for (alpha, v) in &r.volumes {
        ecrire_nifti(&o.sortie.join(format!("sr_a{alpha}.nii.gz")), v);
        if let Some(m) = &gnl {
            let geo = GeometrieReference {
                centre_mm: o.gnl_centre,
                limite_x_mm: o.gnl_limite_x,
            };
            let (c, b) = corriger_volume(v, m, &geo);
            println!(
                "GNL, α = {alpha} : |d| max {:.2} mm, rms {:.2} mm, det min {:.3}, {} voxels au-delà de la limite",
                b.deplacement_max_mm, b.deplacement_rms_mm, b.jacobien_min, b.voxels_au_dela
            );
            ecrire_nifti(&o.sortie.join(format!("sr_a{alpha}_gnl.nii.gz")), &c);
            bilans.push((*alpha, b));
        }
    }
    let mut t = std::fs::File::create(o.sortie.join("sr.tsv")).unwrap();
    writeln!(t, "grandeur\tplan\talpha\tvaleur").unwrap();
    if let Some(m) = &gnl {
        writeln!(t, "gnl_sha256\t\t\t{}", m.sha256).unwrap();
        writeln!(t, "gnl_sans_lineaire\t\t\t{}", o.gnl_sans_lineaire as u8).unwrap();
    }
    if let Some(rr) = &reglages.hqs.robuste {
        writeln!(
            t,
            "robuste_cauchy_c\t\t\t{}\nrobuste_debut\t\t\t{}\nrobuste_lissage_vox\t\t\t{}",
            rr.c, rr.debut, rr.lissage_vox
        )
        .unwrap();
    }
    for (p, a) in &reglages.exclues {
        writeln!(t, "acquisition_exclue\t{p}\t\t{}", if *a == 0 { "reg" } else { "inv" }).unwrap();
    }
    for (alpha, b) in &bilans {
        writeln!(
            t,
            "gnl_deplacement_max_mm\t\t{alpha}\t{}\ngnl_deplacement_rms_mm\t\t{alpha}\t{}\ngnl_jacobien_min\t\t{alpha}\t{}\ngnl_voxels_au_dela\t\t{alpha}\t{}",
            b.deplacement_max_mm, b.deplacement_rms_mm, b.jacobien_min, b.voxels_au_dela
        )
        .unwrap();
    }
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
