//! Super-résolution de plusieurs séances d'un même sujet (MS, docs/ULF.md) : les paires de chaque plan de chaque
//! séance dans une seule SR, sur la grille de référence de la première séance.
//!
//!     cargo run --release -p medoxide-ulf --example ulf_sr_seances [--features cuda] -- <dossier de sortie> \
//!         --seance <nom>=<dossier ISMRMRD>,<recalage.h5>,<dossier étape 1>[,<pose.txt>] (répétable, référence d'abord) \
//!         [--sans-a-priori] [--dispositif cpu|wgpu|cuda] [--iterations n] [--orientation PLI] \
//!         [--gnl <modèle.json> [--gnl-sha256 h] [--gnl-signes sx,sy,sz] [--gnl-centre x,y,z] [--gnl-limite-x mm]
//!          [--gnl-sans-lineaire]] [--exclure <séance>/<plan>:reg|inv]
//!
//! - chaque séance : les sorties de sa chaîne (`ulf_tour.sh` : `entrees/ismrmrd`, `sr/recalage.h5`, `sr/etape1`) ; la
//!   première est la référence (pas de pose) ; les autres ont une pose (`scripts/pose_seance.py`), x_ref = A x + b,
//!   trois lignes « A_i0 A_i1 A_i2 b_i » en mm, axes de la grille de référence ;
//! - `--gnl` et ses options : comme `ulf_sr` (GNL appliquée au volume final, géométrie de la référence) ;
//! - sorties : `sr_a<α>.nii.gz` (et `_gnl`), `sr.tsv` (acquisitions nommées `<séance>/<plan>`), `poses.tsv`,
//!   `provenance.json`.

use std::path::{Path, PathBuf};

use burn::prelude::*;
use medoxide_ulf::chaine::{lire_orientation, APriori, GnlVolume, Lancement};
use medoxide_ulf::drunet::VAR_A_PRIORI;
use medoxide_ulf::gnl::{GeometrieReference, ModeleGnl};
use medoxide_ulf::seances::{executer, OptionsSeances, Seance};

fn trois(texte: &str) -> [f64; 3] {
    let v: Vec<f64> = texte.split(',').map(|x| x.trim().parse().expect("nombre")).collect();
    assert_eq!(v.len(), 3, "trois valeurs séparées par des virgules : {texte}");
    [v[0], v[1], v[2]]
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
    let mut args = std::env::args().skip(1);
    let sortie: PathBuf = args.next().expect("dossier de sortie").into();
    let mut seances = Vec::new();
    let (mut sans_a_priori, mut nom_dispositif, mut iterations) = (false, "cpu".to_string(), None);
    let (mut gnl, mut gnl_sha256, mut gnl_signes, mut gnl_centre, mut gnl_limite_x, mut gnl_sans_lineaire) =
        (None::<PathBuf>, None::<String>, [1.0; 3], [0.0; 3], None, false);
    let mut options = OptionsSeances::default();
    while let Some(a) = args.next() {
        match a.as_str() {
            "--seance" => seances.push(
                Seance::depuis_argument(&args.next().expect("nom=ismrmrd,recalage,etape1[,pose]"))
                    .unwrap_or_else(|e| panic!("{e}")),
            ),
            "--sans-a-priori" => sans_a_priori = true,
            "--dispositif" => nom_dispositif = args.next().expect("cpu, wgpu ou cuda"),
            "--iterations" => iterations = Some(args.next().expect("n").parse::<usize>().expect("entier")),
            "--orientation" => {
                let t = args.next().expect("trois lettres (ex. PLI)");
                options.orientation = Some(lire_orientation(&t).unwrap_or_else(|e| panic!("{e}")));
            }
            "--gnl" => gnl = Some(args.next().expect("modèle GNL").into()),
            "--gnl-sha256" => gnl_sha256 = Some(args.next().expect("empreinte")),
            "--gnl-signes" => gnl_signes = trois(&args.next().expect("sx,sy,sz")),
            "--gnl-centre" => gnl_centre = trois(&args.next().expect("x,y,z")),
            "--gnl-limite-x" => gnl_limite_x = Some(args.next().expect("mm").parse().expect("nombre")),
            "--gnl-sans-lineaire" => gnl_sans_lineaire = true,
            "--exclure" => {
                let t = args.next().expect("séance/plan:reg ou séance/plan:inv");
                let (plan, a) = t.split_once(':').expect("séance/plan:reg ou séance/plan:inv");
                let a = match a {
                    "reg" => 0,
                    "inv" => 1,
                    _ => panic!("--exclure {t} : reg ou inv"),
                };
                options.sr.exclues.push((plan.to_string(), a));
            }
            _ => panic!("option inconnue : {a}"),
        }
    }
    assert!(!seances.is_empty(), "au moins une --seance");
    if let Some(s) = seances.iter().skip(1).find(|s| s.pose.is_none()) {
        panic!(
            "séance {} : pose attendue (seule la première, la référence, n'en a pas)",
            s.nom
        );
    }
    options.gnl_volume = gnl.as_ref().map(|f| {
        let m = ModeleGnl::lire(f, gnl_signes, gnl_sha256.as_deref()).unwrap_or_else(|e| panic!("{e}"));
        GnlVolume {
            modele: if gnl_sans_lineaire { m.sans_lineaire() } else { m },
            geometrie: GeometrieReference {
                centre_mm: gnl_centre,
                limite_x_mm: gnl_limite_x,
            },
            sans_lineaire: gnl_sans_lineaire,
        }
    });
    if let Some(n) = iterations {
        options.sr.hqs.n_iter = n;
    }
    let device = dispositif(&nom_dispositif);
    let a_priori = (!sans_a_priori).then(|| {
        let chemin = std::env::var(VAR_A_PRIORI).unwrap_or_else(|_| panic!("{VAR_A_PRIORI} non définie"));
        APriori::charger(Path::new(&chemin), &device).unwrap_or_else(|e| panic!("{e}"))
    });
    let lancement = Lancement {
        outil: "ulf_sr_seances".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        commit: None,
        ligne_de_commande: std::env::args().collect(),
        dispositif: nom_dispositif.clone(),
    };
    executer(
        &seances,
        &sortie,
        &options,
        a_priori.as_ref(),
        &device,
        &lancement,
        |l| println!("{l}"),
    )
    .unwrap_or_else(|e| panic!("{e}"));
}
