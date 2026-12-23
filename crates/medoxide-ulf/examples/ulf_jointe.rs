//! Reconstruction jointe T1w + T2w (docs/ULF.md, section J, J1.5) : depuis les sorties de `ulf_sr` (ou `medx ulf`) de
//! chaque contraste, champ commun (J1) puis SR de chaque contraste avec ces champs.
//!
//!     cargo run --release -p medoxide-ulf --example ulf_jointe [--features cuda] -- <dossier de sortie> \
//!         --tour t1w:<dossier ISMRMRD>:<sortie de ulf_sr ou calcul de ulf_tour.sh> --tour t2w:<dossier ISMRMRD>:<sortie de ulf_sr ou calcul de ulf_tour.sh> \
//!         [--sans-a-priori] [--dispositif cpu|wgpu|cuda] [--iterations n] [--pas-j1 n] [--pas-champ-mm x] \
//!         [--depart-j1 etape1|projete] [--lr-j1 début:fin] \
//!         [--gnl <modèle.json> [--gnl-sha256 h] [--gnl-signes sx,sy,sz] [--gnl-centre x,y,z] [--gnl-limite-x mm]
//!          [--gnl-sans-lineaire]] [--orientation PLI]
//!
//! Le premier `--tour` est la référence. Options de la GNL : celles de `ulf_sr`. Sorties :
//! [`medoxide_ulf::chaine_jointe::executer_jointe`].

use std::path::{Path, PathBuf};

use burn::prelude::*;
use medoxide_ulf::chaine::{lire_orientation, APriori, GnlVolume};
use medoxide_ulf::chaine_jointe::{executer_jointe, OptionsJointe, TourJ0};
use medoxide_ulf::drunet::VAR_A_PRIORI;
use medoxide_ulf::gnl::{GeometrieReference, ModeleGnl};
use medoxide_ulf::jointe_contrastes::DepartJ1;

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
    let mut tours = Vec::new();
    let (mut sans_a_priori, mut nom_dispositif) = (false, "cpu".to_string());
    let mut options = OptionsJointe::default();
    let (mut gnl, mut gnl_sha, mut signes, mut centre, mut limite, mut sans_lin) =
        (None::<PathBuf>, None::<String>, [1.0; 3], [0.0; 3], None, false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--tour" => {
                let v = args.next().expect("nom:ismrmrd:j0");
                let p: Vec<&str> = v.splitn(3, ':').collect();
                assert_eq!(p.len(), 3, "--tour nom:ismrmrd:j0 ({v})");
                tours.push(TourJ0 {
                    nom: p[0].into(),
                    ismrmrd: p[1].into(),
                    j0: p[2].into(),
                });
            }
            "--sans-a-priori" => sans_a_priori = true,
            "--dispositif" => nom_dispositif = args.next().expect("cpu, wgpu ou cuda"),
            "--iterations" => options.sr.hqs.n_iter = args.next().expect("n").parse().expect("entier"),
            "--pas-j1" => options.j1.n_pas = args.next().expect("n").parse().expect("entier"),
            "--depart-j1" => {
                options.j1.depart = match args.next().expect("etape1 ou projete").as_str() {
                    "etape1" => DepartJ1::Etape1,
                    "projete" => DepartJ1::Projete,
                    d => panic!("--depart-j1 {d} : etape1 ou projete"),
                }
            }
            "--lr-j1" => {
                let v = args.next().expect("début:fin (Hz)");
                let (d, f) = v.split_once(':').expect("--lr-j1 début:fin");
                options.j1.lr_hz = d.parse().expect("nombre");
                options.j1.lr_final_hz = f.parse().expect("nombre");
            }
            "--pas-champ-mm" => options.j1.pas_mm = args.next().expect("mm").parse().expect("nombre"),
            "--gnl" => gnl = Some(args.next().expect("modèle GNL").into()),
            "--gnl-sha256" => gnl_sha = Some(args.next().expect("empreinte")),
            "--gnl-signes" => signes = trois(&args.next().expect("sx,sy,sz")),
            "--gnl-centre" => centre = trois(&args.next().expect("x,y,z")),
            "--gnl-limite-x" => limite = Some(args.next().expect("mm").parse().expect("nombre")),
            "--gnl-sans-lineaire" => sans_lin = true,
            "--orientation" => {
                let t = args.next().expect("trois lettres (ex. PLI)");
                options.orientation = Some(lire_orientation(&t).unwrap_or_else(|e| panic!("{e}")));
            }
            _ => panic!("option inconnue : {a}"),
        }
    }
    // le modèle GNL est lu avant tout calcul
    options.gnl_volume = gnl.as_ref().map(|f| {
        let m = ModeleGnl::lire(f, signes, gnl_sha.as_deref()).unwrap_or_else(|e| panic!("{e}"));
        GnlVolume {
            modele: if sans_lin { m.sans_lineaire() } else { m },
            geometrie: GeometrieReference {
                centre_mm: centre,
                limite_x_mm: limite,
            },
            sans_lineaire: sans_lin,
        }
    });
    let device = dispositif(&nom_dispositif);
    let a_priori = (!sans_a_priori).then(|| {
        let chemin = std::env::var(VAR_A_PRIORI).unwrap_or_else(|_| panic!("{VAR_A_PRIORI} non définie"));
        APriori::charger(Path::new(&chemin), &device).unwrap_or_else(|e| panic!("{e}"))
    });
    executer_jointe(
        &tours,
        &sortie,
        &options,
        a_priori.as_ref().map(|a| &a.modele),
        &device,
        |l| println!("{l}"),
    )
    .unwrap_or_else(|e| panic!("{e}"));
}
