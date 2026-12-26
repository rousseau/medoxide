//! Super-résolution multi-plans de bout en bout (étape 2, docs/ULF.md, G5) : six fichiers ISMRMRD (trois plans, reg et
//! inv), un fichier de recalage, l'étape 1 (calculée, ou lue), PnP-HQS avec l'a priori DRUNet → volumes à 1 mm.
//!
//!     cargo run --release -p medoxide-ulf --example ulf_sr [--features cuda] -- \
//!         <dossier ISMRMRD> <recalage.h5 | calcul> <dossier de sortie> [--etape1 <dossier>] [--sans-a-priori] \
//!         [--dispositif cpu|wgpu|cuda] [--graine n] [--iterations n] [--sans-deformation] \
//!         [--gnl <modèle.json> [--gnl-sha256 h] [--gnl-signes sx,sy,sz] [--gnl-centre x,y,z] [--gnl-limite-x mm]
//!          [--gnl-sans-lineaire]] [--orientation PLI] [--robuste c [--robuste-debut k]] [--exclure plan:reg|inv] \
//!         [--profil-paire]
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
//! - `--profil-paire` : même profil de lecture pour reg et inv ; leur rapport d'intensité vient des seuls gains estimés
//!   sur les données (sans l'option, il est compté deux fois, comme dans fmi).
//! - `--orientation` : vers où croît chaque indice de la grille de référence (lettres R, L, A, P, S, I) ; les volumes
//!   portent alors une affine RAS+ (sans elle : identité).
//!
//! Sorties : `sr_a<α>.nii.gz` (α = 1 et 0,5 ; grille de référence 230 × 230 × 320 pour des plans de 230 mm, sinon le
//! plus grand champ de vue des plans le long de chaque axe, x au moins 320 ; pas de 1 mm, affine diagonale comme
//! dans fmi), avec `--gnl` aussi `sr_a<α>_gnl.nii.gz` (même grille, corrigée), `sr.tsv` (écart aux données par plan et
//! par α ; gains, σ, w_p, durées ; bilan de la GNL), `recalage.h5`, `etape1/<plan>.h5`, `provenance.json`. La chaîne est celle de `medx ulf` ([`medoxide_ulf::chaine::executer`]), dont cet exemple garde
//! les options d'avant (S1.1, docs/ULF.md).

use std::path::{Path, PathBuf};

use burn::prelude::*;
use medoxide_ulf::chaine::{executer, lire_orientation, APriori, GnlVolume, Lancement, OptionsChaine};
use medoxide_ulf::drunet::VAR_A_PRIORI;
use medoxide_ulf::gnl::{GeometrieReference, ModeleGnl};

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
    orientation: Option<[char; 3]>,
    robuste: Option<medoxide_ulf::robuste::ReglagesRobustes>,
    exclues: Vec<(String, usize)>,
    profil_paire: bool,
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
        orientation: None,
        robuste: None,
        exclues: Vec::new(),
        profil_paire: false,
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
            "--profil-paire" => o.profil_paire = true,
            "--robuste-debut" => {
                let r = o.robuste.get_or_insert_with(Default::default);
                r.debut = args.next().expect("itération").parse().expect("entier");
            }
            "--orientation" => {
                let t = args.next().expect("trois lettres (ex. PLI)");
                o.orientation = Some(lire_orientation(&t).unwrap_or_else(|e| panic!("{e}")));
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

fn main() {
    let o = options();
    // le modèle GNL est lu avant tout calcul : un fichier absent ou d'une autre empreinte arrête tout de suite
    let gnl_volume = o.gnl.as_ref().map(|f| {
        let m = ModeleGnl::lire(f, o.gnl_signes, o.gnl_sha256.as_deref()).unwrap_or_else(|e| panic!("{e}"));
        GnlVolume {
            modele: if o.gnl_sans_lineaire { m.sans_lineaire() } else { m },
            geometrie: GeometrieReference {
                centre_mm: o.gnl_centre,
                limite_x_mm: o.gnl_limite_x,
            },
            sans_lineaire: o.gnl_sans_lineaire,
        }
    });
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
        gnl_volume,
        orientation: o.orientation,
        ..OptionsChaine::default()
    };
    if let Some(n) = o.iterations {
        options.sr.hqs.n_iter = n;
    }
    options.sr.hqs.robuste = o.robuste.clone();
    options.sr.exclues = o.exclues.clone();
    options.sr.profil_paire = o.profil_paire;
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
