//! Chaîne complète `chaine::executer` (S1.1, docs/ULF.md, critères b à d) sur un petit cas synthétique, sans données ni
//! poids privés (CPU) : trois plans écrits au format ISMRMRD de fmi (un bloc lumineux, sans champ), étape 1 et recalage
//! donnés (reprise). Vérifie : chaque sortie déclarée dans `medoxide_core::contrat::ULF` est écrite et rien d'autre ;
//! volumes identiques à `sr::reconstruire` sur les mêmes plans ; contenu de `provenance.json` ; reprise depuis le dossier
//! de sortie lui-même.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use burn::prelude::*;
use medoxide_core::contrat::{self, Cardinalite};
use medoxide_ulf::chaine::{executer, Lancement, OptionsChaine};
use medoxide_ulf::reechantillonnage::Recalage;
use medoxide_ulf::sr::{ecrire_recalage, plans_depuis_fichiers, reconstruire, ReglagesSr};
use medoxide_ulf::ModeleCpr;
use ndarray::{Array3, Axis};
use rustfft::num_complex::{Complex32, Complex64};

/// Grille BR (lecture, phase 1, phase 2) : champ de vue de 64 mm, grille fine cubique de 64 voxels à 1 mm.
const DIMS: [usize; 3] = [16, 32, 24];
const DWELL_MS: f64 = 0.04;
const PLANS: [&str; 3] = ["yz", "xy", "zx"];

fn aleatoire(n: usize, graine: u64) -> Vec<f64> {
    let mut e = graine;
    (0..n)
        .map(|_| {
            e = e.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((e >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// Bloc lumineux au centre de la grille BR.
fn bloc() -> Array3<Complex64> {
    Array3::from_shape_fn((DIMS[0], DIMS[1], DIMS[2]), |(i, j, k)| {
        let dedans = (6..10).contains(&i) && (13..19).contains(&j) && (10..14).contains(&k);
        Complex64::new(if dedans { 1.0 } else { 0.0 }, 0.0)
    })
}

/// En-tête XML de fmi (`fmi.io.writers.write_hdf5_file`) : matrice, champ de vue, dwell, plan, polarité.
fn entete(plan: &str, inversee: bool) -> String {
    let [x, y, z] = DIMS;
    format!(
        r#"<?xml version="1.0" encoding="ascii"?>
<ismrmrdHeader xmlns="http://www.ismrm.org/ISMRMRD">
 <experimentalConditions><H1resonanceFrequency_Hz>2063802</H1resonanceFrequency_Hz></experimentalConditions>
 <encoding>
  <encodedSpace><matrixSize><x>{x}</x><y>{y}</y><z>{z}</z></matrixSize>
   <fieldOfView_mm><x>64.0</x><y>64.0</y><z>64.0</z></fieldOfView_mm></encodedSpace>
  <reconSpace><matrixSize><x>{x}</x><y>{y}</y><z>{z}</z></matrixSize>
   <fieldOfView_mm><x>64.0</x><y>64.0</y><z>64.0</z></fieldOfView_mm></reconSpace>
  <encodingLimits>
   <kspace_encoding_step_1><minimum>0</minimum><maximum>{y1}</maximum><center>{yc}</center></kspace_encoding_step_1>
   <kspace_encoding_step_2><minimum>0</minimum><maximum>{z1}</maximum><center>{zc}</center></kspace_encoding_step_2>
  </encodingLimits>
  <trajectory>cartesian</trajectory>
 </encoding>
 <sequenceParameters><TR>500.0</TR><TE>14.0</TE></sequenceParameters>
 <userParameters>
  <userParameterDouble><name>dwellTime</name><value>{DWELL_MS}</value></userParameterDouble>
  <userParameterDouble><name>echoShift</name><value>0.0</value></userParameterDouble>
  <userParameterString><name>plane</name><value>{plan}</value></userParameterString>
  <userParameterString><name>invert_ro_polarity</name><value>{pol}</value></userParameterString>
 </userParameters>
</ismrmrdHeader>
"#,
        y1 = y - 1,
        yc = y / 2,
        z1 = z - 1,
        zc = z / 2,
        pol = if inversee { "True" } else { "False" },
    )
}

/// Écrit une acquisition au format de fmi ; l'écrivain retourne la lecture d'une acquisition inversée.
fn ecrire_acquisition(chemin: &Path, k: &Array3<Complex64>, plan: &str, inversee: bool) {
    let mut k32 = k.mapv(|z| Complex32::new(z.re as f32, z.im as f32));
    if inversee {
        k32.invert_axis(Axis(0));
        k32 = k32.as_standard_layout().into_owned();
    }
    let f = hdf5::File::create(chemin).unwrap();
    f.new_dataset_builder().with_data(&k32).create("kspace").unwrap();
    let xml: hdf5::types::VarLenUnicode = entete(plan, inversee).parse().unwrap();
    f.new_dataset_builder()
        .with_data(&ndarray::arr1(&[xml]))
        .create("xml_header")
        .unwrap();
}

/// Recalages : yz identité, xy et zx par permutation des axes (comme les plans réels, sans rotation).
fn recalages() -> BTreeMap<String, Recalage> {
    let p = |m: [[f64; 3]; 3]| Recalage {
        m,
        t: [0.0; 3],
        deformation: Vec::new(),
    };
    BTreeMap::from([
        ("yz".to_string(), p([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])),
        ("xy".to_string(), p([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])),
        ("zx".to_string(), p([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])),
    ])
}

/// Cas synthétique dans `dossier` : `ismrmrd/` (six fichiers), `etape1/` (b0 nul, le bloc), `recalage.h5`.
fn preparer(dossier: &Path) -> (PathBuf, PathBuf, PathBuf) {
    let (ismrmrd, etape1, recalage) = (
        dossier.join("ismrmrd"),
        dossier.join("etape1"),
        dossier.join("recalage.h5"),
    );
    std::fs::create_dir_all(&ismrmrd).unwrap();
    std::fs::create_dir_all(&etape1).unwrap();
    let u = bloc();
    let b0 = Array3::<f64>::zeros(DIMS);
    let temps: Vec<f64> = (0..DIMS[0])
        .map(|i| (i as f64 - DIMS[0] as f64 / 2.0) * DWELL_MS * 1e-3)
        .collect();
    let modele = ModeleCpr::<f64>::new(DIMS, &temps);
    for (i, plan) in PLANS.iter().enumerate() {
        for (j, inversee) in [false, true].into_iter().enumerate() {
            let bruit = aleatoire(2 * u.len(), (2 * i + j) as u64 + 1);
            let mut k = modele.direct(&u, &b0);
            for (n, z) in k.iter_mut().enumerate() {
                *z += Complex64::new(bruit[2 * n], bruit[2 * n + 1]) * 1e-3;
            }
            let pol = if inversee { "inv" } else { "reg" };
            ecrire_acquisition(&ismrmrd.join(format!("{plan}_{pol}.h5")), &k, plan, inversee);
        }
        let f = hdf5::File::create(etape1.join(format!("{plan}.h5"))).unwrap();
        f.new_dataset_builder().with_data(&b0).create("b0_hz").unwrap();
        f.new_dataset_builder().with_data(&u).create("u").unwrap();
    }
    ecrire_recalage(&recalage, &recalages()).unwrap();
    (ismrmrd, etape1, recalage)
}

/// Réglages réduits : grille étendue à 72 selon x, une itération.
fn reglages() -> ReglagesSr {
    let mut r = ReglagesSr {
        extension: 72,
        ..ReglagesSr::default()
    };
    r.hqs.n_iter = 1;
    r
}

/// Fichiers (chemins relatifs) d'un dossier, récursivement.
fn fichiers(dossier: &Path) -> Vec<String> {
    let mut v = Vec::new();
    for e in std::fs::read_dir(dossier).unwrap().filter_map(Result::ok) {
        let p = e.path();
        let nom = e.file_name().to_string_lossy().into_owned();
        if p.is_dir() {
            v.extend(fichiers(&p).into_iter().map(|f| format!("{nom}/{f}")));
        } else {
            v.push(nom);
        }
    }
    v.sort();
    v
}

/// Sorties déclarées par la table, résolues pour les trois plans.
fn declarees() -> Vec<String> {
    let mut v: Vec<String> = contrat::ULF
        .sorties
        .iter()
        .filter(|s| s.requise)
        .flat_map(|s| match s.cardinalite {
            Cardinalite::ParPlan => PLANS.iter().map(|p| s.motif().replace("{plane}", p)).collect(),
            _ => vec![s.motif()],
        })
        .collect();
    v.sort();
    v
}

#[test]
fn la_chaine_ecrit_les_sorties_declarees_et_la_provenance() {
    let dossier = std::env::temp_dir().join(format!("medoxide-ulf-chaine-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dossier);
    let (ismrmrd, etape1, recalage) = preparer(&dossier);
    let sortie = dossier.join("sortie");
    let device = Device::flex();
    let options = OptionsChaine {
        graine: 3,
        sr: reglages(),
        deformation: false,
        etape1: Some(etape1.clone()),
        recalage: Some(recalage.clone()),
        gnl: None,
        gnl_volume: None,
        orientation: None,
        cout: Default::default(),
    };
    let lancement = Lancement {
        outil: "test".into(),
        version: "0.0.0".into(),
        commit: Some("abc".into()),
        ligne_de_commande: vec!["test".into(), "--seed".into(), "3".into()],
        dispositif: "cpu".into(),
    };
    let mut lignes = Vec::new();
    let bilan = executer(&ismrmrd, &sortie, &options, None, &device, &lancement, |l| {
        lignes.push(l)
    })
    .unwrap();

    // (b) chaque sortie déclarée est écrite, et rien d'autre
    assert_eq!(fichiers(&sortie), declarees());

    // mêmes volumes que `reconstruire` sur les mêmes plans (CPU : déterministe)
    let plans = plans_depuis_fichiers(&ismrmrd, &recalage, &etape1).unwrap();
    let r = reconstruire(&plans, None, &reglages(), &device, |_| {}).unwrap();
    assert_eq!(r.volumes.len(), bilan.sr.volumes.len());
    for ((a, v), (b, w)) in r.volumes.iter().zip(&bilan.sr.volumes) {
        assert_eq!(a, b);
        assert_eq!(v, w, "α = {a}");
    }
    let (lu, _) = nifti::ReaderOptions::new()
        .read_file(sortie.join("sr_a0.5.nii.gz"))
        .map(|o| {
            use nifti::NiftiObject;
            let h = o.header().clone();
            (nifti::IntoNdArray::into_ndarray::<f32>(o.into_volume()).unwrap(), h)
        })
        .unwrap();
    assert_eq!(lu.shape(), &[64, 64, 72]);
    assert!(lignes.iter().any(|l| l.contains("écart aux données")));
    // étape 1 et recalage recopiés tels quels
    for p in PLANS {
        let f = format!("{p}.h5");
        assert_eq!(
            std::fs::read(etape1.join(&f)).unwrap(),
            std::fs::read(sortie.join("etape1").join(&f)).unwrap()
        );
    }
    assert_eq!(
        std::fs::read(&recalage).unwrap(),
        std::fs::read(sortie.join("recalage.h5")).unwrap()
    );

    // (c) provenance
    let prov = std::fs::read_to_string(sortie.join("provenance.json")).unwrap();
    for attendu in [
        "\"tool\": \"test\"",
        "\"commit\": \"abc\"",
        "\"version\": \"0.0.0\"",
        "\"seed\": 3",
        "\"iterations\": 1",
        "\"device\": \"cpu\"",
        "\"command_line\"",
        "\"prior\": null",
        "\"pnp_hqs\"",
        "\"registration\": null",
        "\"total\"",
    ] {
        assert!(prov.contains(attendu), "{attendu} absent de {prov}");
    }
    // empreintes : six acquisitions, trois étapes 1, le recalage
    assert_eq!(prov.matches("\"sha256\"").count(), 10, "{prov}");
    let h = medoxide_ulf::drunet::sha256(&ismrmrd.join("xy_inv.h5")).unwrap();
    assert!(prov.contains(&h));

    // reprise depuis le dossier de sortie lui-même : mêmes volumes
    let reprise = OptionsChaine {
        etape1: Some(sortie.join("etape1")),
        recalage: Some(sortie.join("recalage.h5")),
        ..options
    };
    let bis = executer(&ismrmrd, &sortie, &reprise, None, &device, &lancement, |_| {}).unwrap();
    for ((_, v), (_, w)) in bis.sr.volumes.iter().zip(&bilan.sr.volumes) {
        assert_eq!(v, w);
    }
    assert_eq!(fichiers(&sortie), declarees());
    std::fs::remove_dir_all(&dossier).unwrap();
}

#[test]
fn un_dossier_sans_acquisitions_est_refuse() {
    let dossier = std::env::temp_dir().join(format!("medoxide-ulf-chaine-vide-{}", std::process::id()));
    std::fs::create_dir_all(&dossier).unwrap();
    std::fs::write(dossier.join("yz_reg.h5"), b"pas du HDF5").unwrap();
    let r = executer(
        &dossier,
        &dossier.join("sortie"),
        &OptionsChaine::default(),
        None,
        &Device::flex(),
        &Lancement::default(),
        |_| {},
    );
    assert!(r.is_err());
    std::fs::remove_dir_all(&dossier).unwrap();
}

/// Un recalage repris dont un plan n'a pas d'acquisitions dans le dossier : erreur qui nomme le plan, avant l'étape 1 (sans
/// contrôle, l'étape 1 paniquait).
#[test]
fn un_recalage_dont_un_plan_manque_dans_le_dossier_est_refuse() {
    let dossier = std::env::temp_dir().join(format!("medoxide-ulf-chaine-plan-{}", std::process::id()));
    let ismrmrd = dossier.join("ismrmrd");
    std::fs::create_dir_all(&ismrmrd).unwrap();
    let recalage = dossier.join("recalage.h5");
    ecrire_recalage(&recalage, &recalages()).unwrap();
    let r = executer(
        &ismrmrd,
        &dossier.join("sortie"),
        &OptionsChaine {
            recalage: Some(recalage),
            ..OptionsChaine::default()
        },
        None,
        &Device::flex(),
        &Lancement::default(),
        |_| {},
    );
    let message = r.err().expect("refus attendu").to_string();
    assert!(
        message.contains("le plan") && message.contains("recalage.h5"),
        "{message}"
    );
    std::fs::remove_dir_all(&dossier).unwrap();
}

/// Avec la GNL appliquée au volume super-résolu (G1 de `main`, `ulf_sr --gnl`) : les volumes corrigés sont écrits, la
/// table et la provenance portent l'empreinte du modèle (pas ses coefficients).
#[test]
fn la_chaine_avec_gnl_volume_ecrit_les_volumes_corriges() {
    use medoxide_ulf::chaine::GnlVolume;
    use medoxide_ulf::gnl::{GeometrieReference, ModeleGnl};
    let dossier = std::env::temp_dir().join(format!("medoxide-ulf-chaine-gnlv-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dossier);
    let (ismrmrd, etape1, recalage) = preparer(&dossier);
    let json = r#"{"r0_mm": 160.0, "lm": [[2, 0], [2, 2], [3, -1]],
        "gnl_coefficients_mm": {"x": [0.5, -0.2, 0.1], "y": [0.3, 0.1, -0.4], "z": [-0.6, 0.2, 0.3]}}"#;
    let modele = ModeleGnl::depuis_json(json, [1.0; 3]).unwrap();
    let sha = modele.sha256.clone();
    let options = OptionsChaine {
        sr: reglages(),
        deformation: false,
        etape1: Some(etape1),
        recalage: Some(recalage),
        gnl_volume: Some(GnlVolume {
            modele,
            geometrie: GeometrieReference::default(),
            sans_lineaire: false,
        }),
        ..OptionsChaine::default()
    };
    let sortie = dossier.join("sortie");
    let b = executer(
        &ismrmrd,
        &sortie,
        &options,
        None,
        &Device::flex(),
        &Lancement::default(),
        |_| {},
    )
    .unwrap();
    assert_eq!(b.sr.volumes.len(), 2);
    let mut attendu = declarees();
    attendu.extend(["sr_a1_gnl.nii.gz".to_string(), "sr_a0.5_gnl.nii.gz".to_string()]);
    attendu.sort();
    assert_eq!(fichiers(&sortie), attendu);
    let table = std::fs::read_to_string(sortie.join("sr.tsv")).unwrap();
    assert!(table.contains(&format!("gnl_sha256\t\t\t{sha}")) && table.contains("gnl_jacobien_min"));
    let prov = std::fs::read_to_string(sortie.join("provenance.json")).unwrap();
    assert!(prov.contains(&sha) && !prov.contains("gnl_coefficients"));
    std::fs::remove_dir_all(&dossier).unwrap();
}

/// Avec `--gnl` (modèle synthétique écrit en JSON, l_min = 2) : contrôle « two-step » de chaque plan écrit, empreinte
/// du modèle dans la provenance (pas ses coefficients), et la GNL refusée avec la déformation de lecture.
#[test]
fn la_chaine_avec_gnl_ecrit_le_controle_two_step() {
    use medoxide_ulf::chaine::OptionsGnl;
    let dossier = std::env::temp_dir().join(format!("medoxide-ulf-chaine-gnl-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dossier);
    let (ismrmrd, etape1, recalage) = preparer(&dossier);
    let lm: Vec<(usize, i64)> = (1..=3usize)
        .flat_map(|l| (-(l as i64)..=l as i64).map(move |m| (l, m)))
        .collect();
    let c = |g: f64| -> Vec<String> {
        (0..lm.len())
            .map(|i| format!("{}", 0.5 * ((i as f64 + g) * 1.3).sin()))
            .collect()
    };
    let json = format!(
        r#"{{"frame": "scanner gradient frame: x, y, z = gradient channels; B0 along y", "r0_mm": 160.0, "l_max": 3,
           "lm": [{}], "gnl_coefficients_mm": {{"x": [{}], "y": [{}], "z": [{}]}}}}"#,
        lm.iter()
            .map(|(l, m)| format!("[{l}, {m}]"))
            .collect::<Vec<_>>()
            .join(", "),
        c(0.1).join(", "),
        c(0.7).join(", "),
        c(1.9).join(", ")
    );
    let modele = dossier.join("modele.json");
    std::fs::write(&modele, json).unwrap();
    let sortie = dossier.join("sortie");
    let mut options = OptionsChaine {
        sr: reglages(),
        deformation: false,
        etape1: Some(etape1),
        recalage: Some(recalage),
        gnl: Some(OptionsGnl {
            fichier: modele.clone(),
            l_min: 2,
            x_max: None,
        }),
        ..OptionsChaine::default()
    };
    let device = Device::flex();
    let b = executer(
        &ismrmrd,
        &sortie,
        &options,
        None,
        &device,
        &Lancement::default(),
        |_| {},
    )
    .unwrap();
    assert!(b.secondes_two_step.is_some());
    let mut attendu = declarees();
    attendu.extend(PLANS.iter().map(|p| format!("gnl/{p}.nii.gz")));
    attendu.sort();
    assert_eq!(fichiers(&sortie), attendu);
    assert!(b.sr.volumes.iter().all(|(_, v)| v.iter().all(|x| x.is_finite())));
    let prov = std::fs::read_to_string(sortie.join("provenance.json")).unwrap();
    let h = medoxide_ulf::drunet::sha256(&modele).unwrap();
    assert!(prov.contains(&h) && prov.contains("\"l_min\": 2") && !prov.contains("gnl_coefficients"));
    // déformation de lecture et GNL : refusé quand le recalage est à calculer
    options.recalage = None;
    options.deformation = true;
    assert!(executer(
        &ismrmrd,
        &dossier.join("s2"),
        &options,
        None,
        &device,
        &Lancement::default(),
        |_| {}
    )
    .is_err());
    std::fs::remove_dir_all(&dossier).unwrap();
}
