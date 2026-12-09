//! Chaîne jointe `chaine_jointe::executer_jointe` (J1.4, docs/ULF.md, section J) sur le petit cas synthétique de
//! `tests/chaine.rs` (trois plans, un bloc, sans champ), deux « contrastes » d'intensités différentes : chaîne d'un
//! contraste (J0) pour chacun, puis chaîne jointe. Vérifie les sorties écrites, que J1 ne dégrade pas l'attache des plans
//! (fin ≤ 1,02 × champs de l'étape 1) et que le recalage entre contrastes reste près de l'identité.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use burn::prelude::*;
use medoxide_ulf::chaine::{executer, Lancement, OptionsChaine};
use medoxide_ulf::chaine_jointe::{executer_jointe, OptionsJointe, TourJ0};
use medoxide_ulf::jointe_contrastes::ReglagesJ1;
use medoxide_ulf::reechantillonnage::Recalage;
use medoxide_ulf::sr::{ecrire_recalage, ReglagesSr};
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
fn bloc(intensite: f64) -> Array3<Complex64> {
    Array3::from_shape_fn((DIMS[0], DIMS[1], DIMS[2]), |(i, j, k)| {
        let dedans = (6..10).contains(&i) && (13..19).contains(&j) && (10..14).contains(&k);
        Complex64::new(if dedans { intensite } else { 0.0 }, 0.0)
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
fn preparer(dossier: &Path, intensite: f64) -> (PathBuf, PathBuf, PathBuf) {
    let (ismrmrd, etape1, recalage) = (
        dossier.join("ismrmrd"),
        dossier.join("etape1"),
        dossier.join("recalage.h5"),
    );
    std::fs::create_dir_all(&ismrmrd).unwrap();
    std::fs::create_dir_all(&etape1).unwrap();
    let u = bloc(intensite);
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

#[test]
fn la_chaine_jointe_ecrit_ses_sorties_et_ne_degrade_pas_l_attache() {
    let dossier = std::env::temp_dir().join(format!("medoxide-ulf-jointe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dossier);
    let device = Device::flex();
    let mut tours = Vec::new();
    for (nom, intensite) in [("t1w", 1.0), ("t2w", 0.6)] {
        let d = dossier.join(nom);
        let (ismrmrd, etape1, recalage) = preparer(&d, intensite);
        let j0 = d.join("j0");
        let options = OptionsChaine {
            sr: reglages(),
            deformation: false,
            etape1: Some(etape1),
            recalage: Some(recalage),
            ..OptionsChaine::default()
        };
        let lancement = Lancement {
            outil: "test".into(),
            ..Lancement::default()
        };
        executer(&ismrmrd, &j0, &options, None, &device, &lancement, |_| {}).unwrap();
        tours.push(TourJ0 {
            nom: nom.into(),
            ismrmrd,
            j0,
        });
    }
    let mut options = OptionsJointe {
        sr: reglages(),
        j1: ReglagesJ1 {
            n_pas: 15,
            ..ReglagesJ1::default()
        },
        ..OptionsJointe::default()
    };
    options.contrastes.paliers = vec![(4.0, 60), (2.0, 60)];
    let sortie = dossier.join("jointe");
    let bilan = executer_jointe(&tours, &sortie, &options, None, &device, |l| println!("{l}")).unwrap();
    for f in [
        "j1.json",
        "champ_j1.nii.gz",
        "t1w/sr_a1.nii.gz",
        "t1w/sr_a0.5.nii.gz",
        "t1w/sr.tsv",
        "t2w/sr_a1.nii.gz",
        "t2w/sr_a0.5.nii.gz",
        "t2w/sr.tsv",
    ] {
        assert!(sortie.join(f).is_file(), "{f} absent");
    }
    let j1 = &bilan.j1;
    for (i, (e, f)) in j1.attache_etape1.iter().zip(&j1.attache_fin).enumerate() {
        assert!(f <= &(1.02 * e), "plan {i} : attache {e:.4} → {f:.4}");
    }
    let r = bilan.recalages[1].1.as_ref().unwrap();
    assert!(r.t.iter().all(|t| t.abs() < 1.0), "translation {:?}", r.t);
    assert!(r.angles_deg.iter().all(|a| a.abs() < 1.0), "angles {:?}", r.angles_deg);
    let _ = std::fs::remove_dir_all(&dossier);
}

#[test]
fn affine_reference_oriente_et_centre() {
    use medoxide_ulf::chaine::{affine_reference, lire_orientation};
    // sans orientation : identité
    let a = affine_reference([10, 10, 10], [1.0, 2.0, 3.0], None).unwrap();
    assert_eq!(a[0][0], 1.0);
    assert_eq!(a[0][3], 0.0);
    // P, L, I : indice 0 vers l'arrière (A négatif), 1 vers la gauche (R négatif), 2 vers le bas (S négatif)
    let o = lire_orientation("PLI").unwrap();
    let a = affine_reference([10, 20, 30], [1.0, 2.0, 3.0], Some(o)).unwrap();
    assert_eq!([a[0][1], a[1][0], a[2][2]], [-1.0, -1.0, -1.0]);
    // le voxel central (5, 10, 15) est à la position de la machine (y, z, x) = (2, 3, 1) le long des axes 0, 1, 2
    let ras = |i: [f64; 3]| -> [f64; 3] {
        std::array::from_fn(|l| a[l][0] * i[0] + a[l][1] * i[1] + a[l][2] * i[2] + a[l][3])
    };
    assert_eq!(ras([5.0, 10.0, 15.0]), [-3.0, -2.0, -1.0]);
    assert!(lire_orientation("PPI").is_err());
    assert!(lire_orientation("PL").is_err());
}
