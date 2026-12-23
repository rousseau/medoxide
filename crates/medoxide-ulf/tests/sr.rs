//! Chaîne de l'étape 2 (`sr`, docs/ULF.md, G5.4) sur un petit cas synthétique, sans données ni poids privés (CPU) :
//! fichier de recalage (aller-retour, refus des fichiers mal formés), plans refusés, et `reconstruire` avec et sans a
//! priori (DRUNet aux poids aléatoires) : volumes de la forme attendue, finis, et écart aux données plus petit après
//! trois itérations qu'à l'initialisation.

use std::collections::BTreeMap;

use burn::prelude::*;
use medoxide_ulf::drunet::Drunet;
use medoxide_ulf::entrees::{
    bornes_b0, fenetre_lecture, masque_objet, temps_lecture, Entrees, REMPLISSAGE_LECTURE_S, TAPER,
};
use medoxide_ulf::reechantillonnage::{exposants_deformation, Recalage};
use medoxide_ulf::sr::{ecrire_recalage, lire_recalage, reconstruire, PlanEntree, ReglagesSr};
use medoxide_ulf::ModeleCpr;
use ndarray::Array3;
use rustfft::num_complex::Complex64;

/// Grille BR (lecture, phase 1, phase 2) et pas (mm) : grille fine cubique de 64 voxels à 1 mm.
const DIMS: [usize; 3] = [16, 32, 24];
const PAS: [f64; 3] = [4.0, 2.0, 64.0 / 24.0];

fn aleatoire(n: usize, graine: u64) -> Vec<f64> {
    let mut e = graine;
    (0..n)
        .map(|_| {
            e = e.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((e >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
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

/// Un plan : un bloc lumineux au centre, mesuré sans champ (b0 nul) avec un bruit faible ; étape 1 : le bloc lui-même.
fn plan(nom: &str, graine: u64) -> PlanEntree {
    let u = Array3::from_shape_fn((DIMS[0], DIMS[1], DIMS[2]), |(i, j, k)| {
        let dedans = (6..10).contains(&i) && (13..19).contains(&j) && (10..14).contains(&k);
        Complex64::new(if dedans { 1.0 } else { 0.0 }, 0.0)
    });
    let dwell = 40e-6;
    let temps = temps_lecture(DIMS[0], dwell, REMPLISSAGE_LECTURE_S);
    let modele = ModeleCpr::<f64>::new(DIMS, &temps);
    let b0 = Array3::<f64>::zeros(DIMS);
    let bruit = aleatoire(4 * u.len(), graine);
    let mesure = |decalage: usize| {
        let mut k = modele.direct(&u, &b0);
        for (n, z) in k.iter_mut().enumerate() {
            *z += Complex64::new(bruit[2 * n + decalage], bruit[2 * n + 1 + decalage]) * 1e-3;
        }
        k
    };
    let (k_reg_brut, k_inv_brut) = (mesure(0), mesure(2 * u.len()));
    let (echo, demi) = (DIMS[0] as f64 / 2.0, DIMS[0] as f64 / 2.0 - 1.0);
    let fenetre = fenetre_lecture(DIMS[0], echo, demi, TAPER);
    let fenetrer = |k: &Array3<Complex64>| {
        let mut k = k.clone();
        for ((i, _, _), z) in k.indexed_iter_mut() {
            *z *= fenetre[i];
        }
        k
    };
    let (k_reg, k_inv) = (fenetrer(&k_reg_brut), fenetrer(&k_inv_brut));
    let masque = masque_objet(&k_reg, &k_inv, &temps);
    PlanEntree {
        nom: nom.into(),
        entrees: Entrees {
            k_reg,
            k_inv,
            bornes_b0: bornes_b0(&temps, dwell),
            temps,
            dwell_s: dwell,
            espacement_mm: PAS,
            masque,
            echo_reg: echo,
            echo_inv: echo,
            demi_largeur: demi,
            plan: Some(nom.into()),
            k_reg_brut,
            k_inv_brut,
            fenetre,
        },
        b0_hz: b0,
        u,
        recalage: recalages()[nom].clone(),
    }
}

fn plans() -> Vec<PlanEntree> {
    ["zx", "yz", "xy"]
        .iter()
        .enumerate()
        .map(|(i, n)| plan(n, i as u64 + 1))
        .collect()
}

#[test]
fn recalage_aller_retour() {
    let dossier = std::env::temp_dir().join(format!("medoxide-ulf-sr-{}", std::process::id()));
    std::fs::create_dir_all(&dossier).unwrap();
    let chemin = dossier.join("recalage.h5");
    let mut r = recalages();
    r.get_mut("xy").unwrap().deformation = aleatoire(exposants_deformation().len(), 3);
    r.get_mut("zx").unwrap().t = [1.5, -2.25, 0.125];
    ecrire_recalage(&chemin, &r).unwrap();
    let lu = lire_recalage(&chemin).unwrap();
    assert_eq!(lu.len(), 3);
    for (n, a) in &r {
        let b = &lu[n];
        assert_eq!((a.m, a.t, &a.deformation), (b.m, b.t, &b.deformation), "plan {n}");
    }
    // déformation de mauvaise taille : refusée
    r.get_mut("xy").unwrap().deformation.pop();
    ecrire_recalage(&chemin, &r).unwrap();
    assert!(lire_recalage(&chemin).is_err());
    std::fs::remove_dir_all(&dossier).unwrap();
}

#[test]
fn plans_refuses() {
    let device = Device::flex();
    let mut p = plans();
    p[0].nom = "ab".into();
    assert!(reconstruire(&p, None, &ReglagesSr::default(), &device, |_| {}).is_err());
    let mut p = plans();
    p[0].nom = "yz".into();
    assert!(reconstruire(&p, None, &ReglagesSr::default(), &device, |_| {}).is_err());
}

#[test]
fn reconstruire_reduit_l_ecart_aux_donnees() {
    let device = Device::flex();
    let p = plans();
    let reglages = |n_iter: usize| {
        let mut r = ReglagesSr {
            extension: 72,
            ..ReglagesSr::default()
        };
        r.hqs.n_iter = n_iter;
        r
    };
    let ecart_moyen = |r: &medoxide_ulf::sr::ResultatSr| {
        let e: Vec<f64> = r.ecarts.iter().filter(|e| e.0 == 0.5).map(|e| e.2).collect();
        e.iter().sum::<f64>() / e.len() as f64
    };
    let r0 = reconstruire(&p, None, &reglages(0), &device, |_| {}).unwrap();
    let mut vus = 0;
    let r3 = reconstruire(&p, None, &reglages(3), &device, |_| vus += 1).unwrap();
    assert_eq!(vus, 3);
    for r in [&r0, &r3] {
        assert_eq!(r.volumes.len(), 2);
        for (_, v) in &r.volumes {
            assert_eq!(v.dim(), (64, 64, 72));
            assert!(v.iter().all(|x| x.is_finite()));
        }
        assert_eq!(r.ecarts.len(), 6);
        // plans triés yz, xy, zx ; σ_ref = σ_yz
        assert_eq!(
            r.poids.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(),
            ["yz", "xy", "zx"]
        );
        assert_eq!(r.poids[0].2, 1.0);
    }
    let (e0, e3) = (ecart_moyen(&r0), ecart_moyen(&r3));
    println!("écart aux données moyen : initialisation {e0:.4}, 3 itérations {e3:.4}");
    assert!(e3 < e0, "{e3} ≥ {e0}");
    // avec le DRUNet (poids aléatoires) : la chaîne tourne, volumes finis
    let modele = Drunet::new(&device);
    let r = reconstruire(&p, Some(&modele), &reglages(1), &device, |_| {}).unwrap();
    assert!(r.volumes.iter().all(|(_, v)| v.iter().all(|x| x.is_finite())));
}

fn reglages_courts(n_iter: usize) -> ReglagesSr {
    let mut r = ReglagesSr {
        extension: 72,
        ..ReglagesSr::default()
    };
    r.hqs.n_iter = n_iter;
    r
}

/// SR de plusieurs séances (MS, critère 1) : préfixer les acquisitions d'un nom de séance ne change rien.
#[test]
fn prefixe_de_seance_ne_change_rien() {
    let device = Device::flex();
    let sans = plans();
    let avec: Vec<PlanEntree> = plans()
        .into_iter()
        .map(|mut p| {
            p.nom = format!("1216/{}", p.nom);
            p
        })
        .collect();
    let a = reconstruire(&sans, None, &reglages_courts(2), &device, |_| {}).unwrap();
    let b = reconstruire(&avec, None, &reglages_courts(2), &device, |_| {}).unwrap();
    assert_eq!(
        b.poids.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(),
        ["1216/yz", "1216/xy", "1216/zx"]
    );
    for ((_, va), (_, vb)) in a.volumes.iter().zip(&b.volumes) {
        let max = va.iter().fold(0f32, |m, x| m.max(x.abs()));
        let ecart = va.iter().zip(vb).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        assert!(ecart <= 1e-5 * max, "écart {ecart} (max {max})");
    }
    for (x, y) in a.ecarts.iter().zip(&b.ecarts) {
        assert_eq!(x.2, y.2);
    }
}

/// Deux séances de même géométrie et de bruits indépendants : acquisitions triées par plan puis par séance (la
/// référence d'abord), σ_HR divisé par √2, nom en double refusé.
#[test]
fn deux_seances() {
    let device = Device::flex();
    let seance = |s: &str, graine: u64| -> Vec<PlanEntree> {
        ["zx", "yz", "xy"]
            .iter()
            .enumerate()
            .map(|(i, n)| {
                let mut p = plan(n, graine + i as u64);
                p.nom = format!("{s}/{n}");
                p
            })
            .collect()
    };
    let une = seance("b", 1);
    let mut deux = seance("b", 1);
    deux.extend(seance("a", 11));
    let r1 = reconstruire(&une, None, &reglages_courts(2), &device, |_| {}).unwrap();
    let r2 = reconstruire(&deux, None, &reglages_courts(2), &device, |_| {}).unwrap();
    assert_eq!(
        r2.poids.iter().map(|p| p.0.as_str()).collect::<Vec<_>>(),
        ["b/yz", "a/yz", "b/xy", "a/xy", "b/zx", "a/zx"]
    );
    assert_eq!(r2.ecarts.len(), 12);
    assert!((r1.sigma_hr / r2.sigma_hr - 2f64.sqrt()).abs() < 1e-9);
    assert!(r2.volumes.iter().all(|(_, v)| v.iter().all(|x| x.is_finite())));
    let mut double = seance("a", 1);
    double.extend(seance("a", 5));
    assert!(reconstruire(&double, None, &reglages_courts(0), &device, |_| {}).is_err());
}
