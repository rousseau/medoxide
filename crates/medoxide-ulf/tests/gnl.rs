//! Harmoniques solides de la GNL (G1, docs/ULF.md, critères 1 et 7), sans données privées : formules cartésiennes de
//! l ≤ 2, laplacien nul (différences finies), homogénéité de degré l, et cas de fmi (`scripts/cas_gnl.py` : 2000 points
//! dans une boule de 200 mm, l ≤ 4, valeurs de `gnlcal.harmonics.solid_harmonics`) à 1e-12 relatif près.

use std::f64::consts::PI;
use std::path::Path;

use medoxide_ulf::gnl::{harmoniques_solides, indices_lm};
use ndarray::Ix2;

const R0: f64 = 160.0;

#[test]
fn indices_dans_l_ordre_de_fmi() {
    assert_eq!(
        indices_lm(1, 2),
        [(1, -1), (1, 0), (1, 1), (2, -2), (2, -1), (2, 0), (2, 1), (2, 2)]
    );
    assert_eq!(indices_lm(1, 4).len(), 24);
}

#[test]
fn formules_cartesiennes_jusqu_a_l_2() {
    let r = [31.0, -57.0, 12.5];
    let [x, y, z] = r.map(|c| c / R0);
    let s = harmoniques_solides(r, &indices_lm(0, 2), R0);
    let c1 = (3.0 / (4.0 * PI)).sqrt();
    let attendu = [
        (1.0 / (4.0 * PI)).sqrt(),
        c1 * y,
        c1 * z,
        c1 * x,
        0.5 * (15.0 / PI).sqrt() * x * y,
        0.5 * (15.0 / PI).sqrt() * y * z,
        0.25 * (5.0 / PI).sqrt() * (2.0 * z * z - x * x - y * y),
        0.5 * (15.0 / PI).sqrt() * x * z,
        0.25 * (15.0 / PI).sqrt() * (x * x - y * y),
    ];
    for (i, (a, b)) in s.iter().zip(attendu).enumerate() {
        assert!((a - b).abs() < 1e-15, "{i} : {a} contre {b}");
    }
}

#[test]
fn laplacien_nul_et_homogeneite() {
    let lm = indices_lm(1, 4);
    let r = [40.0, 25.0, -70.0];
    let h = 0.05;
    let s0 = harmoniques_solides(r, &lm, R0);
    let mut lap = vec![0.0; lm.len()];
    for k in 0..3 {
        let (mut p, mut q) = (r, r);
        p[k] += h;
        q[k] -= h;
        let (sp, sq) = (harmoniques_solides(p, &lm, R0), harmoniques_solides(q, &lm, R0));
        for j in 0..lm.len() {
            lap[j] += (sp[j] - 2.0 * s0[j] + sq[j]) / (h * h);
        }
    }
    let echelle = s0.iter().fold(0.0_f64, |a, b| a.max(b.abs())) / (R0 * R0);
    // erreur de troncature des différences centrées sur un polynôme de degré 4 : h² / 12 · ∂⁴S, ≈ 1e-11 ici
    assert!(lap.iter().all(|v| v.abs() < 1e-4 * echelle), "{lap:?}");
    let t = 1.7;
    let st = harmoniques_solides(r.map(|c| c * t), &lm, R0);
    for ((&(l, _), a), b) in lm.iter().zip(&s0).zip(&st) {
        assert!(
            (b - a * t.powi(l as i32)).abs() <= 1e-13 * b.abs().max(1e-300),
            "l = {l}"
        );
    }
}

#[test]
fn comme_fmi_a_1e_12() {
    let chemin = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/donnees/gnl_harmoniques.h5");
    let f = hdf5::File::open(chemin).unwrap();
    let r = f.dataset("r_mm").unwrap().read::<f64, Ix2>().unwrap();
    let lm_fmi = f.dataset("lm").unwrap().read::<i64, Ix2>().unwrap();
    let s_fmi = f.dataset("s").unwrap().read::<f64, Ix2>().unwrap();
    let r0 = f.attr("r0_mm").unwrap().read_scalar::<f64>().unwrap();
    let lm: Vec<(usize, i64)> = lm_fmi.rows().into_iter().map(|p| (p[0] as usize, p[1])).collect();
    assert_eq!(lm, indices_lm(0, 4));
    let (mut num, mut den) = (0.0, 0.0);
    for (i, p) in r.rows().into_iter().enumerate() {
        let s = harmoniques_solides([p[0], p[1], p[2]], &lm, r0);
        for (j, v) in s.iter().enumerate() {
            num += (v - s_fmi[[i, j]]).powi(2);
            den += s_fmi[[i, j]].powi(2);
        }
    }
    let ecart = (num / den).sqrt();
    println!("harmoniques solides, écart relatif L2 à fmi : {ecart:.2e}");
    assert!(ecart <= 1e-12, "{ecart:e}");
}

/// Modèle synthétique (pas le modèle privé) : quelques coefficients de l = 1 à 4, déplacements de quelques mm.
fn modele_synthetique(l_min: usize) -> medoxide_ulf::gnl::ModeleGnl {
    let lm = indices_lm(1, 4);
    let c = |graine: f64| -> Vec<f64> {
        lm.iter()
            .enumerate()
            .map(|(i, (l, _))| 3.0 * ((i as f64 + graine) * 1.7).sin() / *l as f64)
            .collect()
    };
    medoxide_ulf::gnl::ModeleGnl {
        r0: R0,
        lm: lm.clone(),
        coefficients: [c(0.3), c(1.1), c(2.9)],
        l_min,
    }
}

#[test]
fn l_min_retire_les_termes_lineaires() {
    let (m1, m2) = (modele_synthetique(1), modele_synthetique(2));
    let lineaire = |r: [f64; 3]| -> [f64; 3] {
        let (a, b) = (m1.deplacement(r), m2.deplacement(r));
        std::array::from_fn(|k| a[k] - b[k])
    };
    // la différence est linéaire en r : d(2r) = 2 d(r)
    let r = [20.0, -35.0, 50.0];
    let (a, b) = (lineaire(r), lineaire(r.map(|c| 2.0 * c)));
    for k in 0..3 {
        assert!((b[k] - 2.0 * a[k]).abs() < 1e-12, "{a:?} {b:?}");
    }
}

#[test]
fn antecedent_inverse_g() {
    let m = modele_synthetique(2);
    for r in [
        [0.0, 0.0, 0.0],
        [60.0, -40.0, 25.0],
        [-90.0, 70.0, -55.0],
        [100.0, 10.0, 80.0],
    ] {
        let d = m.deplacement(r);
        let q: [f64; 3] = std::array::from_fn(|k| r[k] + d[k]);
        let a = m.antecedent(q);
        let ecart = (0..3).map(|k| (a.r[k] - r[k]).powi(2)).sum::<f64>().sqrt();
        assert!(
            a.residu < 1e-6 && ecart < 1e-5,
            "r {r:?} : retrouvé {:?} (résidu {})",
            a.r,
            a.residu
        );
        assert!(a.det > 0.0);
    }
}

/// Critère 2 : G⁻¹ sur la grille native des trois plans contre `mo_gnl.GnlNative` (fmi `g0/sr-gnl`), modèle réel
/// (privé) : `MEDOXIDE_ULF_GNL=<modele.json> MEDOXIDE_ULF_GNL_CAS=<cas.h5 de scripts/cas_gnl_native.py>`.
#[test]
#[ignore = "modèle GNL privé (MEDOXIDE_ULF_GNL, MEDOXIDE_ULF_GNL_CAS)"]
fn gnl_native_comme_mo_gnl() {
    use medoxide_ulf::gnl::{GnlNative, ModeleGnl};
    let modele = std::env::var("MEDOXIDE_ULF_GNL").expect("MEDOXIDE_ULF_GNL");
    let cas = hdf5::File::open(std::env::var("MEDOXIDE_ULF_GNL_CAS").expect("MEDOXIDE_ULF_GNL_CAS")).unwrap();
    let l_min = cas.attr("l_min").unwrap().read_scalar::<i64>().unwrap() as usize;
    let x_max = cas.attr("x_max").unwrap().read_scalar::<f64>().unwrap();
    let taper = cas.attr("taper").unwrap().read_scalar::<f64>().unwrap();
    let x_max = (!x_max.is_nan()).then_some((x_max, taper));
    let m = ModeleGnl::lire(Path::new(&modele), l_min).unwrap();
    for plan in ["yz", "xy", "zx"] {
        let grp = cas.group(plan).unwrap();
        let forme = grp.dataset("forme").unwrap().read_raw::<i64>().unwrap();
        let dims = [forme[0], forme[1], forme[2]].map(|v| v as usize);
        let g = grp.dataset("g").unwrap().read::<f64, Ix2>().unwrap();
        let r = grp.dataset("r").unwrap().read::<f64, Ix2>().unwrap();
        let w = grp.dataset("poids").unwrap().read_raw::<f64>().unwrap();
        let t = std::time::Instant::now();
        let gnl = GnlNative::pour_grille(&m, plan, dims, [1.0; 3], x_max).unwrap();
        let duree = t.elapsed().as_secs_f64();
        let (mut emax, mut wmax, mut zeros_diff) = (0.0_f64, 0.0_f64, 0usize);
        for (i, p) in g.rows().into_iter().enumerate() {
            let (ri, wi) = gnl.deplacer([p[0], p[1], p[2]]);
            for k in 0..3 {
                emax = emax.max((ri[k] - r[[i, k]]).abs());
            }
            wmax = wmax.max((wi - w[i]).abs() / w[i].abs().max(1e-12));
            zeros_diff += usize::from((wi == 0.0) != (w[i] == 0.0));
        }
        println!(
            "{plan} : déplacement max {emax:.2e} mm, poids {wmax:.2e} relatif, {zeros_diff} poids nuls différents, \
             {:.3} % sans antécédent, inversion {duree:.1} s",
            100.0 * gnl.part_sans_antecedent
        );
        assert!(emax <= 1e-6 && wmax <= 1e-6 && zeros_diff == 0, "{plan}");
    }
}
