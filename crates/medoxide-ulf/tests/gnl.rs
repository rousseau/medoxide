//! G1 (docs/ULF.md) : modèle GNL et correction du volume super-résolu ; plans de Spinloop.

use medoxide_ulf::gnl::{corriger_volume, harmoniques_solides, legendre_associee, GeometrieReference, ModeleGnl};
use medoxide_ulf::recalage::permutation_plan;
use medoxide_ulf::sr::{axe_repli, axes_du_plan};
use ndarray::Array3;

const PARITE: &str = include_str!("donnees/gnl_parite.json");

fn modele_parite(signes: [f64; 3]) -> ModeleGnl {
    let v: serde_json::Value = serde_json::from_str(PARITE).unwrap();
    ModeleGnl::depuis_json(&v["model"].to_string(), signes).unwrap()
}

/// ADR 0035 de Spinloop : les d(r) de `spinloop_calib.gnl`, versionnés dans les deux dépôts, à 1e-9 mm près.
#[test]
fn parite_avec_spinloop() {
    let v: serde_json::Value = serde_json::from_str(PARITE).unwrap();
    let mut n = 0;
    for cas in v["cases"].as_array().unwrap() {
        let s: Vec<f64> = cas["signs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        let m = modele_parite([s[0], s[1], s[2]]);
        for (p, d) in cas["points_mm"]
            .as_array()
            .unwrap()
            .iter()
            .zip(cas["displacement_mm"].as_array().unwrap())
        {
            let r: Vec<f64> = p.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            let attendu: Vec<f64> = d.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
            let obtenu = m.deplacement([r[0], r[1], r[2]]);
            for k in 0..3 {
                assert!(
                    (obtenu[k] - attendu[k]).abs() < 1e-9,
                    "r = {r:?}, axe {k} : {} contre {}",
                    obtenu[k],
                    attendu[k]
                );
            }
            n += 1;
        }
    }
    assert!(n >= 40);
}

#[test]
fn legendre_sans_condon_shortley() {
    // P_1^1 = √(1 − x²), P_2^1 = 3x √(1 − x²), P_2^2 = 3 (1 − x²), P_3^0 = (5x³ − 3x) / 2 : tous positifs pour m > 0
    let x: f64 = 0.3;
    let s = (1.0 - x * x).sqrt();
    assert!((legendre_associee(1, 1, x) - s).abs() < 1e-14);
    assert!((legendre_associee(2, 1, x) - 3.0 * x * s).abs() < 1e-14);
    assert!((legendre_associee(2, 2, x) - 3.0 * (1.0 - x * x)).abs() < 1e-14);
    assert!((legendre_associee(3, 0, x) - (5.0 * x.powi(3) - 3.0 * x) / 2.0).abs() < 1e-14);
    // degré 1 : √(3 / 4π) (y, z, x) / R0 pour m = −1, 0, 1
    let k = (3.0 / (4.0 * std::f64::consts::PI)).sqrt();
    let h = harmoniques_solides(&[(1, -1), (1, 0), (1, 1)], [16.0, 32.0, 48.0], 160.0);
    for (a, b) in h.iter().zip([k * 0.2, k * 0.3, k * 0.1]) {
        assert!((a - b).abs() < 1e-14);
    }
    assert_eq!(harmoniques_solides(&[(2, 1)], [0.0; 3], 160.0), vec![0.0]);
}

#[test]
fn empreinte_exigee() {
    let dir = std::env::temp_dir().join(format!("gnl-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("m.json");
    let v: serde_json::Value = serde_json::from_str(PARITE).unwrap();
    std::fs::write(&f, v["model"].to_string()).unwrap();
    let m = ModeleGnl::lire(&f, [1.0; 3], None).unwrap();
    assert_eq!(m.sha256.len(), 64);
    assert!(ModeleGnl::lire(&f, [1.0; 3], Some(&m.sha256.to_uppercase())).is_ok());
    let e = ModeleGnl::lire(&f, [1.0; 3], Some(&"0".repeat(64))).unwrap_err();
    assert!(e.0.contains("empreinte"), "{e}");
    assert!(ModeleGnl::depuis_json(&v["model"].to_string(), [1.0, 2.0, 1.0]).is_err());
}

#[test]
fn sans_lineaire_retire_l1() {
    let m = modele_parite([1.0; 3]).sans_lineaire();
    // à r petit, d(r) ~ O(r²) : la partie linéaire est partie
    let d = m.deplacement([0.1, -0.1, 0.05]);
    assert!(d.iter().all(|v| v.abs() < 1e-4), "{d:?}");
}

/// Un modèle nul laisse le volume tel quel ; un modèle d'échelle pure le dilate comme attendu, jacobien compris.
#[test]
fn correction_d_un_volume() {
    let (n0, n1, n2) = (24, 20, 28);
    let v = Array3::from_shape_fn((n0, n1, n2), |(i, j, k)| {
        let (y, z, x) = (i as f64 - 12.0, j as f64 - 10.0, k as f64 - 14.0);
        (-(x * x + y * y + z * z) / 60.0).exp() as f32
    });
    let json = |c: f64| {
        format!(r#"{{"r0_mm": 160.0, "lm": [[1, 1]], "gnl_coefficients_mm": {{"x": [{c}], "y": [0.0], "z": [0.0]}}}}"#)
    };
    let nul = ModeleGnl::depuis_json(&json(0.0), [1.0; 3]).unwrap();
    let (w, b) = corriger_volume(&v, &nul, &GeometrieReference::default());
    assert!(v.iter().zip(w.iter()).all(|(a, b)| (a - b).abs() < 1e-6));
    assert!(b.deplacement_max_mm == 0.0 && (b.jacobien_min - 1.0).abs() < 1e-12);
    // d_x = a x avec a = c √(3/4π) / R0 : V(r) = V_d((1 + a) x) (1 + a)
    let c = 10.0;
    let a = c * (3.0 / (4.0 * std::f64::consts::PI)).sqrt() / 160.0;
    let m = ModeleGnl::depuis_json(&json(c), [1.0; 3]).unwrap();
    let (w, b) = corriger_volume(&v, &m, &GeometrieReference::default());
    for k in 4..24 {
        let x = k as f64 - 14.0;
        let xq = (1.0 + a) * x + 14.0;
        let f = xq.floor();
        let lin = v[[12, 10, f as usize]] as f64 * (1.0 - (xq - f)) + v[[12, 10, f as usize + 1]] as f64 * (xq - f);
        assert!((w[[12, 10, k]] as f64 - lin * (1.0 + a)).abs() < 1e-5, "x = {x}");
    }
    assert!((b.jacobien_min - (1.0 + a)).abs() < 1e-9);
    // limite le long du tunnel : déplacement gelé au-delà
    let geo = GeometrieReference {
        centre_mm: [0.0; 3],
        limite_x_mm: Some(5.0),
    };
    let (_, b) = corriger_volume(&v, &m, &geo);
    assert!(b.voxels_au_dela > 0);
    assert!((b.deplacement_max_mm - a * 5.0).abs() < 1e-9);
}

/// Plans de fmi : mêmes permutations et axes repliés qu'avant ; o3 de Spinloop (`yx`) et les autres.
#[test]
fn plans_de_spinloop() {
    assert_eq!(permutation_plan("yz"), Some([0, 1, 2]));
    assert_eq!(permutation_plan("xy"), Some([1, 2, 0]));
    assert_eq!(permutation_plan("zx"), Some([2, 0, 1]));
    assert_eq!(axe_repli("yz"), Some(2));
    assert_eq!(axe_repli("zx"), Some(1));
    assert_eq!(axe_repli("xy"), None);
    assert_eq!(axes_du_plan("yx"), Some(['y', 'x', 'z']));
    assert_eq!(permutation_plan("yx"), Some([0, 2, 1]));
    assert_eq!(axe_repli("yx"), Some(1));
    assert_eq!(axe_repli("xz"), None);
    assert_eq!(permutation_plan("zy"), Some([1, 0, 2]));
    assert_eq!(axe_repli("zy"), Some(2));
    assert_eq!(permutation_plan("yy"), None);
    assert_eq!(axes_du_plan("ab"), None);
}
