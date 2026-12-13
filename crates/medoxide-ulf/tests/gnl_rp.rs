//! GNL de la SR (G1, docs/ULF.md, critères 1 à 4 et 7) : harmoniques de `gnl` contre fmi, inversion et G⁻¹ natif
//! (`gnl_rp`), R_p avec GNL, contrôle « two-step ». Harmoniques solides de la GNL (G1, docs/ULF.md, critères 1 et 7), sans données privées : formules cartésiennes de
//! l ≤ 2, laplacien nul (différences finies), homogénéité de degré l, et cas de fmi (`scripts/cas_gnl.py` : 2000 points
//! dans une boule de 200 mm, l ≤ 4, valeurs de `gnlcal.harmonics.solid_harmonics`) à 1e-12 relatif près.

use std::f64::consts::PI;
use std::path::Path;

use medoxide_ulf::gnl::ModeleGnl;
use medoxide_ulf::gnl_rp::InversionGnl;
use ndarray::Ix2;
use rustfft::num_complex::Complex64;

const R0: f64 = 160.0;

/// (l, m) de l_min à l_max, ordre de fmi.
fn indices_lm(l_min: i32, l_max: i32) -> Vec<(i32, i32)> {
    (l_min..=l_max).flat_map(|l| (-l..=l).map(move |m| (l, m))).collect()
}

/// Harmoniques solides de `gnl` (ordre des arguments de ce test).
fn harmoniques_solides(r: [f64; 3], lm: &[(i32, i32)], r0: f64) -> Vec<f64> {
    medoxide_ulf::gnl::harmoniques_solides(lm, r, r0)
}

/// Modèle réel lu (signes 1, 1, 1), réduit aux degrés ≥ l_min.
fn lire_modele(chemin: &Path, l_min: usize) -> ModeleGnl {
    medoxide_ulf::gnl_rp::modele_l_min(ModeleGnl::lire(chemin, [1.0; 3], None).unwrap(), l_min).unwrap()
}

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
        assert!((b - a * t.powi(l)).abs() <= 1e-13 * b.abs().max(1e-300), "l = {l}");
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
    let lm: Vec<(i32, i32)> = lm_fmi.rows().into_iter().map(|p| (p[0] as i32, p[1] as i32)).collect();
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
fn modele_synthetique(l_min: usize) -> ModeleGnl {
    let lm = indices_lm(1, 4);
    let c = |graine: f64| -> Vec<f64> {
        lm.iter()
            .enumerate()
            .map(|(i, (l, _))| 3.0 * ((i as f64 + graine) * 1.7).sin() / *l as f64)
            .collect()
    };
    let m = ModeleGnl {
        r0_mm: R0,
        lm: lm.clone(),
        coefficients_mm: [c(0.3), c(1.1), c(2.9)],
        signes: [1.0; 3],
        sha256: String::new(),
    };
    medoxide_ulf::gnl_rp::modele_l_min(m, l_min).unwrap()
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
    use medoxide_ulf::gnl_rp::GnlNative;
    let modele = std::env::var("MEDOXIDE_ULF_GNL").expect("MEDOXIDE_ULF_GNL");
    let cas = hdf5::File::open(std::env::var("MEDOXIDE_ULF_GNL_CAS").expect("MEDOXIDE_ULF_GNL_CAS")).unwrap();
    let l_min = cas.attr("l_min").unwrap().read_scalar::<i64>().unwrap() as usize;
    let x_max = cas.attr("x_max").unwrap().read_scalar::<f64>().unwrap();
    let taper = cas.attr("taper").unwrap().read_scalar::<f64>().unwrap();
    let x_max = (!x_max.is_nan()).then_some((x_max, taper));
    let m = lire_modele(Path::new(&modele), l_min);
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

/// Critère 3 : R_p avec GNL contre `FoldedResampler(..., gnl=GnlNative(...))` de fmi `g0/sr-gnl` (float32), direct et
/// adjoint à 5e-5 relatif (seuil de G2.1 amendé, décision du 2026-12-05) : `MEDOXIDE_ULF_GNL=<modele.json> MEDOXIDE_ULF_GNL_RP=<cas.h5 de scripts/cas_gnl_rp.py>`.
/// Produit scalaire en `f64` sur un cas réduit, sans données : voir `rp_gnl_produit_scalaire`.
#[test]
#[ignore = "modèle GNL privé (MEDOXIDE_ULF_GNL, MEDOXIDE_ULF_GNL_RP)"]
fn rp_gnl_comme_g0() {
    use burn::prelude::*;
    use burn::tensor::{DType, TensorData};
    use medoxide_ulf::gnl_rp::GnlNative;
    use medoxide_ulf::reechantillonnage::{Recalage, Reechantillonneur};
    use medoxide_ulf::sr::axe_repli;
    use ndarray::Ix3;
    let device = Device::flex();
    let cas = hdf5::File::open(std::env::var("MEDOXIDE_ULF_GNL_RP").expect("MEDOXIDE_ULF_GNL_RP")).unwrap();
    let l_min = cas.attr("l_min").unwrap().read_scalar::<i64>().unwrap() as usize;
    let x_max = cas.attr("x_max").unwrap().read_scalar::<f64>().unwrap();
    let taper = cas.attr("taper").unwrap().read_scalar::<f64>().unwrap();
    let ext = cas.attr("ext").unwrap().read_scalar::<i64>().unwrap() as usize;
    let x_max = (!x_max.is_nan()).then_some((x_max, taper));
    let m = lire_modele(Path::new(&std::env::var("MEDOXIDE_ULF_GNL").unwrap()), l_min);
    let vers = |a: ndarray::Array3<f32>| {
        let d = a.dim();
        Tensor::<3>::from_data(
            TensorData::new(a.into_raw_vec_and_offset().0, [d.0, d.1, d.2]),
            (&device, DType::F32),
        )
    };
    let ecart = |a: Tensor<3>, b: Tensor<3>| -> f64 {
        let n = (a - b.clone()).powf_scalar(2.0).sum().into_scalar::<f64>().sqrt();
        n / b.powf_scalar(2.0).sum().into_scalar::<f64>().sqrt()
    };
    let u = cas.dataset("u").unwrap().read::<f32, Ix3>().unwrap();
    let dims_ref = [u.dim().0, u.dim().1, u.dim().2];
    let u = vers(u);
    let mut pire = 0.0_f64;
    for plan in ["yz", "xy", "zx"] {
        let grp = cas.group(plan).unwrap();
        let mm = grp.dataset("m").unwrap().read::<f64, Ix2>().unwrap();
        let t = grp.dataset("t").unwrap().read_raw::<f64>().unwrap();
        let rec = Recalage {
            m: std::array::from_fn(|i| std::array::from_fn(|j| mm[[i, j]])),
            t: [t[0], t[1], t[2]],
            deformation: Vec::new(),
        };
        let repli = axe_repli(plan).map(|a| (a, ext));
        let dims_fov = [230; 3];
        let mut dims_nat = dims_fov;
        if let Some((a, n)) = repli {
            dims_nat[a] = n;
        }
        let gnl = GnlNative::pour_grille(&m, plan, dims_nat, [1.0; 3], x_max).unwrap();
        let r = Reechantillonneur::avec_gnl(&rec, dims_ref, dims_fov, repli, Some(&gnl), &device, DType::F32);
        let ru = vers(grp.dataset("ru").unwrap().read::<f32, Ix3>().unwrap());
        let v = vers(grp.dataset("v").unwrap().read::<f32, Ix3>().unwrap());
        let rtv = vers(grp.dataset("rtv").unwrap().read::<f32, Ix3>().unwrap());
        let (ed, ea) = (ecart(r.direct(&u), ru), ecart(r.adjoint(&v), rtv));
        println!("R_p avec GNL, {plan} : direct {ed:.2e}, adjoint {ea:.2e} (seuil 5e-5)");
        pire = pire.max(ed).max(ea);
    }
    assert!(pire <= 5e-5, "{pire:e}");
}

/// Critère 3, produit scalaire de R_p avec GNL en `f64` (modèle synthétique, petite grille, sans données) ≤ 1e-12.
#[test]
fn rp_gnl_produit_scalaire() {
    use burn::prelude::*;
    use burn::tensor::{DType, Distribution};
    use medoxide_ulf::gnl_rp::GnlNative;
    use medoxide_ulf::reechantillonnage::{Recalage, Reechantillonneur};
    let device = Device::flex();
    device.seed(4);
    let m = modele_synthetique(2);
    let rec = Recalage {
        m: [[0.0, 1.0, 0.0], [0.0, 0.0, 1.02], [1.0, 0.0, 0.0]],
        t: [1.3, -0.7, 2.1],
        deformation: Vec::new(),
    };
    let (dims_ref, dims_fov) = ([40, 40, 48], [40, 40, 40]);
    let repli = Some((1, 48));
    let gnl = GnlNative::pour_grille(&m, "zx", [40, 48, 40], [1.0; 3], None).unwrap();
    let r = Reechantillonneur::avec_gnl(&rec, dims_ref, dims_fov, repli, Some(&gnl), &device, DType::F64);
    let u = Tensor::<3>::random(dims_ref, Distribution::Normal(0.0, 1.0), (&device, DType::F64));
    let v = Tensor::<3>::random(dims_fov, Distribution::Normal(0.0, 1.0), (&device, DType::F64));
    let a = (r.direct(&u) * v.clone()).sum().into_scalar::<f64>();
    let b = (u * r.adjoint(&v)).sum().into_scalar::<f64>();
    println!("produit scalaire de R_p avec GNL : {:.2e}", (a - b).abs() / a.abs());
    assert!((a - b).abs() <= 1e-12 * a.abs(), "{a} {b}");
}

fn ecart_complexe(a: &ndarray::Array3<Complex64>, b: &ndarray::Array3<Complex64>) -> f64 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| (x - y).norm_sqr()).sum();
    (num / b.iter().map(|y| y.norm_sqr()).sum::<f64>()).sqrt()
}

/// B-spline cubique contre `scipy.ndimage.map_coordinates(order=3, mode="constant")`, points dedans et dehors.
#[test]
fn b_spline_cubique_comme_scipy() {
    use medoxide_ulf::gnl_rp::{coefficients_b3, evaluer_b3};
    let f = hdf5::File::open(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/donnees/gnl_two_step_synthetique.h5"))
        .unwrap();
    let a = f.dataset("b3_volume").unwrap().read::<f64, ndarray::Ix3>().unwrap();
    let x = f.dataset("b3_points").unwrap().read::<f64, Ix2>().unwrap();
    let v = f.dataset("b3_valeurs").unwrap().read_raw::<f64>().unwrap();
    let c = coefficients_b3(&a);
    let pire = x
        .rows()
        .into_iter()
        .zip(&v)
        .map(|(p, r)| (evaluer_b3(&c, [p[0], p[1], p[2]]) - r).abs())
        .fold(0.0_f64, f64::max);
    println!("B-spline cubique, écart max à scipy : {pire:.2e}");
    assert!(pire <= 1e-12, "{pire:e}");
}

/// Critère 4 sur le cas synthétique (modèle synthétique, image lisse aléatoire) : correction « two-step » contre
/// `gnlcal.correct.correct_volume`, l_min = 1 et 2.
#[test]
fn two_step_comme_correct_volume_synthetique() {
    use medoxide_ulf::gnl_rp::corriger_two_step;
    let f = hdf5::File::open(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/donnees/gnl_two_step_synthetique.h5"))
        .unwrap();
    let image = f.dataset("image").unwrap().read::<Complex64, ndarray::Ix3>().unwrap();
    let voxel = f.dataset("voxel").unwrap().read_raw::<f64>().unwrap();
    for l_min in [1, 2] {
        let attendu = f
            .dataset(&format!("sortie_lmin{l_min}"))
            .unwrap()
            .read::<Complex64, ndarray::Ix3>()
            .unwrap();
        let det_attendu = f
            .dataset(&format!("det_lmin{l_min}"))
            .unwrap()
            .read::<f64, ndarray::Ix3>()
            .unwrap();
        let (sortie, det) = corriger_two_step(&image, [voxel[0], voxel[1], voxel[2]], &modele_synthetique(l_min));
        let e = ecart_complexe(&sortie, &attendu);
        let ed = det
            .iter()
            .zip(&det_attendu)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        println!("two-step synthétique, l_min = {l_min} : image {e:.2e} (L2 relatif), det {ed:.2e} (max)");
        assert!(e <= 1e-12 && ed <= 1e-12, "l_min = {l_min}");
    }
}

/// Critère 4 sur une étape 1 réelle et le modèle réel (privés) : `MEDOXIDE_ULF_GNL=<modele.json>
/// MEDOXIDE_ULF_GNL_2STEP=<cas.h5 de scripts/cas_gnl_two_step.py reel>`. Seuil fixé après la mesure.
#[test]
#[ignore = "modèle GNL et étape 1 privés (MEDOXIDE_ULF_GNL, MEDOXIDE_ULF_GNL_2STEP)"]
fn two_step_comme_correct_volume_reel() {
    use medoxide_ulf::gnl_rp::corriger_two_step;
    let f = hdf5::File::open(std::env::var("MEDOXIDE_ULF_GNL_2STEP").unwrap()).unwrap();
    let l_min = f.attr("l_min").unwrap().read_scalar::<i64>().unwrap() as usize;
    let m = lire_modele(Path::new(&std::env::var("MEDOXIDE_ULF_GNL").unwrap()), l_min);
    let image = f.dataset("image").unwrap().read::<Complex64, ndarray::Ix3>().unwrap();
    let voxel = f.dataset("voxel").unwrap().read_raw::<f64>().unwrap();
    let attendu = f
        .dataset(&format!("sortie_lmin{l_min}"))
        .unwrap()
        .read::<Complex64, ndarray::Ix3>()
        .unwrap();
    let t = std::time::Instant::now();
    let (sortie, _) = corriger_two_step(&image, [voxel[0], voxel[1], voxel[2]], &m);
    let e = ecart_complexe(&sortie, &attendu);
    println!(
        "two-step réel, l_min = {l_min} : {e:.2e} (L2 relatif), {:.1} s",
        t.elapsed().as_secs_f64()
    );
    assert!(e <= 1e-10, "{e:e}");
}
