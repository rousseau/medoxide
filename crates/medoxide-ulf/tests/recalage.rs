//! Recalage des plans (`recalage`, docs/ULF.md, G6.1 et G6.2) sur cas synthétiques (CPU) : interpolation trilinéaire
//! contre une version naïve (voisins hors du volume nuls), translation circulaire retrouvée, zéro-remplissage
//! isotrope, puis transformation connue retrouvée par `rigide` (retournements, angles, translation) et par
//! `echelle_lecture` (κ).

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::recalage::{
    echantillonner, echelle_lecture, iso2mm, meilleur_decalage, orienter, permutation_signee, perte_gradient_rigide,
    rigide, DepartKappa, ReglagesRecalage, Volume, PAS,
};
use ndarray::Array3;
use rustfft::num_complex::Complex64;

fn aleatoire(n: usize, graine: u64) -> Vec<f64> {
    let mut e = graine;
    (0..n)
        .map(|_| {
            e = e.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((e >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn naif(v: &Array3<f32>, p: [f64; 3]) -> f64 {
    let d = v.dim();
    let n = [d.0 as i64, d.1 as i64, d.2 as i64];
    let b = p.map(|x| x.floor());
    let mut s = 0.0;
    for coin in 0..8 {
        let c = [(coin >> 2) & 1, (coin >> 1) & 1, coin & 1];
        let mut w = 1.0;
        let mut i = [0i64; 3];
        for a in 0..3 {
            i[a] = b[a] as i64 + c[a] as i64;
            let f = p[a] - b[a];
            w *= if c[a] == 0 { 1.0 - f } else { f };
        }
        if (0..3).all(|a| (0..n[a]).contains(&i[a])) {
            s += w * f64::from(v[[i[0] as usize, i[1] as usize, i[2] as usize]]);
        }
    }
    s
}

#[test]
fn interpolation_trilineaire() {
    let device = Device::flex();
    let dims = (6, 7, 8);
    let r = aleatoire(6 * 7 * 8, 1);
    let v = Array3::from_shape_vec(dims, r.iter().map(|&x| x as f32).collect()).unwrap();
    let m = 200;
    let q = aleatoire(3 * m, 2);
    // positions de −1,5 à n + 0,5 : bords et hors du volume compris
    let pos: Vec<[f64; 3]> = (0..m)
        .map(|k| {
            let n = [6.0, 7.0, 8.0];
            std::array::from_fn(|a| (q[3 * k + a] + 1.0) / 2.0 * (n[a] + 2.0) - 1.5)
        })
        .collect();
    let p: Vec<f32> = pos.iter().flatten().map(|&x| x as f32).collect();
    let p = Tensor::<2>::from_data(TensorData::new(p, [m, 3]), (&device, DType::F32));
    let w = echantillonner(&Volume::depuis(&v, &device), p);
    let w = w.try_into_data_dtype(DType::F64).unwrap().try_to_vec::<f64>().unwrap();
    for (k, x) in pos.iter().enumerate() {
        // positions passées en f32 : même arrondi des deux côtés
        let xf = x.map(|c| c as f32 as f64);
        assert!(
            (w[k] - naif(&v, xf)).abs() < 1e-5,
            "{k} : {} contre {}",
            w[k],
            naif(&v, xf)
        );
    }
}

#[test]
fn translation_circulaire() {
    let d = (16, 12, 10);
    let r = aleatoire(16 * 12 * 10, 3);
    let a = Array3::from_shape_vec(d, r.iter().map(|&x| x as f32).collect()).unwrap();
    // b(i) = a(i − s) ; xc(d) = Σ a(i + d) b(i) est maximale en d = −s (convention de `best_shift`)
    let s = [3i64, -5, 4];
    let b = Array3::from_shape_fn(d, |(i, j, k)| {
        let w = |x: usize, s: i64, n: usize| (x as i64 + s).rem_euclid(n as i64) as usize;
        a[[w(i, -s[0], 16), w(j, -s[1], 12), w(k, -s[2], 10)]]
    });
    let (dec, score) = meilleur_decalage(&a, &b);
    assert_eq!(dec, s.map(|x| -x));
    assert!((score - 1.0).abs() < 1e-9, "{score}");
}

#[test]
fn zero_remplissage_isotrope() {
    // axe 2 déjà de la taille des autres : |u|
    let r = aleatoire(2 * 9 * 9 * 9, 4);
    let u = Array3::from_shape_fn((9, 9, 9), |(i, j, k)| {
        let n = 2 * (81 * i + 9 * j + k);
        Complex64::new(r[n], r[n + 1])
    });
    let v = iso2mm(&u);
    for (a, b) in v.iter().zip(u.iter()) {
        assert!((f64::from(*a) - b.norm()).abs() < 1e-6);
    }
    // constante sur 5 coupes → constante de même valeur × 5/9 au centre... : le zéro-remplissage d'une constante
    // garde une constante, d'amplitude n₂ / n (TF non normalisée, inverse divisée par n³)
    let u = Array3::from_elem((9, 9, 5), Complex64::new(2.0, 0.0));
    let v = iso2mm(&u);
    for a in v.iter() {
        assert!((f64::from(*a) - 2.0 * 5.0 / 9.0).abs() < 1e-6, "{a}");
    }
    // matrice réduite aussi sur l'axe 1 (T2w en 115 × 97 × 45) : constante d'amplitude n₁ n₂ / n²
    let u = Array3::from_elem((9, 7, 5), Complex64::new(2.0, 0.0));
    let v = iso2mm(&u);
    assert_eq!(v.dim(), (9, 9, 9));
    for a in v.iter() {
        assert!((f64::from(*a) - 2.0 * 7.0 * 5.0 / 81.0).abs() < 1e-6, "{a}");
    }
}

/// Volume analytique (somme de gaussiennes, sans symétrie) en x (mm).
fn objet(x: [f64; 3]) -> f64 {
    let blobs = [
        ([0.0, 0.0, 0.0], 9.0, 1.0),
        ([10.0, -4.0, 3.0], 5.0, 0.8),
        ([-6.0, 8.0, -7.0], 4.0, 0.6),
        ([3.0, 9.0, 10.0], 3.0, 0.5),
    ];
    blobs
        .iter()
        .map(|(c, s, a)| {
            let r2: f64 = (0..3).map(|i| (x[i] - c[i]).powi(2)).sum();
            a * (-0.5 * r2 / (s * s)).exp()
        })
        .sum()
}

fn rot(a: [f64; 3]) -> [[f64; 3]; 3] {
    let (c, s) = (a.map(f64::cos), a.map(f64::sin));
    let r0 = [[1.0, 0.0, 0.0], [0.0, c[0], -s[0]], [0.0, s[0], c[0]]];
    let r1 = [[c[1], 0.0, s[1]], [0.0, 1.0, 0.0], [-s[1], 0.0, c[1]]];
    let r2 = [[c[2], -s[2], 0.0], [s[2], c[2], 0.0], [0.0, 0.0, 1.0]];
    mul(mul(r2, r1), r0)
}

fn mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// Volume natif d'un plan de transformation x_ref = m x_natif + t, sur une grille de n³ voxels de pas PAS.
fn natif(n: usize, m: [[f64; 3]; 3], t: [f64; 3]) -> Array3<f32> {
    Array3::from_shape_fn((n, n, n), |(i, j, k)| {
        let g = [i, j, k].map(|v| (v as f64 - (n / 2) as f64) * PAS);
        let x = std::array::from_fn(|a| (0..3).map(|b| m[a][b] * g[b]).sum::<f64>() + t[a]);
        objet(x) as f32
    })
}

#[test]
fn rigide_retrouve_une_transformation_connue() {
    let device = Device::flex().autodiff();
    let n = 32;
    let reference = natif(n, rot([0.0; 3]), [0.0; 3]);
    let perm = [1, 2, 0];
    let retournements = [false, true, false];
    let angles = [0.04, -0.03, 0.05];
    let t = [3.0, -2.0, 1.5];
    let m = mul(rot(angles), permutation_signee(perm, retournements));
    let mobile = natif(n, m, t);
    let r = rigide(&reference, &mobile, perm, &ReglagesRecalage::default(), &device);
    println!("{r:?}");
    assert_eq!(r.retournements, retournements);
    for i in 0..3 {
        assert!(
            (r.angles_deg[i] - angles[i].to_degrees()).abs() < 0.2,
            "{:?}",
            r.angles_deg
        );
        assert!((r.translation_mm[i] - t[i]).abs() < 0.2, "{:?}", r.translation_mm);
    }
    assert!(r.ncc > 0.99, "{}", r.ncc);
    // l'orientation choisie remet bien le volume dans l'ordre des axes de la référence
    assert_eq!(orienter(&mobile, perm, retournements).dim(), reference.dim());
}

#[test]
fn echelle_lecture_retrouve_kappa() {
    let device = Device::flex().autodiff();
    let n = 32;
    let kappa = 0.93;
    let d = [[kappa, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let plans = [
        ("yz", [0, 1, 2], [false; 3], [0.0; 3], [0.0; 3]),
        (
            "xy",
            [1, 2, 0],
            [false, true, false],
            [0.03, -0.02, 0.01],
            [2.0, -1.0, 1.0],
        ),
    ];
    let mut volumes = Vec::new();
    let mut departs = Vec::new();
    for (nom, perm, ret, a, t) in plans {
        let m = mul(mul(rot(a), permutation_signee(perm, ret)), d);
        volumes.push((nom.to_string(), natif(n, m, t)));
        // départ : transformation rigide exacte, κ à trouver depuis 0,9
        departs.push(DepartKappa {
            perm,
            retournements: ret,
            angles_deg: a.map(f64::to_degrees),
            translation_mm: t,
        });
    }
    let k = echelle_lecture(&volumes, &departs, &ReglagesRecalage::default(), &device);
    println!("κ = {}, {:?}", k.kappa, k.plans);
    assert!((k.kappa - kappa).abs() < 0.005, "{}", k.kappa);
    assert!(k.plans.iter().all(|(_, p)| p.ncc > 0.99));
}

#[test]
fn gradient_rigide_par_differences_finies() {
    let device = Device::flex();
    let n = 24;
    let reference = natif(n, rot([0.0; 3]), [0.0; 3]);
    let perm = [1, 2, 0];
    let ret = [false, true, false];
    let m = mul(rot([0.05, -0.04, 0.03]), permutation_signee(perm, ret));
    let mobile = natif(n, m, [2.0, -1.0, 1.0]);
    // point hors des nœuds
    let (a, t) = ([0.01, -0.008, 0.012], [0.37, -0.53, 0.29]);
    let (_, ga, gt) = perte_gradient_rigide(&reference, &mobile, perm, ret, a, t, 4.0, &device);
    let f = |a: [f64; 3], t: [f64; 3]| perte_gradient_rigide(&reference, &mobile, perm, ret, a, t, 4.0, &device).0;
    // la perte est en f32 et l'interpolation n'est dérivable que par morceaux : différences finies à pas moyen,
    // tolérance de 10 % sur les angles et de 5 % sur les translations (le critère G6.1 compare le gradient à celui de l'autograd de fmi)
    let (ha, ht) = (2e-3, 2e-2);
    for k in 0..3 {
        let (mut ap, mut am) = (a, a);
        ap[k] += ha;
        am[k] -= ha;
        let da = (f(ap, t) - f(am, t)) / (2.0 * ha);
        let (mut tp, mut tm) = (t, t);
        tp[k] += ht;
        tm[k] -= ht;
        let dt = (f(a, tp) - f(a, tm)) / (2.0 * ht);
        println!("angle {k} : {} contre {da} ; t {k} : {} contre {dt}", ga[k], gt[k]);
        assert!(
            (ga[k] - da).abs() < 1e-1 * da.abs().max(1e-3),
            "angle {k} : {} contre {da}",
            ga[k]
        );
        assert!(
            (gt[k] - dt).abs() < 5e-2 * dt.abs().max(1e-4),
            "t {k} : {} contre {dt}",
            gt[k]
        );
    }
}

#[test]
fn gradient_attache_par_differences_finies() {
    use medoxide_ulf::operateur::Complexe;
    use medoxide_ulf::operateur_sr::OperateurSr;
    use medoxide_ulf::recalage::{flou_f32, perte_gradient_sur_attache, PlanAttache};
    let device = Device::flex();
    let (fov, br, ext) = ([16usize, 16, 16], [8usize, 8, 8], 20usize);
    let r = aleatoire(16 * 16 * 20, 5);
    let u = flou_f32(
        &Array3::from_shape_vec((16, 16, 20), r.iter().map(|&x| (x as f32 + 1.0) * 2.0).collect()).unwrap(),
        1.5,
    );
    let u = Volume::depuis(&u, &device);
    let temps: Vec<f64> = (0..br[0]).map(|i| 1e-4 * i as f64).collect();
    let b0 = Tensor::<3>::from_data(
        TensorData::new(
            aleatoire(16 * 16 * 16, 6)
                .iter()
                .map(|x| (x * 20.0) as f32)
                .collect::<Vec<_>>(),
            fov,
        ),
        (&device, DType::F32),
    );
    let acq = Tensor::<3>::ones(br, (&device, DType::F32));
    let op = OperateurSr::new(fov, &temps, b0, acq, &device, DType::F32);
    let y = [7u64, 8].map(|g| {
        let v = aleatoire(2 * 512, g);
        let c = |o: usize| {
            Tensor::<3>::from_data(
                TensorData::new(
                    v[o * 512..(o + 1) * 512].iter().map(|x| *x as f32).collect::<Vec<_>>(),
                    br,
                ),
                (&device, DType::F32),
            )
        };
        Complexe::new(c(0), c(1))
    });
    let plan = PlanAttache {
        op,
        y,
        m0: mul(rot([0.02, -0.01, 0.03]), permutation_signee([0, 1, 2], [false; 3])),
        t0: [0.3, -0.2, 0.4],
        replis: vec![(2, ext)],
        ponderation: None,
        n2: 50.0,
    };
    let def: Vec<f64> = aleatoire(18, 9).iter().map(|x| x * 0.3).collect();
    let (rot0, tr0, lk0) = ([0.01, -0.02, 0.015], [0.2, -0.3, 0.1], 0.02);
    let (_, g) = perte_gradient_sur_attache(&u, &plan, rot0, tr0, lk0, &def, 1e-3, 5);
    let f = |rot: [f64; 3], tr: [f64; 3], lk: f64, d: &[f64]| {
        perte_gradient_sur_attache(&u, &plan, rot, tr, lk, d, 1e-3, 5).0
    };
    let verifier = |i: usize, fd: f64, tol: f64| {
        println!("paramètre {i} : {} contre {fd}", g[i]);
        assert!(
            (g[i] - fd).abs() < tol * fd.abs().max(1e-3),
            "paramètre {i} : {} contre {fd}",
            g[i]
        );
    };
    for k in 0..3 {
        let h = 1e-2;
        let (mut a, mut b) = (tr0, tr0);
        a[k] += h;
        b[k] -= h;
        verifier(3 + k, (f(rot0, a, lk0, &def) - f(rot0, b, lk0, &def)) / (2.0 * h), 5e-2);
        let h = 2e-3;
        let (mut a, mut b) = (rot0, rot0);
        a[k] += h;
        b[k] -= h;
        verifier(k, (f(a, tr0, lk0, &def) - f(b, tr0, lk0, &def)) / (2.0 * h), 1e-1);
    }
    let h = 2e-3;
    verifier(
        6,
        (f(rot0, tr0, lk0 + h, &def) - f(rot0, tr0, lk0 - h, &def)) / (2.0 * h),
        1e-1,
    );
    for l in [0, 3, 17] {
        let h = 2e-2;
        let (mut a, mut b) = (def.clone(), def.clone());
        a[l] += h;
        b[l] -= h;
        verifier(7 + l, (f(rot0, tr0, lk0, &a) - f(rot0, tr0, lk0, &b)) / (2.0 * h), 1e-1);
    }
}
