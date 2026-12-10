//! J1.2 (docs/ULF.md, section J), critère 2 : information mutuelle (IM) et recalage T2w → T1w.
//! - ∂IM/∂b contre les différences finies centrées en `f64` : écart relatif ≤ 1e-4 ;
//! - gradient de la perte du recalage (angles, translation, échelles) contre les différences finies, en `f32`, en un point
//!   hors des nœuds (comme le critère G6.1 amendé) : écart rapporté ;
//! - fantôme synthétique à deux contrastes (intensités non monotones l'une de l'autre), perturbation connue de 5 mm, 5° et
//!   3 % d'échelle : transformation retrouvée à 0,5 mm (déplacement RMS dans l'objet) et 0,5° près.

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::contrastes::{im_gradient, recaler_contrastes, Bornes, Palier, ReglagesContrastes};
use medoxide_ulf::recalage::{rotation, PAS};
use ndarray::Array3;

fn aleatoire(n: usize, graine: u64) -> Vec<f64> {
    let mut e = graine;
    (0..n)
        .map(|_| {
            e = e.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((e >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn vers(v: &[f64], device: &Device, dtype: DType) -> Tensor<1> {
    Tensor::from_data(TensorData::new(v.to_vec(), [v.len()]), (device, dtype))
}

fn valeurs(t: Tensor<1>) -> Vec<f64> {
    t.into_data().iter::<f64>().collect()
}

#[test]
fn gradient_im_contre_differences_finies_f64() {
    let device = Device::flex();
    let n = 3000;
    let a: Vec<f64> = aleatoire(n, 1).iter().map(|x| 10.0 + 4.0 * x).collect();
    // b : fonction non monotone de a, plus du bruit
    let b: Vec<f64> = a
        .iter()
        .zip(aleatoire(n, 2))
        .map(|(x, e)| ((x - 10.0) * 0.8).cos() * 3.0 + 0.4 * e)
        .collect();
    let masque: Vec<f64> = aleatoire(n, 3).iter().map(|x| (*x > -0.6) as u8 as f64).collect();
    let (ta, tm) = (vers(&a, &device, DType::F64), vers(&masque, &device, DType::F64));
    let ba = Bornes::centiles(&ta, &tm);
    let bb = Bornes::centiles(&vers(&b, &device, DType::F64), &tm);
    let im_de = |b: &[f64]| im_gradient(&ta, &vers(b, &device, DType::F64), &tm, 16, ba, bb);
    let (im0, g) = im_de(&b);
    let g = valeurs(g);
    println!("IM = {im0:.6}");
    assert!(im0 > 0.1, "IM trop faible : {im0}");
    let h = 1e-5;
    let mut pire: f64 = 0.0;
    let mut vus = 0;
    for p in aleatoire(400, 4) {
        let i = ((p.abs() * n as f64) as usize).min(n - 1);
        if masque[i] < 0.5 || g[i].abs() < 1e-7 {
            continue;
        }
        let (mut plus, mut moins) = (b.clone(), b.clone());
        plus[i] += h;
        moins[i] -= h;
        let fd = (im_de(&plus).0 - im_de(&moins).0) / (2.0 * h);
        let e = (g[i] - fd).abs() / fd.abs();
        pire = pire.max(e);
        vus += 1;
        if vus == 12 {
            break;
        }
    }
    println!("{vus} voxels, écart relatif maximal {pire:.2e}");
    assert!(vus >= 8 && pire <= 1e-4, "{vus} voxels, écart {pire:.2e}");
}

/// Fantôme continu à deux contrastes, évalué en x (mm, repère de la référence) : une tête ellipsoïdale, deux
/// « tissus » et une cavité ; le contraste 2 inverse l'ordre des intensités de deux tissus et pas des autres.
fn fantome(x: [f64; 3], contraste: usize) -> f64 {
    let doux = |d: f64| 1.0 / (1.0 + (-(1.0 - d) * 12.0).exp()); // ≈ 1 dedans, ≈ 0 dehors
    let ell = |c: [f64; 3], r: [f64; 3]| {
        let d: f64 = (0..3).map(|k| ((x[k] - c[k]) / r[k]).powi(2)).sum::<f64>().sqrt();
        doux(d)
    };
    let tete = ell([0.0, 0.0, 0.0], [44.0, 36.0, 50.0]);
    let t1 = ell([10.0, -6.0, 8.0], [14.0, 10.0, 18.0]);
    let t2 = ell([-14.0, 8.0, -10.0], [10.0, 12.0, 9.0]);
    let cav = ell([4.0, 14.0, -20.0], [6.0, 6.0, 10.0]);
    let [fond, a, b, c] = if contraste == 0 {
        [0.5, 1.0, 0.2, 0.0]
    } else {
        [0.6, 0.15, 1.0, 0.9]
    };
    tete * (fond + (a - fond) * t1 + (b - fond) * t2 + (c - fond) * cav)
}

fn grille_vers_volume(dims: [usize; 3], f: impl Fn([f64; 3]) -> f64) -> Array3<f32> {
    Array3::from_shape_fn((dims[0], dims[1], dims[2]), |(i, j, k)| {
        let x = [i, j, k]
            .iter()
            .zip(dims)
            .map(|(&i, n)| (i as f64 - (n / 2) as f64) * PAS)
            .collect::<Vec<_>>();
        f([x[0], x[1], x[2]]) as f32
    })
}

type M3 = [[f64; 3]; 3];

fn appliquer(m: &M3, t: &[f64; 3], x: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| m[i][j] * x[j]).sum::<f64>() + t[i])
}

/// Transformation vraie : x_ref = R S x_mobile + t.
fn vraie() -> (M3, [f64; 3], [f64; 3]) {
    let deg = std::f64::consts::PI / 180.0;
    let (r, _) = rotation(&[5.0 * deg, -3.0 * deg, 2.0 * deg]);
    let s = [1.03, 0.98, 1.0];
    let m: M3 = std::array::from_fn(|i| std::array::from_fn(|j| r[i][j] * s[j]));
    (m, [5.0, -3.0, 2.0], [5.0, -3.0, 2.0])
}

fn volumes() -> (Array3<f32>, Array3<f32>) {
    let dims = [56, 48, 60];
    let (m, t, _) = vraie();
    let reference = grille_vers_volume(dims, |x| fantome(x, 0));
    let mobile = grille_vers_volume(dims, |x| fantome(appliquer(&m, &t, x), 1));
    (reference, mobile)
}

#[test]
fn gradient_du_recalage_contre_differences_finies_f32() {
    let device = Device::flex();
    let (reference, mobile) = volumes();
    let palier = Palier::nouveau(&reference, &mobile, 4.0, 32, &device);
    // point hors des nœuds
    let (angles, t, log_s) = ([0.031, -0.022, 0.017], [1.37, -0.83, 0.61], [0.011, -0.007, 0.004]);
    let (_, ga, gt, gs) = palier.perte_gradient(&angles, &t, &log_s);
    let perte = |a: [f64; 3], t: [f64; 3], s: [f64; 3]| palier.perte_gradient(&a, &t, &s).0;
    let mut lignes = Vec::new();
    for k in 0..3 {
        let d = |h: f64, f: &dyn Fn(f64) -> f64| (f(h) - f(-h)) / (2.0 * h);
        let fa = d(2e-3, &|h| {
            let mut a = angles;
            a[k] += h;
            perte(a, t, log_s)
        });
        let ft = d(5e-2, &|h| {
            let mut x = t;
            x[k] += h;
            perte(angles, x, log_s)
        });
        let fs = d(2e-3, &|h| {
            let mut s = log_s;
            s[k] += h;
            perte(angles, t, s)
        });
        lignes.push((ga[k], fa, gt[k], ft, gs[k], fs));
    }
    let norme = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let ecart = |an: Vec<f64>, fd: Vec<f64>| {
        let d: Vec<f64> = an.iter().zip(&fd).map(|(a, b)| a - b).collect();
        norme(&d) / norme(&fd)
    };
    let ea = ecart(
        lignes.iter().map(|l| l.0).collect(),
        lignes.iter().map(|l| l.1).collect(),
    );
    let et = ecart(
        lignes.iter().map(|l| l.2).collect(),
        lignes.iter().map(|l| l.3).collect(),
    );
    let es = ecart(
        lignes.iter().map(|l| l.4).collect(),
        lignes.iter().map(|l| l.5).collect(),
    );
    println!("{lignes:?}");
    println!("écarts relatifs : angles {ea:.2e}, translation {et:.2e}, échelles {es:.2e}");
    // f32 et interpolation trilinéaire (dérivée constante par morceaux) : les différences finies ne sont pas exactes
    assert!(ea <= 2e-2 && et <= 2e-2 && es <= 2e-2, "{ea:.2e} {et:.2e} {es:.2e}");
}

#[test]
fn recalage_retrouve_une_transformation_connue() {
    let device = Device::flex();
    let (reference, mobile) = volumes();
    let r = recaler_contrastes(&reference, &mobile, &ReglagesContrastes::default(), &device);
    let (m, t, _) = vraie();
    // déplacement RMS dans l'objet (x_ref prédit − x_ref vrai) pour les voxels de la tête du mobile
    let dims = mobile.dim();
    let (mut s, mut n) = (0.0, 0.0);
    for ((i, j, k), &v) in mobile.indexed_iter() {
        if v < 0.2 {
            continue;
        }
        let x = [
            (i as f64 - (dims.0 / 2) as f64) * PAS,
            (j as f64 - (dims.1 / 2) as f64) * PAS,
            (k as f64 - (dims.2 / 2) as f64) * PAS,
        ];
        let (a, b) = (appliquer(&r.m, &r.t, x), appliquer(&m, &t, x));
        s += (0..3).map(|q| (a[q] - b[q]).powi(2)).sum::<f64>();
        n += 1.0;
    }
    let rms = (s / n).sqrt();
    println!(
        "IM {:.4} → {:.4} ; angles {:?}°, échelles {:?}, t {:?} ; déplacement RMS {rms:.3} mm",
        r.im_depart, r.im, r.angles_deg, r.echelles, r.t
    );
    let ecart_angles = [5.0 - r.angles_deg[0], -3.0 - r.angles_deg[1], 2.0 - r.angles_deg[2]];
    assert!(rms <= 0.5, "déplacement RMS {rms:.3} mm");
    assert!(ecart_angles.iter().all(|e| e.abs() <= 0.5), "angles {:?}", r.angles_deg);
}
