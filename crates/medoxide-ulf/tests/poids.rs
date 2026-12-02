//! Pondération K = F W² Fᴴ (docs/ULF.md, G3) sur petites grilles : identité pour W = 1, auto-adjointe (produit scalaire
//! rapporté à ‖K k‖ ‖k'‖), égale à la somme directe en `f64` ; poids de zone : 1 dans la zone, plancher hors d'elle,
//! rampe entre les deux. Seuils : ≤ 1e-12 en `f64`, ≤ 1e-6 en `f32` (CPU).

use std::f64::consts::TAU;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::operateur::Complexe;
use medoxide_ulf::poids::{poids_zone, PonderationK};
use medoxide_ulf::reechantillonnage::Recalage;

fn aleatoire(n: usize, graine: u64) -> Vec<f64> {
    let mut e = graine;
    (0..n)
        .map(|_| {
            e = e.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((e >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn en_f64(t: &Tensor<3>) -> Vec<f64> {
    t.clone()
        .try_into_data_dtype(DType::F64)
        .unwrap()
        .try_to_vec::<f64>()
        .unwrap()
}

/// K k par sommes directes : Fᴴ, produit par W², F (TF 3D centrée unitaire écrite terme à terme).
fn k_naif(re: &[f64], im: &[f64], w: &[f64], d: [usize; 3]) -> (Vec<f64>, Vec<f64>) {
    let tf = |re: &[f64], im: &[f64], signe: f64| -> (Vec<f64>, Vec<f64>) {
        let n = d.iter().product::<usize>();
        let (mut ore, mut oim) = (vec![0.0; n], vec![0.0; n]);
        let norme = 1.0 / (n as f64).sqrt();
        for k in 0..n {
            let kk = [k / (d[1] * d[2]), (k / d[2]) % d[1], k % d[2]];
            for x in 0..n {
                let xx = [x / (d[1] * d[2]), (x / d[2]) % d[1], x % d[2]];
                let ph: f64 = (0..3)
                    .map(|a| {
                        let h = (d[a] / 2) as f64;
                        signe * TAU * (kk[a] as f64 - h) * (xx[a] as f64 - h) / d[a] as f64
                    })
                    .sum();
                let (c, s) = (ph.cos(), ph.sin());
                ore[k] += (re[x] * c - im[x] * s) * norme;
                oim[k] += (re[x] * s + im[x] * c) * norme;
            }
        }
        (ore, oim)
    };
    let (ire, iim) = tf(re, im, 1.0);
    let ire: Vec<f64> = ire.iter().zip(w).map(|(v, w)| v * w * w).collect();
    let iim: Vec<f64> = iim.iter().zip(w).map(|(v, w)| v * w * w).collect();
    tf(&ire, &iim, -1.0)
}

fn verifier(dtype: DType, seuil: f64) {
    let device = Device::flex();
    for d in [[5, 4, 3], [6, 5, 4]] {
        let n = d.iter().product::<usize>();
        let w: Vec<f64> = aleatoire(n, 1).iter().map(|v| 0.1 + 0.9 * v.abs()).collect();
        let t = |v: &[f64]| Tensor::<3>::from_data(TensorData::new(v.to_vec(), d), (&device, dtype));
        let (re, im, re2, im2) = (aleatoire(n, 2), aleatoire(n, 3), aleatoire(n, 4), aleatoire(n, 5));
        let k = PonderationK::new(&w, d, &device, dtype);
        let kk = k.appliquer(&Complexe::new(t(&re), t(&im)));
        let (kre, kim) = (en_f64(&kk.re), en_f64(&kk.im));
        let (nre, nim) = k_naif(&re, &im, &w, d);
        let num: f64 = kre
            .iter()
            .zip(&nre)
            .chain(kim.iter().zip(&nim))
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let den: f64 = nre.iter().chain(&nim).map(|b| b * b).sum();
        let e_naif = (num / den).sqrt();
        let kk2 = k.appliquer(&Complexe::new(t(&re2), t(&im2)));
        let ps = |a: &[f64], b: &[f64], c: &[f64], e: &[f64]| -> f64 {
            a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>() + c.iter().zip(e).map(|(x, y)| x * y).sum::<f64>()
        };
        let gauche = ps(&kre, &re2, &kim, &im2);
        let droite = ps(&re, &en_f64(&kk2.re), &im, &en_f64(&kk2.im));
        let norme = |a: &[f64], b: &[f64]| ps(a, a, b, b).sqrt();
        let e_ps = (gauche - droite).abs() / (norme(&kre, &kim) * norme(&re2, &im2));
        let un = PonderationK::new(&vec![1.0; n], d, &device, dtype).appliquer(&Complexe::new(t(&re), t(&im)));
        let e_id = en_f64(&un.re)
            .iter()
            .zip(&re)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        println!("{dtype:?} {d:?} : somme directe {e_naif:.2e}, produit scalaire {e_ps:.2e}, identité {e_id:.2e}");
        assert!(e_naif <= seuil && e_ps <= seuil && e_id <= seuil * 10.0, "{d:?}");
    }
}

#[test]
fn ponderation_f64() {
    verifier(DType::F64, 1e-12);
}

#[test]
fn ponderation_f32() {
    verifier(DType::F32, 1e-6);
}

/// Recalage identité : x = (i2 − N₂/2) · pas₂ ; W = 1 au centre, plancher loin, rampe autour de x = 40 et 200.
#[test]
fn poids_de_zone() {
    let rec = Recalage {
        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: [0.0; 3],
        deformation: Vec::new(),
    };
    let w = poids_zone(&rec, [1, 1, 231], [1.0, 1.0, 1.0], 0.1);
    // indice i2 ↔ x = i2 − 115 + 115 = i2
    assert!((w[115] - 1.0).abs() < 1e-15);
    assert!((w[10] - 0.1).abs() < 1e-15 && (w[220] - 0.1).abs() < 1e-15);
    assert!((w[40] - (0.1 + 0.9 * 0.5)).abs() < 1e-12, "{}", w[40]);
    assert!((w[200] - (0.1 + 0.9 * 0.5)).abs() < 1e-12, "{}", w[200]);
}
