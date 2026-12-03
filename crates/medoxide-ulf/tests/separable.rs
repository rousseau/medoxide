//! Flou gaussien et interpolation séparables (docs/ULF.md, G3) contre des versions naïves en `f64` : convolution
//! directe tronquée (bords à zéro) et interpolation trilinéaire point par point (bords répétés). Grilles paires et
//! impaires ; σ non entiers et nuls. Seuils : ≤ 1e-12 en `f64`, ≤ 1e-6 en `f32` (CPU).

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::separable::{flou, interpoler};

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

fn ecart(a: &[f64], r: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(r).map(|(x, y)| (x - y).powi(2)).sum();
    let den: f64 = r.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

fn flou_naif(v: &[f64], d: [usize; 3], sigma: [f64; 3]) -> Vec<f64> {
    let mut v = v.to_vec();
    for a in 0..3 {
        if sigma[a] <= 0.0 {
            continue;
        }
        let r = ((3.0 * sigma[a]).round_ties_even() as i64).max(1);
        let k: Vec<f64> = (-r..=r).map(|t| (-0.5 * (t as f64 / sigma[a]).powi(2)).exp()).collect();
        let s: f64 = k.iter().sum();
        let mut out = vec![0.0; v.len()];
        for i0 in 0..d[0] {
            for i1 in 0..d[1] {
                for i2 in 0..d[2] {
                    let i = [i0, i1, i2];
                    let mut acc = 0.0;
                    for t in -r..=r {
                        let mut j = i.map(|x| x as i64);
                        j[a] += t;
                        if (0..d[a] as i64).contains(&j[a]) {
                            acc += k[(t + r) as usize] / s
                                * v[(j[0] as usize * d[1] + j[1] as usize) * d[2] + j[2] as usize];
                        }
                    }
                    out[(i0 * d[1] + i1) * d[2] + i2] = acc;
                }
            }
        }
        v = out;
    }
    v
}

fn interp_naif(v: &[f64], dl: [usize; 3], dh: [usize; 3]) -> Vec<f64> {
    let mut out = vec![0.0; dh.iter().product()];
    for j0 in 0..dh[0] {
        for j1 in 0..dh[1] {
            for j2 in 0..dh[2] {
                let j = [j0, j1, j2];
                let p: [f64; 3] = std::array::from_fn(|a| {
                    ((j[a] as f64 - (dh[a] / 2) as f64) * (dl[a] as f64 / dh[a] as f64) + (dl[a] / 2) as f64)
                        .clamp(0.0, (dl[a] - 1) as f64)
                });
                let mut acc = 0.0;
                for coin in 0..8 {
                    let c = [(coin >> 2) & 1, (coin >> 1) & 1, coin & 1];
                    let mut w = 1.0;
                    let mut k = [0usize; 3];
                    for a in 0..3 {
                        let f = p[a].floor();
                        let i = f as usize + c[a];
                        w *= if c[a] == 1 { p[a] - f } else { 1.0 - (p[a] - f) };
                        k[a] = i.min(dl[a] - 1);
                    }
                    acc += w * v[(k[0] * dl[1] + k[1]) * dl[2] + k[2]];
                }
                out[(j0 * dh[1] + j1) * dh[2] + j2] = acc;
            }
        }
    }
    out
}

fn verifier(dtype: DType, seuil: f64) {
    let device = Device::flex();
    for (d, sigma) in [([9, 8, 7], [2.0, 1.5652, 0.0]), ([12, 11, 6], [4.0, 0.4, 1.2])] {
        let v = aleatoire(d.iter().product(), 1);
        let t = Tensor::<3>::from_data(TensorData::new(v.clone(), d), (&device, dtype));
        let e = ecart(&en_f64(&flou(t, sigma)), &flou_naif(&v, d, sigma));
        println!("{dtype:?} flou {d:?} σ {sigma:?} : {e:.2e}");
        assert!(e <= seuil, "flou {d:?} : {e:.2e}");
    }
    for (dl, dh) in [([5, 4, 3], [10, 8, 9]), ([6, 5, 4], [12, 10, 11])] {
        let v = aleatoire(dl.iter().product(), 2);
        let t = Tensor::<3>::from_data(TensorData::new(v.clone(), dl), (&device, dtype));
        let e = ecart(&en_f64(&interpoler(t, dh)), &interp_naif(&v, dl, dh));
        println!("{dtype:?} interpolation {dl:?} → {dh:?} : {e:.2e}");
        assert!(e <= seuil, "interpolation {dl:?} : {e:.2e}");
    }
}

#[test]
fn comme_les_versions_naives_f64() {
    verifier(DType::F64, 1e-12);
}

#[test]
fn comme_les_versions_naives_f32() {
    verifier(DType::F32, 1e-6);
}
