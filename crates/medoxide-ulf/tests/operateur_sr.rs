//! A_{p,a} (docs/ULF.md, étape 2, G2) sur petites grilles synthétiques, avant la comparaison aux cas de fmi :
//! - contre la somme directe en `f64` (phases, sensibilités, DFT centrée restreinte, masque, facteur S) ;
//! - test du produit scalaire ⟨A u, y⟩ = ⟨u, Aᴴ y⟩ (parties réelles, deux acquisitions), écart rapporté à ‖A u‖ ‖y‖.
//!
//! Grilles paires et impaires, en un paquet et en paquets de 3 échantillons (dernier paquet incomplet). Seuils (écarts
//! relatifs L2) : ≤ 1e-12 en `f64` (CPU), ≤ 1e-5 en `f32` (CPU ; wgpu si `MEDOXIDE_ULF_GPU` ; CUDA si `MEDOXIDE_ULF_CUDA`
//! avec la feature `cuda`).

use std::f64::consts::TAU;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::operateur::Complexe;
use medoxide_ulf::operateur_sr::OperateurSr;

fn aleatoire(n: usize, graine: u64) -> Vec<f64> {
    let mut e = graine;
    (0..n)
        .map(|_| {
            e = e.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((e >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn vers(v: &[f64], dims: [usize; 3], device: &Device, dtype: DType) -> Tensor<3> {
    Tensor::from_data(TensorData::new(v.to_vec(), dims), (device, dtype))
}

fn en_f64(t: &Tensor<3>) -> Vec<f64> {
    t.clone()
        .try_into_data_dtype(DType::F64)
        .unwrap()
        .try_to_vec::<f64>()
        .unwrap()
}

type C = (Vec<f64>, Vec<f64>);

fn ecart(a: &C, r: &C) -> f64 {
    let num: f64 =
        a.0.iter()
            .zip(&r.0)
            .chain(a.1.iter().zip(&r.1))
            .map(|(x, y)| (x - y).powi(2))
            .sum();
    let den: f64 = r.0.iter().chain(&r.1).map(|y| y * y).sum();
    (num / den).sqrt()
}

/// Élément (k, x) de la DFT centrée unitaire de taille n, k et x indices de la grille complète.
fn dft(n: usize, k: usize, x: usize) -> (f64, f64) {
    let h = (n / 2) as f64;
    let a = -TAU * (k as f64 - h) * (x as f64 - h) / n as f64;
    let s = 1.0 / (n as f64).sqrt();
    (a.cos() * s, a.sin() * s)
}

struct Donnees {
    hr: [usize; 3],
    br: [usize; 3],
    temps: Vec<f64>,
    b0: Vec<f64>,
    acq: Vec<f64>,
    c: [C; 2],
}

fn donnees(hr: [usize; 3], br: [usize; 3]) -> Donnees {
    let n = hr.iter().product::<usize>();
    let c = |g: u64| -> C {
        let (re, im) = (aleatoire(n, g), aleatoire(n, g + 1));
        (
            re.iter().map(|v| 0.8 + 0.2 * v).collect(),
            im.iter().map(|v| 0.3 * v).collect(),
        )
    };
    Donnees {
        hr,
        br,
        temps: (0..br[0]).map(|i| -3.6e-3 + 6.25e-5 * 7.0 * i as f64).collect(),
        b0: aleatoire(n, 7).iter().map(|v| 150.0 * v).collect(),
        acq: aleatoire(br.iter().product(), 8)
            .iter()
            .map(|v| (v.abs() > 0.2) as u8 as f64 * (0.5 + 0.5 * v.abs()))
            .collect(),
        c: [c(10), c(20)],
    }
}

/// Somme directe en `f64` : y_a[i, ky, kz].
fn naif(d: &Donnees, u: &C) -> [C; 2] {
    let [nx, ny, nz] = d.hr;
    let [lx, ly, lz] = d.br;
    let debut = [nx / 2 - lx / 2, ny / 2 - ly / 2, nz / 2 - lz / 2];
    let s = ((lx * ly * lz) as f64 / (nx * ny * nz) as f64).sqrt();
    [(0usize, 1.0f64), (1, -1.0)].map(|(a, signe)| {
        let mut out = (vec![0.0; lx * ly * lz], vec![0.0; lx * ly * lz]);
        for i in 0..lx {
            for ky in 0..ly {
                for kz in 0..lz {
                    let (mut re, mut im) = (0.0, 0.0);
                    for x in 0..nx {
                        for y in 0..ny {
                            for z in 0..nz {
                                let p = (x * ny + y) * nz + z;
                                let (cr, ci) = (d.c[a].0[p], d.c[a].1[p]);
                                let (vr, vi) = (u.0[p] * cr - u.1[p] * ci, u.0[p] * ci + u.1[p] * cr);
                                let th = -signe * TAU * d.b0[p] * d.temps[i];
                                let (er, ei) = (th.cos(), th.sin());
                                let (dx, dy, dz) = (
                                    dft(nx, debut[0] + i, x),
                                    dft(ny, debut[1] + ky, y),
                                    dft(nz, debut[2] + kz, z),
                                );
                                let mut w = (er, ei);
                                for f in [dx, dy, dz] {
                                    w = (w.0 * f.0 - w.1 * f.1, w.0 * f.1 + w.1 * f.0);
                                }
                                re += vr * w.0 - vi * w.1;
                                im += vr * w.1 + vi * w.0;
                            }
                        }
                    }
                    let q = (i * ly + ky) * lz + kz;
                    out.0[q] = re * s * d.acq[q];
                    out.1[q] = im * s * d.acq[q];
                }
            }
        }
        out
    })
}

fn verifier(nom: &str, device: &Device, dtype: DType, seuil: f64) {
    for (hr, br) in [([8, 7, 9], [4, 3, 5]), ([10, 8, 6], [7, 4, 3])] {
        let d = donnees(hr, br);
        let n_hr = hr.iter().product::<usize>();
        let n_br = br.iter().product::<usize>();
        let cpx = |c: &C, dims| Complexe::new(vers(&c.0, dims, device, dtype), vers(&c.1, dims, device, dtype));
        let u: C = (aleatoire(n_hr, 1), aleatoire(n_hr, 2));
        let y: [C; 2] = [
            (aleatoire(n_br, 3), aleatoire(n_br, 4)),
            (aleatoire(n_br, 5), aleatoire(n_br, 6)),
        ];
        let attendu = naif(&d, &u);
        for paquet in [None, Some(3)] {
            let op = OperateurSr::new(
                hr,
                &d.temps,
                vers(&d.b0, hr, device, dtype),
                vers(&d.acq, br, device, dtype),
                device,
                dtype,
            )
            .avec_sensibilites(cpx(&d.c[0], hr), cpx(&d.c[1], hr));
            let op = match paquet {
                Some(p) => op.avec_paquet(p),
                None => op,
            };
            let au = op.direct(&cpx(&u, hr));
            let au: [C; 2] = au.map(|z| (en_f64(&z.re), en_f64(&z.im)));
            let ahy = op.adjoint(&[cpx(&y[0], br), cpx(&y[1], br)]);
            let ahy: C = (en_f64(&ahy.re), en_f64(&ahy.im));
            let e_direct = ecart(&au[0], &attendu[0]).max(ecart(&au[1], &attendu[1]));
            // Re⟨A u, y⟩ = Re⟨u, Aᴴ y⟩
            let ps = |a: &C, b: &C| -> f64 {
                a.0.iter()
                    .zip(&b.0)
                    .chain(a.1.iter().zip(&b.1))
                    .map(|(x, z)| x * z)
                    .sum()
            };
            let norme = |a: &C| ps(a, a).sqrt();
            let gauche = ps(&au[0], &y[0]) + ps(&au[1], &y[1]);
            let droite = ps(&u, &ahy);
            let na = (norme(&au[0]).powi(2) + norme(&au[1]).powi(2)).sqrt();
            let ny_ = (norme(&y[0]).powi(2) + norme(&y[1]).powi(2)).sqrt();
            let e_ps = (gauche - droite).abs() / (na * ny_);
            println!("{nom} {hr:?} → {br:?} paquet {paquet:?} : direct {e_direct:.2e}, produit scalaire {e_ps:.2e}");
            assert!(
                e_direct <= seuil && e_ps <= seuil,
                "{nom} {hr:?} {paquet:?} : {e_direct:.2e} {e_ps:.2e}"
            );
        }
    }
}

#[test]
fn comme_la_somme_directe_f64() {
    verifier("f64 cpu", &Device::flex(), DType::F64, 1e-12);
}

#[test]
fn comme_la_somme_directe_f32() {
    verifier("f32 cpu", &Device::flex(), DType::F32, 1e-5);
}

#[test]
fn comme_la_somme_directe_f32_gpu() {
    if std::env::var("MEDOXIDE_ULF_GPU").is_ok() {
        verifier(
            "f32 wgpu",
            &Device::wgpu(burn::tensor::DeviceKind::DefaultDevice),
            DType::F32,
            1e-5,
        );
    }
    #[cfg(feature = "cuda")]
    if std::env::var("MEDOXIDE_ULF_CUDA").is_ok() {
        verifier("f32 cuda", &Device::cuda(0), DType::F32, 1e-5);
    }
}

/// Critère 1 de J1 (docs/ULF.md, section J) : gradient de l'attache par rapport au champ de chaque acquisition, contre
/// les différences finies centrées en `f64`, champs reg et inv différents, sensibilités et paquets incomplets. Pour
/// L = Σ_a ‖A_a(b0_a) u − d_a‖², g_a = 2 (A_a u − d_a) ; écart relatif ≤ 1e-4 sur des voxels tirés au hasard.
#[test]
fn gradient_b0_contre_differences_finies_f64() {
    let device = Device::flex();
    let dtype = DType::F64;
    let (hr, br) = ([8, 7, 9], [5, 3, 5]);
    let d = donnees(hr, br);
    let n_hr = hr.iter().product::<usize>();
    let n_br = br.iter().product::<usize>();
    let cpx = |c: &C, dims| Complexe::new(vers(&c.0, dims, &device, dtype), vers(&c.1, dims, &device, dtype));
    let u = cpx(&(aleatoire(n_hr, 1), aleatoire(n_hr, 2)), hr);
    let mesures = [
        cpx(&(aleatoire(n_br, 3), aleatoire(n_br, 4)), br),
        cpx(&(aleatoire(n_br, 5), aleatoire(n_br, 6)), br),
    ];
    let b_inv: Vec<f64> = aleatoire(n_hr, 9).iter().map(|v| 120.0 * v).collect();
    let operateur = |b: &[Vec<f64>; 2]| {
        OperateurSr::new(
            hr,
            &d.temps,
            vers(&b[0], hr, &device, dtype),
            vers(&d.acq, br, &device, dtype),
            &device,
            dtype,
        )
        .avec_b0_par_acquisition(vers(&b[0], hr, &device, dtype), vers(&b[1], hr, &device, dtype))
        .avec_sensibilites(cpx(&d.c[0], hr), cpx(&d.c[1], hr))
        .avec_paquet(2)
    };
    let perte = |b: &[Vec<f64>; 2]| -> f64 {
        let y = operateur(b).direct(&u);
        (0..2)
            .map(|a| {
                let r = y[a].sub(&mesures[a]);
                en_f64(&r.norme2()).iter().sum::<f64>()
            })
            .sum()
    };
    let b = [d.b0.clone(), b_inv];
    let op = operateur(&b);
    let y = op.direct(&u);
    let g = [0, 1].map(|a| {
        let r = y[a].sub(&mesures[a]);
        Complexe::new(r.re * 2.0, r.im * 2.0)
    });
    let grad = op.gradient_b0(&u, &g).map(|t| en_f64(&t));
    let h = 1e-3; // Hz
    let mut pire: f64 = 0.0;
    for (j, p) in aleatoire(12, 31).iter().enumerate() {
        let voxel = ((p.abs() * n_hr as f64) as usize).min(n_hr - 1);
        let a = j % 2;
        let mut plus = b.clone();
        plus[a][voxel] += h;
        let mut moins = b.clone();
        moins[a][voxel] -= h;
        let fd = (perte(&plus) - perte(&moins)) / (2.0 * h);
        let e = (grad[a][voxel] - fd).abs() / fd.abs().max(1e-12);
        println!(
            "acquisition {a}, voxel {voxel} : analytique {:.6e}, différences finies {fd:.6e}, écart {e:.1e}",
            grad[a][voxel]
        );
        pire = pire.max(e);
    }
    assert!(pire <= 1e-4, "écart relatif {pire:.2e}");
}
