//! R_p (docs/ULF.md, étape 2, G2) sur petites grilles synthétiques, avant la comparaison aux cas de fmi :
//! - contre une mise en œuvre naïve en `f64` (boucles, chaque coin vérifié dans le volume), avec rotation, déformation
//!   de lecture et repliement ;
//! - test du produit scalaire ⟨R u, v⟩ = ⟨u, Rᵀ v⟩, écart rapporté à ‖R u‖ ‖v‖ ;
//! - identité exacte.
//!
//! Seuils (écarts relatifs L2) : ≤ 1e-12 en `f64` (CPU), ≤ 1e-5 en `f32` (CPU ; wgpu si `MEDOXIDE_ULF_GPU` ; CUDA si
//! `MEDOXIDE_ULF_CUDA` avec la feature `cuda`).

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::reechantillonnage::{exposants_deformation, Recalage, Reechantillonneur};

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

fn ecart(a: &[f64], r: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(r).map(|(x, y)| (x - y).powi(2)).sum();
    let den: f64 = r.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

/// Rotation de quelques degrés autour de chaque axe, axes 1 et 2 échangés (permutation signée), échelle de lecture.
fn recalage_test(deformation: bool) -> Recalage {
    let (a, b, c) = (0.07f64, -0.05f64, 0.11f64);
    let r0 = [[1.0, 0.0, 0.0], [0.0, a.cos(), -a.sin()], [0.0, a.sin(), a.cos()]];
    let r1 = [[b.cos(), 0.0, b.sin()], [0.0, 1.0, 0.0], [-b.sin(), 0.0, b.cos()]];
    let r2 = [[c.cos(), -c.sin(), 0.0], [c.sin(), c.cos(), 0.0], [0.0, 0.0, 1.0]];
    let p = [[1.03, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]];
    let mul = |x: [[f64; 3]; 3], y: [[f64; 3]; 3]| -> [[f64; 3]; 3] {
        std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| x[i][k] * y[k][j]).sum()))
    };
    let n = exposants_deformation().len();
    Recalage {
        m: mul(mul(mul(r2, r1), r0), p),
        t: [0.6, -1.3, 0.4],
        deformation: if deformation {
            aleatoire(n, 9).iter().map(|v| 0.8 * v).collect()
        } else {
            Vec::new()
        },
    }
}

/// R_p naïf en `f64`.
fn naif(
    rec: &Recalage,
    u: &[f64],
    dims_ref: [usize; 3],
    dims_fov: [usize; 3],
    repli: Option<(usize, usize)>,
) -> Vec<f64> {
    let mut dims_nat = dims_fov;
    if let Some((axe, n)) = repli {
        dims_nat[axe] = n;
    }
    let mut out = vec![0.0; dims_fov.iter().product()];
    for i0 in 0..dims_nat[0] {
        for i1 in 0..dims_nat[1] {
            for i2 in 0..dims_nat[2] {
                let i = [i0, i1, i2];
                let g: [f64; 3] = std::array::from_fn(|a| i[a] as f64 - (dims_nat[a] / 2) as f64);
                let x = rec.vers_reference(g);
                let q: [f64; 3] = std::array::from_fn(|a| x[a] + (dims_ref[a] / 2) as f64);
                let mut val = 0.0;
                for coin in 0..8 {
                    let d = [(coin >> 2) & 1, (coin >> 1) & 1, coin & 1];
                    let mut w = 1.0;
                    let mut k = [0i64; 3];
                    for a in 0..3 {
                        let f = q[a].floor();
                        k[a] = f as i64 + d[a] as i64;
                        w *= if d[a] == 1 { q[a] - f } else { 1.0 - (q[a] - f) };
                    }
                    if (0..3).all(|a| (0..dims_ref[a] as i64).contains(&k[a])) {
                        val += w * u[(k[0] as usize * dims_ref[1] + k[1] as usize) * dims_ref[2] + k[2] as usize];
                    }
                }
                let mut j = i.map(|v| v as i64);
                if let Some((axe, n_ext)) = repli {
                    let n = dims_fov[axe] as i64;
                    j[axe] = (j[axe] - (n_ext / 2) as i64 + n / 2).rem_euclid(n);
                }
                out[(j[0] as usize * dims_fov[1] + j[1] as usize) * dims_fov[2] + j[2] as usize] += val;
            }
        }
    }
    out
}

/// (référence, natif, repliement, déformation) des cas testés : grilles paires et impaires, avec et sans repliement.
/// (dimensions de la référence, dimensions natives, repliement (axe, n_ext), déformation).
type Cas = ([usize; 3], [usize; 3], Option<(usize, usize)>, bool);

fn cas() -> Vec<Cas> {
    vec![
        ([10, 9, 12], [10, 9, 9], None, false),
        ([10, 9, 12], [10, 9, 9], None, true),
        ([11, 10, 15], [11, 10, 10], Some((2, 15)), true),
        ([12, 12, 16], [12, 12, 12], Some((1, 17)), true),
    ]
}

fn verifier(nom: &str, device: &Device, dtype: DType, seuil: f64) {
    for (dims_ref, dims_fov, repli, def) in cas() {
        let rec = recalage_test(def);
        let r = Reechantillonneur::new(&rec, dims_ref, dims_fov, repli, device, dtype);
        let n_ref = dims_ref.iter().product::<usize>();
        let n_fov = dims_fov.iter().product::<usize>();
        let (u, v) = (aleatoire(n_ref, 1), aleatoire(n_fov, 2));
        let ru = en_f64(&r.direct(&vers(&u, dims_ref, device, dtype)));
        let rtv = en_f64(&r.adjoint(&vers(&v, dims_fov, device, dtype)));
        let e_direct = ecart(&ru, &naif(&rec, &u, dims_ref, dims_fov, repli));
        let gauche: f64 = ru.iter().zip(&v).map(|(a, b)| a * b).sum();
        let droite: f64 = u.iter().zip(&rtv).map(|(a, b)| a * b).sum();
        // normalisé par ‖R u‖ ‖v‖ (Cauchy-Schwarz) : ⟨R u, v⟩ peut être presque nul pour des vecteurs aléatoires
        let norme = |x: &[f64]| x.iter().map(|a| a * a).sum::<f64>().sqrt();
        let e_ps = (gauche - droite).abs() / (norme(&ru) * norme(&v));
        println!("{nom} {dims_ref:?} → {dims_fov:?} repli {repli:?} déformation {def} : direct {e_direct:.2e}, produit scalaire {e_ps:.2e}");
        assert!(
            e_direct <= seuil && e_ps <= seuil,
            "{nom} {dims_ref:?} {repli:?} : {e_direct:.2e} {e_ps:.2e}"
        );
    }
}

#[test]
fn comme_la_version_naive_f64() {
    verifier("f64 cpu", &Device::flex(), DType::F64, 1e-12);
}

#[test]
fn comme_la_version_naive_f32() {
    verifier("f32 cpu", &Device::flex(), DType::F32, 1e-5);
}

#[test]
fn comme_la_version_naive_f32_gpu() {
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

/// M = I, t = 0, mêmes grilles : R_p est l'identité, au bit près.
#[test]
fn identite_exacte() {
    let device = Device::flex();
    let dims = [6, 5, 7];
    let rec = Recalage {
        m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        t: [0.0; 3],
        deformation: Vec::new(),
    };
    let r = Reechantillonneur::new(&rec, dims, dims, None, &device, DType::F64);
    let u = aleatoire(dims.iter().product(), 3);
    assert_eq!(en_f64(&r.direct(&vers(&u, dims, &device, DType::F64))), u);
    assert_eq!(en_f64(&r.adjoint(&vers(&u, dims, &device, DType::F64))), u);
}

/// Le recalage inverse ramène chaque point à lui-même (sans déformation).
#[test]
fn recalage_inverse_aller_retour() {
    let r = recalage_test(false);
    let ri = medoxide_ulf::initialisation::recalage_inverse(&r);
    for g in [[1.0, -2.0, 3.5], [-40.0, 12.0, 7.0], [0.0, 0.0, 0.0]] {
        let x = ri.vers_reference(r.vers_reference(g));
        assert!((0..3).all(|a| (x[a] - g[a]).abs() < 1e-12), "{g:?} → {x:?}");
    }
}
