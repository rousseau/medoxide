//! Critères G2.1 à G2.3 de l'étape 2 (docs/ULF.md) sur les cas de fmi écrits par `scripts/cas_sr.py` (un fichier par
//! sujet, trois plans chacun), dossier donné par `MEDOXIDE_ULF_SR_CAS` (test ignoré sans lui) :
//! 1. R_p contre `FoldedResampler` : direct et adjoint ≤ 5e-5 (écart relatif L2 ; seuil amendé le 2026-11-30) ;
//!    produit scalaire ≤ 1e-5 ;
//! 2. A_{p,a} contre `SR1mmOperator` (sensibilités initiales de la référence) : direct (entrée : R_p u de fmi) et
//!    adjoint ≤ 1e-5 ; produit scalaire ≤ 1e-5 ;
//! 3. durées d'une application directe et adjointe de R_p et de A_{p,a}, rapportées (après une application à blanc).
//!
//! En `f32` sur CUDA si `MEDOXIDE_ULF_CUDA` (feature `cuda`), sinon sur wgpu si `MEDOXIDE_ULF_GPU`, sinon sur CPU.

use std::path::Path;
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::operateur::Complexe;
use medoxide_ulf::operateur_sr::OperateurSr;
use medoxide_ulf::reechantillonnage::{Recalage, Reechantillonneur};
use ndarray::{Array3, Ix1, Ix2, Ix3};
use rustfft::num_complex::Complex32;

const SEUIL: f64 = 1e-5;
/// Seuil de R_p direct et adjoint, amendé le 2026-11-30 (docs/ULF.md, G2) : 3 fois l'écart CPU–CUDA de la référence.
const SEUIL_R: f64 = 5e-5;

fn dispositif() -> (Device, &'static str) {
    #[cfg(feature = "cuda")]
    if std::env::var("MEDOXIDE_ULF_CUDA").is_ok() {
        return (Device::cuda(0), "cuda");
    }
    if std::env::var("MEDOXIDE_ULF_GPU").is_ok() {
        return (Device::wgpu(burn::tensor::DeviceKind::DefaultDevice), "wgpu");
    }
    (Device::flex(), "cpu")
}

fn reel(f: &hdf5::Group, nom: &str) -> Array3<f32> {
    f.dataset(nom).unwrap().read::<f32, Ix3>().unwrap()
}

fn cplx(f: &hdf5::Group, nom: &str) -> Array3<Complex32> {
    f.dataset(nom).unwrap().read::<Complex32, Ix3>().unwrap()
}

fn tenseur(a: &Array3<f32>, device: &Device) -> Tensor<3> {
    let d = a.dim();
    Tensor::from_data(
        TensorData::new(a.iter().copied().collect::<Vec<_>>(), [d.0, d.1, d.2]),
        (device, DType::F32),
    )
}

fn complexe(a: &Array3<Complex32>, device: &Device) -> Complexe<3> {
    Complexe::new(tenseur(&a.mapv(|z| z.re), device), tenseur(&a.mapv(|z| z.im), device))
}

fn vec_f64(t: &Tensor<3>) -> Vec<f64> {
    t.clone()
        .try_into_data_dtype(DType::F64)
        .unwrap()
        .try_to_vec::<f64>()
        .unwrap()
}

fn ecart_r(a: &Tensor<3>, r: &Array3<f32>) -> f64 {
    let v = vec_f64(a);
    let num: f64 = v.iter().zip(r).map(|(x, y)| (x - *y as f64).powi(2)).sum();
    let den: f64 = r.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den).sqrt()
}

fn ecart_c(a: &Complexe<3>, r: &Array3<Complex32>) -> f64 {
    let (re, im) = (vec_f64(&a.re), vec_f64(&a.im));
    let (mut num, mut den) = (0.0, 0.0);
    for ((x, y), z) in re.iter().zip(&im).zip(r) {
        num += (x - z.re as f64).powi(2) + (y - z.im as f64).powi(2);
        den += (z.re as f64).powi(2) + (z.im as f64).powi(2);
    }
    (num / den).sqrt()
}

fn ps(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Durée (s) de `f`, après une exécution à blanc ; la somme de la sortie, lue sur l'hôte, force le calcul de tout le
/// volume (l'évaluation est paresseuse : lire un seul élément peut n'en calculer qu'une partie).
fn chrono<F: Fn() -> Tensor<3>>(f: F) -> f64 {
    let lire = |t: Tensor<3>| t.sum().into_data();
    lire(f());
    let t0 = Instant::now();
    lire(f());
    t0.elapsed().as_secs_f64()
}

fn verifier_plan(f: &hdf5::File, nom: &str, ext: usize, device: &Device) -> Vec<String> {
    let g = f.group(&format!("plans/{nom}")).unwrap();
    let m = g.dataset("m").unwrap().read::<f32, Ix2>().unwrap();
    let t = g.dataset("t").unwrap().read::<f32, Ix1>().unwrap();
    let deformation: Vec<f64> = match g.dataset("warp") {
        Ok(d) => d.read::<f32, Ix1>().unwrap().iter().map(|&v| v as f64).collect(),
        Err(_) => Vec::new(),
    };
    let rec = Recalage {
        m: std::array::from_fn(|i| std::array::from_fn(|j| m[[i, j]] as f64)),
        t: std::array::from_fn(|i| t[i] as f64),
        deformation,
    };
    let axe: i64 = g.attr("axe_repli").unwrap().read_scalar().unwrap();
    let u_test = reel(f, "u_test");
    let v_test = reel(f, "v_test");
    let dims_ref = [u_test.dim().0, u_test.dim().1, u_test.dim().2];
    let dims_fov = [v_test.dim().0, v_test.dim().1, v_test.dim().2];
    let repli = (axe >= 0).then_some((axe as usize, ext));
    let r = Reechantillonneur::new(&rec, dims_ref, dims_fov, repli, device, DType::F32);
    let (u, v) = (tenseur(&u_test, device), tenseur(&v_test, device));
    let ru = r.direct(&u);
    let rtv = r.adjoint(&v);
    let e_rd = ecart_r(&ru, &reel(&g, "r_direct"));
    let e_ra = ecart_r(&rtv, &reel(&g, "r_adjoint"));
    let (ru64, v64, u64_, rtv64) = (vec_f64(&ru), vec_f64(&v), vec_f64(&u), vec_f64(&rtv));
    let norme = |x: &[f64]| ps(x, x).sqrt();
    let e_rps = (ps(&ru64, &v64) - ps(&u64_, &rtv64)).abs() / (norme(&ru64) * norme(&v64));

    let temps: Vec<f64> = g
        .dataset("temps")
        .unwrap()
        .read::<f32, Ix1>()
        .unwrap()
        .iter()
        .map(|&v| v as f64)
        .collect();
    let op = OperateurSr::new(
        dims_fov,
        &temps,
        tenseur(&reel(&g, "b0_hr"), device),
        tenseur(&reel(&g, "acq"), device),
        device,
        DType::F32,
    )
    .avec_sensibilites(
        complexe(&cplx(&g, "e_reg"), device),
        complexe(&cplx(&g, "e_inv"), device),
    );
    let entree = tenseur(&reel(&g, "r_direct"), device);
    let au = op.direct_reel(&entree);
    let y = [
        complexe(&cplx(f, "y_test_reg"), device),
        complexe(&cplx(f, "y_test_inv"), device),
    ];
    let ahy = op.adjoint(&y);
    let e_ad = ecart_c(&au[0], &cplx(&g, "a_direct_reg")).max(ecart_c(&au[1], &cplx(&g, "a_direct_inv")));
    let e_aa = ecart_c(&ahy, &cplx(&g, "a_adjoint"));
    // Re⟨A x, y⟩ = Re⟨x, Aᴴ y⟩ (x réel : partie réelle de Aᴴ y seulement)
    let gauche: f64 = au
        .iter()
        .zip(&y)
        .map(|(a, b)| ps(&vec_f64(&a.re), &vec_f64(&b.re)) + ps(&vec_f64(&a.im), &vec_f64(&b.im)))
        .sum();
    let x64 = vec_f64(&entree);
    let droite = ps(&x64, &vec_f64(&ahy.re));
    let na: f64 = au
        .iter()
        .map(|a| ps(&vec_f64(&a.re), &vec_f64(&a.re)) + ps(&vec_f64(&a.im), &vec_f64(&a.im)))
        .sum::<f64>()
        .sqrt();
    let ny: f64 = y
        .iter()
        .map(|a| ps(&vec_f64(&a.re), &vec_f64(&a.re)) + ps(&vec_f64(&a.im), &vec_f64(&a.im)))
        .sum::<f64>()
        .sqrt();
    let e_aps = (gauche - droite).abs() / (na * ny);

    let d_rd = chrono(|| r.direct(&u));
    let d_ra = chrono(|| r.adjoint(&v));
    let d_ad = chrono(|| op.direct_reel(&entree)[1].re.clone());
    let d_aa = chrono(|| op.adjoint(&y).re);
    let ligne = format!(
        "{nom} : R direct {e_rd:.2e}, adjoint {e_ra:.2e}, produit scalaire {e_rps:.2e} ; A direct {e_ad:.2e}, adjoint \
         {e_aa:.2e}, produit scalaire {e_aps:.2e} ; durées R {d_rd:.3} s / {d_ra:.3} s, A {d_ad:.3} s / {d_aa:.3} s"
    );
    println!("{ligne}");
    let pire = |l: &[f64]| l.iter().fold(0.0, |m: f64, &v| if v.is_nan() || v > m { v } else { m });
    // NaN compte comme un échec
    if pire(&[e_rd, e_ra]) <= SEUIL_R && pire(&[e_rps, e_ad, e_aa, e_aps]) <= SEUIL {
        Vec::new()
    } else {
        vec![ligne]
    }
}

#[test]
fn comme_fmi_sur_les_cas_de_p1() {
    let Ok(dossier) = std::env::var("MEDOXIDE_ULF_SR_CAS") else {
        eprintln!("MEDOXIDE_ULF_SR_CAS non défini : test ignoré");
        return;
    };
    let (device, nom_disp) = dispositif();
    let mut fichiers: Vec<_> = std::fs::read_dir(&dossier)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "h5"))
        .collect();
    fichiers.sort();
    assert!(!fichiers.is_empty(), "{dossier} : aucun fichier .h5");
    let mut echecs = Vec::new();
    for chemin in &fichiers {
        let f = hdf5::File::open(chemin).unwrap();
        let ext: i64 = f.attr("ext").unwrap().read_scalar().unwrap();
        println!(
            "== {} ({nom_disp})",
            Path::new(chemin).file_name().unwrap().to_string_lossy()
        );
        for plan in ["yz", "xy", "zx"] {
            echecs.extend(verifier_plan(&f, plan, ext as usize, &device));
        }
    }
    assert!(echecs.is_empty(), "au-dessus des seuils : {echecs:#?}");
}
