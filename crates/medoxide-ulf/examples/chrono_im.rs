//! Durée d'une évaluation du terme B0 de la méthode B et de son gradient (coupure du graphe comprise), en LNCC et en IM
//! locale, sur un plan réel (docs/ULF.md, « Information mutuelle dans medoxide », critère 3).
//!
//!     cargo run --release -p medoxide-ulf --example chrono_im [--features cuda] -- <pertes_<plan>.h5> <cpu|wgpu|cuda>
//!         [f64] [--im-sigma-mm 25] [--im-classes 16]
//!
//! `pertes_<plan>.h5` : fichier de `scripts/cas_pertes.py p1` (k-space, temps, espacement, b0). Une évaluation à blanc,
//! puis la médiane de 5 évaluations ; la préparation (`Donnees::nouveau_cout`) est chronométrée à part.

use std::path::Path;
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::DType;
use medoxide_ulf::im::{Cout, ReglagesIm};
use medoxide_ulf::pertes::{evaluer_b0, vers_tenseur, Donnees};
use ndarray::{Ix1, Ix3};
use rustfft::num_complex::Complex64;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let chemin = Path::new(args.get(1).expect("pertes_<plan>.h5"));
    let device = match args.get(2).map(String::as_str).unwrap_or("cpu") {
        "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice).autodiff(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0).autodiff(),
        "cpu" => Device::flex().autodiff(),
        d => panic!("dispositif {d} indisponible"),
    };
    let f64_ = args.iter().any(|a| a == "f64");
    let mut im = ReglagesIm::default();
    for (i, a) in args.iter().enumerate() {
        match a.as_str() {
            "--im-sigma-mm" => im.sigma_mm = args[i + 1].parse().unwrap(),
            "--im-classes" => im.classes = args[i + 1].parse().unwrap(),
            _ => {}
        }
    }
    let f = hdf5::File::open(chemin).unwrap();
    let c = |n: &str| f.dataset(n).unwrap().read::<Complex64, Ix3>().unwrap();
    let (k_reg, k_inv) = (c("k_reg"), c("k_inv"));
    let b0 = f.dataset("b0").unwrap().read::<f64, Ix3>().unwrap();
    let temps = f.dataset("temps").unwrap().read::<f64, Ix1>().unwrap();
    let h = f.dataset("espacement_mm").unwrap().read_raw::<f64>().unwrap();
    println!(
        "{} : {:?}, {}, {}",
        chemin.display(),
        k_reg.dim(),
        args.get(2).map_or("cpu", String::as_str),
        if f64_ { "f64" } else { "f32" }
    );
    for cout in [Cout::Lncc, Cout::Im(im)] {
        if f64_ {
            mesurer::<f64>(
                &k_reg,
                &k_inv,
                &b0,
                &temps,
                [h[0], h[1], h[2]],
                cout,
                &device,
                DType::F64,
            );
        } else {
            mesurer::<f32>(
                &k_reg,
                &k_inv,
                &b0,
                &temps,
                [h[0], h[1], h[2]],
                cout,
                &device,
                DType::F32,
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mesurer<T: medoxide_ulf::Reel>(
    k_reg: &ndarray::Array3<Complex64>,
    k_inv: &ndarray::Array3<Complex64>,
    b0: &ndarray::Array3<f64>,
    temps: &ndarray::Array1<f64>,
    espacement: [f64; 3],
    cout: Cout,
    device: &Device,
    dtype: DType,
) {
    let t = Instant::now();
    let d = Donnees::<T>::nouveau_cout(k_reg, k_inv, temps.as_slice().unwrap(), espacement, cout, device);
    let preparation = t.elapsed().as_secs_f64();
    let fenetres = d.im.as_ref().map_or(0, |im| im.fenetres.len());
    let mut durees = Vec::new();
    let mut valeur = 0.0;
    for k in 0..6 {
        let tb0 = vers_tenseur(b0, device, dtype).require_grad();
        let t = Instant::now();
        let (terme, _, coupure) = evaluer_b0(&d, &tb0);
        let grads = terme.clone().backward();
        let g = coupure.gradient(&d, &grads).sum();
        // synchronisation : lecture sur l'hôte
        let _ = g.into_data();
        valeur = terme.into_data().convert::<f64>().try_to_vec::<f64>().unwrap()[0];
        if k > 0 {
            durees.push(t.elapsed().as_secs_f64());
        }
    }
    durees.sort_by(f64::total_cmp);
    println!(
        "  {:<4} préparation {preparation:.2} s{}, terme {valeur:+.6} : évaluation + gradient {:.3} s (médiane de 5, de {:.3} à {:.3} s)",
        cout.nom(),
        if fenetres > 0 { format!(" ({fenetres} fenêtres)") } else { String::new() },
        durees[2],
        durees[0],
        durees[4]
    );
}
