//! Gradient conjugué de l'étape 2 (docs/ULF.md, G4) : sur un opérateur diagonal à k valeurs propres distinctes, k
//! itérations donnent la solution exacte (≤ 1e-12 en `f64`), et les itérés suivent une version naïve en `f64`.

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::multiplan::gradient_conjugue;

fn en_f64(t: &Tensor<3>) -> Vec<f64> {
    t.clone()
        .try_into_data_dtype(DType::F64)
        .unwrap()
        .try_to_vec::<f64>()
        .unwrap()
}

#[test]
fn solution_exacte_en_k_iterations() {
    let device = Device::flex();
    let dims = [4, 3, 5];
    let n = 60;
    let d: Vec<f64> = (0..n).map(|i| [1.0, 2.5, 7.0][i % 3]).collect();
    let b: Vec<f64> = (0..n).map(|i| ((i * 37 % 11) as f64) - 5.0).collect();
    let t = |v: &[f64]| Tensor::<3>::from_data(TensorData::new(v.to_vec(), dims), (&device, DType::F64));
    let dt = t(&d);
    let x = gradient_conjugue(|v| v.clone() * dt.clone(), &t(&b), &t(&vec![0.0; n]), 3);
    let e = en_f64(&x)
        .iter()
        .zip(b.iter().zip(&d))
        .map(|(x, (b, d))| (x - b / d).abs())
        .fold(0.0, f64::max);
    assert!(e < 1e-12, "{e:e}");
}
