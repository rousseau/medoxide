//! Opérations linéaires séparables de l'étape 2 (docs/ULF.md, G3), appliquées axe par axe comme produits matriciels :
//! - flou gaussien (`utils_cpr.gaussian_blur_3d` de fmi : noyau tronqué à max(1, arrondi(3σ)) voxels, normalisé, bords à
//!   zéro comme `conv3d` avec `padding`) ;
//! - interpolation linéaire d'une grille grossière vers la grille fine (`sr1mm_operators.upsample_to_1mm` : centres
//!   alignés sur la convention de la TF centrée, indice N/2 au centre du champ de vue ; valeur du bord au-delà, comme
//!   `grid_sample` avec `padding_mode="border"`) ;
//! - TF 3D centrée unitaire, par les DFT centrées de chaque axe.

use burn::prelude::*;
use burn::tensor::{DType, TensorData};

use crate::operateur::{dft_centree, Complexe};
use crate::produit::produit;

/// Applique la matrice `m` (L, N) le long de l'axe `axe` (de taille N) d'un volume : sortie de taille L sur cet axe.
pub fn le_long(v: Tensor<3>, axe: usize, m: &Tensor<2>) -> Tensor<3> {
    let v = v.swap_dims(axe, 2);
    let [a, b, n] = v.dims();
    let l = m.dims()[0];
    assert_eq!(
        m.dims()[1],
        n,
        "matrice ({l}, {}) pour un axe de taille {n}",
        m.dims()[1]
    );
    produit(v.reshape([a * b, n]), m.clone().transpose())
        .reshape([a, b, l])
        .swap_dims(axe, 2)
}

/// Matrice (n, n) du flou gaussien d'écart-type `sigma` voxels le long d'un axe de taille n ; identité si `sigma` ≤ 0.
pub fn matrice_flou(n: usize, sigma: f64) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    if sigma <= 0.0 {
        for i in 0..n {
            m[i * n + i] = 1.0;
        }
        return m;
    }
    // round() de Python : arrondi au pair
    let r = ((3.0 * sigma).round_ties_even() as i64).max(1);
    let noyau: Vec<f64> = (-r..=r).map(|t| (-0.5 * (t as f64 / sigma).powi(2)).exp()).collect();
    let somme: f64 = noyau.iter().sum();
    for i in 0..n as i64 {
        for t in -r..=r {
            let j = i + t;
            if (0..n as i64).contains(&j) {
                m[(i * n as i64 + j) as usize] = noyau[(t + r) as usize] / somme;
            }
        }
    }
    m
}

/// Matrice (nh, nl) de l'interpolation linéaire d'un axe de nl voxels vers nh voxels, même champ de vue.
pub fn matrice_interpolation(nl: usize, nh: usize) -> Vec<f64> {
    let mut m = vec![0.0; nh * nl];
    for j in 0..nh {
        let p = (j as f64 - (nh / 2) as f64) * (nl as f64 / nh as f64) + (nl / 2) as f64;
        let p = p.clamp(0.0, (nl - 1) as f64);
        let i0 = (p.floor() as usize).min(nl.saturating_sub(2));
        let f = p - i0 as f64;
        if nl == 1 {
            m[j] = 1.0;
        } else {
            m[j * nl + i0] += 1.0 - f;
            m[j * nl + i0 + 1] += f;
        }
    }
    m
}

/// Matrice (lignes, colonnes) sur le dispositif.
pub fn matrice(v: Vec<f64>, lignes: usize, colonnes: usize, device: &Device, dtype: DType) -> Tensor<2> {
    Tensor::from_data(TensorData::new(v, [lignes, colonnes]), (device, dtype))
}

/// Flou gaussien séparable d'un volume, `sigma` en voxels par axe (0 : pas de flou sur cet axe).
pub fn flou(v: Tensor<3>, sigma: [f64; 3]) -> Tensor<3> {
    let dims = v.dims();
    let (device, dtype) = (v.device(), v.dtype());
    (0..3).fold(v, |v, a| {
        if sigma[a] <= 0.0 {
            return v;
        }
        let m = matrice(matrice_flou(dims[a], sigma[a]), dims[a], dims[a], &device, dtype);
        le_long(v, a, &m)
    })
}

/// Interpolation linéaire d'un volume vers la grille `dims_hr` (même champ de vue).
pub fn interpoler(v: Tensor<3>, dims_hr: [usize; 3]) -> Tensor<3> {
    let dims = v.dims();
    let (device, dtype) = (v.device(), v.dtype());
    (0..3).fold(v, |v, a| {
        let m = matrice(
            matrice_interpolation(dims[a], dims_hr[a]),
            dims_hr[a],
            dims[a],
            &device,
            dtype,
        );
        le_long(v, a, &m)
    })
}

/// Applique la matrice complexe `m` (L, N) le long de l'axe `axe` d'un volume complexe.
pub fn le_long_c(v: &Complexe<3>, axe: usize, m: &Complexe<2>) -> Complexe<3> {
    let f = |t: &Tensor<3>, mm: &Tensor<2>| le_long(t.clone(), axe, mm);
    Complexe::new(f(&v.re, &m.re) - f(&v.im, &m.im), f(&v.re, &m.im) + f(&v.im, &m.re))
}

/// TF 3D centrée unitaire (convention de fmi : `fftshift(fftn(ifftshift(·), norm="ortho"))`), ou son inverse.
pub fn tf_centree(v: &Complexe<3>, inverse: bool) -> Complexe<3> {
    let dims = v.re.dims();
    let (device, dtype) = (v.re.device(), v.re.dtype());
    (0..3).fold(v.clone(), |v, a| {
        // la DFT centrée est symétrique et unitaire : l'inverse est le conjugué
        let d = dft_centree(dims[a], &device, dtype);
        le_long_c(&v, a, &if inverse { d.conj() } else { d })
    })
}
