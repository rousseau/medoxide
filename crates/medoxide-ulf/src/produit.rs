//! Produit matriciel `f32` exact sur CUDA.
//!
//! Burn 0.22.1 (CubeCL 0.11.3) range parmi les candidats de l'autotune du produit matriciel `f32` des noyaux à cœurs
//! tenseurs qui convertissent les entrées en TF32 (10 bits de mantisse au lieu de 23) dès que le GPU le permet (CUDA,
//! compute capability ≥ 8.0 : Ampere et après, dont la GB10 de la PGX, sm_121). Ils sont les plus rapides, l'autotune
//! les choisit, et rien dans l'API de Burn ne les écarte. L'erreur relative passe alors de ~1e-7 à ~1e-4 : sur la PGX,
//! la sortie du réseau du champ est bruitée d'un voxel à l'autre, son lissage (dérivées secondes) vaut 1 000 fois celui
//! de la RTX à l'initialisation, et la méthode B ne converge plus (docs/ULF.md, « PGX »). La RTX 2080 Ti (sm_75) et le
//! Mac (Metal) n'ont pas de TF32 : leurs produits restent en `f32`.
//!
//! Sur ces GPU, [`produit`] calcule donc les produits `f32` en `f64` (conversion aller et retour, gradients compris :
//! le retour de la conversion ramène le gradient en `f32`). `MEDOXIDE_ULF_TF32` (toute valeur) rend le produit natif,
//! pour mesurer l'écart ou le temps.

use burn::prelude::*;
use burn::tensor::DType;

/// Vrai si le produit `f32` natif de `device` peut passer par TF32 : CUDA, compute capability ≥ 8.0.
pub fn tf32_possible(device: &Device) -> bool {
    let Some(identite) = device.identity() else {
        return false;
    };
    identite
        .fingerprint
        .strip_prefix("ptx_sm")
        .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|s| s.parse::<u32>().ok())
        .is_some_and(|sm| sm >= 80)
}

/// `a.matmul(b)`, en `f64` si `a` est en `f32` sur un GPU où le produit natif passerait par TF32 (voir le module).
pub fn produit<const D: usize>(a: Tensor<D>, b: Tensor<D>) -> Tensor<D> {
    if a.dtype() == DType::F32 && std::env::var_os("MEDOXIDE_ULF_TF32").is_none() && tf32_possible(&a.device()) {
        a.cast(DType::F64).matmul(b.cast(DType::F64)).cast(DType::F32)
    } else {
        a.matmul(b)
    }
}
