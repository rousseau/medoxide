//! DRUNet (docs/ULF.md, G4.2), tests sans poids privés : complément des coupes au multiple de 8 contre une version
//! naïve (réflexion, répétition du bord), forme de la sortie du réseau (poids aléatoires), chargement des poids gris de
//! deepinv convertis (`MEDOXIDE_ULF_DRUNET_GRIS`, ignoré sans elle). La comparaison à deepinv est dans `sr_cas.rs`.

use std::path::Path;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::drunet::{completer, Drunet, SHA256_GRIS};

fn coupes(n: usize, h: usize, w: usize, device: &Device) -> (Vec<f32>, Tensor<4>) {
    let v: Vec<f32> = (0..n * h * w).map(|i| ((i * 37) % 101) as f32 / 101.0).collect();
    let t = Tensor::from_data(TensorData::new(v.clone(), [n, 1, h, w]), (device, DType::F32));
    (v, t)
}

/// Indice source du complément : réflexion (sans répéter le bord) ou répétition du bord.
fn source(i: usize, n: usize, reflexion: bool) -> usize {
    match (i < n, reflexion) {
        (true, _) => i,
        (false, true) => 2 * (n - 1) - i,
        (false, false) => n - 1,
    }
}

#[test]
fn complement_comme_pytorch() {
    let device = Device::flex();
    // (h, w) → réflexion si les deux compléments sont plus petits que la coupe, sinon bord répété
    for (h, w, reflexion) in [(13, 21, true), (16, 8, true), (3, 30, false), (9, 7, true)] {
        let (v, t) = coupes(2, h, w, &device);
        let p = completer(t, 8);
        let [n, _, hp, wp] = p.dims();
        assert_eq!((hp % 8, wp % 8), (0, 0));
        let lu = p.into_data().try_to_vec::<f32>().unwrap();
        for b in 0..n {
            for i in 0..hp {
                for j in 0..wp {
                    let attendu = v[(b * h + source(i, h, reflexion)) * w + source(j, w, reflexion)];
                    assert_eq!(lu[(b * hp + i) * wp + j], attendu, "({h}, {w}) en ({b}, {i}, {j})");
                }
            }
        }
    }
}

#[test]
fn sortie_de_la_forme_de_l_entree() {
    let device = Device::flex();
    let (_, x) = coupes(2, 16, 24, &device);
    let y = Drunet::new(&device).forward(x, 0.1);
    assert_eq!(y.dims(), [2, 1, 16, 24]);
}

#[test]
fn charge_les_poids_gris() {
    let Ok(chemin) = std::env::var("MEDOXIDE_ULF_DRUNET_GRIS") else {
        eprintln!("MEDOXIDE_ULF_DRUNET_GRIS non défini : test ignoré");
        return;
    };
    let device = Device::flex();
    Drunet::charger(Path::new(&chemin), Some(SHA256_GRIS), &device).unwrap();
    let err = Drunet::charger(Path::new(&chemin), Some(&"0".repeat(64)), &device).unwrap_err();
    assert!(err.contains("SHA-256"), "{err}");
}
