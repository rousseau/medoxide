//! Durée du DRUNet (docs/ULF.md, étape 2) : un lot de coupes 232 × 320 (taille des coupes de la grille de référence
//! une fois complétées) pour plusieurs tailles de lot, puis un débruitage 2,5D complet d'un volume 230 × 230 × 320
//! (780 coupes). Poids aléatoires (même calcul que les poids affinés) ; entrée aléatoire.
//!
//!     cargo run --release -p medoxide-ulf --example mesure_drunet [--features cuda,autotune,fusion] -- \
//!         [--dispositif cpu|wgpu|cuda] [--lots 8,16,32] [--repetitions 5] [--sans-volume]
//!
//! Chaque mesure suit une exécution à blanc (compilation des noyaux, autoréglage) ; la somme de la sortie, lue sur
//! l'hôte, force la fin du calcul.

use std::time::Instant;

use burn::prelude::*;
use burn::tensor::{DType, Distribution};
use medoxide_ulf::drunet::{debruiter_volume, Drunet};

fn dispositif(nom: &str) -> Device {
    match nom {
        "cpu" => Device::flex(),
        "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        _ => panic!("dispositif {nom} indisponible (cuda : compiler avec --features cuda)"),
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut nom, mut lots, mut rep, mut volume) = ("cpu".to_string(), vec![8usize, 16, 32], 5usize, true);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dispositif" => nom = args.next().expect("dispositif"),
            "--lots" => {
                lots = args
                    .next()
                    .expect("lots")
                    .split(',')
                    .map(|v| v.parse().expect("entier"))
                    .collect()
            }
            "--repetitions" => rep = args.next().expect("n").parse().expect("entier"),
            "--sans-volume" => volume = false,
            _ => panic!("option inconnue : {a}"),
        }
    }
    let options: Vec<&str> = [
        cfg!(feature = "cuda").then_some("cuda"),
        cfg!(feature = "autotune").then_some("autotune"),
        cfg!(feature = "fusion").then_some("fusion"),
    ]
    .into_iter()
    .flatten()
    .collect();
    println!("dispositif {nom}, options de compilation {options:?}");
    let device = dispositif(&nom);
    let modele = Drunet::new(&device);
    for &b in &lots {
        let x = Tensor::<4>::random([b, 1, 232, 320], Distribution::Uniform(0.0, 1.0), (&device, DType::F32));
        let lire = |y: Tensor<4>| y.sum().into_scalar::<f64>();
        lire(modele.forward(x.clone(), 0.05));
        let t = Instant::now();
        for _ in 0..rep {
            lire(modele.forward(x.clone(), 0.05));
        }
        let s = t.elapsed().as_secs_f64() / rep as f64;
        println!(
            "lot de {b:>2} coupes : {s:.3} s ({:.1} ms par coupe ; 780 coupes : {:.0} s)",
            1e3 * s / b as f64,
            780.0 * s / b as f64
        );
    }
    if volume {
        let v = Tensor::<3>::random([230, 230, 320], Distribution::Uniform(0.0, 1.0), (&device, DType::F32));
        let lire = |y: Tensor<3>| y.sum().into_scalar::<f64>();
        lire(debruiter_volume(&modele, &v, 0.05, &[0, 1, 2]));
        let t = Instant::now();
        lire(debruiter_volume(&modele, &v, 0.05, &[0, 1, 2]));
        println!(
            "débruitage 2,5D (lots de 8, 780 coupes) : {:.1} s",
            t.elapsed().as_secs_f64()
        );
    }
}
