//! Profil du DRUNet par couche (docs/ULF.md, étape 2, durée) : chaque opération du réseau est chronométrée seule, aux
//! tailles d'un lot de coupes 232 × 320, puis multipliée par son nombre d'occurrences dans un passage. La convolution
//! 3 × 3, qui domine, est aussi mesurée par deux autres voies, avec leur écart relatif L2 à `conv2d` :
//!
//! - `decalages` : im2col par neuf tranches décalées de l'entrée complétée, puis produit matriciel (`f32`) ;
//! - `f16` : `conv2d` en demi-précision (avec `autotune`, burn peut y choisir la GEMM implicite sur tensor cores).
//!
//! ```text
//! cargo run --release -p medoxide-ulf --example profil_drunet [--features cuda,autotune] -- \
//!     [--dispositif cpu|wgpu|cuda] [--lot 8] [--repetitions 5] [--niveaux 0,1,2,3]
//! ```
//!
//! Chaque mesure suit une exécution à blanc ; la somme de la sortie, lue sur l'hôte, force la fin du calcul.

use std::time::Instant;

use burn::prelude::*;
use burn::tensor::activation::relu;
use burn::tensor::module::{conv2d, conv_transpose2d};
use burn::tensor::ops::{ConvOptions, ConvTransposeOptions, PadMode};
use burn::tensor::{DType, Distribution};

fn dispositif(nom: &str) -> Device {
    match nom {
        "cpu" => Device::flex(),
        "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        _ => panic!("dispositif {nom} indisponible (cuda : compiler avec --features cuda)"),
    }
}

/// Durée moyenne (s) de `f` après une exécution à blanc.
fn chrono<const D: usize>(rep: usize, f: impl Fn() -> Tensor<D>) -> f64 {
    let lire = |y: Tensor<D>| y.cast(DType::F32).sum().into_scalar::<f64>();
    lire(f());
    let t = Instant::now();
    for _ in 0..rep {
        lire(f());
    }
    t.elapsed().as_secs_f64() / rep as f64
}

fn ecart(a: Tensor<4>, r: Tensor<4>) -> f64 {
    let (a, r) = (a.cast(DType::F32), r.cast(DType::F32));
    let n = |t: Tensor<4>| t.powi_scalar(2).sum().into_scalar::<f64>().sqrt();
    n(a - r.clone()) / n(r)
}

/// Convolution 3 × 3 (complément 1, sans biais) par im2col : neuf tranches décalées puis produit matriciel.
fn conv3_decalages(x: Tensor<4>, w: Tensor<4>) -> Tensor<4> {
    let [b, c, h, l] = x.dims();
    let [co, _, _, _] = w.dims();
    let xp = x.pad([(1, 1), (1, 1)], PadMode::Constant(0.0));
    let mut tranches = Vec::with_capacity(9);
    for dy in 0..3 {
        for dx in 0..3 {
            tranches.push(
                xp.clone()
                    .slice([0..b, 0..c, dy..dy + h, dx..dx + l])
                    .reshape([b, c, 1, h * l]),
            );
        }
    }
    // indice de colonne c · 9 + ky · 3 + kx, comme `w.reshape([co, c · 9])`
    let cols = Tensor::cat(tranches, 2).reshape([b, c * 9, h * l]);
    let wm = w.reshape([1, co, c * 9]).repeat_dim(0, b);
    wm.matmul(cols).reshape([b, co, h, l])
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut nom, mut lot, mut rep, mut niveaux) = ("cpu".to_string(), 8usize, 5usize, vec![0usize, 1, 2, 3]);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dispositif" => nom = args.next().expect("dispositif"),
            "--lot" => lot = args.next().expect("lot").parse().expect("entier"),
            "--repetitions" => rep = args.next().expect("n").parse().expect("entier"),
            "--niveaux" => {
                niveaux = args
                    .next()
                    .expect("niveaux")
                    .split(',')
                    .map(|v| v.parse().expect("entier"))
                    .collect()
            }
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
    println!("dispositif {nom}, options de compilation {options:?}, lot {lot}");
    let device = dispositif(&nom);
    let alea = |d: [usize; 4], s: f64| Tensor::<4>::random(d, Distribution::Uniform(-s, s), (&device, DType::F32));
    let c3 = ConvOptions::new([1, 1], [1, 1], [1, 1], 1);
    let s2 = ConvOptions::new([2, 2], [0, 0], [1, 1], 1);
    let t2 = ConvTransposeOptions::new([2, 2], [0, 0], [0, 0], [1, 1], 1);
    let (h0, l0) = (232usize, 320usize);
    let mut total = 0.0;
    println!(
        "{:<34} {:>9} {:>4} {:>9}  {:>7}",
        "opération", "ms", "n", "ms × n", "Gflop/s"
    );
    let mut ligne = |op: String, s: f64, n: usize, gflop: f64| {
        total += s * n as f64;
        println!(
            "{op:<34} {:>9.2} {n:>4} {:>9.1}  {:>7.0}",
            1e3 * s,
            1e3 * s * n as f64,
            gflop / s
        );
    };
    // tête (2 → 64) et queue (64 → 1)
    let x = alea([lot, 2, h0, l0], 1.0);
    let w = alea([64, 2, 3, 3], 0.2);
    let g = 2.0 * (lot * h0 * l0 * 64 * 2 * 9) as f64 / 1e9;
    ligne(
        "tête conv 3×3 2→64".into(),
        chrono(rep, || conv2d(x.clone(), w.clone(), None, c3.clone())),
        1,
        g,
    );
    let x = alea([lot, 64, h0, l0], 1.0);
    let w = alea([1, 64, 3, 3], 0.05);
    let g = 2.0 * (lot * h0 * l0 * 64 * 9) as f64 / 1e9;
    ligne(
        "queue conv 3×3 64→1".into(),
        chrono(rep, || conv2d(x.clone(), w.clone(), None, c3.clone())),
        1,
        g,
    );
    let mut autres = Vec::new();
    for &k in &niveaux {
        let (c, h, l) = (64usize << k, h0 >> k, l0 >> k);
        // blocs résiduels : 8 par niveau (descente et montée), 4 au fond ; deux convolutions par bloc
        let blocs = if k == 3 { 4 } else { 8 };
        let x = alea([lot, c, h, l], 1.0);
        let w = alea([c, c, 3, 3], (1.0 / (9 * c) as f64).sqrt());
        let g = 2.0 * (lot * h * l * c * c * 9) as f64 / 1e9;
        let s = chrono(rep, || conv2d(x.clone(), w.clone(), None, c3.clone()));
        ligne(format!("niveau {k} conv 3×3 {c}→{c} {h}×{l}"), s, 2 * blocs, g);
        let s = chrono(rep, || x.clone() + relu(x.clone()));
        ligne(format!("niveau {k} relu + somme"), s, blocs, 0.0);
        if k < 3 {
            let w2 = alea([2 * c, c, 2, 2], 0.05);
            let g2 = 2.0 * (lot * (h / 2) * (l / 2) * 2 * c * c * 4) as f64 / 1e9;
            let s = chrono(rep, || conv2d(x.clone(), w2.clone(), None, s2.clone()));
            ligne(format!("niveau {k} conv 2×2 pas 2 {c}→{}", 2 * c), s, 1, g2);
            let xb = alea([lot, 2 * c, h / 2, l / 2], 1.0);
            let wt = alea([2 * c, c, 2, 2], 0.05);
            let s = chrono(rep, || conv_transpose2d(xb.clone(), wt.clone(), None, t2.clone()));
            ligne(format!("niveau {k} conv transp. 2×2 {}→{c}", 2 * c), s, 1, g2);
        }
        // autres voies pour la convolution 3 × 3
        let r = conv2d(x.clone(), w.clone(), None, c3.clone());
        let sd = chrono(rep, || conv3_decalages(x.clone(), w.clone()));
        let ed = ecart(conv3_decalages(x.clone(), w.clone()), r.clone());
        let (xh, wh) = (x.clone().cast(DType::F16), w.clone().cast(DType::F16));
        let sh = chrono(rep, || conv2d(xh.clone(), wh.clone(), None, c3.clone()));
        let eh = ecart(conv2d(xh.clone(), wh.clone(), None, c3.clone()), r);
        autres.push((k, c, g, sd, ed, sh, eh));
    }
    println!(
        "total estimé d'un passage : {:.0} ms ({:.1} ms par coupe)",
        1e3 * total,
        1e3 * total / lot as f64
    );
    println!("convolution 3 × 3, autres voies : ms (Gflop/s), écart relatif L2 à conv2d f32");
    for (k, c, g, sd, ed, sh, eh) in autres {
        println!(
            "niveau {k} ({c} canaux) : im2col par décalages {:.2} ms ({:.0}), écart {ed:.1e} ; f16 {:.2} ms ({:.0}), écart {eh:.1e}",
            1e3 * sd,
            g / sd,
            1e3 * sh,
            g / sh
        );
    }
}
