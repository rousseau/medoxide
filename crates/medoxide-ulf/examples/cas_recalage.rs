//! Critères G6.1 et G6.2 (docs/ULF.md) : recalage rigide et échelle de lecture κ de `medoxide_ulf::recalage` contre
//! fmi, sur le cas de test de `scripts/cas_recalage.py`. Chaque étage part des entrées de fmi (volumes isotropes de fmi ;
//! pour G6.2, sortie rigide de fmi). Seuil de chaque mesure : max(seuil fixe, 2 × dispersion de fmi), la dispersion
//! étant l'écart entre deux exécutions de fmi (CPU et CUDA) données par `--dispersion`.
//!
//! ```text
//! cargo run --release -p medoxide-ulf --example cas_recalage [--features cuda] -- \
//!     <cas_fmi.h5> [--dispersion <cas_fmi_autre.h5>] [--dispositif cpu|wgpu|cuda]
//! ```

use std::time::Instant;

use burn::prelude::*;
use medoxide_ulf::recalage::{
    echelle_lecture, iso2mm, permutation_plan, perte_gradient_rigide, rigide, DepartKappa, ReglagesRecalage,
};

/// Point hors des nœuds de G6.1 (comme `scripts/cas_recalage.py`) : décalage ajouté à la translation entière (mm) et
/// angles (rad).
const DECALAGE_MM: [f64; 3] = [0.37, -0.53, 0.29];
const ANGLES_RAD: [f64; 3] = [0.01, -0.008, 0.012];
use ndarray::{Array3, Ix3};
use rustfft::num_complex::Complex64;

fn dispositif(nom: &str) -> Device {
    match nom {
        "cpu" => Device::flex().autodiff(),
        "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice).autodiff(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0).autodiff(),
        _ => panic!("dispositif {nom} indisponible (cuda : compiler avec --features cuda)"),
    }
}

struct Cas(hdf5::File);

impl Cas {
    fn f64s(&self, chemin: &str, attr: &str) -> Vec<f64> {
        let o = self.0.group(chemin).unwrap();
        let a = o.attr(attr).unwrap_or_else(|_| panic!("{chemin} : attribut {attr}"));
        a.read_raw::<f64>().unwrap()
    }
    fn f64(&self, chemin: &str, attr: &str) -> f64 {
        self.f64s(chemin, attr)[0]
    }
    fn i64s(&self, chemin: &str, attr: &str) -> Vec<i64> {
        self.0
            .group(chemin)
            .unwrap()
            .attr(attr)
            .unwrap()
            .read_raw::<i64>()
            .unwrap()
    }
    fn iso(&self, plan: &str) -> Array3<f32> {
        self.0
            .dataset(&format!("iso/{plan}"))
            .unwrap()
            .read::<f32, Ix3>()
            .unwrap()
    }
    fn mat(&self, chemin: &str) -> Vec<f64> {
        self.0.dataset(chemin).unwrap().read_raw::<f64>().unwrap()
    }
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(1e-30)
}

fn rel_l2(a: &[f64], b: &[f64]) -> f64 {
    let n: f64 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
    n / b.iter().map(|y| y * y).sum::<f64>().sqrt().max(1e-30)
}

fn max_abs(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
}

struct Bilan {
    tenus: usize,
    total: usize,
}

impl Bilan {
    /// Une ligne : écart Rust − fmi, dispersion de fmi, seuil = max(fixe, 2 × dispersion).
    fn ligne(&mut self, nom: &str, ecart: f64, dispersion: Option<f64>, fixe: f64) {
        let seuil = fixe.max(2.0 * dispersion.unwrap_or(0.0));
        let tenu = ecart <= seuil;
        self.total += 1;
        self.tenus += usize::from(tenu);
        let d = dispersion.map_or("—".to_string(), |d| format!("{d:.2e}"));
        println!(
            "  {nom:<34} {ecart:>10.2e}  {d:>10}  {seuil:>9.1e}  {}",
            if tenu { "tenu" } else { "NON TENU" }
        );
    }

    /// Mesure rapportée sans verdict.
    fn rapport(&self, nom: &str, ecart: f64) {
        println!("  {nom:<34} {ecart:>10.2e}  {:>10}  {:>9}  rapporté", "—", "");
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let chemin = args.next().expect("cas_fmi.h5");
    let (mut autre, mut nom) = (None, "cpu".to_string());
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dispersion" => autre = Some(args.next().expect("cas_fmi_autre.h5")),
            "--dispositif" => nom = args.next().expect("cpu, wgpu ou cuda"),
            _ => panic!("option inconnue : {a}"),
        }
    }
    let f = Cas(hdf5::File::open(&chemin).unwrap());
    let g = autre.map(|c| Cas(hdf5::File::open(c).unwrap()));
    let device = dispositif(&nom);
    let reglages = ReglagesRecalage::default();
    let plans = ["yz", "xy", "zx"];
    let mut b = Bilan { tenus: 0, total: 0 };
    println!(
        "  {:<34} {:>10}  {:>10}  {:>9}",
        "mesure", "Rust − fmi", "dispersion", "seuil"
    );

    // zéro-remplissage isotrope (rapporté ; entrée des deux étages : les volumes de fmi)
    for p in plans {
        let u =
            f.0.dataset(&format!("u/{p}"))
                .unwrap()
                .read::<Complex64, Ix3>()
                .unwrap();
        let (r, v) = (iso2mm(&u), f.iso(p));
        let n = |x: &Array3<f32>| x.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
        let e = n(&(&r - &v)) / n(&v);
        b.ligne(&format!("iso2mm {p} (L2 relatif)"), e, None, 1e-6);
    }
    let iso: Vec<(String, Array3<f32>)> = plans.iter().map(|p| (p.to_string(), f.iso(p))).collect();

    // G6.1
    for p in ["xy", "zx"] {
        let c = format!("rigide/{p}");
        let t0 = Instant::now();
        let r = rigide(
            &iso[0].1,
            &iso[plans.iter().position(|q| *q == p).unwrap()].1,
            permutation_plan(p).unwrap(),
            &reglages,
            &device,
        );
        println!(
            "G6.1 {p} : {:.1} s (fmi {:.1} s)",
            t0.elapsed().as_secs_f64(),
            f.f64(&c, "secondes")
        );
        let fl: Vec<bool> = f.i64s(&c, "flips").iter().map(|&x| x != 0).collect();
        let de = f.i64s(&c, "decalage");
        b.ligne(
            "retournement et translation entière",
            if fl == r.retournements && de == r.decalage {
                0.0
            } else {
                1.0
            },
            None,
            0.0,
        );
        let d = |a: &str| g.as_ref().map(|g| (f.f64s(&c, a), g.f64s(&c, a)));
        let ang = f.f64s(&c, "angles_deg");
        b.ligne(
            "angles (°, max)",
            max_abs(&r.angles_deg, &ang),
            d("angles_deg").map(|(x, y)| max_abs(&x, &y)),
            0.02,
        );
        let tr = f.f64s(&c, "shift_mm");
        b.ligne(
            "translations (mm, max)",
            max_abs(&r.translation_mm, &tr),
            d("shift_mm").map(|(x, y)| max_abs(&x, &y)),
            0.02,
        );
        b.ligne(
            "NCC finale (relatif)",
            rel(r.ncc, f.f64(&c, "ncc")),
            d("ncc").map(|(x, y)| rel(x[0], y[0])),
            1e-5,
        );
        // perte et gradient hors des nœuds (critère amendé), au palier de 4 mm, même point que `cas_recalage.py`
        let ip = plans.iter().position(|q| *q == p).unwrap();
        let t_hors: [f64; 3] = std::array::from_fn(|k| de[k] as f64 * 2.0 + DECALAGE_MM[k]);
        let (perte, ga, gt) = perte_gradient_rigide(
            &iso[0].1,
            &iso[ip].1,
            permutation_plan(p).unwrap(),
            r.retournements,
            ANGLES_RAD,
            t_hors,
            4.0,
            &device,
        );
        b.ligne(
            "perte hors des nœuds (relatif)",
            rel(perte, f.f64(&c, "perte_hors")),
            d("perte_hors").map(|(x, y)| rel(x[0], y[0])),
            1e-5,
        );
        let gr: Vec<f64> = ga.iter().chain(&gt).copied().collect();
        let grad = |h: &Cas| [h.f64s(&c, "grad_hors_angles"), h.f64s(&c, "grad_hors_t")].concat();
        b.ligne(
            "gradient hors des nœuds (L2 relatif)",
            rel_l2(&gr, &grad(&f)),
            g.as_ref().map(|g| rel_l2(&grad(g), &grad(&f))),
            1e-4, // amendé le 2026-12-02 (docs/ULF.md, G6)
        );
        // sensibilité du gradient à l'arrondi des positions : même évaluation, translation décalée de 1e-5 voxel
        // (2e-5 mm) sur chaque axe ; la dérivée de l'interpolation trilinéaire saute aux nœuds, et l'arrondi `f32` des
        // coordonnées (≈ 6e-6 voxel vers l'indice 100) décide du côté pour les points qui en sont tout proches
        let t_eps: [f64; 3] = std::array::from_fn(|k| t_hors[k] + 2e-5);
        let (_, ga2, gt2) = perte_gradient_rigide(
            &iso[0].1,
            &iso[ip].1,
            permutation_plan(p).unwrap(),
            r.retournements,
            ANGLES_RAD,
            t_eps,
            4.0,
            &device,
        );
        let gr2: Vec<f64> = ga2.iter().chain(&gt2).copied().collect();
        b.rapport("gradient, décalage 1e-5 voxel", rel_l2(&gr2, &gr));
    }

    // G6.2, depuis la sortie rigide de fmi
    let departs: Vec<DepartKappa> = plans
        .iter()
        .map(|&p| {
            if p == "yz" {
                return DepartKappa {
                    perm: [0, 1, 2],
                    retournements: [false; 3],
                    angles_deg: [0.0; 3],
                    translation_mm: [0.0; 3],
                };
            }
            let c = format!("rigide/{p}");
            let fl = f.i64s(&c, "flips");
            let a = f.f64s(&c, "angles_deg");
            let t = f.f64s(&c, "shift_mm");
            DepartKappa {
                perm: permutation_plan(p).unwrap(),
                retournements: [fl[0] != 0, fl[1] != 0, fl[2] != 0],
                angles_deg: [a[0], a[1], a[2]],
                translation_mm: [t[0], t[1], t[2]],
            }
        })
        .collect();
    let t0 = Instant::now();
    let k = echelle_lecture(&iso, &departs, &reglages, &device);
    println!(
        "G6.2 : {:.1} s (fmi {:.1} s)",
        t0.elapsed().as_secs_f64(),
        f.f64("kappa", "secondes")
    );
    let d = |c: &str, a: &str| g.as_ref().map(|g| (f.f64s(c, a), g.f64s(c, a)));
    b.ligne(
        "κ (relatif)",
        rel(k.kappa, f.f64("kappa", "kappa")),
        d("kappa", "kappa").map(|(x, y)| rel(x[0], y[0])),
        1e-5,
    );
    b.ligne(
        "perte au départ (relatif)",
        rel(k.perte0, f.f64("kappa", "perte0")),
        d("kappa", "perte0").map(|(x, y)| rel(x[0], y[0])),
        1e-5,
    );
    let mut gr = vec![k.grad0_log_kappa];
    let grad = |h: &Cas| {
        let mut v = h.f64s("kappa", "grad0_log_k");
        for p in ["xy", "zx"] {
            v.extend(h.f64s(&format!("kappa/{p}"), "grad0_angles"));
            v.extend(h.f64s(&format!("kappa/{p}"), "grad0_t"));
        }
        v
    };
    for (_, p) in k.plans.iter().filter(|(n, _)| n != "yz") {
        gr.extend(p.grad0_angles.unwrap());
        gr.extend(p.grad0_translation.unwrap());
    }
    b.ligne(
        "gradient au départ (L2 relatif)",
        rel_l2(&gr, &grad(&f)),
        g.as_ref().map(|g| rel_l2(&grad(g), &grad(&f))),
        1e-4, // amendé le 2026-12-02 (docs/ULF.md, G6)
    );
    for (p, r) in &k.plans {
        let c = format!("kappa/{p}");
        let a = f.f64s(&c, "angles_deg");
        b.ligne(
            &format!("{p} : angles (°, max)"),
            max_abs(&r.angles_deg, &a),
            d(&c, "angles_deg").map(|(x, y)| max_abs(&x, &y)),
            0.02,
        );
        let t = f.mat(&format!("{c}/t"));
        let dt = g.as_ref().map(|g| max_abs(&g.mat(&format!("{c}/t")), &t));
        b.ligne(&format!("{p} : t (mm, max)"), max_abs(&r.t, &t), dt, 0.02);
        b.ligne(
            &format!("{p} : NCC finale (relatif)"),
            rel(r.ncc, f.f64(&c, "ncc")),
            d(&c, "ncc").map(|(x, y)| rel(x[0], y[0])),
            1e-5,
        );
    }
    println!("{} mesures tenues sur {}", b.tenus, b.total);
}
