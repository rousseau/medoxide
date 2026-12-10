//! Critères G6.3 (recalage fin) et G6.4 (déformation de lecture) de docs/ULF.md : `recaler_sur_attache` contre fmi
//! (`mo_register_fine` / `mo_register_warp`), sur un cas de `scripts/cas_recalage_fin.py` : même SR de départ, mêmes
//! sensibilités, mêmes mesures. Seuil de chaque mesure : max(seuil fixe, 2 × dispersion de fmi), la dispersion étant
//! l'écart entre deux exécutions de fmi données par `--dispersion`.
//!
//! ```text
//! cargo run --release -p medoxide-ulf --example cas_recalage_fin [--features cuda] -- \
//!     <cas_fmi.h5> [--dispersion <cas_fmi_autre.h5>] [--dispositif cpu|wgpu|cuda]
//! ```

use std::time::Instant;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::operateur::Complexe;
use medoxide_ulf::operateur_sr::OperateurSr;
use medoxide_ulf::poids::PonderationK;
use medoxide_ulf::recalage::{perte_gradient_sur_attache, recaler_sur_attache, PlanAttache, ReglagesAttache, Volume};
use medoxide_ulf::reechantillonnage::{exposants_deformation, ECHELLE_DEFORMATION};
use ndarray::{Array3, Ix1, Ix2, Ix3};
use rustfft::num_complex::Complex32;

fn dispositif(nom: &str) -> Device {
    match nom {
        "cpu" => Device::flex(),
        "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0),
        _ => panic!("dispositif {nom} indisponible (cuda : compiler avec --features cuda)"),
    }
}

fn tenseur(a: &Array3<f32>, device: &Device) -> Tensor<3> {
    let d = a.dim();
    Tensor::from_data(
        TensorData::new(a.iter().copied().collect::<Vec<_>>(), [d.0, d.1, d.2]),
        (device, DType::F32),
    )
}

fn complexe(g: &hdf5::Group, nom: &str, device: &Device) -> Complexe<3> {
    let a = g.dataset(nom).unwrap().read::<Complex32, Ix3>().unwrap();
    Complexe::new(tenseur(&a.mapv(|z| z.re), device), tenseur(&a.mapv(|z| z.im), device))
}

fn mat(g: &hdf5::Group, nom: &str) -> [[f64; 3]; 3] {
    let m = g.dataset(nom).unwrap().read::<f64, Ix2>().unwrap();
    std::array::from_fn(|i| std::array::from_fn(|j| m[[i, j]]))
}

fn vec3(g: &hdf5::Group, nom: &str) -> [f64; 3] {
    let v = g.dataset(nom).unwrap().read::<f64, Ix1>().unwrap();
    [v[0], v[1], v[2]]
}

fn attr(g: &hdf5::Group, nom: &str) -> Vec<f64> {
    g.attr(nom).unwrap().read_raw::<f64>().unwrap()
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

/// Écart maximal (mm) entre les positions dans la référence de deux transformations (m, t, déformation), sur la grille
/// native du champ de vue prise un point sur quatre.
fn deplacement_max(
    a: (&[[f64; 3]; 3], &[f64; 3], &[f64]),
    b: (&[[f64; 3]; 3], &[f64; 3], &[f64]),
    dims: [usize; 3],
) -> f64 {
    let e = exposants_deformation();
    let x = |(m, t, c): (&[[f64; 3]; 3], &[f64; 3], &[f64]), g: [f64; 3]| -> [f64; 3] {
        let s = g.map(|v| v / ECHELLE_DEFORMATION);
        let d: f64 = c
            .iter()
            .zip(&e)
            .map(|(ci, ex)| ci * s[0].powi(ex[0]) * s[1].powi(ex[1]) * s[2].powi(ex[2]))
            .sum();
        let gp = [g[0] + d, g[1], g[2]];
        std::array::from_fn(|j| (0..3).map(|k| m[j][k] * gp[k]).sum::<f64>() + t[j])
    };
    let mut max: f64 = 0.0;
    for i in (0..dims[0]).step_by(4) {
        for j in (0..dims[1]).step_by(4) {
            for k in (0..dims[2]).step_by(4) {
                let g = [i, j, k]
                    .iter()
                    .zip(dims)
                    .map(|(&v, n)| v as f64 - (n / 2) as f64)
                    .collect::<Vec<_>>();
                let g = [g[0], g[1], g[2]];
                let (p, q) = (x(a, g), x(b, g));
                max = max.max((0..3).map(|l| (p[l] - q[l]).powi(2)).sum::<f64>().sqrt());
            }
        }
    }
    max
}

struct Bilan {
    tenus: usize,
    total: usize,
}

impl Bilan {
    /// Mesure rapportée sans verdict (le déplacement induit résume rotation, translation et échelle : G6.3).
    fn rapport(&self, nom: &str, ecart: f64, dispersion: Option<f64>) {
        let d = dispersion.map_or("—".to_string(), |d| format!("{d:.2e}"));
        println!("  {nom:<38} {ecart:>10.2e}  {d:>10}  {:>9}  rapporté", "");
    }

    fn ligne(&mut self, nom: &str, ecart: f64, dispersion: Option<f64>, fixe: f64) {
        let seuil = fixe.max(2.0 * dispersion.unwrap_or(0.0));
        let tenu = ecart <= seuil;
        self.total += 1;
        self.tenus += usize::from(tenu);
        let d = dispersion.map_or("—".to_string(), |d| format!("{d:.2e}"));
        println!(
            "  {nom:<38} {ecart:>10.2e}  {d:>10}  {seuil:>9.1e}  {}",
            if tenu { "tenu" } else { "NON TENU" }
        );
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
    let f = hdf5::File::open(&chemin).unwrap();
    let g2 = autre.map(|c| hdf5::File::open(c).unwrap());
    let etage: String = f
        .attr("etage")
        .unwrap()
        .read_scalar::<hdf5::types::VarLenUnicode>()
        .unwrap()
        .to_string();
    let device = dispositif(&nom);
    let u = Volume::depuis(&f.dataset("u").unwrap().read::<f32, Ix3>().unwrap(), &device);
    let mut b = Bilan { tenus: 0, total: 0 };
    println!("étage {etage}, dispositif {nom}");
    println!(
        "  {:<38} {:>10}  {:>10}  {:>9}",
        "mesure", "Rust − fmi", "dispersion", "seuil"
    );
    let plans = f.group("plans").unwrap().member_names().unwrap();
    for p in ["yz", "xy", "zx"].iter().filter(|p| plans.iter().any(|q| q == *p)) {
        let g = f.group(&format!("plans/{p}")).unwrap();
        let autre = g2.as_ref().map(|h| h.group(&format!("plans/{p}")).unwrap());
        let temps: Vec<f64> = g
            .dataset("temps")
            .unwrap()
            .read::<f32, Ix1>()
            .unwrap()
            .iter()
            .map(|&v| v as f64)
            .collect();
        let b0 = tenseur(&g.dataset("b0_hr").unwrap().read::<f32, Ix3>().unwrap(), &device);
        let acq = g.dataset("acq").unwrap().read::<f32, Ix3>().unwrap();
        let dims_br = [acq.dim().0, acq.dim().1, acq.dim().2];
        let dims_hr = b0.dims();
        let op = OperateurSr::new(dims_hr, &temps, b0, tenseur(&acq, &device), &device, DType::F32)
            .avec_sensibilites(complexe(&g, "e_reg", &device), complexe(&g, "e_inv", &device));
        let ponderation = g.dataset("poids").ok().map(|d| {
            let w: Vec<f64> = d.read::<f32, Ix3>().unwrap().iter().map(|&x| x as f64).collect();
            PonderationK::new(&w, dims_br, &device, DType::F32)
        });
        let axe: i64 = g.attr("axe_repli").unwrap().read_scalar().unwrap();
        let ext: i64 = g.attr("ext").unwrap().read_scalar().unwrap();
        let plan = PlanAttache {
            op,
            y: [complexe(&g, "y_reg", &device), complexe(&g, "y_inv", &device)],
            m0: mat(&g, "m0"),
            t0: vec3(&g, "t0"),
            replis: (axe >= 0).then_some((axe as usize, ext as usize)).into_iter().collect(),
            ponderation,
            n2: attr(&g, "n2")[0],
        };
        let deformation = etage == "deformation";
        let reglages = if deformation {
            ReglagesAttache::deformation(*p != "yz")
        } else {
            ReglagesAttache::fin()
        };
        // perte et gradient au départ (corrections nulles)
        let zero_c = vec![0.0; if deformation { exposants_deformation().len() } else { 0 }];
        let t0 = Instant::now();
        let (perte, gr) = perte_gradient_sur_attache(
            &u,
            &plan,
            [0.0; 3],
            [0.0; 3],
            0.0,
            &zero_c,
            reglages.beta,
            reglages.tranche,
        );
        let s_pas = t0.elapsed().as_secs_f64();
        // l'autre exécution de fmi tire sa norme du bruit `n2` sur son dispositif (graine 0, mais suites différentes
        // sur CPU et CUDA : ≈ 1e-3 relatif) ; sa perte et son gradient au départ, proportionnels à 1/n2 (le terme β
        // est nul au départ), sont ramenés au `n2` de ce cas
        let d = |a: &str| autre.as_ref().map(|h| (attr(&g, a), attr(h, a)));
        let echelle = |h: &hdf5::Group| attr(h, "n2")[0] / attr(&g, "n2")[0];
        b.ligne(
            &format!("{p} : perte au départ (relatif)"),
            rel(perte, attr(&g, "perte0")[0]),
            autre
                .as_ref()
                .map(|h| rel(attr(h, "perte0")[0] * echelle(h), attr(&g, "perte0")[0])),
            1e-5,
        );
        let grad = |h: &hdf5::Group| {
            let mut v = Vec::new();
            if reglages.rigide {
                v.extend(attr(h, "grad0_rotation"));
                v.extend(attr(h, "grad0_translation"));
                v.extend(attr(h, "grad0_log_echelle"));
            }
            if deformation {
                v.extend(attr(h, "grad0_warp"));
            }
            v
        };
        let gr_r: Vec<f64> = if reglages.rigide { gr[..7].to_vec() } else { Vec::new() }
            .into_iter()
            .chain(if deformation { gr[7..].to_vec() } else { Vec::new() })
            .collect();
        b.ligne(
            &format!("{p} : gradient au départ (L2 relatif)"),
            rel_l2(&gr_r, &grad(&g)),
            autre.as_ref().map(|h| {
                let e = echelle(h);
                rel_l2(&grad(h).iter().map(|x| x * e).collect::<Vec<_>>(), &grad(&g))
            }),
            1e-4, // amendé le 2026-12-02 (docs/ULF.md, G6)
        );
        // sensibilité du gradient à l'arrondi des positions : translation décalée de 1e-5 voxel de u (1e-5 mm) sur
        // chaque axe (la dérivée de l'interpolation trilinéaire saute aux nœuds)
        let (_, gr2) = perte_gradient_sur_attache(
            &u,
            &plan,
            [0.0; 3],
            [1e-5; 3],
            0.0,
            &zero_c,
            reglages.beta,
            reglages.tranche,
        );
        b.rapport(&format!("{p} : gradient, décalage 1e-5 voxel"), rel_l2(&gr2, &gr), None);
        // recalage complet
        let t0 = Instant::now();
        let r = recaler_sur_attache(&u, &plan, &reglages);
        println!(
            "{p} : {:.0} s ({:.2} s par évaluation ; fmi {:.0} s)",
            t0.elapsed().as_secs_f64(),
            s_pas,
            attr(&g, "secondes")[0]
        );
        let (mf, tf) = (mat(&g, "m"), vec3(&g, "t"));
        let wf: Vec<f64> = g
            .dataset("warp")
            .map(|d| d.read_raw::<f64>().unwrap())
            .unwrap_or_default();
        let dims_fov = plan.op.dims_hr();
        let disp = autre.as_ref().map(|h| {
            let wh: Vec<f64> = h
                .dataset("warp")
                .map(|d| d.read_raw::<f64>().unwrap())
                .unwrap_or_default();
            deplacement_max((&mat(h, "m"), &vec3(h, "t"), &wh), (&mf, &tf, &wf), dims_fov)
        });
        b.ligne(
            &format!("{p} : déplacement induit (mm, max)"),
            deplacement_max((&r.m, &r.t, &r.deformation), (&mf, &tf, &wf), dims_fov),
            disp,
            0.01,
        );
        if reglages.rigide {
            b.rapport(
                &format!("{p} : rotation (°, max)"),
                max_abs(&r.rotation_deg, &attr(&g, "rotation_deg")),
                d("rotation_deg").map(|(x, y)| max_abs(&x, &y)),
            );
            b.rapport(
                &format!("{p} : translation (mm, max)"),
                max_abs(&r.translation_mm, &attr(&g, "translation_mm")),
                d("translation_mm").map(|(x, y)| max_abs(&x, &y)),
            );
            b.rapport(
                &format!("{p} : échelle de lecture (relatif)"),
                rel(r.echelle_lecture, attr(&g, "echelle_lecture")[0]),
                d("echelle_lecture").map(|(x, y)| rel(x[0], y[0])),
            );
        }
    }
    println!("{} mesures tenues sur {}", b.tenus, b.total);
}
