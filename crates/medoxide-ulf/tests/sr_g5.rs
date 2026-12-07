//! Critères G5.1 et G5.2 de l'étape 2 (docs/ULF.md) sur les sujets de P1. Données :
//! - `MEDOXIDE_ULF_G5` : un dossier par cas (`<cas>/ismrmrd/` : les six fichiers ISMRMRD ; `<cas>/recalage.h5`,
//!   `scripts/recalage_h5.py` ; `<cas>/etape1_p1/<plan>.h5`, étape 1 de P1, `scripts/etape1_h5.py`) ;
//! - `MEDOXIDE_ULF_SR_CAS` : les cas de fmi (`<cas>.h5`, `scripts/cas_sr.py`), qui servent de référence ;
//! - `MEDOXIDE_ULF_RHO` (facultatif) : fichier `<cas>.h5` de `scripts/rho_fmi.py` (tirages de ρ par fmi).
//!
//! G5.1 (CPU, `f64`) : profil du bruit, σ_p, lignes acquises, acq, w_p, σ_y ≤ 1e-6 ; ρ dans ± 3 erreurs-types de la
//! moyenne des tirages de fmi. G5.2 (dispositif du test, `f32`) : états de départ du cas (profil de lecture,
//! sensibilités initiales, K_p, R_p, A_{p,a}, initialisation, support) aux seuils de G2 et G3.

use std::path::Path;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::bruit::ModeleBruit;
use medoxide_ulf::operateur::Complexe;
use medoxide_ulf::sr::{assembler, plans_depuis_fichiers, ReglagesSr};
use ndarray::{Array3, Ix1, Ix3};
use rustfft::num_complex::Complex32;

const SEUIL_BRUIT: f64 = 1e-6;
const SEUIL: f64 = 1e-5;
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

fn vecteur(g: &hdf5::Group, nom: &str) -> Vec<f64> {
    g.dataset(nom)
        .unwrap()
        .read::<f32, Ix1>()
        .unwrap()
        .iter()
        .map(|&v| v as f64)
        .collect()
}

fn attr(g: &hdf5::Location, nom: &str) -> f64 {
    g.attr(nom).unwrap().read_scalar::<f64>().unwrap()
}

fn vec_f64(t: &Tensor<3>) -> Vec<f64> {
    t.clone()
        .try_into_data_dtype(DType::F64)
        .unwrap()
        .try_to_vec::<f64>()
        .unwrap()
}

fn ecart_v(a: &[f64], r: &[f64]) -> f64 {
    let num: f64 = a.iter().zip(r).map(|(x, y)| (x - y).powi(2)).sum();
    let den: f64 = r.iter().map(|y| y * y).sum();
    (num / den).sqrt()
}

fn ecart_r(a: &Tensor<3>, r: &Array3<f32>) -> f64 {
    ecart_v(&vec_f64(a), &r.iter().map(|&v| v as f64).collect::<Vec<_>>())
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

/// Cas présents dans les deux dossiers.
fn cas() -> Option<Vec<(String, std::path::PathBuf, hdf5::File)>> {
    let (Ok(g5), Ok(refs)) = (std::env::var("MEDOXIDE_ULF_G5"), std::env::var("MEDOXIDE_ULF_SR_CAS")) else {
        eprintln!("MEDOXIDE_ULF_G5 ou MEDOXIDE_ULF_SR_CAS non défini : test ignoré");
        return None;
    };
    let mut out: Vec<_> = std::fs::read_dir(&g5)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .filter_map(|p| {
            let nom = p.file_name()?.to_string_lossy().to_string();
            let f = Path::new(&refs).join(format!("{nom}.h5"));
            f.exists().then(|| (nom, p.clone(), hdf5::File::open(f).unwrap()))
        })
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    assert!(
        !out.is_empty(),
        "aucun cas commun à MEDOXIDE_ULF_G5 et MEDOXIDE_ULF_SR_CAS"
    );
    Some(out)
}

fn verifier(echecs: &mut Vec<String>, nom: String, e: f64, seuil: f64) {
    let ok = !e.is_nan() && e <= seuil;
    println!(
        "  {nom} : {e:.2e} (seuil {seuil:.0e}){}",
        if ok { "" } else { "  ÉCHEC" }
    );
    if !ok {
        echecs.push(format!("{nom} : {e:.2e}"));
    }
}

#[test]
fn g5_1_modele_de_bruit_comme_fmi() {
    let Some(cas) = cas() else { return };
    let mut echecs = Vec::new();
    for (nom, dossier, f) in &cas {
        println!("== {nom}");
        let plans = plans_depuis_fichiers(
            &dossier.join("ismrmrd"),
            &dossier.join("recalage.h5"),
            &dossier.join("etape1_p1"),
        )
        .unwrap();
        for p in &plans {
            let g = f.group(&format!("plans/{}", p.nom)).unwrap();
            let b = &ModeleBruit::depuis_entrees(&p.entrees).unwrap();
            let n = &p.nom;
            verifier(
                &mut echecs,
                format!("{n} profil"),
                ecart_v(&b.profil, &vecteur(&g, "profil_bruit")),
                SEUIL_BRUIT,
            );
            let s_ref = attr(&g, "sigma");
            verifier(
                &mut echecs,
                format!("{n} σ_p"),
                (b.sigma / s_ref - 1.0).abs(),
                SEUIL_BRUIT,
            );
            let acq_ref = reel(&g, "acq");
            let lignes_ref = acq_ref.map_axis(ndarray::Axis(0), |l| l.iter().any(|&v| v != 0.0));
            let diff = b.lignes.iter().zip(lignes_ref.iter()).filter(|(a, b)| a != b).count();
            verifier(
                &mut echecs,
                format!("{n} lignes acquises (différences)"),
                diff as f64,
                0.0,
            );
            let acq = b.acq();
            verifier(
                &mut echecs,
                format!("{n} acq"),
                ecart_v(
                    &acq.iter().copied().collect::<Vec<_>>(),
                    &acq_ref.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                ),
                SEUIL_BRUIT,
            );
        }
        let device = Device::flex();
        // ρ, w_p, σ_y : depuis l'assemblage (sans les volumes, qui demandent le dispositif : voir G5.2)
        let bruits: Vec<ModeleBruit> = plans
            .iter()
            .map(|p| ModeleBruit::depuis_entrees(&p.entrees).unwrap())
            .collect();
        let sigmas: Vec<f64> = bruits.iter().map(|b| b.sigma).collect();
        let yz = plans.iter().position(|p| p.nom == "yz").unwrap();
        for (p, s) in plans.iter().zip(&sigmas) {
            let g = f.group(&format!("plans/{}", p.nom)).unwrap();
            verifier(
                &mut echecs,
                format!("{} w_p", p.nom),
                (sigmas[yz] / s / attr(&g, "poids") - 1.0).abs(),
                SEUIL_BRUIT,
            );
        }
        let b = &bruits[yz];
        let acq = b.acq();
        let sigma_y = sigmas[yz] / (acq.iter().map(|v| v * v).sum::<f64>() / acq.len() as f64).sqrt();
        verifier(
            &mut echecs,
            "σ_y".into(),
            (sigma_y / attr(f, "sigma_y") - 1.0).abs(),
            SEUIL_BRUIT,
        );
        let rho = medoxide_ulf::bruit::rapport_sigma_hr(&b.profil, &b.fenetre, 230);
        let rho_ref = attr(f, "rapport_hr");
        println!("  ρ : {rho:.6} (fmi, quatre tirages, utilisé par la référence : {rho_ref:.6})");
        if let Ok(fr) = std::env::var("MEDOXIDE_ULF_RHO") {
            let fr = hdf5::File::open(Path::new(&fr).join(format!("{nom}.h5"))).unwrap();
            let tirages = fr.dataset("tirages").unwrap().read::<f64, Ix1>().unwrap();
            let n = tirages.len() as f64;
            let m = tirages.sum() / n;
            let et = (tirages.iter().map(|t| (t - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
            println!(
                "  ρ de fmi : moyenne de {n} tirages de l'estimateur à quatre réalisations {m:.6}, écart-type {et:.2e}, \
                 erreur-type {:.2e}",
                et / n.sqrt()
            );
            verifier(
                &mut echecs,
                "ρ (en erreurs-types)".into(),
                (rho - m).abs() / (et / n.sqrt()),
                3.0,
            );
        }
        drop(device);
    }
    assert!(echecs.is_empty(), "G5.1 : {echecs:?}");
}

#[test]
fn g5_2_assemblage_comme_fmi() {
    let Some(cas) = cas() else { return };
    let (device, nom_disp) = dispositif();
    let mut echecs = Vec::new();
    for (nom, dossier, f) in &cas {
        println!("== {nom} ({nom_disp})");
        let plans = plans_depuis_fichiers(
            &dossier.join("ismrmrd"),
            &dossier.join("recalage.h5"),
            &dossier.join("etape1_p1"),
        )
        .unwrap();
        let reglages = ReglagesSr {
            extension: f.attr("ext").unwrap().read_scalar::<i64>().unwrap() as usize,
            plancher_poids: Some(attr(f, "plancher")),
            ..ReglagesSr::default()
        };
        let pb = assembler(&plans, &reglages, &device).unwrap();
        verifier(
            &mut echecs,
            "σ_y".into(),
            (pb.sigma_y / attr(f, "sigma_y") - 1.0).abs(),
            SEUIL_BRUIT,
        );
        println!(
            "  σ_HR {:.6} (fmi {:.6} ; rapport des ρ {:.6})",
            pb.sigma_hr,
            attr(f, "sigma_hr"),
            pb.rapport_hr / attr(f, "rapport_hr")
        );
        let y_test = [
            complexe(&cplx(f, "y_test_reg"), &device),
            complexe(&cplx(f, "y_test_inv"), &device),
        ];
        let u_test = tenseur(&reel(f, "u_test"), &device);
        for (n, p) in pb.noms.iter().zip(&pb.plans) {
            let g = f.group(&format!("plans/{n}")).unwrap();
            verifier(
                &mut echecs,
                format!("{n} w_p"),
                (p.poids / attr(&g, "poids") - 1.0).abs(),
                SEUIL_BRUIT,
            );
            // cas d'avant le miroir (M1) : un seul profil, commun à reg et inv
            let reg = vecteur(&g, "profil_lecture");
            let inv = if g.link_exists("profil_lecture_inv") {
                vecteur(&g, "profil_lecture_inv")
            } else {
                reg.clone()
            };
            for (a, (pr, r)) in ["reg", "inv"]
                .iter()
                .zip(p.profil.as_ref().unwrap().iter().zip([&reg, &inv]))
            {
                verifier(&mut echecs, format!("{n} profil de lecture {a}"), ecart_v(pr, r), SEUIL);
            }
            let c = p.op.sensibilites().unwrap();
            let e = ecart_c(&c[0], &cplx(&g, "e_reg")).max(ecart_c(&c[1], &cplx(&g, "e_inv")));
            verifier(&mut echecs, format!("{n} sensibilités initiales"), e, SEUIL);
            let k = p.k.as_ref().unwrap();
            let e = ecart_c(&k.appliquer(&y_test[0]), &cplx(&g, "k_test_reg"))
                .max(ecart_c(&k.appliquer(&y_test[1]), &cplx(&g, "k_test_inv")));
            verifier(&mut echecs, format!("{n} K"), e, SEUIL);
            verifier(
                &mut echecs,
                format!("{n} R_p direct"),
                ecart_r(&p.r.direct(&u_test), &reel(&g, "r_direct")),
                SEUIL_R,
            );
            // A_{p,a} assemblé (b0 à 1 mm, acq, sensibilités initiales) sur l'entrée de G2.2
            let a = p.op.direct_reel(&tenseur(&reel(&g, "r_direct"), &device));
            let e = ecart_c(&a[0], &cplx(&g, "a_direct_reg")).max(ecart_c(&a[1], &cplx(&g, "a_direct_inv")));
            verifier(&mut echecs, format!("{n} A direct"), e, SEUIL);
            let e = ecart_c(&p.y[0], &cplx(&g, "k_reg")).max(ecart_c(&p.y[1], &cplx(&g, "k_inv")));
            verifier(&mut echecs, format!("{n} mesures"), e, SEUIL_BRUIT);
        }
        verifier(
            &mut echecs,
            "initialisation".into(),
            ecart_r(&pb.init, &reel(f, "init")),
            SEUIL,
        );
        verifier(
            &mut echecs,
            "support".into(),
            ecart_r(&pb.masque, &reel(f, "masque")),
            0.0,
        );
    }
    assert!(echecs.is_empty(), "G5.2 : {echecs:?}");
}
