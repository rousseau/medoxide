//! Critères G2.1 à G2.3 de l'étape 2 (docs/ULF.md) sur les cas de fmi écrits par `scripts/cas_sr.py` (un fichier par
//! sujet, trois plans chacun), dossier donné par `MEDOXIDE_ULF_SR_CAS` (test ignoré sans lui) :
//! 1. R_p contre `FoldedResampler` : direct et adjoint ≤ 5e-5 (écart relatif L2 ; seuil amendé le 2026-11-30) ;
//!    produit scalaire ≤ 1e-5 ;
//! 2. A_{p,a} contre `SR1mmOperator` (sensibilités initiales de la référence) : direct (entrée : R_p u de fmi) et
//!    adjoint ≤ 1e-5 ; produit scalaire ≤ 1e-5 ;
//! 3. durées d'une application directe et adjointe de R_p et de A_{p,a}, rapportées (après une application à blanc).
//!
//! Plus G3 (`g3_…`), G4.1 (`g4_gradient_conjugue_…`) et G4.2 (`g4_drunet_comme_deepinv`, poids donnés par
//! `MEDOXIDE_ULF_A_PRIORI` et `MEDOXIDE_ULF_DRUNET_GRIS`, fichiers convertis par `scripts/drunet_poids.py`).
//!
//! En `f32` sur CUDA si `MEDOXIDE_ULF_CUDA` (feature `cuda`), sinon sur wgpu si `MEDOXIDE_ULF_GPU`, sinon sur CPU.

use std::path::Path;
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::operateur::Complexe;
use medoxide_ulf::operateur_sr::OperateurSr;
use medoxide_ulf::reechantillonnage::{Recalage, Reechantillonneur};
use ndarray::{Array3, Ix1, Ix2, Ix3};
use rustfft::num_complex::Complex32;

const SEUIL: f64 = 1e-5;
/// Seuil de R_p direct et adjoint, amendé le 2026-11-30 (docs/ULF.md, G2) : 3 fois l'écart CPU–CUDA de la référence.
const SEUIL_R: f64 = 5e-5;
/// Seuil des sensibilités mises à jour (G3.1), amendé le 2026-11-30 (docs/ULF.md) : 3 fois l'écart CPU–CUDA de la
/// référence.
const SEUIL_SENS: f64 = 1e-4;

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

fn vec_f64(t: &Tensor<3>) -> Vec<f64> {
    t.clone()
        .try_into_data_dtype(DType::F64)
        .unwrap()
        .try_to_vec::<f64>()
        .unwrap()
}

fn ecart_r(a: &Tensor<3>, r: &Array3<f32>) -> f64 {
    let v = vec_f64(a);
    let num: f64 = v.iter().zip(r).map(|(x, y)| (x - *y as f64).powi(2)).sum();
    let den: f64 = r.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den).sqrt()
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

fn ps(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Durée (s) de `f`, après une exécution à blanc ; la somme de la sortie, lue sur l'hôte, force le calcul de tout le
/// volume (l'évaluation est paresseuse : lire un seul élément peut n'en calculer qu'une partie).
fn chrono<F: Fn() -> Tensor<3>>(f: F) -> f64 {
    let lire = |t: Tensor<3>| t.sum().into_data();
    lire(f());
    let t0 = Instant::now();
    lire(f());
    t0.elapsed().as_secs_f64()
}

fn verifier_plan(f: &hdf5::File, nom: &str, ext: usize, device: &Device) -> Vec<String> {
    let g = f.group(&format!("plans/{nom}")).unwrap();
    let m = g.dataset("m").unwrap().read::<f32, Ix2>().unwrap();
    let t = g.dataset("t").unwrap().read::<f32, Ix1>().unwrap();
    let deformation: Vec<f64> = match g.dataset("warp") {
        Ok(d) => d.read::<f32, Ix1>().unwrap().iter().map(|&v| v as f64).collect(),
        Err(_) => Vec::new(),
    };
    let rec = Recalage {
        m: std::array::from_fn(|i| std::array::from_fn(|j| m[[i, j]] as f64)),
        t: std::array::from_fn(|i| t[i] as f64),
        deformation,
    };
    let axe: i64 = g.attr("axe_repli").unwrap().read_scalar().unwrap();
    let u_test = reel(f, "u_test");
    let v_test = reel(f, "v_test");
    let dims_ref = [u_test.dim().0, u_test.dim().1, u_test.dim().2];
    let dims_fov = [v_test.dim().0, v_test.dim().1, v_test.dim().2];
    let repli = (axe >= 0).then_some((axe as usize, ext));
    let r = Reechantillonneur::new(&rec, dims_ref, dims_fov, repli, device, DType::F32);
    let (u, v) = (tenseur(&u_test, device), tenseur(&v_test, device));
    let ru = r.direct(&u);
    let rtv = r.adjoint(&v);
    let e_rd = ecart_r(&ru, &reel(&g, "r_direct"));
    let e_ra = ecart_r(&rtv, &reel(&g, "r_adjoint"));
    let (ru64, v64, u64_, rtv64) = (vec_f64(&ru), vec_f64(&v), vec_f64(&u), vec_f64(&rtv));
    let norme = |x: &[f64]| ps(x, x).sqrt();
    let e_rps = (ps(&ru64, &v64) - ps(&u64_, &rtv64)).abs() / (norme(&ru64) * norme(&v64));

    let temps: Vec<f64> = g
        .dataset("temps")
        .unwrap()
        .read::<f32, Ix1>()
        .unwrap()
        .iter()
        .map(|&v| v as f64)
        .collect();
    let op = OperateurSr::new(
        dims_fov,
        &temps,
        tenseur(&reel(&g, "b0_hr"), device),
        tenseur(&reel(&g, "acq"), device),
        device,
        DType::F32,
    )
    .avec_sensibilites(
        complexe(&cplx(&g, "e_reg"), device),
        complexe(&cplx(&g, "e_inv"), device),
    );
    let entree = tenseur(&reel(&g, "r_direct"), device);
    let au = op.direct_reel(&entree);
    let y = [
        complexe(&cplx(f, "y_test_reg"), device),
        complexe(&cplx(f, "y_test_inv"), device),
    ];
    let ahy = op.adjoint(&y);
    let e_ad = ecart_c(&au[0], &cplx(&g, "a_direct_reg")).max(ecart_c(&au[1], &cplx(&g, "a_direct_inv")));
    let e_aa = ecart_c(&ahy, &cplx(&g, "a_adjoint"));
    // Re⟨A x, y⟩ = Re⟨x, Aᴴ y⟩ (x réel : partie réelle de Aᴴ y seulement)
    let gauche: f64 = au
        .iter()
        .zip(&y)
        .map(|(a, b)| ps(&vec_f64(&a.re), &vec_f64(&b.re)) + ps(&vec_f64(&a.im), &vec_f64(&b.im)))
        .sum();
    let x64 = vec_f64(&entree);
    let droite = ps(&x64, &vec_f64(&ahy.re));
    let na: f64 = au
        .iter()
        .map(|a| ps(&vec_f64(&a.re), &vec_f64(&a.re)) + ps(&vec_f64(&a.im), &vec_f64(&a.im)))
        .sum::<f64>()
        .sqrt();
    let ny: f64 = y
        .iter()
        .map(|a| ps(&vec_f64(&a.re), &vec_f64(&a.re)) + ps(&vec_f64(&a.im), &vec_f64(&a.im)))
        .sum::<f64>()
        .sqrt();
    let e_aps = (gauche - droite).abs() / (na * ny);

    let d_rd = chrono(|| r.direct(&u));
    let d_ra = chrono(|| r.adjoint(&v));
    let d_ad = chrono(|| op.direct_reel(&entree)[1].re.clone());
    let d_aa = chrono(|| op.adjoint(&y).re);
    let ligne = format!(
        "{nom} : R direct {e_rd:.2e}, adjoint {e_ra:.2e}, produit scalaire {e_rps:.2e} ; A direct {e_ad:.2e}, adjoint \
         {e_aa:.2e}, produit scalaire {e_aps:.2e} ; durées R {d_rd:.3} s / {d_ra:.3} s, A {d_ad:.3} s / {d_aa:.3} s"
    );
    println!("{ligne}");
    let pire = |l: &[f64]| l.iter().fold(0.0, |m: f64, &v| if v.is_nan() || v > m { v } else { m });
    // NaN compte comme un échec
    if pire(&[e_rd, e_ra]) <= SEUIL_R && pire(&[e_rps, e_ad, e_aa, e_aps]) <= SEUIL {
        Vec::new()
    } else {
        vec![ligne]
    }
}

#[test]
fn comme_fmi_sur_les_cas_de_p1() {
    let Ok(dossier) = std::env::var("MEDOXIDE_ULF_SR_CAS") else {
        eprintln!("MEDOXIDE_ULF_SR_CAS non défini : test ignoré");
        return;
    };
    let (device, nom_disp) = dispositif();
    let mut fichiers: Vec<_> = std::fs::read_dir(&dossier)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "h5"))
        .collect();
    fichiers.sort();
    assert!(!fichiers.is_empty(), "{dossier} : aucun fichier .h5");
    let mut echecs = Vec::new();
    for chemin in &fichiers {
        let f = hdf5::File::open(chemin).unwrap();
        let ext: i64 = f.attr("ext").unwrap().read_scalar().unwrap();
        println!(
            "== {} ({nom_disp})",
            Path::new(chemin).file_name().unwrap().to_string_lossy()
        );
        for plan in ["yz", "xy", "zx"] {
            echecs.extend(verifier_plan(&f, plan, ext as usize, &device));
        }
    }
    assert!(echecs.is_empty(), "au-dessus des seuils : {echecs:#?}");
}

/// Recalage d'un plan lu dans le cas.
fn recalage(g: &hdf5::Group) -> Recalage {
    let m = g.dataset("m").unwrap().read::<f32, Ix2>().unwrap();
    let t = g.dataset("t").unwrap().read::<f32, Ix1>().unwrap();
    Recalage {
        m: std::array::from_fn(|i| std::array::from_fn(|j| m[[i, j]] as f64)),
        t: std::array::from_fn(|i| t[i] as f64),
        deformation: match g.dataset("warp") {
            Ok(d) => d.read::<f32, Ix1>().unwrap().iter().map(|&v| v as f64).collect(),
            Err(_) => Vec::new(),
        },
    }
}

/// Profils de lecture (reg, inv) de la référence ; cas d'avant le miroir (M1) : un seul profil, commun aux deux.
fn profils_ref(g: &hdf5::Group) -> [Vec<f64>; 2] {
    let reg = vecteur(g, "profil_lecture");
    let inv = if g.link_exists("profil_lecture_inv") {
        vecteur(g, "profil_lecture_inv")
    } else {
        reg.clone()
    };
    [reg, inv]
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

/// Critères G3.0 à G3.3 (docs/ULF.md) sur les cas de fmi : profil de lecture et sensibilités initiales (G3.0), poids de
/// zone et K (G3.2), initialisation et support (G3.3), puis une mise à jour des sensibilités et des gains globaux depuis
/// l'état de départ de la référence (G3.1). Seuils : 1e-5 relatif (W : 1e-6 ; gains : 1e-5 absolu ; support : exact ;
/// sensibilités mises à jour : 1e-4, amendé le 2026-11-30).
#[test]
fn g3_comme_fmi_sur_les_cas_de_p1() {
    use medoxide_ulf::initialisation::{support, vers_reference, zero_remplissage};
    use medoxide_ulf::poids::{poids_zone, PonderationK};
    use medoxide_ulf::sensibilites::{
        appliquer_profil, gains_globaux, mettre_a_jour, profils_lecture, sensibilites_initiales,
    };

    let Ok(dossier) = std::env::var("MEDOXIDE_ULF_SR_CAS") else {
        eprintln!("MEDOXIDE_ULF_SR_CAS non défini : test ignoré");
        return;
    };
    let (device, nom_disp) = dispositif();
    let cpu = Device::flex();
    let pas_br = [2.0, 2.0, 230.0 / 45.0];
    let mut fichiers: Vec<_> = std::fs::read_dir(&dossier)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "h5"))
        .collect();
    fichiers.sort();
    let mut echecs = Vec::new();
    let mut verifier = |nom: String, e: f64, seuil: f64| {
        println!("  {nom} : {e:.2e}");
        // NaN compte comme un échec
        if e.partial_cmp(&seuil) != Some(std::cmp::Ordering::Less) && e != seuil {
            echecs.push(format!("{nom} : {e:.2e} > {seuil:e}"));
        }
    };
    for chemin in &fichiers {
        let f = hdf5::File::open(chemin).unwrap();
        let ext = f.attr("ext").unwrap().read_scalar::<i64>().unwrap() as usize;
        let plancher = f.attr("plancher").unwrap().read_scalar::<f64>().unwrap();
        let phase_mm = f.attr("phase_mm").unwrap().read_scalar::<f64>().unwrap();
        println!(
            "== {} ({nom_disp})",
            Path::new(chemin).file_name().unwrap().to_string_lossy()
        );
        let init_ref = reel(&f, "init");
        let dims_ref = [init_ref.dim().0, init_ref.dim().1, init_ref.dim().2];
        let y_test = [
            complexe(&cplx(&f, "y_test_reg"), &device),
            complexe(&cplx(&f, "y_test_inv"), &device),
        ];
        let mut init: Option<Tensor<3>> = None;
        let mut ops = Vec::new();
        let mut vs = Vec::new();
        let mut ys = Vec::new();
        let mut profils = Vec::new();
        let masque = reel(&f, "masque");
        let z = tenseur(&init_ref, &device) * tenseur(&masque, &device);
        for plan in ["yz", "xy", "zx"] {
            let g = f.group(&format!("plans/{plan}")).unwrap();
            let rec = recalage(&g);
            let axe: i64 = g.attr("axe_repli").unwrap().read_scalar().unwrap();
            let repli = (axe >= 0).then_some((axe as usize, ext));
            let temps = vecteur(&g, "temps");
            // G3.0
            let profil = profils_lecture(&vecteur(&g, "profil_bruit"), 230);
            let p_ref = profils_ref(&g);
            for (a, (p, r)) in ["reg", "inv"].iter().zip(profil.iter().zip(&p_ref)) {
                let e = (p.iter().zip(r).map(|(a, b)| (a - b).powi(2)).sum::<f64>()
                    / r.iter().map(|b| b * b).sum::<f64>())
                .sqrt();
                verifier(format!("{plan} profil de lecture {a}"), e, SEUIL);
            }
            let vers_cpu64 = |a: Array3<Complex32>| {
                let d = a.dim();
                let v = |f: fn(&Complex32) -> f32| {
                    Tensor::<3>::from_data(
                        TensorData::new(a.iter().map(|z| f(z) as f64).collect::<Vec<_>>(), [d.0, d.1, d.2]),
                        (&cpu, DType::F64),
                    )
                };
                Complexe::new(v(|z| z.re), v(|z| z.im))
            };
            let k = [vers_cpu64(cplx(&g, "k_reg")), vers_cpu64(cplx(&g, "k_inv"))];
            let b0 = reel(&g, "b0_br");
            let b0 = Tensor::<3>::from_data(
                TensorData::new(
                    b0.iter().map(|&v| v as f64).collect::<Vec<_>>(),
                    [b0.dim().0, b0.dim().1, b0.dim().2],
                ),
                (&cpu, DType::F64),
            );
            let c0 = sensibilites_initiales(&k, &temps, &b0, pas_br, [230, 230, 230], &device, DType::F32);
            let e = ecart_c(&c0[0], &cplx(&g, "e_reg")).max(ecart_c(&c0[1], &cplx(&g, "e_inv")));
            verifier(format!("{plan} sensibilités initiales"), e, SEUIL);
            // G3.2
            let w = poids_zone(&rec, [115, 115, 45], pas_br, plancher);
            let w_ref = reel(&g, "w_zone");
            let e = (w
                .iter()
                .zip(w_ref.iter())
                .map(|(a, b)| (a - *b as f64).powi(2))
                .sum::<f64>()
                / w_ref.iter().map(|b| (*b as f64).powi(2)).sum::<f64>())
            .sqrt();
            verifier(format!("{plan} poids de zone"), e, 1e-6);
            let kp = PonderationK::new(&w, [115, 115, 45], &device, DType::F32);
            let e = ecart_c(&kp.appliquer(&y_test[0]), &cplx(&g, "k_test_reg"))
                .max(ecart_c(&kp.appliquer(&y_test[1]), &cplx(&g, "k_test_inv")));
            verifier(format!("{plan} K"), e, SEUIL);
            // G3.3 (somme des plans)
            let zf = zero_remplissage(&tenseur(&reel(&g, "u_br"), &device), [230, 230, 230]);
            let r = vers_reference(&zf, &rec, dims_ref, repli, DType::F32);
            init = Some(match init {
                Some(s) => s + r,
                None => r,
            });
            // état de départ de G3.1
            let op = OperateurSr::new(
                [230, 230, 230],
                &temps,
                tenseur(&reel(&g, "b0_hr"), &device),
                tenseur(&reel(&g, "acq"), &device),
                &device,
                DType::F32,
            )
            .avec_sensibilites(
                complexe(&cplx(&g, "e_reg"), &device),
                complexe(&cplx(&g, "e_inv"), &device),
            );
            let rp = Reechantillonneur::new(&rec, dims_ref, [230, 230, 230], repli, &device, DType::F32);
            vs.push(rp.direct(&z));
            ys.push([
                complexe(&cplx(&g, "k_reg"), &device),
                complexe(&cplx(&g, "k_inv"), &device),
            ]);
            ops.push(op);
            profils.push(p_ref);
        }
        let init = init.unwrap() / 3.0;
        verifier("initialisation".into(), ecart_r(&init, &init_ref), SEUIL);
        let s = support(dims_ref, 230, &device, DType::F32);
        verifier("support".into(), ecart_r(&s, &masque), 0.0);
        // G3.1
        for ((op, v), (y, p)) in ops.iter_mut().zip(&vs).zip(ys.iter().zip(&profils)) {
            let c = mettre_a_jour(op, v, y, phase_mm, true);
            op.fixer_sensibilites(appliquer_profil(&c, p));
        }
        let gains = gains_globaux(&mut ops, &vs, &ys);
        let h = f.group("hqs_0").unwrap();
        let g_ref = vecteur(&h, "gains");
        let e = gains.iter().zip(&g_ref).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        println!("  gains {gains:?} (fmi {g_ref:?})");
        verifier("gains globaux".into(), e, SEUIL);
        for (op, plan) in ops.iter().zip(["yz", "xy", "zx"]) {
            let c = op.sensibilites().unwrap();
            let e = ecart_c(&c[0], &cplx(&h, &format!("e_reg_{plan}")))
                .max(ecart_c(&c[1], &cplx(&h, &format!("e_inv_{plan}"))));
            verifier(format!("{plan} sensibilités mises à jour"), e, SEUIL_SENS);
        }
    }
    assert!(echecs.is_empty(), "au-dessus des seuils : {echecs:#?}");
}

/// Critère G4.1 (docs/ULF.md) : depuis l'état de la première itération HQS de la référence (sensibilités mises à jour
/// de `hqs_0`, z = init · masque, α), 6 itérations du gradient conjugué sur (masque · normal · masque + α) u =
/// masque · second membre + α z : ≤ 1e-4 de `u_cg`. Rapportés aussi : second membre et opérateur normal appliqué à
/// `u_test` (diagnostic, sans seuil propre).
#[test]
fn g4_gradient_conjugue_comme_fmi() {
    use medoxide_ulf::multiplan::{gradient_conjugue, normal, second_membre, PlanSr};
    use medoxide_ulf::poids::{poids_zone, PonderationK};

    let Ok(dossier) = std::env::var("MEDOXIDE_ULF_SR_CAS") else {
        eprintln!("MEDOXIDE_ULF_SR_CAS non défini : test ignoré");
        return;
    };
    let (device, nom_disp) = dispositif();
    let mut fichiers: Vec<_> = std::fs::read_dir(&dossier)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "h5"))
        .collect();
    fichiers.sort();
    let mut echecs = Vec::new();
    for chemin in &fichiers {
        let f = hdf5::File::open(chemin).unwrap();
        let ext = f.attr("ext").unwrap().read_scalar::<i64>().unwrap() as usize;
        let plancher = f.attr("plancher").unwrap().read_scalar::<f64>().unwrap();
        let n_cg = f.attr("n_cg").unwrap().read_scalar::<i64>().unwrap() as usize;
        println!(
            "== {} ({nom_disp})",
            Path::new(chemin).file_name().unwrap().to_string_lossy()
        );
        let h = f.group("hqs_0").unwrap();
        let alpha = h.attr("alpha").unwrap().read_scalar::<f64>().unwrap();
        let init = reel(&f, "init");
        let dims_ref = [init.dim().0, init.dim().1, init.dim().2];
        let masque = tenseur(&reel(&f, "masque"), &device);
        let z = tenseur(&init, &device) * masque.clone();
        let plans: Vec<PlanSr> = ["yz", "xy", "zx"]
            .iter()
            .map(|plan| {
                let g = f.group(&format!("plans/{plan}")).unwrap();
                let rec = recalage(&g);
                let axe: i64 = g.attr("axe_repli").unwrap().read_scalar().unwrap();
                let repli = (axe >= 0).then_some((axe as usize, ext));
                let op = OperateurSr::new(
                    [230, 230, 230],
                    &vecteur(&g, "temps"),
                    tenseur(&reel(&g, "b0_hr"), &device),
                    tenseur(&reel(&g, "acq"), &device),
                    &device,
                    DType::F32,
                )
                .avec_sensibilites(
                    complexe(&cplx(&h, &format!("e_reg_{plan}")), &device),
                    complexe(&cplx(&h, &format!("e_inv_{plan}")), &device),
                );
                let w = poids_zone(&rec, [115, 115, 45], [2.0, 2.0, 230.0 / 45.0], plancher);
                PlanSr {
                    r: Reechantillonneur::new(&rec, dims_ref, [230, 230, 230], repli, &device, DType::F32),
                    op,
                    k: Some(PonderationK::new(&w, [115, 115, 45], &device, DType::F32)),
                    poids: g.attr("poids").unwrap().read_scalar::<f64>().unwrap(),
                    y: [
                        complexe(&cplx(&g, "k_reg"), &device),
                        complexe(&cplx(&g, "k_inv"), &device),
                    ],
                    profil: None,
                }
            })
            .collect();
        let b = second_membre(&plans) * masque.clone();
        println!("  second membre : {:.2e}", ecart_r(&b, &reel(&h, "second_membre")));
        let u_test = tenseur(&reel(&f, "u_test"), &device);
        let nt = normal(&plans, &(u_test * masque.clone())) * masque.clone();
        println!(
            "  opérateur normal (u_test) : {:.2e}",
            ecart_r(&nt, &reel(&h, "normal_test"))
        );
        let t0 = Instant::now();
        let u = gradient_conjugue(
            |v| normal(&plans, &(v.clone() * masque.clone())) * masque.clone() + v.clone() * alpha,
            &(b + z.clone() * alpha),
            &z,
            n_cg,
        );
        let e = ecart_r(&u, &reel(&h, "u_cg"));
        println!(
            "  gradient conjugué ({n_cg} itérations, {:.1} s) : {e:.2e}",
            t0.elapsed().as_secs_f64()
        );
        if e.partial_cmp(&1e-4) != Some(std::cmp::Ordering::Less) && e != 1e-4 {
            echecs.push(format!("{} : {e:.2e}", chemin.display()));
        }
    }
    assert!(echecs.is_empty(), "au-dessus de 1e-4 : {echecs:#?}");
}

/// G4.2 : DRUNet contre deepinv sur le lot de coupes du cas (poids affinés si `MEDOXIDE_ULF_A_PRIORI`, poids gris si
/// `MEDOXIDE_ULF_DRUNET_GRIS`) ; débruitage 2,5D de max(u_cg, 0) de la première itération HQS (poids affinés) contre
/// `hqs_0/z`. Seuil 1e-4 relatif.
#[test]
fn g4_drunet_comme_deepinv() {
    use medoxide_ulf::drunet::{debruiter_volume, Drunet, SHA256_GRIS};
    use ndarray::Ix4;

    const SEUIL_DRUNET: f64 = 1e-4;
    let Ok(dossier) = std::env::var("MEDOXIDE_ULF_SR_CAS") else {
        eprintln!("MEDOXIDE_ULF_SR_CAS non défini : test ignoré");
        return;
    };
    let (device, nom_disp) = dispositif();
    let mut modeles = Vec::new();
    match Drunet::a_priori(&device) {
        Ok(m) => modeles.push(("sortie_a_priori", m)),
        Err(e) => eprintln!("a priori : {e} (ignoré)"),
    }
    if let Ok(chemin) = std::env::var("MEDOXIDE_ULF_DRUNET_GRIS") {
        modeles.push((
            "sortie_gris",
            Drunet::charger(Path::new(&chemin), Some(SHA256_GRIS), &device).unwrap(),
        ));
    }
    let mut fichiers: Vec<_> = std::fs::read_dir(&dossier)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "h5"))
        .collect();
    fichiers.sort();
    let mut echecs = Vec::new();
    for chemin in &fichiers {
        let f = hdf5::File::open(chemin).unwrap();
        let nom = Path::new(chemin).file_name().unwrap().to_string_lossy().to_string();
        println!("== {nom} ({nom_disp})");
        let d = f.group("drunet").unwrap();
        let sigma = d.attr("sigma").unwrap().read_scalar::<f64>().unwrap();
        let lire4 = |n: &str| d.dataset(n).unwrap().read::<f32, Ix4>().unwrap();
        let entree = lire4("entree");
        let dims = entree.dim();
        let dims = [dims.0, dims.1, dims.2, dims.3];
        let x = Tensor::<4>::from_data(
            TensorData::new(entree.iter().copied().collect::<Vec<_>>(), dims),
            (&device, DType::F32),
        );
        for (sortie, modele) in &modeles {
            let t0 = Instant::now();
            let y = modele.forward(x.clone(), sigma);
            let v: Vec<f64> = y.try_into_data_dtype(DType::F64).unwrap().try_to_vec::<f64>().unwrap();
            let duree = t0.elapsed().as_secs_f64();
            let r = lire4(sortie);
            let num: f64 = v.iter().zip(r.iter()).map(|(a, b)| (a - *b as f64).powi(2)).sum();
            let den: f64 = r.iter().map(|b| (*b as f64).powi(2)).sum();
            let e = (num / den).sqrt();
            println!("  DRUNet {sortie} (lot {dims:?}) : {e:.2e} ({duree:.2} s)");
            if e > SEUIL_DRUNET {
                echecs.push(format!("{nom} {sortie} : {e:.2e}"));
            }
        }
        if let Some((_, modele)) = modeles.iter().find(|(s, _)| *s == "sortie_a_priori") {
            let h = f.group("hqs_0").unwrap();
            let sigma_k = h.attr("sigma_k").unwrap().read_scalar::<f64>().unwrap();
            let u = tenseur(&reel(&h, "u_cg"), &device).clamp_min(0.0);
            let t0 = Instant::now();
            let z = debruiter_volume(modele, &u, sigma_k, &[0, 1, 2]);
            let e = ecart_r(&z, &reel(&h, "z"));
            println!("  débruitage 2,5D : {e:.2e} ({:.1} s)", t0.elapsed().as_secs_f64());
            if e > SEUIL_DRUNET {
                echecs.push(format!("{nom} 2,5D : {e:.2e}"));
            }
        }
    }
    assert!(echecs.is_empty(), "G4.2 : {echecs:?}");
}

/// Plans d'un cas à leur état de départ (sensibilités initiales de la référence, profil de lecture, K, poids w_p),
/// comme `mo_sr1mm.main` avant `pnp_multi`.
fn plans_initiaux(f: &hdf5::File, device: &Device) -> Vec<medoxide_ulf::multiplan::PlanSr> {
    use medoxide_ulf::multiplan::PlanSr;
    use medoxide_ulf::poids::{poids_zone, PonderationK};

    let ext = f.attr("ext").unwrap().read_scalar::<i64>().unwrap() as usize;
    let plancher = f.attr("plancher").unwrap().read_scalar::<f64>().unwrap();
    let init = reel(f, "init");
    let dims_ref = [init.dim().0, init.dim().1, init.dim().2];
    let pas_br = [2.0, 2.0, 230.0 / 45.0];
    ["yz", "xy", "zx"]
        .iter()
        .map(|plan| {
            let g = f.group(&format!("plans/{plan}")).unwrap();
            let rec = recalage(&g);
            let axe: i64 = g.attr("axe_repli").unwrap().read_scalar().unwrap();
            let repli = (axe >= 0).then_some((axe as usize, ext));
            let op = OperateurSr::new(
                [230, 230, 230],
                &vecteur(&g, "temps"),
                tenseur(&reel(&g, "b0_hr"), device),
                tenseur(&reel(&g, "acq"), device),
                device,
                DType::F32,
            )
            .avec_sensibilites(
                complexe(&cplx(&g, "e_reg"), device),
                complexe(&cplx(&g, "e_inv"), device),
            );
            let w = poids_zone(&rec, [115, 115, 45], pas_br, plancher);
            PlanSr {
                r: Reechantillonneur::new(&rec, dims_ref, [230, 230, 230], repli, device, DType::F32),
                op,
                k: Some(PonderationK::new(&w, [115, 115, 45], device, DType::F32)),
                poids: g.attr("poids").unwrap().read_scalar::<f64>().unwrap(),
                y: [
                    complexe(&cplx(&g, "k_reg"), device),
                    complexe(&cplx(&g, "k_inv"), device),
                ],
                profil: Some(profils_ref(&g)),
            }
        })
        .collect()
}

/// G4.3 (sans a priori) et G4.4 (avec, `MEDOXIDE_ULF_SR_MODE=avec` et `MEDOXIDE_ULF_A_PRIORI`) : PnP-HQS complet
/// depuis l'état de départ du cas, volumes finaux (α = 1 et 0,5) contre les exécutions de la référence, fichiers
/// `<cas>_<sans|avec>_a_priori_<k>.h5` de `MEDOXIDE_ULF_SR_REF` (`scripts/volumes_sr.py`). Seuil de G4.3 : 1e-3, ou
/// 3 fois l'écart entre exécutions s'il est plus grand. Seuil de G4.4 (amendé, α = 0,5) : écart à la référence de P1
/// (`k = 0`) ≤ 3 fois celui des exécutions `c64_<cas>_<k>.h5` (coordonnées de R_p en `f64`). Dans les deux cas, écart
/// aux données de chaque plan dans [min, max] des exécutions élargi de 0,5 %.
#[test]
fn g4_pnp_hqs_comme_fmi() {
    use medoxide_ulf::drunet::{debruiter_volume, Drunet};
    use medoxide_ulf::hqs::{ecart_aux_donnees, melange, pnp_hqs, ReglagesHqs};

    let (Ok(dossier), Ok(refs)) = (
        std::env::var("MEDOXIDE_ULF_SR_CAS"),
        std::env::var("MEDOXIDE_ULF_SR_REF"),
    ) else {
        eprintln!("MEDOXIDE_ULF_SR_CAS ou MEDOXIDE_ULF_SR_REF non défini : test ignoré");
        return;
    };
    let avec = std::env::var("MEDOXIDE_ULF_SR_MODE").is_ok_and(|m| m == "avec");
    let mode = if avec { "avec_a_priori" } else { "sans_a_priori" };
    let (device, nom_disp) = dispositif();
    let modele = avec.then(|| Drunet::a_priori(&device).unwrap());
    let mut fichiers: Vec<_> = std::fs::read_dir(&dossier)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|e| e == "h5"))
        .collect();
    fichiers.sort();
    let mut echecs = Vec::new();
    for chemin in &fichiers {
        let f = hdf5::File::open(chemin).unwrap();
        let cas = chemin.file_stem().unwrap().to_string_lossy().to_string();
        println!("== {cas} {mode} ({nom_disp})");
        let lire = |n: &str| f.attr(n).unwrap().read_scalar::<f64>().unwrap();
        let reglages = ReglagesHqs {
            n_iter: lire("n_iter") as usize,
            n_cg: lire("n_cg") as usize,
            lam: lire("lam"),
            sigma_debut: lire("sigma_debut"),
            sigma_fin: lire("sigma_fin"),
            lissage_phase_mm: lire("phase_mm"),
            ..ReglagesHqs::default()
        };
        let mut plans = plans_initiaux(&f, &device);
        let init = tenseur(&reel(&f, "init"), &device);
        let masque = tenseur(&reel(&f, "masque"), &device);
        let t0 = Instant::now();
        let (z, u) = pnp_hqs(
            &mut plans,
            &init,
            &masque,
            lire("sigma_hr"),
            lire("sigma_y"),
            &reglages,
            |u, s| match &modele {
                Some(m) => debruiter_volume(m, &u.clone().clamp_min(0.0), s, &[0, 1, 2]),
                None => u.clone(),
            },
            |it| {
                println!(
                    "  itération {:2} : σ_k {:.3}, gains {:?} ({:.0} s)",
                    it.k,
                    it.sigma_k,
                    it.gains.iter().map(|g| (g * 1e3).round() / 1e3).collect::<Vec<_>>(),
                    t0.elapsed().as_secs_f64()
                )
            },
        );
        let refs_dossier = &refs;
        let mut runs: Vec<_> = std::fs::read_dir(refs_dossier)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(&format!("{cas}_{mode}_"))
            })
            .collect();
        runs.sort();
        assert!(!runs.is_empty(), "aucune exécution de référence pour {cas} {mode}");
        for alpha in ["1", "0.5"] {
            let v = melange(&z, &u, alpha.parse().unwrap());
            let refs: Vec<Array3<f32>> = runs
                .iter()
                .map(|r| {
                    hdf5::File::open(r)
                        .unwrap()
                        .dataset(&format!("a{alpha}"))
                        .unwrap()
                        .read::<f32, Ix3>()
                        .unwrap()
                })
                .collect();
            let ecarts: Vec<f64> = refs.iter().map(|r| ecart_r(&v, r)).collect();
            let mut entre = 0.0f64;
            for i in 0..refs.len() {
                for j in i + 1..refs.len() {
                    let num: f64 = refs[i]
                        .iter()
                        .zip(refs[j].iter())
                        .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                        .sum();
                    let den: f64 = refs[j].iter().map(|b| (*b as f64).powi(2)).sum();
                    entre = entre.max((num / den).sqrt());
                }
            }
            let e = ecarts.iter().copied().fold(0.0, f64::max);
            let liste: Vec<String> = ecarts.iter().map(|e| format!("{e:.2e}")).collect();
            println!(
                "  α = {alpha} : écart aux exécutions [{}] (entre exécutions {entre:.2e})",
                liste.join(", ")
            );
            if !avec {
                let seuil = 1e-3f64.max(3.0 * entre);
                if e.is_nan() || e > seuil {
                    echecs.push(format!("{cas} α = {alpha} : {e:.2e} > {seuil:.2e}"));
                }
                continue;
            }
            // G4.4 (amendé) : écart à la référence de P1 (`_0`) ≤ 3 fois celui des exécutions de fmi avec les
            // coordonnées de R_p en `f64` (`c64_<cas>_<k>.h5`) ; seuil appliqué à α = 0,5
            let i0 = runs
                .iter()
                .position(|r| r.file_stem().unwrap().to_string_lossy().ends_with("_0"))
                .expect("référence de P1 (_0) absente");
            let c64: Vec<f64> = std::fs::read_dir(refs_dossier)
                .unwrap()
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .unwrap()
                        .to_string_lossy()
                        .starts_with(&format!("c64_{cas}_"))
                })
                .map(|p| {
                    let c = hdf5::File::open(&p)
                        .unwrap()
                        .dataset(&format!("a{alpha}"))
                        .unwrap()
                        .read::<f32, Ix3>()
                        .unwrap();
                    let num: f64 = c
                        .iter()
                        .zip(refs[i0].iter())
                        .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                        .sum();
                    let den: f64 = refs[i0].iter().map(|b| (*b as f64).powi(2)).sum();
                    (num / den).sqrt()
                })
                .collect();
            assert!(!c64.is_empty(), "aucune exécution c64_{cas}_* pour le seuil de G4.4");
            let seuil = 3.0 * c64.iter().copied().fold(0.0, f64::max);
            let e0 = ecarts[i0];
            println!("  α = {alpha} : écart à la référence de P1 {e0:.2e}, seuil G4.4 {seuil:.2e}");
            if alpha == "0.5" && (e0.is_nan() || e0 > seuil) {
                echecs.push(format!("{cas} α = {alpha} : {e0:.2e} > {seuil:.2e}"));
            }
        }
        // écart aux données de chaque plan (α = 0,5) dans [min, max] des exécutions élargi de 0,5 %
        let v = melange(&z, &u, 0.5);
        for (p, plan) in plans.iter().zip(["yz", "xy", "zx"]) {
            let g = f.group(&format!("plans/{plan}")).unwrap();
            let e = ecart_aux_donnees(
                &p.op,
                &p.r.direct(&v),
                &p.y,
                &vecteur(&g, "profil_bruit"),
                &tenseur(&reel(&g, "acq"), &device),
            );
            let r: Vec<f64> = runs
                .iter()
                .map(|r| {
                    hdf5::File::open(r)
                        .unwrap()
                        .attr(&format!("ecart_{plan}"))
                        .unwrap()
                        .read_scalar::<f64>()
                        .unwrap()
                })
                .collect();
            let (min, max) = (
                r.iter().copied().fold(f64::MAX, f64::min),
                r.iter().copied().fold(f64::MIN, f64::max),
            );
            println!("  écart aux données {plan} : {e:.4} (exécutions [{min:.4}, {max:.4}])");
            if !(e >= min * 0.995 && e <= max * 1.005) {
                echecs.push(format!("{cas} écart aux données {plan} : {e:.4}"));
            }
        }
        println!("  durée totale {:.0} s", t0.elapsed().as_secs_f64());
    }
    assert!(echecs.is_empty(), "G4.3 / G4.4 : {echecs:?}");
}
