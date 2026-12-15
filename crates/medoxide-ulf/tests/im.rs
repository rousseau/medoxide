//! Information mutuelle dans medoxide (docs/ULF.md, « Information mutuelle dans medoxide »), critères 1 et 2 : parité
//! avec l'IM locale de Robin (fmi `main`, f14429b), références écrites par `scripts/cas_im.py`.
//!
//! - Critère 1, fonction IM (`tests/donnees/im_fonction.h5`) : bornes et fenêtres (masse, moment) à ≤ 1e-12 relatif,
//!   boîtes identiques ; valeur et gradients par rapport aux deux images à ≤ 1e-12 en `f64` et ≤ 1e-5 en `f32` (écarts
//!   relatifs L2).
//! - Critère 2, terme B0 en IM à travers la coupure du graphe (`tests/donnees/im_terme.h5`, entrées de
//!   `pertes_synthetique.h5`) : méthode B (`evaluer_b0`) et terme `b0` de la jointe (`evaluer`), valeur à ≤ 1e-10 et
//!   ∂/∂b0 à ≤ 1e-8 en `f64` ; en `f32`, 1e-5 et 1e-4, ou deux fois l'écart de PyTorch float32 au float64.

use std::path::{Path, PathBuf};

use burn::prelude::*;
use burn::tensor::DType;
use medoxide_ulf::im::{Cout, ImLocale, ReglagesIm};
use medoxide_ulf::pertes::{depuis_tenseur, evaluer, evaluer_b0, vers_tenseur, Donnees};
use medoxide_ulf::Reel;
use ndarray::{Array1, Array2, Array3, Ix1, Ix2, Ix3};
use rustfft::num_complex::Complex64;

fn donnees(nom: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/donnees").join(nom)
}

fn dtype<T: Reel>() -> DType {
    if std::mem::size_of::<T>() == 8 {
        DType::F64
    } else {
        DType::F32
    }
}

fn scalaire(t: Tensor<1>) -> f64 {
    t.try_into_data_dtype(DType::F64).unwrap().try_to_vec::<f64>().unwrap()[0]
}

fn ecart(a: impl Iterator<Item = f64> + Clone, r: impl Iterator<Item = f64> + Clone) -> f64 {
    let num = a.zip(r.clone()).map(|(x, y)| (x - y).powi(2)).sum::<f64>().sqrt();
    let den = r.map(|y| y * y).sum::<f64>().sqrt();
    if den == 0.0 {
        num
    } else {
        num / den
    }
}

fn rel(a: f64, r: f64) -> f64 {
    if r == 0.0 {
        a.abs()
    } else {
        ((a - r) / r).abs()
    }
}

/// Réglage d'un groupe `reglage_<i>` : (σ mm, classes, masse minimale).
fn reglage(g: &hdf5::Group) -> (f64, usize, f64) {
    let a = |n: &str| g.attr(n).unwrap().read_scalar::<f64>().unwrap();
    (a("sigma_mm"), a("classes") as usize, a("masse_min"))
}

fn groupes(f: &hdf5::File) -> Vec<hdf5::Group> {
    let mut noms: Vec<String> = f
        .member_names()
        .unwrap()
        .into_iter()
        .filter(|n| n.starts_with("reglage_"))
        .collect();
    noms.sort();
    noms.iter().map(|n| f.group(n).unwrap()).collect()
}

/// Bornes et fenêtres de `im` contre la référence du groupe `g` ; rend l'écart relatif le plus grand.
fn verifier_preparation(im: &ImLocale, g: &hdf5::Group, dims: [usize; 3]) -> f64 {
    let bornes = g.dataset("bornes").unwrap().read::<f64, Ix2>().unwrap();
    let mut pire: f64 = 0.0;
    for (i, (bas, haut)) in im.bornes.iter().enumerate() {
        pire = pire.max(rel(*bas, bornes[[i, 0]])).max(rel(*haut, bornes[[i, 1]]));
    }
    let lire_i = |n: &str| g.dataset(&format!("fenetres/{n}")).unwrap().read::<i64, Ix2>().unwrap();
    let lire_f = |n: &str| g.dataset(&format!("fenetres/{n}")).unwrap().read::<f64, Ix1>().unwrap();
    let (debut, fin, masse, moment): (Array2<i64>, Array2<i64>, Array1<f64>, Array1<f64>) =
        (lire_i("debut"), lire_i("fin"), lire_f("masse"), lire_f("moment"));
    assert_eq!(im.fenetres.len(), masse.len(), "nombre de fenêtres");
    for (j, f) in im.fenetres.iter().enumerate() {
        for a in 0..3 {
            assert_eq!(f.debut[a] as i64, debut[[j, a]], "fenêtre {j}, début de l'axe {a}");
            assert_eq!(f.fin[a] as i64, fin[[j, a]], "fenêtre {j}, fin de l'axe {a}");
        }
        let mut m = 0.0;
        let mut k = 0;
        for i0 in f.debut[0]..f.fin[0] {
            for i1 in f.debut[1]..f.fin[1] {
                for i2 in f.debut[2]..f.fin[2] {
                    m += f.poids[k] * ((i0 * dims[1] + i1) * dims[2] + i2 + 1) as f64;
                    k += 1;
                }
            }
        }
        pire = pire.max(rel(f.masse, masse[j])).max(rel(m / f.masse, moment[j]));
    }
    pire
}

/// Critère 1 en précision T : écarts (préparation, valeur, ∂/∂a, ∂/∂b) de chaque réglage.
fn ecarts_fonction<T: Reel>() -> Vec<[f64; 4]> {
    let f = hdf5::File::open(donnees("im_fonction.h5")).unwrap();
    let r = |n: &str| f.dataset(n).unwrap().read::<f64, Ix3>().unwrap();
    let (a, b) = (r("a"), r("b"));
    let masque = f.dataset("masque").unwrap().read::<u8, Ix3>().unwrap().mapv(|m| m != 0);
    let e = f.dataset("espacement_mm").unwrap().read_raw::<f64>().unwrap();
    let dims: [usize; 3] = a.dim().into();
    let device = Device::flex().autodiff();
    groupes(&f)
        .iter()
        .map(|g| {
            let (sigma, classes, masse) = reglage(g);
            let reglages = ReglagesIm {
                sigma_mm: sigma,
                classes,
                masse_min: masse,
            };
            let im = ImLocale::nouveau(&a, &b, &masque, [e[0], e[1], e[2]], reglages, &device, dtype::<T>());
            let prep = verifier_preparation(&im, g, dims);
            let vers = |x: &Array3<f64>| vers_tenseur(x, &device, dtype::<T>()).require_grad();
            let (ta, tb) = (vers(&a), vers(&b));
            let v = im.im(ta.clone(), tb.clone());
            let valeur = scalaire(v.clone());
            let grads = v.backward();
            let grad = |t: &Tensor<3>| depuis_tenseur::<T>(t.grad(&grads).map(Tensor::from_inner).unwrap());
            let (ga, gb) = (grad(&ta), grad(&tb));
            let s = |n: &str| g.dataset(n).unwrap().read_scalar::<f64>().unwrap();
            let rg = |n: &str| g.dataset(n).unwrap().read::<f64, Ix3>().unwrap();
            let e = [
                prep,
                rel(valeur, s("valeur")),
                ecart(ga.iter().map(|x| x.to_f64().unwrap()), rg("grad_a").iter().copied()),
                ecart(gb.iter().map(|x| x.to_f64().unwrap()), rg("grad_b").iter().copied()),
            ];
            println!(
                "  σ {sigma} mm, {classes} classes : {} fenêtres, IM {valeur:.12} (Robin {:.12}), écarts {:.1e} {:.1e} {:.1e} {:.1e}",
                im.fenetres.len(),
                s("valeur"),
                e[0],
                e[1],
                e[2],
                e[3]
            );
            e
        })
        .collect()
}

#[test]
fn im_fonction_comme_robin() {
    println!("f64");
    let e64 = ecarts_fonction::<f64>();
    println!("f32");
    let e32 = ecarts_fonction::<f32>();
    let mut echecs = Vec::new();
    for (i, (a, b)) in e64.iter().zip(&e32).enumerate() {
        if a[0] > 1e-12 || b[0] > 1e-12 {
            echecs.push(format!("réglage {i} : préparation {:.1e} / {:.1e} > 1e-12", a[0], b[0]));
        }
        for q in 1..4 {
            if a[q] > 1e-12 {
                echecs.push(format!("réglage {i} f64 [{q}] : {:.1e} > 1e-12", a[q]));
            }
            if b[q] > 1e-5 {
                echecs.push(format!("réglage {i} f32 [{q}] : {:.1e} > 1e-5", b[q]));
            }
        }
    }
    assert!(echecs.is_empty(), "hors seuil :\n{}", echecs.join("\n"));
}

/// Critère 2 en précision T : par réglage, (préparation, [valeur, ∂/∂b0] de la méthode B, [valeur, ∂/∂b0] de la jointe),
/// et les écarts de PyTorch float32 (valeur, ∂/∂b0).
fn ecarts_terme<T: Reel>(entrees: &Path, references: &Path) -> Vec<(f64, [f64; 4], [f64; 2])> {
    let e = hdf5::File::open(entrees).unwrap();
    let c = |n: &str| e.dataset(n).unwrap().read::<Complex64, Ix3>().unwrap();
    let (k_reg, k_inv, u) = (c("k_reg"), c("k_inv"), c("u"));
    let b0 = e.dataset("b0").unwrap().read::<f64, Ix3>().unwrap();
    let temps = e.dataset("temps").unwrap().read::<f64, Ix1>().unwrap();
    let h = e.dataset("espacement_mm").unwrap().read_raw::<f64>().unwrap();
    let f = hdf5::File::open(references).unwrap();
    let device = Device::flex().autodiff();
    let dt = dtype::<T>();
    groupes(&f)
        .iter()
        .map(|g| {
            let (sigma, classes, masse_min) = reglage(g);
            let cout = Cout::Im(ReglagesIm {
                sigma_mm: sigma,
                classes,
                masse_min,
            });
            let d = Donnees::<T>::nouveau_cout(&k_reg, &k_inv, temps.as_slice().unwrap(), [h[0], h[1], h[2]], cout, &device);
            let prep = verifier_preparation(d.im.as_ref().unwrap(), g, d.dims);
            let s = |n: &str| g.dataset(n).unwrap().read_scalar::<f64>().unwrap();
            let ref_g = g.dataset("grad_b0").unwrap().read::<f64, Ix3>().unwrap();
            let gb = |x: Array3<T>| ecart(x.iter().map(|v| v.to_f64().unwrap()), ref_g.iter().copied());
            let vers = |x: Array3<f64>| vers_tenseur(&x, &device, dt).require_grad();
            // méthode B
            let tb0 = vers(b0.clone());
            let (terme, _, coupure) = evaluer_b0(&d, &tb0);
            let vb = scalaire(terme.clone());
            let grads = terme.backward();
            let g_b = depuis_tenseur::<T>(coupure.gradient(&d, &grads));
            // terme b0 de la jointe
            let (u_re, u_im, tb0) = (vers(u.mapv(|z| z.re)), vers(u.mapv(|z| z.im)), vers(b0.clone()));
            let (termes, coupure) = evaluer(&d, &u_re, &u_im, &tb0);
            let vj = scalaire(termes.b0.clone());
            let grads = termes.b0.backward();
            let (_, g_j) = coupure.gradients(&d, &grads);
            let direct = tb0.grad(&grads).map_or_else(|| Array3::<T>::zeros(d.dims), depuis_tenseur::<T>);
            let g_j = &depuis_tenseur::<T>(g_j) + &direct;
            let r = [rel(vb, s("valeur")), gb(g_b), rel(vj, s("valeur")), gb(g_j)];
            let p = [s("ecart_pytorch_f32/valeur"), s("ecart_pytorch_f32/grad_b0")];
            println!(
                "  σ {sigma} mm, {classes} classes : {} fenêtres, terme {vb:+.12} (fmi {:+.12}), préparation {prep:.1e}, \
                 méthode B {:.1e} {:.1e}, jointe {:.1e} {:.1e} (PyTorch f32 {:.1e} {:.1e})",
                d.im.as_ref().unwrap().fenetres.len(),
                s("valeur"),
                r[0],
                r[1],
                r[2],
                r[3],
                p[0],
                p[1]
            );
            (prep, r, p)
        })
        .collect()
}

fn verifier_terme(entrees: &Path, references: &Path) {
    println!("{} — f64", references.display());
    let e64 = ecarts_terme::<f64>(entrees, references);
    println!("{} — f32", references.display());
    let e32 = ecarts_terme::<f32>(entrees, references);
    let mut echecs = Vec::new();
    for (i, ((p64, a, _), (p32, b, plancher))) in e64.iter().zip(&e32).enumerate() {
        if *p64 > 1e-12 || *p32 > 1e-12 {
            echecs.push(format!("réglage {i} : préparation {p64:.1e} / {p32:.1e} > 1e-12"));
        }
        for (q, (s64, s32, pl)) in [
            (1e-10, 1e-5, plancher[0]),
            (1e-8, 1e-4, plancher[1]),
            (1e-10, 1e-5, plancher[0]),
            (1e-8, 1e-4, plancher[1]),
        ]
        .into_iter()
        .enumerate()
        {
            if a[q] > s64 {
                echecs.push(format!("réglage {i} f64 [{q}] : {:.1e} > {s64:.0e}", a[q]));
            }
            let limite = f64::max(s32, 2.0 * pl);
            if b[q] > limite {
                echecs.push(format!("réglage {i} f32 [{q}] : {:.1e} > {limite:.1e}", b[q]));
            }
        }
    }
    assert!(
        echecs.is_empty(),
        "{} hors seuil :\n{}",
        references.display(),
        echecs.join("\n")
    );
}

#[test]
fn terme_b0_im_comme_fmi() {
    verifier_terme(&donnees("pertes_synthetique.h5"), &donnees("im_terme.h5"));
}

/// Plans réels : `MEDOXIDE_ULF_P1_IM` désigne un dossier de `im_terme_<plan>.h5` (`scripts/cas_im.py terme`) et
/// `MEDOXIDE_ULF_P1_PERTES` celui des `pertes_<plan>.h5` correspondants (hors dépôt).
#[test]
fn terme_b0_im_comme_fmi_plans_reels() {
    let (Ok(im), Ok(pertes)) = (
        std::env::var("MEDOXIDE_ULF_P1_IM"),
        std::env::var("MEDOXIDE_ULF_P1_PERTES"),
    ) else {
        eprintln!("MEDOXIDE_ULF_P1_IM ou MEDOXIDE_ULF_P1_PERTES absent : test sur plans réels sauté");
        return;
    };
    let mut fichiers: Vec<_> = std::fs::read_dir(&im)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("im_terme_"))
        .collect();
    fichiers.sort();
    assert!(!fichiers.is_empty(), "{im} : aucun im_terme_*.h5");
    for r in fichiers {
        let plan = r.file_name().unwrap().to_string_lossy().replace("im_terme_", "pertes_");
        verifier_terme(&Path::new(&pertes).join(plan), &r);
    }
}
