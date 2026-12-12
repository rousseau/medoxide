//! J1.3 (docs/ULF.md, section J) sur un petit cas synthétique, deux contrastes × deux plans, en `f64` :
//! - gradient de la perte (champ commun f et coefficients par acquisition) contre les différences finies centrées :
//!   écart relatif ≤ 1e-4 ;
//! - données simulées avec un champ connu (un champ d'aimant commun + degré ≤ 2 propre à chaque acquisition), départ
//!   dans des champs « de l'étape 1 » faux de 25 Hz RMS par plan : J1 ramène l'erreur des champs posés sous la moitié
//!   de celle du départ, et l'attache baisse ;
//! - plans de grilles différentes (matrice et champ de vue propres à chaque plan, axes de phase repliés) et contrastes
//!   de références différentes : gradient exact, grille du champ couvrant la plus grande référence, champs améliorés.

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::jointe_contrastes::{estimer, Contraste, ProblemeJ1, ReglagesJ1, ECHELLE_HARMONIQUES_MM};
use medoxide_ulf::multiplan::PlanSr;
use medoxide_ulf::operateur::Complexe;
use medoxide_ulf::operateur_sr::OperateurSr;
use medoxide_ulf::reechantillonnage::{Recalage, Reechantillonneur};

type M3 = [[f64; 3]; 3];

const REF: [usize; 3] = [16, 14, 12];

fn tenseur(v: Vec<f64>, dims: [usize; 3], device: &Device) -> Tensor<3> {
    Tensor::from_data(TensorData::new(v, dims), (device, DType::F64))
}

fn valeurs(t: &Tensor<3>) -> Vec<f64> {
    t.clone().into_data().iter::<f64>().collect()
}

fn appliquer(m: &M3, t: &[f64; 3], x: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|j| m[i][j] * x[j]).sum::<f64>() + t[i])
}

/// Champ d'aimant vrai (Hz), x en mm dans la référence du premier contraste.
fn champ_vrai(x: [f64; 3]) -> f64 {
    40.0 * (x[0] / 9.0).sin() + 25.0 * (x[1] / 7.0).cos() * (x[2] / 11.0).cos() + 3.0 * x[1]
}

fn harmoniques(g: [f64; 3]) -> [f64; 9] {
    let [x, y, z] = g.map(|v| v / ECHELLE_HARMONIQUES_MM);
    [
        1.0,
        x,
        y,
        z,
        x * y,
        x * z,
        y * z,
        x * x - y * y,
        2.0 * z * z - x * x - y * y,
    ]
}

/// Image d'un contraste sur sa grille de référence `dims` (blobs placés depuis le coin, comme pour [`REF`]).
fn image(c: usize, dims: [usize; 3]) -> Vec<f64> {
    let mut v = Vec::new();
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            for k in 0..dims[2] {
                let x = [i, j, k].map(|q| q as f64);
                let blob =
                    |c0: [f64; 3], r: f64| (-(0..3).map(|a| (x[a] - c0[a]).powi(2)).sum::<f64>() / (2.0 * r * r)).exp();
                let a = blob([8.0, 7.0, 6.0], 4.0);
                let b = blob([5.0, 9.0, 4.0], 1.8);
                let d = blob([11.0, 5.0, 8.0], 2.2);
                v.push(if c == 0 {
                    a + 0.8 * b - 0.4 * d
                } else {
                    0.7 * a - 0.5 * b + 0.9 * d
                });
            }
        }
    }
    v
}

struct Plan {
    nom: &'static str,
    recalage: Recalage,
    dims_hr: [usize; 3],
    /// Axes de phase repliés ((axe natif, n_ext)) ; vide : aucun.
    replis: Vec<(usize, usize)>,
}

/// Référence du contraste `ci` : la même pour tous, ou, avec des grilles différentes, plus longue selon l'axe 2 pour le
/// second.
fn reference(ci: usize, grilles_differentes: bool) -> [usize; 3] {
    if grilles_differentes && ci == 1 {
        [16, 14, 16]
    } else {
        REF
    }
}

/// Plans du contraste `ci` ; avec des grilles différentes, chaque plan a sa matrice et son champ de vue, ses axes de
/// phase plus courts que la référence repliés (comme `sr::replis_du_plan`).
fn plans_grilles(ci: usize, grilles_differentes: bool) -> Vec<Plan> {
    let mut ps = plans();
    if grilles_differentes {
        let (yz, zx) = if ci == 0 {
            // référence 16 × 14 × 12 : yz réduit selon ses deux phases, zx lu sur 12 mm seulement
            (([16, 12, 10], vec![(1, 14), (2, 12)]), ([12, 16, 12], vec![]))
        } else {
            // référence 16 × 14 × 16 : yz plus court selon x (phase 2), zx de pleine taille
            (([16, 14, 12], vec![(2, 16)]), ([14, 16, 16], vec![]))
        };
        (ps[0].dims_hr, ps[0].replis) = yz;
        (ps[1].dims_hr, ps[1].replis) = zx;
    }
    ps
}

fn plans() -> Vec<Plan> {
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    // second plan : lecture le long du deuxième axe de la référence (permutation), léger décalage
    let perm = [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]];
    vec![
        Plan {
            nom: "yz",
            recalage: Recalage {
                m: id,
                t: [0.0; 3],
                deformation: vec![],
            },
            dims_hr: [16, 14, 12],
            replis: vec![],
        },
        Plan {
            nom: "zx",
            recalage: Recalage {
                m: perm,
                t: [0.4, -0.3, 0.2],
                deformation: vec![],
            },
            dims_hr: [14, 16, 12],
            replis: vec![],
        },
    ]
}

/// Champs vrais (reg, inv) d'un plan, et champs « de l'étape 1 » (faux) pour le départ.
fn champs_plan(
    p: &Plan,
    vers_premier: &(M3, [f64; 3]),
    coeffs: &[[f64; 9]; 2],
    graine: f64,
) -> ([Vec<f64>; 2], Vec<f64>) {
    let d = p.dims_hr;
    let mut vrais = [Vec::new(), Vec::new()];
    let mut faux = Vec::new();
    for i in 0..d[0] {
        for j in 0..d[1] {
            for k in 0..d[2] {
                let g = [i, j, k]
                    .iter()
                    .zip(d)
                    .map(|(&q, n)| q as f64 - (n / 2) as f64)
                    .collect::<Vec<_>>();
                let g = [g[0], g[1], g[2]];
                let x = appliquer(&vers_premier.0, &vers_premier.1, p.recalage.vers_reference(g));
                let f = champ_vrai(x);
                let y = harmoniques(g);
                for a in 0..2 {
                    vrais[a].push(f + (0..9).map(|q| coeffs[a][q] * y[q]).sum::<f64>());
                }
                let erreur = 25.0 * ((g[0] + graine) / 5.0).sin() * ((g[1] - graine) / 6.0).cos() + 10.0;
                faux.push(f + erreur);
            }
        }
    }
    (vrais, faux)
}

fn temps(l: usize) -> Vec<f64> {
    (0..l).map(|i| (i as f64 - (l / 2) as f64) * 4e-4).collect()
}

/// Deux contrastes, deux plans chacun ; mesures simulées avec les champs vrais ; opérateurs au départ « étape 1 ».
fn cas(device: &Device) -> (Vec<Contraste>, Vec<[Vec<f64>; 2]>) {
    cas_grilles(device, false)
}

/// [`cas`], avec des grilles propres à chaque plan et à chaque contraste si `grilles_differentes`.
fn cas_grilles(device: &Device, grilles_differentes: bool) -> (Vec<Contraste>, Vec<[Vec<f64>; 2]>) {
    let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let c = 0.02f64.cos();
    let s = 0.02f64.sin();
    let vers: [(M3, [f64; 3]); 2] = [
        (id, [0.0; 3]),
        ([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], [0.3, -0.2, 0.1]),
    ];
    let mut contrastes = Vec::new();
    let mut vrais_tous = Vec::new();
    for (ci, vp) in vers.iter().enumerate() {
        let dims_ref = reference(ci, grilles_differentes);
        let u = tenseur(image(ci, dims_ref), dims_ref, device);
        let mut plans_sr = Vec::new();
        let mut recalages = Vec::new();
        let mut noms = Vec::new();
        for (pi, p) in plans_grilles(ci, grilles_differentes).into_iter().enumerate() {
            let coeffs: [[f64; 9]; 2] = std::array::from_fn(|a| {
                std::array::from_fn(|q| 8.0 * ((ci * 31 + pi * 7 + a * 3 + q) as f64 * 1.7).sin())
            });
            let (vrais, faux) = champs_plan(&p, vp, &coeffs, (ci * 2 + pi) as f64);
            let br = [p.dims_hr[0] / 2, p.dims_hr[1] / 2 + 1, p.dims_hr[2] / 2];
            let acq = tenseur(vec![1.0; br.iter().product()], br, device);
            let r = Reechantillonneur::avec_replis(&p.recalage, dims_ref, p.dims_hr, &p.replis, device, DType::F64);
            let t = temps(br[0]);
            let vrai = OperateurSr::new(
                p.dims_hr,
                &t,
                tenseur(vrais[0].clone(), p.dims_hr, device),
                acq.clone(),
                device,
                DType::F64,
            )
            .avec_b0_par_acquisition(
                tenseur(vrais[0].clone(), p.dims_hr, device),
                tenseur(vrais[1].clone(), p.dims_hr, device),
            );
            let y = vrai.direct_reel(&r.direct(&u));
            let un = || {
                let o = tenseur(vec![1.0; p.dims_hr.iter().product()], p.dims_hr, device);
                Complexe::new(o.clone(), o.zeros_like())
            };
            let op = OperateurSr::new(p.dims_hr, &t, tenseur(faux, p.dims_hr, device), acq, device, DType::F64)
                .avec_sensibilites(un(), un());
            plans_sr.push(PlanSr {
                r,
                op,
                k: None,
                poids: 1.0,
                y,
                profil: None,
            });
            recalages.push(p.recalage);
            noms.push(p.nom.to_string());
            vrais_tous.push(vrais);
        }
        contrastes.push(Contraste {
            nom: ["t1w", "t2w"][ci].to_string(),
            noms_plans: noms,
            plans: plans_sr,
            u,
            vers_premier: *vp,
            recalages,
            sigma_ref: 0.01,
        });
    }
    (contrastes, vrais_tous)
}

fn reglages() -> ReglagesJ1 {
    ReglagesJ1 {
        pas_mm: 2.0,
        n_pas: 250,
        lr_hz: 2.0,
        lissage_sensibilites_mm: 4.0,
        gain: false,
        ..ReglagesJ1::default()
    }
}

/// Erreur RMS (Hz) des champs posés dans les opérateurs contre les champs vrais, dans l'objet (|u| vu par le plan).
fn erreur_champs(contrastes: &[Contraste], vrais: &[[Vec<f64>; 2]]) -> f64 {
    let (mut s, mut n) = (0.0, 0.0);
    let mut q = 0;
    for c in contrastes {
        for p in &c.plans {
            let v = valeurs(&p.r.direct(&c.u));
            let max = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            for (ba, va) in p.op.b0().iter().zip(&vrais[q]) {
                let b = valeurs(ba);
                for ((bi, vi), wi) in b.iter().zip(va).zip(&v) {
                    if wi.abs() > 0.2 * max {
                        s += (bi - vi).powi(2);
                        n += 1.0;
                    }
                }
            }
            q += 1;
        }
    }
    (s / n).sqrt()
}

/// Plus grand écart relatif du gradient aux différences finies centrées (nœuds du champ de plus fort gradient et
/// quelques coefficients).
fn ecart_gradient(grilles_differentes: bool) -> f64 {
    let device = Device::flex();
    let (mut contrastes, _) = cas_grilles(&device, grilles_differentes);
    let pb = ProblemeJ1::nouveau(&mut contrastes, &reglages(), &device);
    let (f, coeffs) = pb.depart();
    let (_, g_f, g_c) = pb.perte_gradient(&mut contrastes, &f, &coeffs);
    let mut perte = |f: &[f64], c: &[[Vec<f64>; 2]]| pb.perte_gradient(&mut contrastes, f, c).0;
    let mut pire: f64 = 0.0;
    // champ : les nœuds de plus fort gradient
    let mut ordre: Vec<usize> = (0..f.len()).collect();
    ordre.sort_by(|&a, &b| g_f[b].abs().total_cmp(&g_f[a].abs()));
    let h = 1e-3;
    for &i in ordre.iter().take(6) {
        let (mut p, mut m) = (f.clone(), f.clone());
        p[i] += h;
        m[i] -= h;
        let fd = (perte(&p, &coeffs) - perte(&m, &coeffs)) / (2.0 * h);
        let e = (g_f[i] - fd).abs() / fd.abs();
        println!("f[{i}] : {:.6e} contre {fd:.6e} ({e:.1e})", g_f[i]);
        pire = pire.max(e);
    }
    for (pl, a, k) in [(0, 0, 0), (1, 1, 2), (2, 0, 8), (3, 1, 4)] {
        let (mut p, mut m) = (coeffs.clone(), coeffs.clone());
        p[pl][a][k] += h;
        m[pl][a][k] -= h;
        let fd = (perte(&f, &p) - perte(&f, &m)) / (2.0 * h);
        let an = g_c[pl][a * 9 + k];
        let e = (an - fd).abs() / fd.abs();
        println!("c[{pl}][{a}][{k}] : {an:.6e} contre {fd:.6e} ({e:.1e})");
        pire = pire.max(e);
    }
    pire
}

#[test]
fn gradient_contre_differences_finies_f64() {
    let pire = ecart_gradient(false);
    assert!(pire <= 1e-4, "écart relatif {pire:.2e}");
}

/// Plans de grilles différentes (matrices, champs de vue, axes de phase repliés) et contrastes de références
/// différentes : le problème s'assemble, la grille du champ couvre la plus grande référence, le gradient reste exact et
/// J1 rapproche les champs des champs vrais.
#[test]
fn grilles_differentes_par_plan_et_par_contraste() {
    let pire = ecart_gradient(true);
    assert!(pire <= 1e-4, "écart relatif {pire:.2e}");
    let device = Device::flex();
    let (mut contrastes, vrais) = cas_grilles(&device, true);
    let dims: Vec<[usize; 3]> = contrastes
        .iter()
        .flat_map(|c| c.plans.iter().map(|p| p.op.dims_hr()))
        .collect();
    assert_eq!(dims, vec![[16, 12, 10], [12, 16, 12], [16, 14, 12], [14, 16, 16]]);
    let pb = ProblemeJ1::nouveau(&mut contrastes, &reglages(), &device);
    // pas de 2 mm : ⌈n / 2⌉ + 4 le long de chaque axe de la plus grande référence (16 × 14 × 16)
    assert_eq!(pb.dims_grossiere(), [12, 11, 12]);
    let avant = erreur_champs(&contrastes, &vrais);
    let r = estimer(&mut contrastes, &reglages(), &device);
    let apres = erreur_champs(&contrastes, &vrais);
    println!("grilles différentes : erreur des champs {avant:.2} → {apres:.2} Hz RMS");
    assert!(apres <= 0.5 * avant, "{avant:.2} → {apres:.2} Hz");
    let somme = |v: &[f64]| v.iter().sum::<f64>();
    assert!(somme(&r.attache_fin) < somme(&r.attache_etape1));
}

#[test]
fn champ_commun_retrouve_sur_donnees_simulees() {
    let device = Device::flex();
    let (mut contrastes, vrais) = cas(&device);
    let avant = erreur_champs(&contrastes, &vrais);
    let r = estimer(&mut contrastes, &reglages(), &device);
    let apres = erreur_champs(&contrastes, &vrais);
    println!(
        "erreur des champs : {avant:.2} → {apres:.2} Hz RMS ; attache étape 1 {:?} → départ {:?} → fin {:?}",
        r.attache_etape1, r.attache_depart, r.attache_fin
    );
    assert!(apres <= 0.5 * avant, "{avant:.2} → {apres:.2} Hz");
    // départ par défaut : exactement les champs de l'étape 1
    assert_eq!(r.attache_depart, r.attache_etape1);
    let somme = |v: &[f64]| v.iter().sum::<f64>();
    assert!(somme(&r.attache_fin) < somme(&r.attache_etape1));
}
