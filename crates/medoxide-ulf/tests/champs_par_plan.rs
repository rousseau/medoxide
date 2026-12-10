//! Plans de champs de vue différents (matrices et pas propres à chaque plan) : repliement sur plusieurs axes de R_p,
//! grille de référence et axes repliés de l'assemblage, grille isotrope du recalage de départ. Avec des champs égaux,
//! chaque fonction rend ce qu'elle rendait avant (un seul axe replié, celui qui encode x en phase).

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::recalage::{boites_iso, iso2mm, iso2mm_champs};
use medoxide_ulf::reechantillonnage::{dims_etendues, indices_replies, Recalage, Reechantillonneur};
use medoxide_ulf::sr::{axe_repli, grille_reference, replis_du_plan};
use ndarray::Array3;
use rustfft::num_complex::Complex64;

fn aleatoire(n: usize, graine: u64) -> Vec<f64> {
    let mut e = graine;
    (0..n)
        .map(|_| {
            e = e.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((e >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

fn en_f64(t: &Tensor<3>) -> Vec<f64> {
    t.clone()
        .try_into_data_dtype(DType::F64)
        .unwrap()
        .iter::<f64>()
        .collect()
}

/// Champs égaux : la référence et les replis d'avant (x étendu à `extension`, seul replié).
#[test]
fn champs_egaux_comme_avant() {
    let noms = ["yz", "zx", "yx"];
    let fines = [[230, 230, 230]; 3];
    let (dims, n_fov) = grille_reference(&noms, &fines, 320);
    assert_eq!((dims, n_fov), ([230, 230, 320], 230));
    for nom in noms {
        let attendu: Vec<(usize, usize)> = axe_repli(nom).map(|a| (a, 320)).into_iter().collect();
        assert_eq!(replis_du_plan(nom, [230, 230, 230], dims), attendu, "{nom}");
    }
    // sans extension : rien de replié
    let (dims, _) = grille_reference(&noms, &fines, 230);
    assert!(noms.iter().all(|n| replis_du_plan(n, [230, 230, 230], dims).is_empty()));
}

/// Champs de la tête (o1 : lecture y 230, phase 1 z 190, phase 2 x 200 ; o2 : lecture z 230, phase 1 x 202, phase 2
/// y 230 ; o3 : lecture y 230, phase 1 x 202, phase 2 z 189) et une axiale à 322 mm selon x.
#[test]
fn champs_de_la_tete() {
    let noms = ["yz", "zx", "yx"];
    let fines = [[230, 190, 200], [230, 202, 230], [230, 202, 189]];
    let (dims, n_fov) = grille_reference(&noms, &fines, 320);
    assert_eq!((dims, n_fov), ([230, 230, 320], 202));
    assert_eq!(replis_du_plan("yz", fines[0], dims), vec![(1, 230), (2, 320)]);
    assert_eq!(replis_du_plan("zx", fines[1], dims), vec![(1, 320)]);
    assert_eq!(replis_du_plan("yx", fines[2], dims), vec![(1, 320), (2, 230)]);
    let fines = [[230, 230, 322], [230, 230, 230], [230, 230, 230]];
    let (dims, n_fov) = grille_reference(&noms, &fines, 320);
    assert_eq!((dims, n_fov), ([230, 230, 322], 322));
    assert!(replis_du_plan("yz", fines[0], dims).is_empty());
    assert_eq!(replis_du_plan("zx", fines[1], dims), vec![(1, 322)]);
}

/// Deux axes repliés : produit scalaire ⟨R u, v⟩ = ⟨u, Rᵀ v⟩, et le repli des deux axes est celui d'un axe puis de
/// l'autre.
#[test]
fn repli_sur_deux_axes() {
    let device = Device::flex();
    let rec = Recalage {
        m: [[0.98, 0.05, 0.0], [-0.04, 1.0, 0.02], [0.0, -0.03, 1.01]],
        t: [0.7, -1.2, 2.3],
        deformation: Vec::new(),
    };
    let (dims_ref, dims_fov) = ([9, 10, 13], [9, 7, 8]);
    let replis = [(1, 10), (2, 13)];
    let r = Reechantillonneur::avec_replis(&rec, dims_ref, dims_fov, &replis, &device, DType::F64);
    assert_eq!(r.n_points(), 9 * 10 * 13);
    let u: Vec<f64> = aleatoire(dims_ref.iter().product(), 1);
    let v: Vec<f64> = aleatoire(dims_fov.iter().product(), 2);
    let ru = en_f64(&r.direct(&Tensor::from_data(
        TensorData::new(u.clone(), dims_ref),
        (&device, DType::F64),
    )));
    let rtv = en_f64(&r.adjoint(&Tensor::from_data(
        TensorData::new(v.clone(), dims_fov),
        (&device, DType::F64),
    )));
    let a: f64 = ru.iter().zip(&v).map(|(x, y)| x * y).sum();
    let b: f64 = u.iter().zip(&rtv).map(|(x, y)| x * y).sum();
    let n = |w: &[f64]| w.iter().map(|x| x * x).sum::<f64>().sqrt();
    assert!((a - b).abs() <= 1e-12 * n(&ru) * n(&v), "{a} {b}");
    // indices : chaque point de la grille étendue tombe dans le champ ; chaque voxel du champ reçoit
    // ∏ (n_ext / N) points à un près
    assert_eq!(dims_etendues(dims_fov, &replis), [9, 10, 13]);
    let idx = indices_replies(dims_fov, &replis);
    let mut compte = vec![0usize; dims_fov.iter().product()];
    for &i in &idx {
        compte[i as usize] += 1;
    }
    assert!(compte.iter().all(|&c| (1..=4).contains(&c)));
    assert_eq!(compte.iter().sum::<usize>(), 9 * 10 * 13);
    // un seul axe : comme `new`
    let r1 = Reechantillonneur::new(&rec, dims_ref, dims_fov, Some((1, 10)), &device, DType::F64);
    let r2 = Reechantillonneur::avec_replis(&rec, dims_ref, dims_fov, &[(1, 10)], &device, DType::F64);
    let w = Tensor::from_data(TensorData::new(u, dims_ref), (&device, DType::F64));
    assert_eq!(en_f64(&r1.direct(&w)), en_f64(&r2.direct(&w)));
}

/// Grille isotrope : champs égaux, c'est iso2mm ; un axe de champ plus grand (o1 à 322 mm) garde son étendue en mm et
/// les autres plans sont complétés de zéros jusqu'à la même boîte.
#[test]
fn grille_isotrope_des_champs() {
    let r = aleatoire(2 * 9 * 7 * 5, 4);
    let u = Array3::from_shape_fn((9, 7, 5), |(i, j, k)| {
        let n = 2 * (35 * i + 5 * j + k);
        Complex64::new(r[n], r[n + 1])
    });
    // pas 2, 18/7, 18/5 : même champ de vue (18 mm) le long des trois axes
    let pas = [2.0, 18.0 / 7.0, 18.0 / 5.0];
    let a = iso2mm(&u);
    let b = iso2mm_champs(&u, pas, 2.0, [9, 9, 9]);
    assert_eq!(a.dim(), b.dim());
    assert!(a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 1e-6));
    // un plan dont l'axe 2 couvre 26 mm (13 voxels de 2 mm) et deux de 18 mm : la boîte commune selon x est de 13
    let boites = boites_iso(
        &[("yz", [9, 9, 5], [2.0, 2.0, 5.2]), ("zx", [9, 9, 9], [2.0, 2.0, 2.0])],
        2.0,
    );
    assert_eq!(boites, vec![[9, 9, 13], [9, 13, 9]]);
    let c = Array3::from_elem((9, 9, 9), Complex64::new(1.0, 0.0));
    let v = iso2mm_champs(&c, [2.0; 3], 2.0, boites[1]);
    assert_eq!(v.dim(), (9, 13, 9));
    // constante au centre, zéros aux bords ajoutés (2 voxels de chaque côté selon l'axe 1)
    assert!((v[[4, 6, 4]] - 1.0).abs() < 1e-6 && v[[4, 0, 4]] == 0.0 && v[[4, 12, 4]] == 0.0);
    assert!((v[[4, 2, 4]] - 1.0).abs() < 1e-6 && (v[[4, 10, 4]] - 1.0).abs() < 1e-6);
}
