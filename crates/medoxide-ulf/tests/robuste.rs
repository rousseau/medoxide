//! Attache robuste : facteurs de Cauchy d'une énergie résiduelle synthétique (bruit plus un trait fort).

use medoxide_ulf::robuste::{facteurs_cauchy, lisser, ReglagesRobustes};
use ndarray::Array3;

/// Bruit complexe gaussien d'écart-type 1 (énergie |e|², loi exponentielle de moyenne 2), plus un trait de
/// 20 voxels dont l'énergie vaut 30 fois celle du bruit : le trait tombe sous 1/3, le bruit reste au-dessus de 0,75
/// (1 / (1 + 1/c²) = 0,8 pour un voxel de bruit à c = 2).
#[test]
fn trait_attenue_bruit_garde() {
    let dims = (40, 40, 12);
    // générateur congruentiel : pas de dépendance pour un test
    let mut graine: u64 = 12345;
    let mut alea = || {
        graine = graine
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((graine >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut e = Array3::from_shape_fn(dims, |_| -2.0 * alea().ln());
    for i in 10..30 {
        e[[i, 20, 6]] = 60.0;
    }
    let r = ReglagesRobustes::default();
    let f = facteurs_cauchy(&e, &r);
    let trait_max = (10..30).map(|i| f[[i, 20, 6]]).fold(0.0, f64::max);
    let mut loin: Vec<f64> = f
        .indexed_iter()
        .filter(|((_, j, k), _)| (*j as i64 - 20).abs() > 4 || (*k as i64 - 6).abs() > 4)
        .map(|(_, v)| *v)
        .collect();
    loin.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_loin = loin[loin.len() / 2];
    assert!(trait_max < 1.0 / 3.0, "trait : facteur max {trait_max}");
    assert!(med_loin > 0.75, "bruit : facteur médian {med_loin}");
}

/// Le lissage garde la somme (noyau normalisé) loin des bords et laisse une constante inchangée.
#[test]
fn lissage_constante() {
    let v = Array3::from_elem((9, 9, 9), 3.0);
    let l = lisser(&v, 1.0);
    assert!(l.iter().all(|x| (x - 3.0).abs() < 1e-12));
}
