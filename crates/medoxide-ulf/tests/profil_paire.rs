//! Rapport d'intensité reg / inv le long de la lecture (`sensibilites::mettre_a_jour` puis `appliquer_profil`), sur des
//! données synthétiques sans bruit : y_a = A(p_a u), p_reg profil asymétrique, p_inv son miroir. Les gains estimés portent
//! déjà p_reg / p_inv ; avec un profil par acquisition, le rapport des sensibilités vaut son carré, avec le profil commun
//! (`profils_paire`) il est retrouvé.

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_ulf::operateur::Complexe;
use medoxide_ulf::operateur_sr::OperateurSr;
use medoxide_ulf::sensibilites::{appliquer_profil, mettre_a_jour, profils_lecture, profils_paire};

const HR: [usize; 3] = [48, 24, 24];

fn vers(v: Vec<f64>, d: [usize; 3], device: &Device) -> Tensor<3> {
    Tensor::from_data(TensorData::new(v, d), (device, DType::F64))
}

/// ln(|c_reg| / |c_inv|) au milieu des axes de phase, le long de la lecture.
fn log_rapport(c: &[Complexe<3>; 2]) -> Vec<f64> {
    let l = |z: &Complexe<3>| -> Vec<f64> {
        z.norme2()
            .slice([0..HR[0], 12..13, 12..13])
            .try_into_data_dtype(DType::F64)
            .unwrap()
            .try_to_vec::<f64>()
            .unwrap()
    };
    l(&c[0]).iter().zip(l(&c[1])).map(|(a, b)| 0.5 * (a / b).ln()).collect()
}

/// Pente (moindres carrés) de `v` sur les positions `plage`.
fn pente(v: &[f64], plage: std::ops::Range<usize>) -> f64 {
    let n = plage.len() as f64;
    let mx = plage.clone().map(|i| i as f64).sum::<f64>() / n;
    let mv = plage.clone().map(|i| v[i]).sum::<f64>() / n;
    let num: f64 = plage.clone().map(|i| (i as f64 - mx) * (v[i] - mv)).sum();
    num / plage.map(|i| (i as f64 - mx).powi(2)).sum::<f64>()
}

#[test]
fn rapport_reg_inv_compte_une_fois() {
    let device = Device::flex();
    let n = HR.iter().product::<usize>();
    // profil BR impair (le retournement est exact), pente de ln p : 0,01 par position fine
    let br: Vec<f64> = (0..47)
        .map(|i| (0.01 * (i as f64 - 23.0) * 48.0 / 47.0).exp())
        .collect();
    let profils = profils_lecture(&br, HR[0]);
    // objet lisse, positif, centré
    let u: Vec<f64> = (0..n)
        .map(|i| {
            let (x, y, z) = (i / (HR[1] * HR[2]), i / HR[2] % HR[1], i % HR[2]);
            let q = |v: usize, m: usize, s: f64| ((v as f64 - (m / 2) as f64) / s).powi(2);
            (-0.5 * (q(x, HR[0], 14.0) + q(y, HR[1], 6.0) + q(z, HR[2], 6.0))).exp()
        })
        .collect();
    let u = vers(u, HR, &device);
    let b0 = Tensor::zeros(HR, (&device, DType::F64));
    let acq = Tensor::ones(HR, (&device, DType::F64));
    let temps: Vec<f64> = (0..HR[0]).map(|i| (i as f64 - 24.0) * 4e-5).collect();
    let mut op = OperateurSr::new(HR, &temps, b0, acq, &device, DType::F64);
    let un = Complexe::new(u.ones_like(), u.zeros_like());
    let vrai = appliquer_profil(&[un.clone(), un.clone()], &profils);
    op.fixer_sensibilites(vrai.clone());
    let y = op.direct_reel(&u);
    op.fixer_sensibilites([un.clone(), un]);

    let c = mettre_a_jour(&op, &u, &y, 2.0, true);
    let plage = 12..36;
    let attendu = pente(&log_rapport(&vrai), plage.clone());
    let rapport = |p: &[Vec<f64>; 2]| pente(&log_rapport(&appliquer_profil(&c, p)), plage.clone()) / attendu;
    let (deux_fois, une_fois) = (rapport(&profils), rapport(&profils_paire(&profils)));
    println!("rapport reg / inv, pente rapportée à la vraie : profils séparés {deux_fois:.3}, commun {une_fois:.3}");
    assert!((une_fois - 1.0).abs() < 0.1, "profil commun : {une_fois}");
    assert!((deux_fois - 2.0).abs() < 0.1, "profils séparés : {deux_fois}");
}

#[test]
fn profil_symetrique_inchange() {
    let br: Vec<f64> = (0..47).map(|i| 1.0 - 0.01 * (i as f64 - 23.0).abs()).collect();
    let br_fin = profils_lecture(&br, 47);
    let p = profils_paire(&br_fin);
    for a in 0..2 {
        for (x, y) in p[a].iter().zip(&br_fin[a]) {
            assert!((x - y).abs() < 1e-14);
        }
    }
}
