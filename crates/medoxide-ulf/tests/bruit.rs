//! Modèle de bruit (docs/ULF.md, G5.1 et M1), cas synthétiques : médiane basse et MAD, lissage à bords répétés, profil
//! estimé dans le fond (coupes sans fond remplies par la plus proche), miroir de inv (profil asymétrique retrouvé,
//! `profil_miroir` contre une version naïve, profil symétrique inchangé), σ dans l'objet, et espérance de ρ contre une
//! mise en œuvre indépendante (rustfft, TF centrée par décalages, zéro-remplissage explicite) appliquée aux vecteurs
//! de base.

use medoxide_ulf::bruit::{
    ecart_type_mad, fond, lisser_repete, mediane_basse, profil_bruit, profil_miroir, rapport_sigma_hr, sigma_objet,
    Acq, VOXELS_FOND_MIN,
};
use ndarray::Array3;
use rustfft::num_complex::Complex64;
use rustfft::FftPlanner;

fn aleatoire(n: usize, graine: u64) -> Vec<f64> {
    let mut e = graine;
    (0..n)
        .map(|_| {
            e = e.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((e >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn mediane_et_mad() {
    assert_eq!(mediane_basse(&mut [4.0, 1.0, 3.0, 2.0]), 2.0);
    assert_eq!(mediane_basse(&mut [5.0, 1.0, 3.0]), 3.0);
    // valeurs 1..4 : médiane basse 2, écarts 1, 0, 1, 2 → médiane basse 1
    let mad = ecart_type_mad(&mut [1.0, 2.0, 3.0, 4.0]);
    assert!((mad - 1.4826).abs() < 1e-15, "{mad}");
}

#[test]
fn lissage_bords_repetes() {
    let v: Vec<f64> = (0..30).map(|i| (i as f64 * 0.7).sin() + i as f64 * 0.1).collect();
    let s = 3.0;
    let r = 9i64;
    let k: Vec<f64> = (-r..=r).map(|t| (-0.5 * (t as f64 / s).powi(2)).exp()).collect();
    let somme: f64 = k.iter().sum();
    let attendu: Vec<f64> = (0..30i64)
        .map(|i| {
            (-r..=r)
                .map(|t| k[(t + r) as usize] / somme * v[(i + t).clamp(0, 29) as usize])
                .sum()
        })
        .collect();
    let obtenu = lisser_repete(&v, s);
    for (a, b) in obtenu.iter().zip(&attendu) {
        assert!((a - b).abs() < 1e-14);
    }
    // une constante reste constante
    assert!(lisser_repete(&[2.5; 12], s).iter().all(|x| (x - 2.5).abs() < 1e-14));
}

#[test]
fn profil_dans_le_fond() {
    // bruit d'écart-type σ(i) croissant le long de la lecture ; objet (support) au centre ; les coupes 0 à 2 n'ont
    // pas de fond (support sur toute la coupe) : elles prennent la valeur de la coupe 3
    let d = (24, 40, 30);
    let sig = |i: usize| 1.0 + 0.1 * i as f64;
    let u = aleatoire(4 * d.0 * d.1 * d.2, 7);
    let mut it = u.chunks(2);
    let mut img = |i: usize| {
        // Box-Muller : deux gaussiennes indépendantes
        let c = it.next().unwrap();
        let (u1, u2) = ((c[0] + 1.0) / 2.0 + 1e-12, (c[1] + 1.0) / 2.0);
        let r = (-2.0 * u1.ln()).sqrt();
        let t = std::f64::consts::TAU * u2;
        Complex64::new(r * t.cos(), r * t.sin()) * sig(i)
    };
    let a = Array3::from_shape_fn(d, |(i, _, _)| img(i));
    // inv : lecture inversée, profil retourné (M1)
    let b = Array3::from_shape_fn(d, |(i, _, _)| img(d.0 - 1 - i));
    let support = Array3::from_shape_fn(d, |(i, j, k)| i < 3 || ((14..26).contains(&j) && (10..20).contains(&k)));
    let bg = fond(&support);
    assert!(!bg[[3, 13, 15]] && !bg[[4, 20, 9]] && bg[[4, 12, 15]] && !bg[[3, 0, 0]] && bg[[4, 0, 0]]);
    let p = profil_bruit(&a, &b, &support).unwrap();
    assert_eq!(p.len(), d.0);
    // la coupe 3 touche le support de la coupe 2 : pas de fond ; les coupes 0 à 3 prennent la valeur de la coupe 4
    for (i, pi) in p.iter().enumerate().take(d.0 - 8).skip(8) {
        let e = (pi / sig(i) - 1.0).abs();
        assert!(e < 0.08, "coupe {i} : {pi} contre {}", sig(i));
    }
    let masque = Array3::from_shape_fn(d, |(i, j, _)| i >= 10 && j < 2);
    let s = sigma_objet(&p, &masque);
    let attendu = ((10..d.0).map(|i| p[i] * p[i]).sum::<f64>() / (d.0 - 10) as f64).sqrt();
    assert!((s - attendu).abs() < 1e-14);
}

/// TF 1D centrée unitaire par rustfft (ifftshift, FFT, fftshift).
fn tf_centree(v: &[Complex64], inverse: bool) -> Vec<Complex64> {
    let n = v.len();
    let mut w: Vec<Complex64> = (0..n).map(|i| v[(i + n / 2) % n]).collect(); // ifftshift
    let mut planner = FftPlanner::new();
    let f = if inverse {
        planner.plan_fft_inverse(n)
    } else {
        planner.plan_fft_forward(n)
    };
    f.process(&mut w);
    let s = 1.0 / (n as f64).sqrt();
    (0..n).map(|i| w[(i + n - n / 2) % n] * s).collect() // fftshift
}

#[test]
fn rho_comme_le_zero_remplissage_explicite() {
    for (n, n_hr) in [(115, 230), (16, 32), (9, 20)] {
        let profil: Vec<f64> = (0..n).map(|i| 1.0 + 0.5 * (i as f64 / n as f64 * 3.0).cos()).collect();
        let fenetre: Vec<f64> = (0..n)
            .map(|i| {
                let d = (i as f64 - n as f64 * 0.45).abs();
                (0.5 - 0.5 * (std::f64::consts::PI * ((n as f64 * 0.4 - d) / 3.0).clamp(0.0, 1.0)).cos()).max(0.0)
            })
            .collect();
        // variance de la partie réelle par position, bruit blanc complexe de variance 2 (1 par partie) multiplié par
        // le profil : somme sur les vecteurs de base e_j de |G e_j|² p_j²
        let mut var_lr = vec![0.0; n];
        let mut var_hr = vec![0.0; n_hr];
        for j in 0..n {
            let mut e = vec![Complex64::new(0.0, 0.0); n];
            e[j] = Complex64::new(profil[j], 0.0);
            let k: Vec<Complex64> = tf_centree(&e, false).iter().zip(&fenetre).map(|(z, w)| z * w).collect();
            for (v, z) in var_lr.iter_mut().zip(tf_centree(&k, true)) {
                *v += z.norm_sqr();
            }
            let mut kh = vec![Complex64::new(0.0, 0.0); n_hr];
            let dec = n_hr / 2 - n / 2;
            for (i, z) in k.iter().enumerate() {
                kh[i + dec] = *z;
            }
            for (v, z) in var_hr.iter_mut().zip(tf_centree(&kh, true)) {
                *v += z.norm_sqr();
            }
        }
        // zéro-remplissage : facteur 1 / S le long de la lecture (n_hr / n en variance) ; les axes de phase ne
        // changent pas le rapport (facteur commun, voir `rapport_sigma_hr`)
        let centre = |v: &[f64]| {
            let m = v.len();
            v[m / 4..3 * m / 4].iter().sum::<f64>() / (3 * m / 4 - m / 4) as f64
        };
        let attendu = (centre(&var_hr) * n_hr as f64 / n as f64 / centre(&var_lr)).sqrt();
        let rho = rapport_sigma_hr(&profil, &fenetre, n_hr);
        println!("n {n} → {n_hr} : ρ {rho:.6} (explicite {attendu:.6})");
        assert!((rho / attendu - 1.0).abs() < 1e-12, "{rho} contre {attendu}");
    }
    // fenêtre plate et profil constant : ρ = 1
    let rho = rapport_sigma_hr(&[1.0; 16], &[1.0; 16], 32);
    assert!((rho - 1.0).abs() < 1e-12, "{rho}");
}

/// Bruit gaussien complexe d'écart-type `sig(i)` par partie le long de la lecture (Box-Muller).
fn bruit_module(d: (usize, usize, usize), graine: u64, sig: impl Fn(usize) -> f64) -> Array3<Complex64> {
    let u = aleatoire(2 * d.0 * d.1 * d.2, graine);
    let mut it = u.chunks(2);
    Array3::from_shape_fn(d, |(i, _, _)| {
        let c = it.next().unwrap();
        let (u1, u2) = ((c[0] + 1.0) / 2.0 + 1e-12, (c[1] + 1.0) / 2.0);
        let r = (-2.0 * u1.ln()).sqrt();
        let t = std::f64::consts::TAU * u2;
        Complex64::new(r * t.cos(), r * t.sin()) * sig(i)
    })
}

fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let m = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let (ma, mb) = (m(a), m(b));
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        sab += (x - ma) * (y - mb);
        saa += (x - ma).powi(2);
        sbb += (y - mb).powi(2);
    }
    sab / (saa * sbb).sqrt()
}

/// M1, critère 4 : profil asymétrique (pic décentré, comme le contrôle synthétique de `check_noise_profile.py` de
/// fmi) tiré pour reg et retourné pour inv, sans objet : le profil estimé est celui de reg.
#[test]
fn miroir_profil_asymetrique_retrouve() {
    let d = (115, 60, 45);
    let vrai: Vec<f64> = (0..d.0)
        .map(|i| (-0.5 * ((i as f64 - 70.0) / 30.0).powi(2)).exp() + 0.2)
        .collect();
    let reg = bruit_module(d, 11, |i| vrai[i]);
    let inv = bruit_module(d, 12, |i| vrai[d.0 - 1 - i]);
    let support = Array3::from_elem(d, false);
    let p = profil_bruit(&reg, &inv, &support).unwrap();
    let c = correlation(&p, &vrai);
    let q: Vec<f64> = p.iter().zip(&vrai).map(|(a, b)| a / b).collect();
    let mq = q.iter().sum::<f64>() / q.len() as f64;
    let cv = (q.iter().map(|x| (x - mq).powi(2)).sum::<f64>() / q.len() as f64).sqrt() / mq;
    let pic = p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
    assert!(c > 0.99, "corrélation {c}");
    assert!(cv < 0.05, "variation du rapport {cv}");
    assert!((pic as i64 - 70).abs() <= 3, "pic {pic}");
    // l'ancienne estimation (reg[x] et inv[x] regroupés) donnerait un profil symétrisé : nettement moins corrélé
    let inv_meme_indice = bruit_module(d, 12, |i| vrai[i]);
    let c_miroir_faux = correlation(&profil_bruit(&reg, &inv_meme_indice, &support).unwrap(), &vrai);
    assert!(c_miroir_faux < c, "{c_miroir_faux} contre {c}");
}

/// M1, critère 4 : `profil_miroir` contre une version naïve.
#[test]
fn miroir_profil_de_chaque_acquisition() {
    let p: Vec<f64> = aleatoire(115, 3).iter().map(|x| 1.0 + x.abs()).collect();
    let n = p.len();
    assert_eq!(profil_miroir(&p, Acq::Reg), p);
    let inv = profil_miroir(&p, Acq::Inv);
    let paire = profil_miroir(&p, Acq::Paire);
    for i in 0..n {
        assert_eq!(inv[i], p[n - 1 - i]);
        let attendu = ((p[i].powi(2) + p[n - 1 - i].powi(2)) / 2.0).sqrt();
        assert!((paire[i] - attendu).abs() < 1e-15);
    }
    // la paire est symétrique, et la moyenne de p² est la même pour reg, inv et la paire
    let m2 = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64;
    assert!((m2(&p) - m2(&inv)).abs() < 1e-14 && (m2(&p) - m2(&paire)).abs() < 1e-14);
    for i in 0..n {
        assert_eq!(paire[i], paire[n - 1 - i]);
    }
}

/// M1, critère 4 : avec une image de inv symétrique le long de la lecture (et un support symétrique), le miroir ne
/// change rien : même profil que l'ancienne estimation (reg[x] et inv[x] regroupés), recalculée ici.
#[test]
fn miroir_sans_effet_si_symetrique() {
    let d = (40, 30, 24);
    let sig = |i: usize| 1.0 + 0.3 * ((i as f64 - 19.5) / 10.0).powi(2);
    let reg = bruit_module(d, 21, sig);
    let moitie = bruit_module(d, 22, sig);
    let inv = Array3::from_shape_fn(d, |(i, j, k)| moitie[[i.min(d.0 - 1 - i), j, k]]);
    let support = Array3::from_shape_fn(d, |(i, j, k)| {
        (12..28).contains(&i) && (10..20).contains(&j) && (8..16).contains(&k)
    });
    let p = profil_bruit(&reg, &inv, &support).unwrap();
    // ancienne estimation : coupe i de reg et coupe i de inv, si leur fond commun a assez de voxels
    let bg = fond(&support);
    let ancien: Vec<f64> = (0..d.0)
        .map(|i| {
            let mut v = Vec::new();
            let mut nb = 0;
            for img in [&reg, &inv] {
                for part in [|z: &Complex64| z.re, |z: &Complex64| z.im] {
                    for j in 0..d.1 {
                        for k in 0..d.2 {
                            if bg[[i, j, k]] {
                                v.push(part(&img[[i, j, k]]));
                                nb += 1;
                            }
                        }
                    }
                }
            }
            assert!(nb / 4 >= VOXELS_FOND_MIN);
            ecart_type_mad(&mut v)
        })
        .collect();
    let ancien = lisser_repete(&ancien, medoxide_ulf::bruit::LISSAGE_PROFIL);
    for (a, b) in p.iter().zip(&ancien) {
        assert!((a - b).abs() < 1e-14, "{a} contre {b}");
    }
}
