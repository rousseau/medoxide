//! Non-linéarité des gradients (GNL, G1, docs/ULF.md) : harmoniques solides réelles régulières et déplacement d'un
//! modèle de GNL (modèle de Lucile, fmi `jungle/lucile/distortion_correction/gnl_clean/gnlcal/harmonics.py`).
//!
//! S_lm(r) = (|r|/R0)^l · Y_lm(θ, φ), Y_lm les harmoniques sphériques réelles orthonormées :
//! m > 0 : √2 (−1)^m Re Y_l^m ; m = 0 : Y_l^0 ; m < 0 : √2 (−1)^m Im Y_l^|m| (Y_l^m de scipy, phase de Condon–Shortley
//! comprise), si bien que S_1,−1 ∝ y, S_10 ∝ z, S_11 ∝ x.
//!
//! Évaluation sans angles : chaque S_lm est un polynôme homogène de degré l en (x, y, z) / R0,
//! S_lm = N_lm · Π_l^|m|(z, s²) · {Re (x + iy)^m si m > 0 ; Im (x + iy)^|m| si m < 0 ; 1 si m = 0}, où s² = x² + y² + z²
//! et Π la récurrence cartésienne des fonctions de Legendre associées (sans la phase de Condon–Shortley, que les signes
//! (−1)^m de la définition compensent). Définie et lisse partout, origine comprise.

/// Couples (l, m) rangés par l puis m = −l … l, de `l_min` à `l_max` (ordre de `harmonics.lm_indices`).
pub fn indices_lm(l_min: usize, l_max: usize) -> Vec<(usize, i64)> {
    (l_min..=l_max)
        .flat_map(|l| (-(l as i64)..=l as i64).map(move |m| (l, m)))
        .collect()
}

/// n! en `f64` (n ≤ 20 suffit ici : l ≤ 10).
fn factorielle(n: usize) -> f64 {
    (1..=n).map(|k| k as f64).product()
}

/// Facteur de normalisation N_lm = √((2l + 1) / 4π · (l − |m|)! / (l + |m|)!), × √2 si m ≠ 0.
fn normalisation(l: usize, m: i64) -> f64 {
    let am = m.unsigned_abs() as usize;
    let n = ((2 * l + 1) as f64 / (4.0 * std::f64::consts::PI) * factorielle(l - am) / factorielle(l + am)).sqrt();
    if m == 0 {
        n
    } else {
        n * std::f64::consts::SQRT_2
    }
}

/// Harmoniques solides S_lm au point `r` (mm, repère des gradients, origine à l'isocentre), pour les couples `lm`,
/// rayon de référence `r0` (mm). Sans dimension.
pub fn harmoniques_solides(r: [f64; 3], lm: &[(usize, i64)], r0: f64) -> Vec<f64> {
    let l_max = lm.iter().map(|p| p.0).max().unwrap_or(0);
    let [x, y, z] = r.map(|c| c / r0);
    let s2 = x * x + y * y + z * z;
    // (x + iy)^m, m = 0 … l_max
    let mut puissances = vec![(1.0, 0.0); l_max + 1];
    for m in 1..=l_max {
        let (a, b) = puissances[m - 1];
        puissances[m] = (a * x - b * y, a * y + b * x);
    }
    // Π_l^m(z, s²) : Π_m^m = (2m − 1)!!, Π_{m+1}^m = (2m + 1) z Π_m^m,
    // Π_l^m = ((2l − 1) z Π_{l−1}^m − (l + m − 1) s² Π_{l−2}^m) / (l − m)
    let mut pi = vec![vec![0.0; l_max + 1]; l_max + 1]; // pi[m][l]
    for m in 0..=l_max {
        pi[m][m] = (1..=m).map(|k| (2 * k - 1) as f64).product();
        if m < l_max {
            pi[m][m + 1] = (2 * m + 1) as f64 * z * pi[m][m];
        }
        for l in m + 2..=l_max {
            pi[m][l] =
                ((2 * l - 1) as f64 * z * pi[m][l - 1] - (l + m - 1) as f64 * s2 * pi[m][l - 2]) / (l - m) as f64;
        }
    }
    lm.iter()
        .map(|&(l, m)| {
            let am = m.unsigned_abs() as usize;
            let (re, im) = puissances[am];
            let angulaire = match m.signum() {
                1 => re,
                -1 => im,
                _ => 1.0,
            };
            normalisation(l, m) * pi[am][l] * angulaire
        })
        .collect()
}
