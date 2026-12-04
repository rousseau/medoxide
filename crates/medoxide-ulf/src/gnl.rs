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

/// Pas (mm) des différences centrées du jacobien (`mo_gnl.H_JAC`).
pub const H_JACOBIEN: f64 = 0.5;
/// Itérations et tolérance (mm) de l'inversion de G par Newton (`mo_gnl.NEWTON_ITER`, `NEWTON_TOL`).
pub const NEWTON_ITER: usize = 30;
pub const NEWTON_TOL: f64 = 1e-6;
/// Pas maximal d'une itération de Newton, par composante (mm) : amortissement de `mo_gnl.invert`.
pub const PAS_MAX: f64 = 10.0;

/// Modèle de GNL : d_k(r) = Σ c[k][lm] S_lm(r), en mm, à la position vraie r ; la position encodée est q = r + d(r).
/// Seuls les termes de degré l ≥ `l_min` sont appliqués (G1 : `l_min` = 2, κ du recalage absorbe l = 1).
#[derive(Clone, Debug)]
pub struct ModeleGnl {
    /// Rayon de référence (mm).
    pub r0: f64,
    /// Couples (l, m) des colonnes des coefficients.
    pub lm: Vec<(usize, i64)>,
    /// Coefficients (mm) des axes x, y, z du repère des gradients.
    pub coefficients: [Vec<f64>; 3],
    /// Plus petit degré appliqué.
    pub l_min: usize,
}

/// Point inversé : position vraie r telle que G(r) = q, det ∇G(r), résidu |G(r) − q| (mm).
#[derive(Clone, Copy, Debug)]
pub struct Antecedent {
    pub r: [f64; 3],
    pub det: f64,
    pub residu: f64,
}

fn det3(a: &[[f64; 3]; 3]) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

/// Résout a x = b (règle de Cramer ; a de taille 3, déterminant non nul).
fn resoudre3(a: &[[f64; 3]; 3], b: [f64; 3]) -> [f64; 3] {
    let d = det3(a);
    std::array::from_fn(|k| {
        let mut ak = *a;
        for (i, ligne) in ak.iter_mut().enumerate() {
            ligne[k] = b[i];
        }
        det3(&ak) / d
    })
}

impl ModeleGnl {
    /// Déplacement d(r) (mm), termes de degré ≥ `l_min`.
    pub fn deplacement(&self, r: [f64; 3]) -> [f64; 3] {
        let s = harmoniques_solides(r, &self.lm, self.r0);
        std::array::from_fn(|k| {
            self.lm
                .iter()
                .zip(&s)
                .zip(&self.coefficients[k])
                .filter(|((lm, _), _)| lm.0 >= self.l_min)
                .map(|((_, s), c)| s * c)
                .sum()
        })
    }

    /// Jacobien ∇G = I + ∇d au point r, par différences centrées de pas [`H_JACOBIEN`] (comme `mo_gnl._jacobian`).
    pub fn jacobien(&self, r: [f64; 3]) -> [[f64; 3]; 3] {
        let mut j = [[0.0; 3]; 3];
        for k in 0..3 {
            let (mut p, mut q) = (r, r);
            p[k] += H_JACOBIEN;
            q[k] -= H_JACOBIEN;
            let (dp, dq) = (self.deplacement(p), self.deplacement(q));
            for i in 0..3 {
                j[i][k] = (dp[i] - dq[i]) / (2.0 * H_JACOBIEN) + if i == k { 1.0 } else { 0.0 };
            }
        }
        j
    }

    /// Antécédent de la position encodée q par G(r) = r + d(r) : départ r = q − d(q), puis Newton amorti (pas borné à
    /// [`PAS_MAX`] par composante), arrêt sous [`NEWTON_TOL`] mm ou après [`NEWTON_ITER`] itérations (`mo_gnl.invert`).
    pub fn antecedent(&self, q: [f64; 3]) -> Antecedent {
        let d = self.deplacement(q);
        let mut r: [f64; 3] = std::array::from_fn(|k| q[k] - d[k]);
        for _ in 0..NEWTON_ITER {
            let d = self.deplacement(r);
            let res: [f64; 3] = std::array::from_fn(|k| r[k] + d[k] - q[k]);
            if res.iter().map(|v| v * v).sum::<f64>().sqrt() < NEWTON_TOL {
                break;
            }
            let j = self.jacobien(r);
            if det3(&j).abs() <= 1e-6 {
                break;
            }
            let pas = resoudre3(&j, res);
            for k in 0..3 {
                r[k] -= pas[k].clamp(-PAS_MAX, PAS_MAX);
            }
        }
        let d = self.deplacement(r);
        Antecedent {
            r,
            det: det3(&self.jacobien(r)),
            residu: (0..3).map(|k| (r[k] + d[k] - q[k]).powi(2)).sum::<f64>().sqrt(),
        }
    }
}
