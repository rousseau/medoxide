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
    /// Lit un modèle de GNL (`gnl_model.json` de fmi : `r0_mm`, `lm`, `gnl_coefficients_mm` {x, y, z}) ; refuse un
    /// repère qui n'est pas celui des voies de gradient avec B0 selon y (comme `mo_gnl.load_model`). Les coefficients ne
    /// sont jamais écrits ailleurs : la provenance n'en garde que l'empreinte du fichier.
    pub fn lire(chemin: &std::path::Path, l_min: usize) -> Result<Self, String> {
        let ctx = |m: String| format!("{} : {m}", chemin.display());
        let texte = std::fs::read_to_string(chemin).map_err(|e| ctx(e.to_string()))?;
        let v: serde_json::Value = serde_json::from_str(&texte).map_err(|e| ctx(e.to_string()))?;
        let repere = v["frame"].as_str().unwrap_or_default();
        if !repere.contains("gradient") || !repere.contains("B0 along y") {
            return Err(ctx(format!("repère du modèle inattendu ({repere:?})")));
        }
        let r0 = v["r0_mm"].as_f64().ok_or_else(|| ctx("r0_mm absent".into()))?;
        let lm = v["lm"]
            .as_array()
            .ok_or_else(|| ctx("lm absent".into()))?
            .iter()
            .map(|p| match (p[0].as_u64(), p[1].as_i64()) {
                (Some(l), Some(m)) if m.unsigned_abs() <= l => Ok((l as usize, m)),
                _ => Err(ctx(format!("couple (l, m) invalide : {p}"))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let axe = |k: &str| -> Result<Vec<f64>, String> {
            let c = v["gnl_coefficients_mm"][k]
                .as_array()
                .ok_or_else(|| ctx(format!("gnl_coefficients_mm.{k} absent")))?;
            let c: Vec<f64> = c.iter().filter_map(|x| x.as_f64()).collect();
            if c.len() != lm.len() {
                return Err(ctx(format!(
                    "gnl_coefficients_mm.{k} : {} valeurs pour {} couples",
                    c.len(),
                    lm.len()
                )));
            }
            Ok(c)
        };
        Ok(Self {
            r0,
            coefficients: [axe("x")?, axe("y")?, axe("z")?],
            lm,
            l_min,
        })
    }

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

/// Pas (mm) de la grille grossière où G est inversé (`mo_gnl.COARSE_MM`).
pub const PAS_GROSSIER: f64 = 4.0;
/// En dessous de ce det ∇G, G n'est plus inversible de façon fiable (`mo_gnl.DET_MIN`) : poids nul.
pub const DET_MIN: f64 = 0.1;

/// Permutation des axes natifs (lecture, phase 1, phase 2) vers le repère des gradients : scanner[i] = natif[perm[i]]
/// (`fmi.methods.gnl.data.array_to_scanner`) ; `None` pour un plan inconnu.
pub fn permutation_plan(plan: &str) -> Option<[usize; 3]> {
    let axes = ['x', 'y', 'z'];
    let mut ordre: Vec<char> = plan.chars().collect();
    if ordre.len() != 2 || !ordre.iter().all(|c| axes.contains(c)) || ordre[0] == ordre[1] {
        return None;
    }
    ordre.push(*axes.iter().find(|c| !ordre.contains(c))?);
    Some(std::array::from_fn(|i| {
        ordre.iter().position(|&c| c == axes[i]).unwrap()
    }))
}

/// Gradient d'un tableau 1D échantillonné au pas h, comme `numpy.gradient` (différences centrées à l'intérieur, du
/// premier ordre aux bords).
fn gradient_1d(f: &[f64], h: f64) -> Vec<f64> {
    let n = f.len();
    (0..n)
        .map(|i| match i {
            _ if n < 2 => 0.0,
            0 => (f[1] - f[0]) / h,
            _ if i == n - 1 => (f[n - 1] - f[n - 2]) / h,
            _ => (f[i + 1] - f[i - 1]) / (2.0 * h),
        })
        .collect()
}

/// G⁻¹ dans les coordonnées natives d'un plan (variante A de G0, `mo_gnl.GnlNative`) : pour un point natif nominal g
/// (mm, axes natifs, origine au centre), sa position vraie g + δ(g) (axes natifs) et le poids 1 / det ∇G (0 sans
/// antécédent fiable). G est inversé une fois sur une grille grossière de pas [`PAS_GROSSIER`] qui couvre les points
/// natifs (boîte arrondie au pas, élargie d'un pas), puis δ et le poids sont interpolés de façon trilinéaire (bords
/// répétés). Avec `x_max`, la correction est ramenée à zéro par un raccord en cosinus sur `raccord` mm quand la
/// position encodée x approche x_max, et le poids devient det ∂r/∂q (différences finies sur la grille grossière).
#[derive(Clone, Debug)]
pub struct GnlNative {
    /// Origine (mm, axes natifs) et dimensions de la grille grossière.
    origine: [f64; 3],
    dims: [usize; 3],
    /// δ (mm, axes natifs) et poids, aplatis en ordre C sur la grille grossière.
    delta: Vec<[f64; 3]>,
    poids: Vec<f64>,
    /// Part des points de la grille grossière sans antécédent fiable.
    pub part_sans_antecedent: f64,
}

impl GnlNative {
    /// Inverse G pour le plan `plan` sur la boîte des points natifs `[bas, haut]` (mm, axes natifs).
    pub fn nouveau(
        modele: &ModeleGnl,
        plan: &str,
        bas: [f64; 3],
        haut: [f64; 3],
        x_max: Option<(f64, f64)>,
    ) -> Result<Self, String> {
        let perm = permutation_plan(plan).ok_or_else(|| format!("plan inconnu : {plan}"))?;
        let origine = bas.map(|v| (v / PAS_GROSSIER).floor() * PAS_GROSSIER - PAS_GROSSIER);
        let fin = haut.map(|v| (v / PAS_GROSSIER).ceil() * PAS_GROSSIER + PAS_GROSSIER);
        // np.arange(lo, hi + pas, pas) : de lo à hi compris
        let dims: [usize; 3] = std::array::from_fn(|a| ((fin[a] - origine[a]) / PAS_GROSSIER).round() as usize + 1);
        let n = dims.iter().product::<usize>();
        let (mut delta, mut poids, mut x_enc) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        let mut sans = 0usize;
        for i0 in 0..dims[0] {
            for i1 in 0..dims[1] {
                for i2 in 0..dims[2] {
                    let g = [i0, i1, i2];
                    let g: [f64; 3] = std::array::from_fn(|a| origine[a] + g[a] as f64 * PAS_GROSSIER);
                    let q: [f64; 3] = std::array::from_fn(|i| g[perm[i]]);
                    let a = modele.antecedent(q);
                    let ok = a.det > DET_MIN && a.residu < 1e-3;
                    sans += usize::from(!ok);
                    // δ dans les axes natifs : natif[perm[i]] = scanner[i]
                    let mut d = [0.0; 3];
                    for i in 0..3 {
                        d[perm[i]] = a.r[i] - q[i];
                    }
                    delta.push(d);
                    poids.push(if ok { 1.0 / a.det.max(DET_MIN) } else { 0.0 });
                    x_enc.push(q[0]);
                }
            }
        }
        if let Some((x_max, raccord)) = x_max {
            let s = |x: f64| {
                let t = ((x - (x_max - raccord)) / raccord).clamp(0.0, 1.0);
                0.5 * (1.0 + (std::f64::consts::PI * t).cos())
            };
            for (d, x) in delta.iter_mut().zip(&x_enc) {
                let s = s(*x);
                *d = if s > 0.0 { d.map(|v| v * s) } else { [0.0; 3] };
            }
            // poids = max(det(I + ∂δ/∂g), 0), ∂δ/∂g par numpy.gradient le long de chaque axe de la grille grossière
            let pas = [dims[1] * dims[2], dims[2], 1];
            let mut jac = vec![[[0.0; 3]; 3]; n];
            for c in 0..3 {
                for k in 0..3 {
                    // lignes de la grille le long de l'axe k
                    let autres: Vec<usize> = (0..3).filter(|&a| a != k).collect();
                    for u in 0..dims[autres[0]] {
                        for v in 0..dims[autres[1]] {
                            let idx: Vec<usize> = (0..dims[k])
                                .map(|w| {
                                    let mut i = [0; 3];
                                    i[autres[0]] = u;
                                    i[autres[1]] = v;
                                    i[k] = w;
                                    i[0] * pas[0] + i[1] * pas[1] + i[2]
                                })
                                .collect();
                            let f: Vec<f64> = idx.iter().map(|&i| delta[i][c]).collect();
                            for (&i, gv) in idx.iter().zip(gradient_1d(&f, PAS_GROSSIER)) {
                                jac[i][c][k] = gv;
                            }
                        }
                    }
                }
            }
            for (p, j) in poids.iter_mut().zip(jac) {
                let j: [[f64; 3]; 3] = std::array::from_fn(|c| std::array::from_fn(|k| j[c][k] + f64::from(c == k)));
                *p = det3(&j).max(0.0);
            }
        }
        Ok(Self {
            origine,
            dims,
            delta,
            poids,
            part_sans_antecedent: sans as f64 / n as f64,
        })
    }

    /// Couvre la grille native `dims` (pas `pas` mm, origine au centre : (i − n/2) × pas).
    pub fn pour_grille(
        modele: &ModeleGnl,
        plan: &str,
        dims: [usize; 3],
        pas: [f64; 3],
        x_max: Option<(f64, f64)>,
    ) -> Result<Self, String> {
        let bas = std::array::from_fn(|a| -((dims[a] / 2) as f64) * pas[a]);
        let haut = std::array::from_fn(|a| (dims[a] as f64 - 1.0 - (dims[a] / 2) as f64) * pas[a]);
        Self::nouveau(modele, plan, bas, haut, x_max)
    }

    /// Position vraie (axes natifs, mm) et poids du point natif nominal g, par interpolation trilinéaire (bords répétés).
    pub fn deplacer(&self, g: [f64; 3]) -> ([f64; 3], f64) {
        let mut bas = [0usize; 3];
        let mut frac = [0.0; 3];
        for a in 0..3 {
            let p = ((g[a] - self.origine[a]) / PAS_GROSSIER).clamp(0.0, (self.dims[a] - 1) as f64);
            let f = p.floor().min((self.dims[a].max(2) - 2) as f64);
            bas[a] = f as usize;
            frac[a] = p - f;
        }
        let pas = [self.dims[1] * self.dims[2], self.dims[2], 1];
        let (mut d, mut w) = ([0.0; 3], 0.0);
        for coin in 0..8 {
            let c = [(coin >> 2) & 1, (coin >> 1) & 1, coin & 1];
            let poids: f64 = (0..3)
                .map(|a| if c[a] == 1 { frac[a] } else { 1.0 - frac[a] })
                .product();
            let i: usize = (0..3).map(|a| (bas[a] + c[a]) * pas[a]).sum();
            for (dk, ek) in d.iter_mut().zip(self.delta[i]) {
                *dk += poids * ek;
            }
            w += poids * self.poids[i];
        }
        (std::array::from_fn(|k| g[k] + d[k]), w)
    }
}
