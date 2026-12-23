//! Non-linéarité des gradients (GNL, docs/ULF.md, G1) : modèle en harmoniques solides mesuré par l'équipe, et correction
//! du volume super-résolu.
//!
//! **Convention** (ADR 0035 de Spinloop : une seule, celle de `spinloop_calib.gnl`). Un spin à la position VRAIE r (mm,
//! repère des voies de gradient x, y, z) est imagé en r + d(r), avec pour chaque axe k
//!
//! ```text
//! d_k(r) = Σ_lm c[k][lm] (r / R0)^l Y_lm(θ, φ)      (mm),
//! ```
//!
//! Y_lm réelles et orthonormées sur la sphère, SANS la phase de Condon-Shortley, √2 Re pour m > 0 et √2 Im (de la
//! fonction d'ordre |m|) pour m < 0, l'axe polaire étant z. Le repère du modèle ne diffère de celui des axes joués que
//! par le signe de chaque axe (`signes`) : r_modèle = s · r_joué, d_joué = s · d_modèle. Le fichier du modèle est privé
//! (valeurs de la machine) ; son empreinte SHA-256 le désigne.
//!
//! **Où la correction s'applique.** Le déplacement d(r) vient des seules bobines de gradient : il est le même pour les
//! trois plans, que l'axe soit lu ou codé en phase, et ne change pas avec la polarité de lecture (Baldwin et al., Med
//! Phys 34 (2007) 388-399 ; travail de L. Quillien dans fridge-magnet-imaging). La SR, dont la référence est le plan yz
//! et dont les plans sont recalés sur lui, rend donc l'objet vu à travers la même déformation que chaque plan : le volume
//! super-résolu V_d est l'image déformée. La correction le ramène sur la grille vraie, par rappel, sans inverser le
//! modèle (comme `correct_pair.py` de fmi, sans le terme B0 que la SR a déjà traité) :
//!
//! ```text
//! V(r) = V_d(r + d(r)) · det(I + ∇d(r)).
//! ```
//!
//! Le repère de la référence est celui du plan yz exporté par Spinloop : axes (y, z, x) de la machine, pas de 1 mm,
//! indice i ↔ position (i − N/2) + centre (le centre du champ de vue dans la machine, à l'isocentre par défaut), indice
//! croissant avec la coordonnée de la machine. Au-delà de `limite_x` le long du tunnel, le gradient s'aplatit et le
//! modèle n'est plus fiable : le déplacement y est gelé à sa valeur à la limite.

use std::path::Path;

use ndarray::Array3;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

/// Erreur de lecture ou d'usage du modèle.
#[derive(Debug)]
pub struct ErreurGnl(pub String);

impl std::fmt::Display for ErreurGnl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ErreurGnl {}

/// Un modèle GNL : R0 (mm), ses (l, m), ses coefficients (mm) par axe x, y, z, les signes des axes et l'empreinte du
/// fichier lu.
#[derive(Clone, Debug)]
pub struct ModeleGnl {
    pub r0_mm: f64,
    pub lm: Vec<(i32, i32)>,
    pub coefficients_mm: [Vec<f64>; 3],
    pub signes: [f64; 3],
    pub sha256: String,
}

/// Empreinte SHA-256 (hexadécimale) d'un contenu.
pub fn empreinte(octets: &[u8]) -> String {
    Sha256::digest(octets).iter().map(|o| format!("{o:02x}")).collect()
}

impl ModeleGnl {
    /// Le modèle d'un texte JSON (`r0_mm`, `lm`, `gnl_coefficients_mm` par axe), avec `signes`.
    pub fn depuis_json(texte: &str, signes: [f64; 3]) -> Result<Self, ErreurGnl> {
        let e = |m: &str| ErreurGnl(format!("modèle GNL : {m}"));
        let v: serde_json::Value = serde_json::from_str(texte).map_err(|x| e(&x.to_string()))?;
        let r0_mm = v["r0_mm"].as_f64().ok_or_else(|| e("r0_mm absent"))?;
        let lm: Vec<(i32, i32)> = v["lm"]
            .as_array()
            .ok_or_else(|| e("lm absent"))?
            .iter()
            .map(|p| {
                let a = p
                    .as_array()
                    .filter(|a| a.len() == 2)
                    .ok_or_else(|| e("(l, m) mal formé"))?;
                match (a[0].as_i64(), a[1].as_i64()) {
                    (Some(l), Some(m)) if l >= 0 && m.abs() <= l => Ok((l as i32, m as i32)),
                    _ => Err(e("(l, m) mal formé")),
                }
            })
            .collect::<Result<_, _>>()?;
        let lire_axe = |k: &str| -> Result<Vec<f64>, ErreurGnl> {
            let c: Vec<f64> = v["gnl_coefficients_mm"][k]
                .as_array()
                .ok_or_else(|| e(&format!("coefficients de l'axe {k} absents")))?
                .iter()
                .map(|x| x.as_f64().ok_or_else(|| e("coefficient non numérique")))
                .collect::<Result<_, _>>()?;
            if c.len() != lm.len() {
                return Err(e(&format!(
                    "axe {k} : {} coefficients pour {} (l, m)",
                    c.len(),
                    lm.len()
                )));
            }
            Ok(c)
        };
        let coefficients_mm = [lire_axe("x")?, lire_axe("y")?, lire_axe("z")?];
        if signes.iter().any(|s| (s.abs() - 1.0).abs() > 1e-12) {
            return Err(e("signes : trois valeurs ±1"));
        }
        Ok(Self {
            r0_mm,
            lm,
            coefficients_mm,
            signes,
            sha256: empreinte(texte.as_bytes()),
        })
    }

    /// Le modèle d'un fichier JSON ; si `sha256` est donné, refuse un fichier d'une autre empreinte (ADR 0035 : le
    /// modèle désigné par l'acquisition, jamais « le dernier »).
    pub fn lire(chemin: &Path, signes: [f64; 3], sha256: Option<&str>) -> Result<Self, ErreurGnl> {
        let texte = std::fs::read_to_string(chemin).map_err(|x| ErreurGnl(format!("{} : {x}", chemin.display())))?;
        let m = Self::depuis_json(&texte, signes)?;
        if let Some(attendue) = sha256 {
            if !attendue.eq_ignore_ascii_case(&m.sha256) {
                return Err(ErreurGnl(format!(
                    "{} : empreinte {} au lieu de {attendue}",
                    chemin.display(),
                    m.sha256
                )));
            }
        }
        Ok(m)
    }

    /// Le modèle sans ses termes l = 1 (sa partie linéaire, relative aux échelles des gradients avec lesquelles ses
    /// données ont été codées, `spinloop_calib.gnl.without_linear`).
    pub fn sans_lineaire(&self) -> Self {
        let mut m = self.clone();
        for (j, (l, _)) in self.lm.iter().enumerate() {
            if *l == 1 {
                for k in 0..3 {
                    m.coefficients_mm[k][j] = 0.0;
                }
            }
        }
        m
    }

    /// (r / R0)^l Y_lm au point `r_mm` (repère du modèle), dans l'ordre de `lm`.
    pub fn harmoniques(&self, r_mm: [f64; 3]) -> Vec<f64> {
        harmoniques_solides(&self.lm, r_mm, self.r0_mm)
    }

    /// d(r) (mm, axes joués) à la position vraie `r_mm` (axes joués).
    pub fn deplacement(&self, r_mm: [f64; 3]) -> [f64; 3] {
        let s = self.signes;
        let h = self.harmoniques([r_mm[0] * s[0], r_mm[1] * s[1], r_mm[2] * s[2]]);
        std::array::from_fn(|k| s[k] * self.coefficients_mm[k].iter().zip(&h).map(|(c, y)| c * y).sum::<f64>())
    }
}

/// P_l^m(x) pour m ≥ 0, SANS la phase de Condon-Shortley : P_m^m = (2m − 1)!! (1 − x²)^(m/2), P_{m+1}^m = x (2m + 1)
/// P_m^m, puis (l − m) P_l^m = (2l − 1) x P_{l−1}^m − (l + m − 1) P_{l−2}^m.
pub fn legendre_associee(l: i32, m: i32, x: f64) -> f64 {
    let mut pmm = 1.0;
    let s = ((1.0 - x) * (1.0 + x)).max(0.0).sqrt();
    let mut impair = 1.0;
    for _ in 0..m {
        pmm *= impair * s;
        impair += 2.0;
    }
    if l == m {
        return pmm;
    }
    let mut p1 = x * (2 * m + 1) as f64 * pmm;
    if l == m + 1 {
        return p1;
    }
    let mut p0 = pmm;
    for ll in (m + 2)..=l {
        let p = ((2 * ll - 1) as f64 * x * p1 - (ll + m - 1) as f64 * p0) / (ll - m) as f64;
        p0 = p1;
        p1 = p;
    }
    p1
}

fn factorielle(n: i32) -> f64 {
    (1..=n).map(|v| v as f64).product()
}

/// (r / R0)^l Y_lm au point `r_mm`, pour chaque (l, m) : convention du module. Nul à l'origine pour l ≥ 1.
pub fn harmoniques_solides(lm: &[(i32, i32)], r_mm: [f64; 3], r0_mm: f64) -> Vec<f64> {
    let [x, y, z] = r_mm;
    let r = (x * x + y * y + z * z).sqrt();
    let ct = if r > 0.0 { (z / r).clamp(-1.0, 1.0) } else { 1.0 };
    let phi = y.atan2(x);
    lm.iter()
        .map(|&(l, m)| {
            if r == 0.0 {
                return if l == 0 {
                    (1.0 / (4.0 * std::f64::consts::PI)).sqrt()
                } else {
                    0.0
                };
            }
            let a = m.abs();
            let n =
                ((2 * l + 1) as f64 / (4.0 * std::f64::consts::PI) * factorielle(l - a) / factorielle(l + a)).sqrt();
            let ang = match m.cmp(&0) {
                std::cmp::Ordering::Equal => 1.0,
                std::cmp::Ordering::Greater => std::f64::consts::SQRT_2 * (a as f64 * phi).cos(),
                std::cmp::Ordering::Less => std::f64::consts::SQRT_2 * (a as f64 * phi).sin(),
            };
            (r / r0_mm).powi(l) * n * legendre_associee(l, a, ct) * ang
        })
        .collect()
}

/// Géométrie de la référence de la SR dans la machine : axes (y, z, x), pas de 1 mm, centre du champ de vue.
#[derive(Clone, Copy, Debug)]
pub struct GeometrieReference {
    /// Position (mm, axes x, y, z de la machine) du voxel d'indices (N₀/2, N₁/2, N₂/2).
    pub centre_mm: [f64; 3],
    /// Au-delà de |x| > limite (mm, le long du tunnel), le déplacement est gelé à sa valeur à la limite ; `None` : aucune.
    pub limite_x_mm: Option<f64>,
}

impl Default for GeometrieReference {
    fn default() -> Self {
        Self {
            centre_mm: [0.0; 3],
            limite_x_mm: None,
        }
    }
}

/// Bilan de la correction.
#[derive(Clone, Debug, Default)]
pub struct BilanGnl {
    /// Plus grand |d| (mm, norme) et moyenne quadratique de |d| sur les voxels où le volume dépasse 20 % de son 99,5e
    /// centile.
    pub deplacement_max_mm: f64,
    pub deplacement_rms_mm: f64,
    /// Plus petit det(I + ∇d) sur ces voxels (≤ 0 : repli).
    pub jacobien_min: f64,
    /// Voxels de l'objet au-delà de la limite le long du tunnel.
    pub voxels_au_dela: usize,
}

/// Interpolation trilinéaire de `v` en indices continus `p`, zéro hors du volume (comme le rééchantillonnage R_p).
fn trilineaire(v: &Array3<f32>, p: [f64; 3]) -> f64 {
    let d = v.dim();
    let dims = [d.0, d.1, d.2];
    let f = p.map(f64::floor);
    let mut s = 0.0;
    for c in 0..8usize {
        let mut w = 1.0;
        let mut idx = [0usize; 3];
        let mut dedans = true;
        for a in 0..3 {
            let haut = (c >> a) & 1 == 1;
            let k = f[a] as i64 + haut as i64;
            let fr = p[a] - f[a];
            w *= if haut { fr } else { 1.0 - fr };
            if k < 0 || k >= dims[a] as i64 {
                dedans = false;
            }
            idx[a] = k.max(0) as usize;
        }
        if dedans && w != 0.0 {
            s += w * v[[idx[0], idx[1], idx[2]]] as f64;
        }
    }
    s
}

/// Le volume vrai V(r) = V_d(r + d(r)) · det(I + ∇d(r)) sur la grille de la référence (voir le module), et son bilan.
/// La dérivée de d est prise par différences centrées de ±0,5 mm.
pub fn corriger_volume(v: &Array3<f32>, modele: &ModeleGnl, geo: &GeometrieReference) -> (Array3<f32>, BilanGnl) {
    let (n0, n1, n2) = v.dim();
    let centre_idx = [n0 / 2, n1 / 2, n2 / 2].map(|c| c as f64);
    // axes de la référence (y, z, x) → axes de la machine (x, y, z)
    let machine = |i: [f64; 3]| -> [f64; 3] {
        [
            i[2] - centre_idx[2] + geo.centre_mm[0],
            i[0] - centre_idx[0] + geo.centre_mm[1],
            i[1] - centre_idx[1] + geo.centre_mm[2],
        ]
    };
    let d_gele = |r: [f64; 3]| -> [f64; 3] {
        let mut q = r;
        if let Some(l) = geo.limite_x_mm {
            q[0] = q[0].clamp(-l, l);
        }
        modele.deplacement(q)
    };
    let mut seuil_vals: Vec<f32> = v.iter().copied().collect();
    seuil_vals.sort_by(|a, b| a.total_cmp(b));
    let p995 = seuil_vals[((seuil_vals.len() - 1) as f64 * 0.995) as usize] as f64;
    let seuil = 0.2 * p995;
    let h = 0.5;
    let lignes: Vec<(Vec<f32>, f64, f64, f64, usize, usize)> = (0..n0)
        .into_par_iter()
        .map(|i0| {
            let mut sortie = Vec::with_capacity(n1 * n2);
            let (mut dmax, mut d2, mut jmin, mut n_obj, mut au_dela) = (0.0f64, 0.0f64, f64::INFINITY, 0usize, 0usize);
            for i1 in 0..n1 {
                for i2 in 0..n2 {
                    let r = machine([i0 as f64, i1 as f64, i2 as f64]);
                    let d = d_gele(r);
                    let mut jac = [[0.0; 3]; 3];
                    for a in 0..3 {
                        let mut rp = r;
                        let mut rm = r;
                        rp[a] += h;
                        rm[a] -= h;
                        let (dp, dm) = (d_gele(rp), d_gele(rm));
                        for k in 0..3 {
                            jac[k][a] = (dp[k] - dm[k]) / (2.0 * h) + if k == a { 1.0 } else { 0.0 };
                        }
                    }
                    let det = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
                        - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
                        + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
                    // position imagée q = r + d, en indices de la référence (y, z, x)
                    let q = [r[0] + d[0], r[1] + d[1], r[2] + d[2]];
                    let p = [
                        q[1] - geo.centre_mm[1] + centre_idx[0],
                        q[2] - geo.centre_mm[2] + centre_idx[1],
                        q[0] - geo.centre_mm[0] + centre_idx[2],
                    ];
                    sortie.push((trilineaire(v, p) * det) as f32);
                    if (v[[i0, i1, i2]] as f64) > seuil {
                        let nd = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                        dmax = dmax.max(nd);
                        d2 += nd * nd;
                        jmin = jmin.min(det);
                        n_obj += 1;
                        if geo.limite_x_mm.is_some_and(|l| r[0].abs() > l) {
                            au_dela += 1;
                        }
                    }
                }
            }
            (sortie, dmax, d2, jmin, n_obj, au_dela)
        })
        .collect();
    let mut out = Vec::with_capacity(n0 * n1 * n2);
    let mut bilan = BilanGnl {
        jacobien_min: f64::INFINITY,
        ..Default::default()
    };
    let (mut d2, mut n) = (0.0, 0usize);
    for (s, dmax, d2l, jmin, nl, au_dela) in lignes {
        out.extend(s);
        bilan.deplacement_max_mm = bilan.deplacement_max_mm.max(dmax);
        bilan.jacobien_min = bilan.jacobien_min.min(jmin);
        bilan.voxels_au_dela += au_dela;
        d2 += d2l;
        n += nl;
    }
    bilan.deplacement_rms_mm = if n > 0 { (d2 / n as f64).sqrt() } else { 0.0 };
    (Array3::from_shape_vec((n0, n1, n2), out).expect("forme"), bilan)
}
