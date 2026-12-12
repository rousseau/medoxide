//! Reconstruction jointe T1w + T2w (docs/ULF.md, section J), J1.3 : un champ d'aimant commun aux acquisitions des deux
//! contrastes, ajusté aux données à images fixées. Généralise `b0_single_joint.py` de fmi (un contraste, trois plans) à
//! plusieurs contrastes.
//!
//! Pour l'acquisition a (polarité s_a) du plan p du contraste c, sur la grille fine native du plan :
//!
//! ```text
//! b_a = F_p f + Σ_k c_{a,k} Y_k,      L = Σ_p (w_p² / n_p) Σ_a Re⟨r_a, K_p r_a⟩ + β Σ c² + λ ‖Δ(f − f₀)‖²,
//! r_a = A_{p,a}(b_a) R_p u_c − y_a,
//! ```
//!
//! - f : le champ commun, sur une grille grossière (pas `pas_mm`) centrée sur la référence du premier contraste ;
//! - F_p : interpolation trilinéaire de f aux points natifs du plan, par la transformation du plan vers sa référence
//!   (recalage de l'étape 2, déformation de lecture comprise) composée, pour les autres contrastes, avec leur
//!   transformation vers la référence du premier (J1.2) ; c'est un [`Reechantillonneur`] dont la « référence » est la
//!   grille grossière, d'où son adjoint exact pour le gradient en f ;
//! - Y_k : les 9 harmoniques solides de degré ≤ 2 (constante comprise), en coordonnées natives du plan (mm / 100), comme
//!   `sh_basis` de fmi ; leurs coefficients sont propres à chaque acquisition (dérive entre les deux demi-paires) ;
//! - u_c, sensibilités, K_p, w_p : ceux de la SR du contraste (`sr::assembler`), u fixé, sensibilités remises à jour à u
//!   fixé au départ (comme `b0_single_joint.py`) ; n_p : énergie du bruit attendue du plan (2 σ_ref² × nombre
//!   d'échantillons mesurés), pour que l'attache se lise en multiples du bruit.
//!
//! Départ ([`DepartJ1`]) : par défaut ([`DepartJ1::Etape1`]), les champs de l'étape 1 b_a⁽¹⁾ restent un terme fixe
//! propre à chaque acquisition, b_a = b_a⁽¹⁾ + F_p f + Σ_k c_{a,k} Y_k, avec f et c partant de 0 et f₀ = 0 : J1 part
//! exactement des champs de l'étape 1 et n'y ajoute qu'une correction commune lisse. [`DepartJ1::Projete`] (premier
//! essai, 2026-12-09) : sans terme fixe, f₀ = moyenne des champs de l'étape 1 et c = moindres carrés du reste ; ce départ
//! était plus loin des données que l'étape 1 sur tous les plans réels (docs/ULF.md).
//!
//! Optimisation : Adam, pas décroissant en cosinus de `lr_hz` à `lr_final_hz`, et retour au meilleur point visité.
//!
//! Gradients : ∂L/∂b_a par [`OperateurSr::gradient_b0`] (J1.1), puis ∂L/∂c_{a,k} = Σ ∂L/∂b_a Y_k et
//! ∂L/∂f = F_pᵀ (∂L/∂b_reg + ∂L/∂b_inv). Adam sur l'hôte, en `f64`.

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use ndarray::Array3;

use crate::hqs::mettre_a_jour_sensibilites;
use crate::multiplan::PlanSr;
use crate::operateur::Complexe;
use crate::recalage::{flou_hote, sommes, vecteur, AdamHote};
use crate::reechantillonnage::{Recalage, Reechantillonneur};

/// Nombre d'harmoniques solides de degré ≤ 2 (1 + 3 + 5).
pub const N_HARMONIQUES: usize = 9;

/// Échelle (mm) des coordonnées des harmoniques.
pub const ECHELLE_HARMONIQUES_MM: f64 = 100.0;

/// Un contraste : plans de sa SR (sensibilités comprises), image fixée sur sa grille de référence, et transformation de
/// sa référence vers celle du premier contraste (x₁ = m x + t, mm ; identité pour le premier).
pub struct Contraste {
    pub nom: String,
    pub noms_plans: Vec<String>,
    pub plans: Vec<PlanSr>,
    pub u: Tensor<3>,
    pub vers_premier: ([[f64; 3]; 3], [f64; 3]),
    /// Recalage de chaque plan vers la référence du contraste (le même que celui de `plans[i].r`).
    pub recalages: Vec<Recalage>,
    /// σ de référence de la SR du contraste.
    pub sigma_ref: f64,
}

/// Départ de J1.3 (voir l'en-tête du module).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepartJ1 {
    /// Champs de l'étape 1 gardés en terme fixe, correction commune partant de 0.
    Etape1,
    /// Champ commun projeté depuis les champs de l'étape 1 (sans terme fixe).
    Projete,
}

/// Réglages de J1.3.
#[derive(Clone, Debug)]
pub struct ReglagesJ1 {
    /// Pas (mm) de la grille grossière du champ commun.
    pub pas_mm: f64,
    pub n_pas: usize,
    /// Pas d'Adam (Hz), champ et coefficients (`LR_HZ` de fmi), au premier pas, puis décroissance en cosinus jusqu'à
    /// `lr_final_hz` au dernier.
    pub lr_hz: f64,
    pub lr_final_hz: f64,
    pub depart: DepartJ1,
    /// Poids du laplacien de f − f₀ (`LAMBDA_LAP`) et de la norme des coefficients (`BETA`).
    pub lambda_laplacien: f64,
    pub beta: f64,
    /// Lissage (mm) et gains des sensibilités remises à jour au départ (ceux de la SR).
    pub lissage_sensibilites_mm: f64,
    pub gain: bool,
}

impl Default for ReglagesJ1 {
    fn default() -> Self {
        Self {
            pas_mm: 4.0,
            n_pas: 120,
            lr_hz: 3.0,
            lr_final_hz: 0.3,
            depart: DepartJ1::Etape1,
            lambda_laplacien: 1e-6,
            beta: 1e-6,
            lissage_sensibilites_mm: 4.0,
            gain: true,
        }
    }
}

/// Résultat de J1.3.
#[derive(Clone, Debug)]
pub struct ResultatJ1 {
    /// Champ commun f (Hz), grille grossière, et son départ f₀.
    pub champ: Array3<f64>,
    pub champ_depart: Array3<f64>,
    pub pas_mm: f64,
    /// Par contraste, par plan : (contraste, plan, coefficients reg, coefficients inv).
    pub coefficients: Vec<(String, String, [Vec<f64>; 2])>,
    /// Par contraste, par plan : champs (reg, inv) sur la grille fine native (Hz), à injecter dans la SR (J1.4).
    pub champs: Vec<(String, String, [Array3<f32>; 2])>,
    /// Attache de chaque plan (multiples du bruit) au départ (champs de l'étape 1) et à la fin, dans l'ordre des
    /// contrastes et des plans.
    pub attache_etape1: Vec<f64>,
    pub attache_depart: Vec<f64>,
    pub attache_fin: Vec<f64>,
    /// Perte totale à chaque pas.
    pub historique: Vec<f64>,
    /// Pas du meilleur point visité (celui rendu ; `n_pas` : le point final).
    pub meilleur_pas: usize,
}

type M3 = [[f64; 3]; 3];

/// Coefficients (reg, inv) des harmoniques de chaque plan.
type Coefficients = Vec<[Vec<f64>; 2]>;

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

/// Harmonique k (0..9) en coordonnées natives (mm / 100) de la grille `dims` (origine au voxel n/2, pas de 1 mm).
fn harmonique(k: usize, dims: [usize; 3], device: &Device, dtype: DType) -> Tensor<3> {
    let axe = |a: usize| {
        let v: Vec<f64> = (0..dims[a])
            .map(|i| (i as f64 - (dims[a] / 2) as f64) / ECHELLE_HARMONIQUES_MM)
            .collect();
        let mut forme = [1, 1, 1];
        forme[a] = dims[a];
        Tensor::<1>::from_data(TensorData::new(v, [dims[a]]), (device, dtype))
            .reshape(forme)
            .expand(dims)
    };
    let (x, y, z) = (axe(0), axe(1), axe(2));
    match k {
        0 => x.ones_like(),
        1 => x,
        2 => y,
        3 => z,
        4 => x * y,
        5 => x * z,
        6 => y * z,
        7 => x.clone() * x - y.clone() * y,
        8 => z.clone() * z * 2.0 - x.clone() * x - y.clone() * y,
        _ => panic!("harmonique {k} : 0 à 8"),
    }
}

fn combinaison(c: &[f64], dims: [usize; 3], device: &Device, dtype: DType) -> Tensor<3> {
    (0..N_HARMONIQUES)
        .map(|k| harmonique(k, dims, device, dtype) * c[k])
        .reduce(|a, b| a + b)
        .unwrap()
}

/// Laplacien à 7 points, bords nuls (symétrique).
fn laplacien(v: &Array3<f64>) -> Array3<f64> {
    let (n0, n1, n2) = v.dim();
    let mut out = Array3::<f64>::zeros((n0, n1, n2));
    for ((i, j, k), o) in out.indexed_iter_mut() {
        let at = |a: i64, b: i64, c: i64| {
            if a < 0 || b < 0 || c < 0 || a >= n0 as i64 || b >= n1 as i64 || c >= n2 as i64 {
                0.0
            } else {
                v[(a as usize, b as usize, c as usize)]
            }
        };
        let (a, b, c) = (i as i64, j as i64, k as i64);
        *o = at(a - 1, b, c) + at(a + 1, b, c) + at(a, b - 1, c) + at(a, b + 1, c) + at(a, b, c - 1) + at(a, b, c + 1)
            - 6.0 * v[(i, j, k)];
    }
    out
}

fn vers_dispositif(a: &Array3<f64>, device: &Device, dtype: DType) -> Tensor<3> {
    let (n0, n1, n2) = a.dim();
    Tensor::from_data(
        TensorData::new(a.iter().copied().collect::<Vec<_>>(), [n0, n1, n2]),
        (device, dtype),
    )
}

fn vers_hote(t: Tensor<3>) -> Array3<f64> {
    let [n0, n1, n2] = t.dims();
    Array3::from_shape_vec((n0, n1, n2), t.into_data().iter::<f64>().collect()).unwrap()
}

fn vers_hote_f32(t: Tensor<3>) -> Array3<f32> {
    vers_hote(t).mapv(|v| v as f32)
}

/// Un plan prêt pour J1 : interpolation du champ commun, image vue par le plan, normalisation.
struct PlanJ1 {
    contraste: usize,
    plan: usize,
    champ: Reechantillonneur,
    /// Terme fixe (reg, inv) : champs de l'étape 1 ([`DepartJ1::Etape1`]), ou `None`.
    fixe: Option<[Tensor<3>; 2]>,
    v: Complexe<3>,
    n: f64,
    dims: [usize; 3],
}

fn dims_grossiere(dims_ref: [usize; 3], pas: f64) -> [usize; 3] {
    dims_ref.map(|n| (n as f64 / pas).ceil() as usize + 4)
}

/// Attache (multiples du bruit) et, si demandé, (∂L/∂b_reg, ∂L/∂b_inv) d'un plan pour ses champs actuels.
fn attache_plan(p: &PlanSr, pj: &PlanJ1, gradient: bool) -> (f64, Option<[Tensor<3>; 2]>) {
    let pred = p.op.direct(&pj.v);
    let mut total = 0.0;
    let mut g: Vec<Complexe<3>> = Vec::with_capacity(2);
    for (pa, ya) in pred.iter().zip(&p.y) {
        let r = pa.sub(ya);
        let kr = match &p.k {
            Some(k) => k.appliquer(&r),
            None => r.clone(),
        };
        let s = sommes(vec![aplatir(
            r.re.clone() * kr.re.clone() + r.im.clone() * kr.im.clone(),
        )]);
        total += p.poids.powi(2) * s[0] / pj.n;
        let f = 2.0 * p.poids.powi(2) / pj.n;
        g.push(Complexe::new(kr.re * f, kr.im * f));
    }
    let grad = gradient.then(|| p.op.gradient_b0(&pj.v, &[g[0].clone(), g[1].clone()]));
    (total, grad)
}

/// Problème de J1.3 assemblé : plans, grille grossière, départ (f₀, coefficients), réglages.
pub struct ProblemeJ1 {
    pjs: Vec<PlanJ1>,
    dims_g: [usize; 3],
    f0: Array3<f64>,
    coeffs0: Vec<[Vec<f64>; 2]>,
    reglages: ReglagesJ1,
    device: Device,
    dtype: DType,
    /// Attache de chaque plan avec les champs de l'étape 1 (témoin).
    pub attache_etape1: Vec<f64>,
}

impl ProblemeJ1 {
    /// Remet à jour les sensibilités des plans à u fixé, puis prend le départ dans les champs de l'étape 1 portés par
    /// les opérateurs : f₀ = leur moyenne pondérée dans l'objet, prolongée hors de l'objet, et les coefficients par
    /// moindres carrés du reste.
    pub fn nouveau(contrastes: &mut [Contraste], reglages: &ReglagesJ1, device: &Device) -> Self {
        assert!(!contrastes.is_empty(), "au moins un contraste");
        let dtype = contrastes[0].u.dtype();
        let pas = reglages.pas_mm;
        // la grille grossière couvre la plus grande référence des contrastes (champs de vue propres à chacun), centrée
        // sur celle du premier
        let dims_ref = contrastes.iter().fold([0usize; 3], |d, c| {
            let n = c.u.dims();
            std::array::from_fn(|a| d[a].max(n[a]))
        });
        let dims_g = dims_grossiere(dims_ref, pas);
        let mut pjs: Vec<PlanJ1> = Vec::new();
        for (ci, c) in contrastes.iter_mut().enumerate() {
            mettre_a_jour_sensibilites(&mut c.plans, &c.u, reglages.lissage_sensibilites_mm, reglages.gain);
            let (m_c, t_c) = c.vers_premier;
            for (pi, (p, rec)) in c.plans.iter().zip(&c.recalages).enumerate() {
                let m = mul(&m_c, &rec.m);
                let t: [f64; 3] = std::array::from_fn(|i| (0..3).map(|j| m_c[i][j] * rec.t[j]).sum::<f64>() + t_c[i]);
                let grossier = Recalage {
                    m: m.map(|l| l.map(|v| v / pas)),
                    t: t.map(|v| v / pas),
                    deformation: rec.deformation.clone(),
                };
                let dims = p.op.dims_hr();
                let champ = Reechantillonneur::new(&grossier, dims_g, dims, None, device, dtype);
                let v = p.r.direct(&c.u);
                let v = Complexe::new(v.clone(), v.zeros_like());
                let n_mes = sommes(vec![aplatir(p.op.acq().clone().greater_elem(0.0).float().cast(dtype))])[0];
                let fixe = (reglages.depart == DepartJ1::Etape1).then(|| p.op.b0().clone());
                pjs.push(PlanJ1 {
                    contraste: ci,
                    plan: pi,
                    champ,
                    fixe,
                    v,
                    n: 2.0 * c.sigma_ref.powi(2) * n_mes,
                    dims,
                });
            }
        }
        let attache_etape1: Vec<f64> = pjs
            .iter()
            .map(|pj| attache_plan(&contrastes[pj.contraste].plans[pj.plan], pj, false).0)
            .collect();
        if reglages.depart == DepartJ1::Etape1 {
            let zero = vec![0.0; N_HARMONIQUES];
            return Self {
                coeffs0: pjs.iter().map(|_| [zero.clone(), zero.clone()]).collect(),
                pjs,
                dims_g,
                f0: Array3::zeros(tuple(dims_g)),
                reglages: reglages.clone(),
                device: device.clone(),
                dtype,
                attache_etape1,
            };
        }
        let (mut num, mut den) = (Array3::<f64>::zeros(tuple(dims_g)), Array3::<f64>::zeros(tuple(dims_g)));
        let mut objets: Vec<Tensor<3>> = Vec::new();
        for pj in &pjs {
            let p = &contrastes[pj.contraste].plans[pj.plan];
            let a = pj.v.re.clone().abs();
            let q = quantile(&a, 0.99);
            let objet = a.greater_elem(0.1 * q).float().cast(dtype);
            let b = (p.op.b0()[0].clone() + p.op.b0()[1].clone()) * 0.5;
            num = num + vers_hote(pj.champ.adjoint(&(b * objet.clone())));
            den = den + vers_hote(pj.champ.adjoint(&objet));
            objets.push(objet);
        }
        let f0 = prolonger(&num, &den);
        let f0_t = vers_dispositif(&f0, device, dtype);
        let coeffs0 = pjs
            .iter()
            .zip(&objets)
            .map(|(pj, objet)| {
                let p = &contrastes[pj.contraste].plans[pj.plan];
                let fh = pj.champ.direct(&f0_t);
                std::array::from_fn(|a| {
                    let r = (p.op.b0()[a].clone() - fh.clone()) * objet.clone();
                    moindres_carres(&r, objet, pj.dims, device, dtype)
                })
            })
            .collect();
        Self {
            pjs,
            dims_g,
            f0,
            coeffs0,
            reglages: reglages.clone(),
            device: device.clone(),
            dtype,
            attache_etape1,
        }
    }

    /// Dimensions de la grille grossière.
    pub fn dims_grossiere(&self) -> [usize; 3] {
        self.dims_g
    }

    /// Départ : f₀ (aplati) et coefficients (reg, inv) de chaque plan.
    pub fn depart(&self) -> (Vec<f64>, Vec<[Vec<f64>; 2]>) {
        (self.f0.iter().copied().collect(), self.coeffs0.clone())
    }

    /// Pose les champs b_a = F_p f + Σ_k c_{a,k} Y_k dans les opérateurs des plans.
    pub fn poser(&self, contrastes: &mut [Contraste], f: &[f64], coeffs: &[[Vec<f64>; 2]]) {
        let n_g = f.len();
        let ft =
            Tensor::<1>::from_data(TensorData::new(f.to_vec(), [n_g]), (&self.device, self.dtype)).reshape(self.dims_g);
        for (pj, c) in self.pjs.iter().zip(coeffs) {
            let fh = pj.champ.direct(&ft);
            let [b0, b1]: [Tensor<3>; 2] = std::array::from_fn(|a| {
                let b = fh.clone() + combinaison(&c[a], pj.dims, &self.device, self.dtype);
                match &pj.fixe {
                    Some(f) => b + f[a].clone(),
                    None => b,
                }
            });
            contrastes[pj.contraste].plans[pj.plan]
                .op
                .fixer_b0_par_acquisition(b0, b1);
        }
    }

    /// Attache de chaque plan pour les champs posés.
    pub fn attaches(&self, contrastes: &[Contraste]) -> Vec<f64> {
        self.pjs
            .iter()
            .map(|pj| attache_plan(&contrastes[pj.contraste].plans[pj.plan], pj, false).0)
            .collect()
    }

    /// Pose (f, coefficients), puis rend la perte L et ses gradients : (L, ∂L/∂f aplati, ∂L/∂c de chaque plan, reg
    /// puis inv).
    pub fn perte_gradient(
        &self,
        contrastes: &mut [Contraste],
        f: &[f64],
        coeffs: &[[Vec<f64>; 2]],
    ) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
        self.poser(contrastes, f, coeffs);
        let (device, dtype, r) = (&self.device, self.dtype, &self.reglages);
        let n_g = f.len();
        let mut total = 0.0;
        let mut g_f = vec![0.0; n_g];
        let mut g_cs: Vec<Vec<f64>> = Vec::with_capacity(self.pjs.len());
        for (pj, c) in self.pjs.iter().zip(coeffs) {
            let p = &contrastes[pj.contraste].plans[pj.plan];
            let (att, grad) = attache_plan(p, pj, true);
            let [g0, g1] = grad.unwrap();
            total += att;
            for (i, v) in vecteur(aplatir(pj.champ.adjoint(&(g0.clone() + g1.clone()))))
                .into_iter()
                .enumerate()
            {
                g_f[i] += v;
            }
            let mut termes = Vec::with_capacity(2 * N_HARMONIQUES);
            for g in [&g0, &g1] {
                for k in 0..N_HARMONIQUES {
                    termes.push(aplatir(g.clone() * harmonique(k, pj.dims, device, dtype)));
                }
            }
            let mut gc = sommes(termes);
            for a in 0..2 {
                for k in 0..N_HARMONIQUES {
                    gc[a * N_HARMONIQUES + k] += 2.0 * r.beta * c[a][k];
                    total += r.beta * c[a][k].powi(2);
                }
            }
            g_cs.push(gc);
        }
        // λ ‖Δ(f − f₀)‖², gradient 2λ Δ(Δ(f − f₀)) (Δ symétrique)
        let d = Array3::from_shape_vec(
            tuple(self.dims_g),
            f.iter().zip(self.f0.iter()).map(|(a, b)| a - b).collect(),
        )
        .unwrap();
        let ld = laplacien(&d);
        total += r.lambda_laplacien * ld.iter().map(|v| v * v).sum::<f64>();
        for (g, v) in g_f.iter_mut().zip(laplacien(&ld).iter()) {
            *g += 2.0 * r.lambda_laplacien * v;
        }
        (total, g_f, g_cs)
    }

    /// Champs (reg, inv) posés dans chaque plan, sur l'hôte : (contraste, plan, champs).
    pub fn champs(&self, contrastes: &[Contraste]) -> Vec<(String, String, [Array3<f32>; 2])> {
        self.pjs
            .iter()
            .map(|pj| {
                let c = &contrastes[pj.contraste];
                let op = &c.plans[pj.plan].op;
                (
                    c.nom.clone(),
                    c.noms_plans[pj.plan].clone(),
                    op.b0().clone().map(vers_hote_f32),
                )
            })
            .collect()
    }
}

/// Ajuste le champ commun aux plans de tous les contrastes, images fixées ([`ProblemeJ1`], puis Adam). Les opérateurs
/// ressortent avec les champs de J1.
pub fn estimer(contrastes: &mut [Contraste], reglages: &ReglagesJ1, device: &Device) -> ResultatJ1 {
    estimer_suivi(contrastes, reglages, device, |_, _| {})
}

/// [`estimer`], avec `suivi(pas, attache totale)` appelé après chaque pas.
pub fn estimer_suivi<S: FnMut(usize, f64)>(
    contrastes: &mut [Contraste],
    reglages: &ReglagesJ1,
    device: &Device,
    mut suivi: S,
) -> ResultatJ1 {
    let pb = ProblemeJ1::nouveau(contrastes, reglages, device);
    let (mut f, mut coeffs) = pb.depart();
    pb.poser(contrastes, &f, &coeffs);
    let attache_depart = pb.attaches(contrastes);
    let mut adam_f = AdamHote::nouveau(f.len());
    let mut adam_c: Vec<AdamHote> = (0..coeffs.len())
        .map(|_| AdamHote::nouveau(2 * N_HARMONIQUES))
        .collect();
    let mut historique = Vec::with_capacity(reglages.n_pas + 1);
    let mut meilleur: Option<(f64, usize, Vec<f64>, Coefficients)> = None;
    for pas in 0..=reglages.n_pas {
        let (total, g_f, g_cs) = pb.perte_gradient(contrastes, &f, &coeffs);
        historique.push(total);
        suivi(pas, total);
        if meilleur.as_ref().is_none_or(|m| total < m.0) {
            meilleur = Some((total, pas, f.clone(), coeffs.clone()));
        }
        if pas == reglages.n_pas {
            break;
        }
        let lr = pas_cosinus(reglages, pas);
        adam_f.pas(&mut f, &g_f, lr);
        for ((c, gc), adam) in coeffs.iter_mut().zip(&g_cs).zip(adam_c.iter_mut()) {
            let mut x: Vec<f64> = c[0].iter().chain(&c[1]).copied().collect();
            adam.pas(&mut x, gc, lr);
            c[0] = x[..N_HARMONIQUES].to_vec();
            c[1] = x[N_HARMONIQUES..].to_vec();
        }
    }
    let (_, meilleur_pas, f, coeffs) = meilleur.unwrap();
    pb.poser(contrastes, &f, &coeffs);
    let attache_fin = pb.attaches(contrastes);
    ResultatJ1 {
        champ: Array3::from_shape_vec(tuple(pb.dims_g), f).unwrap(),
        champ_depart: pb.f0.clone(),
        pas_mm: reglages.pas_mm,
        coefficients: pb
            .champs(contrastes)
            .into_iter()
            .zip(&coeffs)
            .map(|((a, b, _), c)| (a, b, c.clone()))
            .collect(),
        champs: pb.champs(contrastes),
        attache_etape1: pb.attache_etape1.clone(),
        attache_depart,
        attache_fin,
        historique,
        meilleur_pas,
    }
}

/// Pas d'Adam au pas `k` : cosinus de `lr_hz` (k = 0) à `lr_final_hz` (k = n_pas − 1).
fn pas_cosinus(r: &ReglagesJ1, k: usize) -> f64 {
    let t = if r.n_pas > 1 {
        k as f64 / (r.n_pas - 1) as f64
    } else {
        0.0
    };
    r.lr_final_hz + 0.5 * (r.lr_hz - r.lr_final_hz) * (1.0 + (std::f64::consts::PI * t).cos())
}

/// Volume aplati.
fn aplatir(t: Tensor<3>) -> Tensor<1> {
    let n = t.dims().iter().product::<usize>();
    t.reshape([n])
}

fn tuple(d: [usize; 3]) -> (usize, usize, usize) {
    (d[0], d[1], d[2])
}

/// Quantile `q` des valeurs d'un volume (lu sur l'hôte, un voxel sur sept).
fn quantile(t: &Tensor<3>, q: f64) -> f64 {
    let mut v: Vec<f64> = vecteur(aplatir(t.clone())).into_iter().step_by(7).collect();
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// num / den, prolongé hors du support par convolution normalisée (σ = 1,5 puis 4 voxels), 0 au-delà.
fn prolonger(num: &Array3<f64>, den: &Array3<f64>) -> Array3<f64> {
    let max = den.iter().copied().fold(0.0, f64::max);
    let seuil = 1e-3 * max.max(1e-30);
    let mut out = Array3::<f64>::zeros(num.dim());
    let (n1, d1) = (flou_hote(num, 1.5), flou_hote(den, 1.5));
    let (n4, d4) = (flou_hote(num, 4.0), flou_hote(den, 4.0));
    for ((o, (&a, &b)), (&c, &e)) in out
        .iter_mut()
        .zip(n1.iter().zip(d1.iter()))
        .zip(n4.iter().zip(d4.iter()))
    {
        *o = if b > seuil {
            a / b
        } else if e > seuil {
            c / e
        } else {
            0.0
        };
    }
    out
}

/// Coefficients des harmoniques qui approchent `r` dans `poids` (moindres carrés, équations normales en `f64`).
#[allow(clippy::needless_range_loop)] // matrice symétrique remplie par indices : plus lisible ainsi
fn moindres_carres(r: &Tensor<3>, poids: &Tensor<3>, dims: [usize; 3], device: &Device, dtype: DType) -> Vec<f64> {
    let y: Vec<Tensor<3>> = (0..N_HARMONIQUES).map(|k| harmonique(k, dims, device, dtype)).collect();
    let mut termes = Vec::new();
    for i in 0..N_HARMONIQUES {
        for j in 0..=i {
            termes.push(aplatir(y[i].clone() * y[j].clone() * poids.clone()));
        }
        termes.push(aplatir(y[i].clone() * r.clone()));
    }
    let s = sommes(termes);
    let mut a = vec![[0.0; N_HARMONIQUES]; N_HARMONIQUES];
    let mut b = [0.0; N_HARMONIQUES];
    let mut q = 0;
    for i in 0..N_HARMONIQUES {
        for j in 0..=i {
            a[i][j] = s[q];
            q += 1;
        }
        b[i] = s[q];
        q += 1;
    }
    for i in 0..N_HARMONIQUES {
        for j in i + 1..N_HARMONIQUES {
            a[i][j] = a[j][i];
        }
    }
    resoudre(a, b).to_vec()
}

/// Élimination de Gauss avec pivot partiel, petite régularisation de la diagonale.
fn resoudre(mut a: Vec<[f64; N_HARMONIQUES]>, mut b: [f64; N_HARMONIQUES]) -> [f64; N_HARMONIQUES] {
    let n = N_HARMONIQUES;
    let tr: f64 = (0..n).map(|i| a[i][i]).sum::<f64>() / n as f64;
    for (i, l) in a.iter_mut().enumerate() {
        l[i] += 1e-9 * tr.max(1e-30);
    }
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).unwrap();
        a.swap(c, p);
        b.swap(c, p);
        let pivot = a[c];
        for i in c + 1..n {
            let f = a[i][c] / pivot[c];
            for (x, y) in a[i][c..].iter_mut().zip(&pivot[c..]) {
                *x -= f * y;
            }
            b[i] -= f * b[c];
        }
    }
    let mut x = [0.0; N_HARMONIQUES];
    for i in (0..n).rev() {
        x[i] = (b[i] - (i + 1..n).map(|j| a[i][j] * x[j]).sum::<f64>()) / a[i][i];
    }
    x
}
