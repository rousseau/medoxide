//! Modèle direct A_{p,a} de la super-résolution (étape 2, docs/ULF.md, G2) : image sur la grille native 1 mm d'un plan →
//! k-space mesuré des deux acquisitions (reg, inv), et son adjoint. Portage de `sr1mm_operators.SR1mmOperator`
//! (fmi @ 904827d).
//!
//! ```text
//! y_a = M · S · C · E(s_a b0)(u · c_a),   s_reg = +1, s_inv = −1
//! ```
//!
//! - c_a : sensibilité complexe lisse de l'acquisition (absente : 1) ;
//! - E(b0) : pour chaque échantillon de lecture i (temps tᵢ), phase exp(−2iπ b0 tᵢ), puis DFT centrée unitaire 3D dont
//!   on ne garde que le plan kx = kxᵢ ;
//! - C : fréquences mesurées, au centre de la grille fine (les `dims_br` fréquences centrales de chaque axe) ;
//!   S = √(N_BR / N_HR) ;
//! - M : masque des lignes acquises × fenêtre de lecture (`acq`, grille BR).
//!
//! Ordre des contractions : pour l'échantillon i, d'abord la seule ligne kxᵢ de la DFT selon x (le volume devient une
//! coupe), puis les DFT selon y et z restreintes aux fréquences mesurées (produits matriciels). Les échantillons sont
//! traités par paquets pour borner la mémoire.

use std::f64::consts::TAU;

use burn::prelude::*;
use burn::tensor::DType;

use crate::operateur::{cmatmul, dft_centree, Complexe};

/// Lignes `debut..debut + n` de la DFT centrée unitaire de taille `taille` (fréquences gardées).
pub(crate) fn dft_restreinte(taille: usize, n: usize, device: &Device, dtype: DType) -> Complexe<2> {
    let debut = taille / 2 - n / 2;
    let d = dft_centree(taille, device, dtype);
    Complexe::new(
        d.re.slice([debut..debut + n, 0..taille]),
        d.im.slice([debut..debut + n, 0..taille]),
    )
}

/// Étend une matrice (L, N) en lot (B, L, N).
fn en_lot(m: &Complexe<2>, b: usize) -> Complexe<3> {
    let [l, n] = m.re.dims();
    Complexe::new(
        m.re.clone().unsqueeze::<3>().expand([b, l, n]),
        m.im.clone().unsqueeze::<3>().expand([b, l, n]),
    )
}

/// Variable d'environnement : nombre d'éléments visé par tenseur intermédiaire (défaut 24 millions). Plus petit, la
/// mémoire du dispositif baisse au prix de plus de noyaux (reconstruction jointe sur un GPU de 11 Go).
pub const VAR_PAQUET: &str = "MEDOXIDE_ULF_PAQUET_ELEMENTS";

/// A_{p,a} d'un plan, pour ses deux acquisitions, sur le dispositif.
#[derive(Clone, Debug)]
pub struct OperateurSr {
    /// Grille fine (native 1 mm) : (N_x, N_y, N_z), lecture le long de l'axe 0.
    dims_hr: [usize; 3],
    /// Grille mesurée : (L_x, L_y, L_z), L_x échantillons de lecture.
    dims_br: [usize; 3],
    /// Temps tᵢ (s), forme (L_x).
    temps: Tensor<1>,
    /// Champ B0 (Hz) de chaque acquisition (reg, inv) sur la grille fine ; le même par défaut.
    b0: [Tensor<3>; 2],
    /// Masque × fenêtre, grille mesurée, multiplié par S.
    acq: Tensor<3>,
    /// Sensibilités (reg, inv) sur la grille fine ; absentes : 1.
    sensibilites: Option<[Complexe<3>; 2]>,
    /// Lignes gardées de la DFT centrée selon chaque axe : (L_a, N_a).
    w: [Complexe<2>; 3],
    /// Nombre d'échantillons de lecture traités ensemble.
    paquet: usize,
}

impl OperateurSr {
    /// `temps` : L_x valeurs (s) ; `b0` (Hz) sur la grille fine ; `acq` (masque × fenêtre) sur la grille mesurée.
    pub fn new(
        dims_hr: [usize; 3],
        temps: &[f64],
        b0: Tensor<3>,
        acq: Tensor<3>,
        device: &Device,
        dtype: DType,
    ) -> Self {
        let dims_br = acq.dims();
        assert_eq!(
            temps.len(),
            dims_br[0],
            "{} temps pour {} échantillons",
            temps.len(),
            dims_br[0]
        );
        assert_eq!(b0.dims(), dims_hr, "b0 hors de la grille fine");
        let echelle = (dims_br.iter().product::<usize>() as f64 / dims_hr.iter().product::<usize>() as f64).sqrt();
        // paquet : environ 24 millions d'éléments par tenseur intermédiaire (m × N_x N_y N_z), ou `VAR_PAQUET`
        let budget = std::env::var(VAR_PAQUET)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(24_000_000);
        let paquet = (budget / dims_hr.iter().product::<usize>()).clamp(1, dims_br[0]);
        Self {
            dims_hr,
            dims_br,
            temps: Tensor::from_data(
                burn::tensor::TensorData::new(temps.to_vec(), [dims_br[0]]),
                (device, dtype),
            ),
            b0: [b0.clone(), b0],
            acq: acq * echelle,
            sensibilites: None,
            w: std::array::from_fn(|a| dft_restreinte(dims_hr[a], dims_br[a], device, dtype)),
            paquet,
        }
    }

    /// Même opérateur, échantillons traités par paquets de `paquet` au plus.
    pub fn avec_paquet(mut self, paquet: usize) -> Self {
        assert!(paquet >= 1, "paquet vide");
        self.paquet = paquet.min(self.dims_br[0]);
        self
    }

    /// Fixe les sensibilités (reg, inv), sur la grille fine.
    pub fn avec_sensibilites(mut self, reg: Complexe<3>, inv: Complexe<3>) -> Self {
        self.sensibilites = Some([reg, inv]);
        self
    }

    /// Un champ propre à chaque acquisition (reg, inv), sur la grille fine : b0 de reg et b0 de inv ne diffèrent alors
    /// pas seulement par le signe de la lecture (reconstruction jointe J1 : dérive et termes de degré ≤ 2 par acquisition).
    /// Le signe de la lecture reste appliqué par l'opérateur : la phase de l'acquisition a est exp(−2iπ s_a b0_a tᵢ).
    pub fn avec_b0_par_acquisition(mut self, reg: Tensor<3>, inv: Tensor<3>) -> Self {
        assert_eq!(reg.dims(), self.dims_hr, "b0 de reg hors de la grille fine");
        assert_eq!(inv.dims(), self.dims_hr, "b0 de inv hors de la grille fine");
        self.b0 = [reg, inv];
        self
    }

    /// Remplace les champs (reg, inv) : voir [`Self::avec_b0_par_acquisition`].
    pub fn fixer_b0_par_acquisition(&mut self, reg: Tensor<3>, inv: Tensor<3>) {
        assert_eq!(reg.dims(), self.dims_hr, "b0 de reg hors de la grille fine");
        assert_eq!(inv.dims(), self.dims_hr, "b0 de inv hors de la grille fine");
        self.b0 = [reg, inv];
    }

    /// Masque × fenêtre × S des échantillons mesurés (grille BR).
    pub fn acq(&self) -> &Tensor<3> {
        &self.acq
    }

    /// Champs (reg, inv) sur la grille fine (Hz), signe de la lecture non compris.
    pub fn b0(&self) -> &[Tensor<3>; 2] {
        &self.b0
    }

    /// Sensibilités (reg, inv), si elles sont fixées.
    pub fn sensibilites(&self) -> Option<&[Complexe<3>; 2]> {
        self.sensibilites.as_ref()
    }

    /// Remplace les sensibilités (reg, inv).
    pub fn fixer_sensibilites(&mut self, c: [Complexe<3>; 2]) {
        self.sensibilites = Some(c);
    }

    /// Facteur S = √(N_BR / N_HR).
    pub fn echelle(&self) -> f64 {
        (self.dims_br.iter().product::<usize>() as f64 / self.dims_hr.iter().product::<usize>() as f64).sqrt()
    }

    /// M · S · C · E(s_a b0) v pour l'acquisition `a` (0 : reg, 1 : inv), sans sensibilité.
    pub fn encoder_mesure(&self, v: &Complexe<3>, a: usize) -> Complexe<3> {
        self.encoder(v, a).mul_reel(&self.acq)
    }

    /// Adjoint de [`Self::encoder_mesure`].
    pub fn encoder_mesure_adjoint(&self, k: &Complexe<3>, a: usize) -> Complexe<3> {
        self.encoder_adjoint(&k.mul_reel(&self.acq), a, false).0
    }

    fn signe(a: usize) -> f64 {
        [1.0, -1.0][a]
    }

    pub fn dims_hr(&self) -> [usize; 3] {
        self.dims_hr
    }

    pub fn dims_br(&self) -> [usize; 3] {
        self.dims_br
    }

    /// Phase exp(signe · 2iπ b0_a tᵢ) des échantillons `debut..fin`, forme (m, N_x, N_y N_z).
    fn phase(&self, debut: usize, fin: usize, a: usize, signe: f64) -> Complexe<3> {
        let [nx, ny, nz] = self.dims_hr;
        let m = fin - debut;
        let t = self.temps.clone().slice(debut..fin).reshape([m, 1, 1]);
        let theta = self.b0[a].clone().reshape([1, nx, ny * nz]) * t * (signe * TAU);
        Complexe::new(theta.clone().cos(), theta.sin())
    }

    /// Lignes `debut..fin` de la DFT selon x, forme (m, N_x, 1).
    fn wx(&self, debut: usize, fin: usize) -> Complexe<3> {
        let (m, nx) = (fin - debut, self.dims_hr[0]);
        Complexe::new(
            self.w[0].re.clone().slice([debut..fin, 0..nx]).reshape([m, nx, 1]),
            self.w[0].im.clone().slice([debut..fin, 0..nx]).reshape([m, nx, 1]),
        )
    }

    /// E(s_a b0_a) v restreint aux fréquences mesurées, sans le masque : (L_x, L_y, L_z).
    fn encoder(&self, v: &Complexe<3>, a: usize) -> Complexe<3> {
        let signe = Self::signe(a);
        let [nx, ny, nz] = self.dims_hr;
        let [lx, _, _] = self.dims_br;
        let v = v.reshape::<3>([1, nx, ny * nz]);
        let mut paquets = Vec::new();
        for debut in (0..lx).step_by(self.paquet) {
            let fin = (debut + self.paquet).min(lx);
            let m = fin - debut;
            let w = self.phase(debut, fin, a, -signe).mul(&v).mul(&self.wx(debut, fin));
            let coupe = Complexe::new(w.re.sum_dim(1), w.im.sum_dim(1)).reshape::<3>([m, ny, nz]);
            let k = cmatmul(&en_lot(&self.w[1], m), &coupe);
            let wz = Complexe::new(self.w[2].re.clone().transpose(), self.w[2].im.clone().transpose());
            paquets.push(cmatmul(&k, &en_lot(&wz, m)));
        }
        Complexe::new(
            Tensor::cat(paquets.iter().map(|p| p.re.clone()).collect(), 0),
            Tensor::cat(paquets.iter().map(|p| p.im.clone()).collect(), 0),
        )
    }

    /// Adjoint de [`Self::encoder`] : (L_x, L_y, L_z) → grille fine. Avec `pondere`, rend aussi l'adjoint dont chaque
    /// échantillon i est pondéré par son temps tᵢ, Σᵢ tᵢ Eᵢᴴ kᵢ (gradient par rapport à b0, [`Self::gradient_b0`]).
    fn encoder_adjoint(&self, k: &Complexe<3>, a: usize, pondere: bool) -> (Complexe<3>, Option<Complexe<3>>) {
        let signe = Self::signe(a);
        let [nx, ny, nz] = self.dims_hr;
        let [lx, ly, lz] = self.dims_br;
        let wy = Complexe::new(self.w[1].re.clone().transpose(), self.w[1].im.clone().transpose()).conj();
        let wz = self.w[2].conj();
        let ajouter = |o: Option<Complexe<3>>, s: Complexe<3>| match o {
            Some(o) => o.add(&s),
            None => s,
        };
        let mut out: Option<Complexe<3>> = None;
        let mut out_t: Option<Complexe<3>> = None;
        for debut in (0..lx).step_by(self.paquet) {
            let fin = (debut + self.paquet).min(lx);
            let m = fin - debut;
            let km = Complexe::new(
                k.re.clone().slice([debut..fin, 0..ly, 0..lz]),
                k.im.clone().slice([debut..fin, 0..ly, 0..lz]),
            );
            let coupe = cmatmul(&cmatmul(&en_lot(&wy, m), &km), &en_lot(&wz, m)).reshape::<3>([m, 1, ny * nz]);
            let v = coupe
                .mul(&self.wx(debut, fin).conj())
                .mul(&self.phase(debut, fin, a, signe));
            if pondere {
                let t = self.temps.clone().slice(debut..fin).reshape([m, 1, 1]);
                let vt = v.mul_reel(&t);
                out_t = Some(ajouter(out_t, Complexe::new(vt.re.sum_dim(0), vt.im.sum_dim(0))));
            }
            out = Some(ajouter(out, Complexe::new(v.re.sum_dim(0), v.im.sum_dim(0))));
        }
        (
            out.expect("au moins un échantillon").reshape([nx, ny, nz]),
            out_t.map(|o| o.reshape([nx, ny, nz])),
        )
    }

    /// (y_reg, y_inv) = A u, u sur la grille fine.
    pub fn direct(&self, u: &Complexe<3>) -> [Complexe<3>; 2] {
        [0, 1].map(|a| self.encoder(&self.ponderer(u, a), a).mul_reel(&self.acq))
    }

    /// Aᴴ (y_reg, y_inv) = Σ_a conj(c_a) E(s_a b0)ᴴ (S M y_a), sur la grille fine.
    pub fn adjoint(&self, y: &[Complexe<3>; 2]) -> Complexe<3> {
        let mut out: Option<Complexe<3>> = None;
        for a in [0, 1] {
            let x = self.encoder_adjoint(&y[a].mul_reel(&self.acq), a, false).0;
            let x = match &self.sensibilites {
                Some(c) => x.mul(&c[a].conj()),
                None => x,
            };
            out = Some(match out {
                Some(o) => o.add(&x),
                None => x,
            });
        }
        out.expect("deux acquisitions")
    }

    /// c_a · u (sensibilité de l'acquisition `a` ; u si elles ne sont pas fixées).
    fn ponderer(&self, u: &Complexe<3>, a: usize) -> Complexe<3> {
        match &self.sensibilites {
            Some(c) => u.mul(&c[a]),
            None => u.clone(),
        }
    }

    /// Gradient d'une perte L par rapport au champ de chaque acquisition, (∂L/∂b0_reg, ∂L/∂b0_inv), sur la grille fine,
    /// pour y_a = A_a(b0_a) u et `g[a]` = ∂L/∂y_a au sens dL = Σ_a Re⟨g_a, dy_a⟩ (pour L = ‖y − d‖², g = 2 (y − d)).
    ///
    /// La phase de l'échantillon i vaut exp(−2iπ s_a b0_a tᵢ) ; sa dérivée par rapport à b0_a(r) est −2iπ s_a tᵢ fois
    /// elle-même. Avec v = c_a u et Hₜ = Σᵢ tᵢ Eᵢᴴ (M S gᵢ) (adjoint pondéré par le temps) :
    ///
    /// ```text
    /// ∂L/∂b0_a(r) = Re[−2iπ s_a v(r) conj(Hₜ(r))] = 2π s_a (v.im Hₜ.re − v.re Hₜ.im).
    /// ```
    pub fn gradient_b0(&self, u: &Complexe<3>, g: &[Complexe<3>; 2]) -> [Tensor<3>; 2] {
        [0, 1].map(|a| {
            let v = self.ponderer(&u.detach(), a);
            let ht = self
                .encoder_adjoint(&g[a].mul_reel(&self.acq), a, true)
                .1
                .expect("adjoint pondéré demandé");
            (v.im * ht.re - v.re * ht.im) * (Self::signe(a) * TAU)
        })
    }

    /// A u pour une image réelle.
    pub fn direct_reel(&self, u: &Tensor<3>) -> [Complexe<3>; 2] {
        self.direct(&Complexe::new(u.clone(), u.zeros_like()))
    }
}
