//! Rééchantillonnage R_p de la super-résolution multi-plans (étape 2, docs/ULF.md, G2) : volume de référence u → grille
//! native 1 mm d'un plan, et son adjoint exact. Portage de `mo_operators.FoldedResampler` (fmi @ 904827d).
//!
//! Pour chaque voxel natif g (mm, origine au centre : (indice − N/2) × pas), éventuellement déplacé le long de son axe 0
//! (lecture) par la déformation polynomiale d(g) du recalage, la position dans la référence est x = M g + t (mm) ; en
//! indices de la référence, p = x / pas + N/2 (convention de `grid_sample` avec `align_corners=True`). La valeur est
//! l'interpolation trilinéaire de u en p, les voisins hors du volume valant zéro (`padding_mode="zeros"`).
//!
//! Repliement : si un axe natif encode x en phase (plans yz et zx), la grille native est étendue à `n_ext` voxels le
//! long de cet axe, puis repliée périodiquement sur les N voxels du champ de vue (indice replié (k − n_ext/2 + N/2) mod N).
//! Plusieurs axes peuvent être repliés ainsi ([`Reechantillonneur::avec_replis`]) : un champ de vue de phase plus court
//! que la référence le long de cet axe (acquisitions de champs différents, `crate::sr::replis_du_plan`).
//!
//! Mise en œuvre sur le dispositif : pour chaque point natif, l'indice (aplati) du coin inférieur et, par axe, les poids
//! du voisin bas et du voisin haut, mis à zéro quand ce voisin sort du volume ; les huit coins s'en déduisent par
//! décalage. Direct : `gather` des huit coins ; adjoint : `scatter` avec addition (non déterministe sur GPU, comme
//! l'adjoint de `grid_sample` dans PyTorch). Le repliement est une addition par indices (`scatter`), le dépliement une
//! lecture (`gather`).

use burn::prelude::*;
use burn::tensor::{DType, IndexingUpdateOp, TensorData};

/// Échelle (mm) des coordonnées normalisées de la déformation de lecture (`mo_operators.WARP_SCALE`, demi-champ de vue).
pub const ECHELLE_DEFORMATION: f64 = 115.0;

/// Exposants (a, b, c) des monômes s₀ᵃ s₁ᵇ s₂ᶜ de la déformation de lecture (`mo_operators.WARP_EXPONENTS`) : degré ≤ 3,
/// sans terme constant ni terme en s₀ (translation et échelle de lecture sont dans le recalage), dans l'ordre de fmi.
pub fn exposants_deformation() -> Vec<[i32; 3]> {
    let mut e = Vec::new();
    for a in 0..4 {
        for b in 0..4 {
            for c in 0..4 {
                if a + b + c <= 3 && [a, b, c] != [0, 0, 0] && [a, b, c] != [1, 0, 0] {
                    e.push([a, b, c]);
                }
            }
        }
    }
    e
}

/// Recalage d'un plan : x_ref = M (g + d(g) e₀) + t (mm), g dans le repère natif.
#[derive(Clone, Debug)]
pub struct Recalage {
    /// Matrice M (lignes), permutation signée, rotation et échelle de lecture comprises.
    pub m: [[f64; 3]; 3],
    /// Translation t (mm).
    pub t: [f64; 3],
    /// Coefficients (mm) de la déformation de lecture, dans l'ordre de [`exposants_deformation`] ; vide : aucune.
    pub deformation: Vec<f64>,
}

impl Recalage {
    /// Position (mm) dans la référence du point natif g (mm).
    pub fn vers_reference(&self, g: [f64; 3]) -> [f64; 3] {
        let mut g = g;
        if !self.deformation.is_empty() {
            let s = g.map(|v| v / ECHELLE_DEFORMATION);
            let d: f64 = self
                .deformation
                .iter()
                .zip(exposants_deformation())
                .map(|(c, [a, b, e])| c * s[0].powi(a) * s[1].powi(b) * s[2].powi(e))
                .sum();
            g[0] += d;
        }
        std::array::from_fn(|i| (0..3).map(|j| self.m[i][j] * g[j]).sum::<f64>() + self.t[i])
    }
}

/// R_p d'un plan, sur le dispositif.
#[derive(Clone, Debug)]
pub struct Reechantillonneur {
    /// Dimensions de la grille de référence.
    dims_ref: [usize; 3],
    /// Dimensions de la grille native (étendue le long de l'axe replié s'il y en a un).
    dims_nat: [usize; 3],
    /// Dimensions de la grille native repliée (champ de vue).
    dims_fov: [usize; 3],
    /// Indice aplati, dans la référence, du coin inférieur de chaque point natif (forme (P)).
    base: Tensor<1, Int>,
    /// Par axe a : poids du voisin bas et du voisin haut (forme (P) chacun), nuls hors du volume.
    poids: [[Tensor<1>; 2]; 3],
    /// Indice aplati, dans la grille repliée, de chaque point natif (absent sans repliement).
    repli: Option<Tensor<1, Int>>,
}

impl Reechantillonneur {
    /// Précalcule R_p pour une référence `dims_ref` et une grille native `dims_fov` (pas de 1 mm des deux côtés, comme
    /// dans fmi), repliée le long de `axe_repli` depuis `n_ext` voxels s'il est donné.
    pub fn new(
        recalage: &Recalage,
        dims_ref: [usize; 3],
        dims_fov: [usize; 3],
        axe_repli: Option<(usize, usize)>,
        device: &Device,
        dtype: DType,
    ) -> Self {
        let replis: Vec<(usize, usize)> = axe_repli.into_iter().collect();
        Self::avec_replis_gnl(recalage, dims_ref, dims_fov, &replis, None, device, dtype)
    }

    /// Comme [`Self::new`], repliée le long de chaque axe de `replis` ((axe natif, n_ext), un axe au plus une fois).
    pub fn avec_replis(
        recalage: &Recalage,
        dims_ref: [usize; 3],
        dims_fov: [usize; 3],
        replis: &[(usize, usize)],
        device: &Device,
        dtype: DType,
    ) -> Self {
        Self::avec_replis_gnl(recalage, dims_ref, dims_fov, replis, None, device, dtype)
    }

    /// Comme [`Self::new`], avec la GNL (G1, variante A de G0, `mo_operators._grid` avec `gnl`) : chaque point natif
    /// nominal g est d'abord remplacé par sa position vraie G⁻¹(g), puis x = M G⁻¹(g) + t ; la valeur est multipliée par
    /// le poids 1 / det ∇G du point (conservation de la masse ; 0 sans antécédent fiable). La GNL exclut la déformation
    /// de lecture du recalage (comme dans G0) : `gnl` doit couvrir la grille native étendue.
    ///
    /// # Panique
    /// Si `gnl` est donné avec un recalage qui a une déformation de lecture.
    pub fn avec_gnl(
        recalage: &Recalage,
        dims_ref: [usize; 3],
        dims_fov: [usize; 3],
        axe_repli: Option<(usize, usize)>,
        gnl: Option<&crate::gnl_rp::GnlNative>,
        device: &Device,
        dtype: DType,
    ) -> Self {
        let replis: Vec<(usize, usize)> = axe_repli.into_iter().collect();
        Self::avec_replis_gnl(recalage, dims_ref, dims_fov, &replis, gnl, device, dtype)
    }

    /// Cas général : repli le long de chaque axe de `replis` ([`Self::avec_replis`]) et GNL facultative
    /// ([`Self::avec_gnl`]).
    ///
    /// # Panique
    /// Si `gnl` est donné avec un recalage qui a une déformation de lecture.
    pub fn avec_replis_gnl(
        recalage: &Recalage,
        dims_ref: [usize; 3],
        dims_fov: [usize; 3],
        replis: &[(usize, usize)],
        gnl: Option<&crate::gnl_rp::GnlNative>,
        device: &Device,
        dtype: DType,
    ) -> Self {
        assert!(
            gnl.is_none() || recalage.deformation.is_empty(),
            "GNL et déformation de lecture : l'une ou l'autre (comme dans G0)"
        );
        let dims_nat = dims_etendues(dims_fov, replis);
        let p = dims_nat.iter().product::<usize>();
        let pas_ref = [dims_ref[1] * dims_ref[2], dims_ref[2], 1];
        let mut base = Vec::with_capacity(p);
        let mut poids: [[Vec<f64>; 2]; 3] = std::array::from_fn(|_| [Vec::with_capacity(p), Vec::with_capacity(p)]);
        for i0 in 0..dims_nat[0] {
            for i1 in 0..dims_nat[1] {
                for i2 in 0..dims_nat[2] {
                    let g = [i0, i1, i2].map(|i| i as f64);
                    let g = std::array::from_fn(|a| g[a] - (dims_nat[a] / 2) as f64);
                    let (g, w_gnl) = match gnl {
                        Some(gnl) => gnl.deplacer(g),
                        None => (g, 1.0),
                    };
                    let x = recalage.vers_reference(g);
                    let mut b = 0i64;
                    for a in 0..3 {
                        let q = x[a] + (dims_ref[a] / 2) as f64;
                        let f = q.floor();
                        let (bas, frac) = (f as i64, q - f);
                        let dedans = |k: i64| (0..dims_ref[a] as i64).contains(&k);
                        // le poids de la GNL entre une fois dans le produit des trois axes : par l'axe 0
                        let w = if a == 0 { w_gnl } else { 1.0 };
                        poids[a][0].push(if dedans(bas) { (1.0 - frac) * w } else { 0.0 });
                        poids[a][1].push(if dedans(bas + 1) { frac * w } else { 0.0 });
                        b += bas * pas_ref[a] as i64;
                    }
                    base.push(b);
                }
            }
        }
        let repli = (!replis.is_empty())
            .then(|| Tensor::from_data(TensorData::new(indices_replies(dims_fov, replis), [p]), device));
        let vers = |v: Vec<f64>| Tensor::<1>::from_data(TensorData::new(v, [p]), (device, dtype));
        Self {
            dims_ref,
            dims_nat,
            dims_fov,
            base: Tensor::from_data(TensorData::new(base, [p]), device),
            poids: poids.map(|[bas, haut]| [vers(bas), vers(haut)]),
            repli,
        }
    }

    /// Dimensions de la grille de référence.
    pub fn dims_ref(&self) -> [usize; 3] {
        self.dims_ref
    }

    /// Dimensions de la grille native repliée (sortie de [`Self::direct`]).
    pub fn dims_fov(&self) -> [usize; 3] {
        self.dims_fov
    }

    /// Les huit coins : (décalage d'indice aplati, poids) ; l'indice est ramené dans le volume (son poids est nul s'il
    /// en sortait).
    fn coins(&self) -> Vec<(Tensor<1, Int>, Tensor<1>)> {
        let n = self.dims_ref.iter().product::<usize>() as i64;
        let pas = [self.dims_ref[1] * self.dims_ref[2], self.dims_ref[2], 1];
        let mut c = Vec::with_capacity(8);
        for coin in 0..8 {
            let d = [(coin >> 2) & 1, (coin >> 1) & 1, coin & 1];
            let decalage: usize = (0..3).map(|a| d[a] * pas[a]).sum();
            let indice = (self.base.clone() + decalage as i64).clamp(0, n - 1);
            let w = self.poids[0][d[0]].clone() * self.poids[1][d[1]].clone() * self.poids[2][d[2]].clone();
            c.push((indice, w));
        }
        c
    }

    /// R_p u : u sur la grille de référence → grille native repliée.
    pub fn direct(&self, u: &Tensor<3>) -> Tensor<3> {
        let u = u.clone().reshape([self.dims_ref.iter().product::<usize>()]);
        let mut v: Option<Tensor<1>> = None;
        for (indice, w) in self.coins() {
            let terme = u.clone().gather(0, indice) * w;
            v = Some(match v {
                Some(s) => s + terme,
                None => terme,
            });
        }
        let v = v.expect("huit coins");
        let v = match &self.repli {
            Some(r) => {
                let n = self.dims_fov.iter().product::<usize>();
                Tensor::zeros([n], (&v.device(), v.dtype())).scatter(0, r.clone(), v, IndexingUpdateOp::Add)
            }
            None => v,
        };
        v.reshape(self.dims_fov)
    }

    /// R_pᵀ v : grille native repliée → grille de référence.
    pub fn adjoint(&self, v: &Tensor<3>) -> Tensor<3> {
        let v = v.clone().reshape([self.dims_fov.iter().product::<usize>()]);
        let v = match &self.repli {
            Some(r) => v.gather(0, r.clone()),
            None => v,
        };
        let n = self.dims_ref.iter().product::<usize>();
        let mut u = Tensor::zeros([n], (&v.device(), v.dtype()));
        for (indice, w) in self.coins() {
            u = u.scatter(0, indice, v.clone() * w, IndexingUpdateOp::Add);
        }
        u.reshape(self.dims_ref)
    }

    /// Nombre de points de la grille native étendue.
    pub fn n_points(&self) -> usize {
        self.dims_nat.iter().product()
    }
}

/// Dimensions de la grille native étendue : `dims_fov`, avec n_ext voxels le long de chaque axe de `replis`.
pub fn dims_etendues(dims_fov: [usize; 3], replis: &[(usize, usize)]) -> [usize; 3] {
    let mut d = dims_fov;
    for &(axe, n_ext) in replis {
        assert!(
            n_ext >= dims_fov[axe],
            "repli de l'axe {axe} : {n_ext} voxels < champ de vue {}",
            dims_fov[axe]
        );
        d[axe] = n_ext;
    }
    d
}

/// Indice aplati, dans la grille repliée `dims_fov`, de chaque point de la grille étendue ([`dims_etendues`]), dans
/// l'ordre C : le long d'un axe replié de n_ext voxels sur N, k → (k − n_ext/2 + N/2) mod N.
pub fn indices_replies(dims_fov: [usize; 3], replis: &[(usize, usize)]) -> Vec<i64> {
    let dims = dims_etendues(dims_fov, replis);
    let pas = [dims_fov[1] * dims_fov[2], dims_fov[2], 1].map(|v| v as i64);
    let mut r = Vec::with_capacity(dims.iter().product());
    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                let mut i = [i0, i1, i2].map(|v| v as i64);
                for &(axe, n_ext) in replis {
                    let n = dims_fov[axe] as i64;
                    i[axe] = (i[axe] - (n_ext / 2) as i64 + n / 2).rem_euclid(n);
                }
                r.push(i[0] * pas[0] + i[1] * pas[1] + i[2]);
            }
        }
    }
    r
}
