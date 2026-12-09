//! Pondération spatiale de l'attache aux données (étape 2, docs/ULF.md, G3) : poids de zone W sur la grille BR native
//! d'un plan et opérateur K(k) = F (W² Fᴴ k) (F : TF 3D centrée unitaire). Portage de `mo_sr1mm.zone_weight`,
//! `data_weight` et `weight_operator` (fmi @ 904827d).
//!
//! W vaut 1 dans la zone centrale (indices x de la référence dans [40, 200)), `plancher` au-dessus du vertex et au cou,
//! avec des rampes linéaires de 10 mm ; la position x de chaque voxel BR natif est donnée par le recalage (sans
//! déformation de lecture ni repliement, comme dans fmi).

use burn::prelude::*;
use burn::tensor::{DType, TensorData};

use crate::operateur::Complexe;
use crate::reechantillonnage::Recalage;
use crate::separable::tf_centree;

/// Bornes (indices x de la référence, 1 mm) de la zone centrale et largeur (mm) des rampes (`W_SUP`, `W_INF`, `W_RAMP`).
pub const ZONE: (f64, f64, f64) = (40.0, 200.0, 10.0);
/// Axe de la référence qui porte x (supéro-inférieur).
pub const AXE_X_REF: usize = 2;
/// Demi-champ de vue de la référence selon x, en voxels de 1 mm (indice x = position + 115).
pub const CENTRE_X_REF: f64 = 115.0;

/// Poids de zone W (valeurs aplaties, grille `dims_br` de pas `pas_br` mm), calculé en `f64`.
pub fn poids_zone(recalage: &Recalage, dims_br: [usize; 3], pas_br: [f64; 3], plancher: f64) -> Vec<f64> {
    let (sup, inf, rampe) = ZONE;
    let sans_deformation = Recalage {
        deformation: Vec::new(),
        ..recalage.clone()
    };
    let mut w = Vec::with_capacity(dims_br.iter().product());
    for i0 in 0..dims_br[0] {
        for i1 in 0..dims_br[1] {
            for i2 in 0..dims_br[2] {
                let i = [i0, i1, i2];
                let g = std::array::from_fn(|a| (i[a] as f64 - (dims_br[a] / 2) as f64) * pas_br[a]);
                let x = sans_deformation.vers_reference(g)[AXE_X_REF] + CENTRE_X_REF;
                let r = ((x - sup + rampe / 2.0) / rampe).clamp(0.0, 1.0)
                    * ((inf + rampe / 2.0 - x) / rampe).clamp(0.0, 1.0);
                w.push(plancher + (1.0 - plancher) * r);
            }
        }
    }
    w
}

/// K_a(k) = F (W² f_a Fᴴ k) sur la grille BR, sur le dispositif : W² commun aux deux acquisitions (reg, inv) d'un
/// plan, facteurs f_a propres à chacune (attache robuste, [`crate::robuste`] ; 1 par défaut).
#[derive(Clone, Debug)]
pub struct PonderationK {
    /// W².
    w2: Tensor<3>,
    /// W² f_a de chaque acquisition.
    w2_acq: [Tensor<3>; 2],
    /// Poids fixe de chaque acquisition (0 : écartée de l'attache), appliqué par-dessus les facteurs.
    fixes: [f64; 2],
}

impl PonderationK {
    /// `w` : poids W (valeurs aplaties de la grille `dims`).
    pub fn new(w: &[f64], dims: [usize; 3], device: &Device, dtype: DType) -> Self {
        let w2: Vec<f64> = w.iter().map(|v| v * v).collect();
        let w2: Tensor<3> = Tensor::from_data(TensorData::new(w2, dims), (device, dtype));
        Self {
            w2_acq: [w2.clone(), w2.clone()],
            w2,
            fixes: [1.0; 2],
        }
    }

    /// Pondération uniforme (W = 1), point de départ des facteurs robustes d'un plan sans poids de zone.
    pub fn uniforme(dims: [usize; 3], device: &Device, dtype: DType) -> Self {
        Self::new(&vec![1.0; dims.iter().product()], dims, device, dtype)
    }

    /// Remplace les facteurs f_a des deux acquisitions (grille BR) ; W² et les poids fixes restent.
    pub fn avec_facteurs(&self, f: [Tensor<3>; 2]) -> Self {
        let [f0, f1] = f;
        Self {
            w2: self.w2.clone(),
            w2_acq: [
                self.w2.clone() * f0 * self.fixes[0],
                self.w2.clone() * f1 * self.fixes[1],
            ],
            fixes: self.fixes,
        }
    }

    /// Poids fixes des deux acquisitions (0 : l'acquisition est écartée de l'attache, par exemple un volume entier
    /// abîmé) ; les facteurs sont remis à 1, et ceux de [`Self::avec_facteurs`] seront multipliés par ces poids.
    pub fn avec_fixes(&self, fixes: [f64; 2]) -> Self {
        Self {
            w2: self.w2.clone(),
            w2_acq: [self.w2.clone() * fixes[0], self.w2.clone() * fixes[1]],
            fixes,
        }
    }

    /// K k (W² seul, sans facteur d'acquisition).
    pub fn appliquer(&self, k: &Complexe<3>) -> Complexe<3> {
        tf_centree(&tf_centree(k, true).mul_reel(&self.w2), false)
    }

    /// K_a k de l'acquisition `a` (0 : reg, 1 : inv).
    pub fn appliquer_acq(&self, a: usize, k: &Complexe<3>) -> Complexe<3> {
        tf_centree(&tf_centree(k, true).mul_reel(&self.w2_acq[a]), false)
    }
}
