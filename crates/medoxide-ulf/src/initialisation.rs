//! Initialisation de la super-résolution (étape 2, docs/ULF.md, G3) : moyenne sur les plans du zéro-remplissage à 1 mm
//! de |u| de l'étape 1, ramené dans la référence par la transformation inverse du recalage (pas l'adjoint), et support
//! de u selon x. Portage de `sr1mm_operators.zero_fill_1mm`, `FoldedResampler.to_ref` et `mo_sr1mm.support_mask`
//! (fmi @ 904827d).

use burn::prelude::*;
use burn::tensor::DType;

use crate::operateur::Complexe;
use crate::operateur_sr::dft_restreinte;
use crate::poids::AXE_X_REF;
use crate::reechantillonnage::{Recalage, Reechantillonneur};
use crate::separable::{le_long_c, tf_centree};

/// Zéro-remplissage d'une image réelle BR vers la grille fine `dims_hr` (même champ de vue, même échelle d'intensité) :
/// TF centrée, fréquences placées au centre de la grille fine et divisées par S = √(N_BR / N_HR), TF inverse, partie
/// réelle.
pub fn zero_remplissage(v: &Tensor<3>, dims_hr: [usize; 3]) -> Tensor<3> {
    let dims = v.dims();
    let (device, dtype) = (v.device(), v.dtype());
    let s = (dims.iter().product::<usize>() as f64 / dims_hr.iter().product::<usize>() as f64).sqrt();
    let k = tf_centree(&Complexe::new(v.clone(), v.zeros_like()), false);
    let k = Complexe::new(k.re / s, k.im / s);
    let hr = (0..3).fold(k, |k, a| {
        // Wᴴ (N, L) : la TF inverse de la grille fine restreinte aux fréquences gardées
        let w = dft_restreinte(dims_hr[a], dims[a], &device, dtype);
        let wh = Complexe::new(w.re.transpose(), w.im.transpose().neg());
        le_long_c(&k, a, &wh)
    });
    hr.re
}

/// Recalage inverse (référence → natif), sans déformation de lecture (comme `Resampler.grid_inv` de fmi).
pub fn recalage_inverse(r: &Recalage) -> Recalage {
    let m = r.m;
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let cof = |i: usize, j: usize| {
        // lignes et colonnes restantes une fois la ligne i et la colonne j ôtées
        let (r0, r1) = ([1, 0, 0][i], [2, 2, 1][i]);
        let (c0, c1) = ([1, 0, 0][j], [2, 2, 1][j]);
        let s = if (i + j).is_multiple_of(2) { 1.0 } else { -1.0 };
        s * (m[r0][c0] * m[r1][c1] - m[r0][c1] * m[r1][c0])
    };
    let mi: [[f64; 3]; 3] = std::array::from_fn(|i| std::array::from_fn(|j| cof(j, i) / det));
    let t = std::array::from_fn(|i| -(0..3).map(|j| mi[i][j] * r.t[j]).sum::<f64>());
    Recalage {
        m: mi,
        t,
        deformation: Vec::new(),
    }
}

/// Volume natif (champ de vue `dims_fov`) → référence `dims_ref`, comme `FoldedResampler.to_ref` : si `repli` = (axe,
/// n_ext), le volume est d'abord placé au centre de la grille native étendue à n_ext voxels le long de cet axe.
pub fn vers_reference(
    v: &Tensor<3>,
    recalage: &Recalage,
    dims_ref: [usize; 3],
    repli: Option<(usize, usize)>,
    dtype: DType,
) -> Tensor<3> {
    let replis: Vec<(usize, usize)> = repli.into_iter().collect();
    vers_reference_replis(v, recalage, dims_ref, &replis, dtype)
}

/// Comme [`vers_reference`], avec plusieurs axes repliés ((axe natif, n_ext) chacun).
pub fn vers_reference_replis(
    v: &Tensor<3>,
    recalage: &Recalage,
    dims_ref: [usize; 3],
    replis: &[(usize, usize)],
    dtype: DType,
) -> Tensor<3> {
    let device = v.device();
    let mut source = v.clone();
    let mut dims_nat = v.dims();
    for &(axe, n_ext) in replis {
        let n = dims_nat[axe];
        let avant = n_ext / 2 - n / 2;
        let apres = n_ext - n - avant;
        let zeros = |k: usize| {
            let mut d = dims_nat;
            d[axe] = k;
            Tensor::<3>::zeros(d, (&device, dtype))
        };
        source = Tensor::cat(vec![zeros(avant), source, zeros(apres)], axe);
        dims_nat[axe] = n_ext;
    }
    let r = Reechantillonneur::new(&recalage_inverse(recalage), dims_nat, dims_ref, None, &device, dtype);
    r.direct(&source)
}

/// Support de u : 1 partout, sauf la bande supérieure de la grille étendue selon x (indices x < (n − `n_fov`) / 2), qui
/// vaut 0 (`support_mask(..., "inferior")`).
pub fn support(dims_ref: [usize; 3], n_fov: usize, device: &Device, dtype: DType) -> Tensor<3> {
    let n = dims_ref[AXE_X_REF];
    let bande = n.saturating_sub(n_fov) / 2;
    let un = Tensor::<3>::ones(dims_ref, (device, dtype));
    if bande == 0 {
        return un;
    }
    let mut d = dims_ref;
    d[AXE_X_REF] = bande;
    un.slice_assign(
        [0..dims_ref[0], 0..dims_ref[1], 0..bande],
        Tensor::zeros(d, (device, dtype)),
    )
}
