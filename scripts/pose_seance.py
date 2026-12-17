#!/usr/bin/env python3
"""Pose d'une séance pour la SR de plusieurs séances (docs/ULF.md, MS).

Recale par affine (12 paramètres, information mutuelle de Mattes, SimpleITK, trois niveaux, départ rigide) le volume SR
d'une séance (`sr_a1.nii.gz`, avant GNL) sur celui de la séance de référence, puis écrit la pose x_ref = A x + b dans
le repère de la grille de référence de medoxide : axes 0, 1, 2 des tableaux, pas de 1 mm, origine au centre
(indice − N/2, division entière). Les en-têtes NIfTI sont ignorés (ils diffèrent d'une version de la chaîne à l'autre) :
les deux volumes doivent être sur des grilles de 1 mm rangées de la même façon (y, z, x de la machine).

    uv run --with SimpleITK --with nibabel scripts/pose_seance.py <référence.nii.gz> <séance.nii.gz> <pose.txt>

Écrit aussi `<pose>.json` : échelles (valeurs singulières de A), angle de rotation, translation, IM finale, et
corrélation dans l'objet après rééchantillonnage.
"""

import json
import sys

import nibabel as nib
import numpy as np
import SimpleITK as sitk


def image(tableau):
    """Tableau (n0, n1, n2) → image SimpleITK, pas 1, origine telle que le point physique soit indice − N/2."""
    im = sitk.GetImageFromArray(np.ascontiguousarray(tableau, dtype=np.float32))
    # SimpleITK range les axes à l'envers : (X, Y, Z) = (axe 2, axe 1, axe 0)
    n = tableau.shape
    im.SetOrigin(tuple(float(-(n[a] // 2)) for a in (2, 1, 0)))
    im.SetSpacing((1.0, 1.0, 1.0))
    return im


def recaler(fixe, mobile, transformation, iterations):
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    r.SetMetricSamplingStrategy(r.RANDOM)
    r.SetMetricSamplingPercentage(0.15, seed=0)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=iterations, relaxationFactor=0.6
    )
    r.SetOptimizerScalesFromPhysicalShift()
    r.SetShrinkFactorsPerLevel([4, 2, 1])
    r.SetSmoothingSigmasPerLevel([2.0, 1.0, 0.0])
    r.SetInitialTransform(transformation, inPlace=False)
    t = r.Execute(fixe, mobile)
    return t, r.GetMetricValue()


def main(reference, seance, sortie):
    vf = np.asarray(nib.load(reference).dataobj, dtype=np.float32)
    vm = np.asarray(nib.load(seance).dataobj, dtype=np.float32)
    if vf.ndim != 3 or vm.ndim != 3:
        raise SystemExit("volumes 3D attendus")
    vf, vm = np.clip(vf, 0, None), np.clip(vm, 0, None)
    fixe, mobile = image(vf), image(vm)
    rigide = sitk.CenteredTransformInitializer(
        fixe, mobile, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS
    )
    t_rigide, _ = recaler(fixe, mobile, rigide, 200)
    affine = sitk.AffineTransform(3)
    rig = sitk.CompositeTransform(t_rigide).GetNthTransform(0) if isinstance(t_rigide, sitk.CompositeTransform) else t_rigide
    rig = sitk.Euler3DTransform(rig)
    affine.SetCenter(rig.GetCenter())
    affine.SetMatrix(rig.GetMatrix())
    affine.SetTranslation(rig.GetTranslation())
    t_aff, im_finale = recaler(fixe, mobile, affine, 300)
    if isinstance(t_aff, sitk.CompositeTransform):
        t_aff = t_aff.GetNthTransform(0)
    t_aff = sitk.AffineTransform(t_aff)
    # SimpleITK : x_mobile = M (x_fixe − c) + c + t ; on veut x_ref = A x_séance + b (inverse)
    m = np.array(t_aff.GetMatrix()).reshape(3, 3)
    c = np.array(t_aff.GetCenter())
    tr = np.array(t_aff.GetTranslation())
    a_s = np.linalg.inv(m)
    b_s = -a_s @ (c + tr - m @ c)
    # repère SimpleITK (X, Y, Z) = axes (2, 1, 0) → axes de la grille
    p = np.eye(3)[::-1]
    a = p @ a_s @ p
    b = p @ b_s
    with open(sortie, "w") as f:
        f.write(f"# pose de {seance} vers {reference} : x_ref = A x + b (mm, axes de la grille, origine au centre)\n")
        for i in range(3):
            f.write(" ".join(f"{v:.9g}" for v in (*a[i], b[i])) + "\n")
    # contrôle : séance rééchantillonnée dans la référence, corrélation dans l'objet
    res = sitk.GetArrayFromImage(sitk.Resample(mobile, fixe, t_aff, sitk.sitkLinear, 0.0))
    objet = vf > 0.2 * np.percentile(vf[vf > 0], 99)
    corr = float(np.corrcoef(vf[objet], res[objet])[0, 1])
    u, s, vt = np.linalg.svd(a)
    rot = u @ vt
    angle = float(np.degrees(np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1))))
    bilan = {
        "reference": reference,
        "session": seance,
        "A": a.tolist(),
        "b_mm": b.tolist(),
        "diag_A": np.diag(a).tolist(),
        "singular_values": s.tolist(),
        "rotation_deg": angle,
        "mattes_mi": float(im_finale),
        "correlation_in_object": corr,
    }
    with open(sortie + ".json", "w") as f:
        json.dump(bilan, f, indent=2)
    print(json.dumps(bilan, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])
