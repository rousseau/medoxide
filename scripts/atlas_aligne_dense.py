"""Place un volume sur l'atlas par la référence du sujet, comme `atlas_aligne_sur_reference.py`, quand le volume et la référence n'ont PAS été reconstruits dans le même repère.

Là-bas, deux départs suffisent parce que référence et volume viennent des mêmes piles. Ici (dHCP, F5.1.4), la référence est fournie par un autre logiciel : l'orientation relative est
quelconque. Recherche sur toutes les orientations : NCC à 3,2 mm (24 rotations cubiques et `N_ROTATIONS` tirées uniformément, graine fixe, centres de masse superposés) ; les
`N_GROSSIER` meilleures, distinctes de plus de `DISTINCT_DEG`, sont optimisées ; les `N_FIN` meilleures sont raffinées ; la première est finie à pleine résolution.
Le volume n'est interpolé qu'une fois. La référence doit être masquée (cerveau seul), comme les reconstructions.

Affiche l'avance de la solution retenue sur la meilleure autre (plus de 30° plus loin ; NCC au même lissage), qui dit si le placement est sans ambiguïté, puis, en DERNIÈRE ligne, « corrélation avec la référence <x> ». Volume vide ou constant : « nan », sans sortie, code 0.

Avec `--reference` : place d'abord la référence elle-même sur la grille de l'atlas (STA31 ou MEDOXIDE_ATLAS), cerveau seul, SANS tourner : son en-tête la donne déjà en RAS anatomique.
Un recalage sur l'atlas ferait moins bien : au pilote, la tête de 22,7 semaines, bien plus petite que STA31, y partait à 130°. Seuls les centres de masse sont superposés.

Usage : python scripts/atlas_aligne_dense.py <dossier atlas du sujet, avec s2s.nii.gz> <volume> <sortie>
        python scripts/atlas_aligne_dense.py --reference <volume de référence> <masque du cerveau> <dossier atlas du sujet>"""

import itertools
import os
import sys

import numpy as np
import SimpleITK as sitk
from scipy.spatial.transform import Rotation

N_ROTATIONS, N_GROSSIER, N_FIN, DISTINCT_DEG, AUTRE_DEG = 800, 16, 4, 15.0, 30.0


def rotations():
    """(k, 3, 3) : les 24 rotations du cube, puis `N_ROTATIONS` rotations uniformes."""
    cube = []
    for perm in itertools.permutations(range(3)):
        for signes in itertools.product([1, -1], repeat=3):
            m = np.zeros((3, 3))
            m[range(3), perm] = signes
            if np.linalg.det(m) > 0:
                cube.append(m)
    return np.concatenate([cube, Rotation.random(N_ROTATIONS, random_state=3).as_matrix()])


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def matrice(tx):
    return np.array(tx.GetMatrix()).reshape(3, 3)


def centre_de_masse(image):
    v = np.clip(sitk.GetArrayFromImage(image), 0, None)
    axes = [np.arange(n) for n in v.shape]
    ijk = [float((v.sum(tuple(j for j in range(3) if j != i)) * axes[i]).sum() / v.sum()) for i in range(3)]
    return np.array(image.TransformContinuousIndexToPhysicalPoint(ijk[::-1]))


def recalage(reduction, lissage):
    r = sitk.ImageRegistrationMethod()
    r.SetMetricAsCorrelation()
    r.SetMetricSamplingStrategy(r.NONE)
    r.SetInterpolator(sitk.sitkLinear)
    r.SetShrinkFactorsPerLevel([reduction])
    r.SetSmoothingSigmasPerLevel([lissage])
    return r


def optimiser(reference, volume, tx, reduction, lissage, pas):
    """Powell (sans gradient), `pas` en mm : sur la tête fabriquée, la descente de gradient à pas régulier s'arrête de 1 à 9° avant le maximum, Powell à 0,01°."""
    r = recalage(reduction, lissage)
    r.SetOptimizerAsPowell(numberOfIterations=20, maximumLineIterations=100, stepLength=pas, stepTolerance=1e-3, valueTolerance=1e-6)
    r.SetOptimizerScalesFromPhysicalShift()
    tx = sitk.Euler3DTransform(tx)
    r.SetInitialTransform(tx, inPlace=True)
    r.Execute(reference, volume)
    return -r.GetMetricValue(), tx


def reduire(image, facteur):
    return sitk.Shrink(sitk.SmoothingRecursiveGaussian(image, facteur * min(image.GetSpacing()) / 2), [facteur] * 3)


def placer(reference, volume):
    """(NCC, transformation référence → volume, avance de NCC sur la meilleure autre solution, au même lissage)."""
    c_ref, c_vol = centre_de_masse(reference), centre_de_masse(volume)
    petit_ref = reduire(reference, 4)
    petit_vol = reduire(volume, max(1, round(4 * min(reference.GetSpacing()) / min(volume.GetSpacing()))))
    departs = []
    r = recalage(1, 0.0)
    for m in rotations():
        tx = sitk.Euler3DTransform()
        tx.SetCenter(c_ref.tolist())
        tx.SetMatrix(m.ravel().tolist(), 1e-6)
        tx.SetTranslation((c_vol - c_ref).tolist())
        r.SetInitialTransform(tx)
        departs.append((-r.MetricEvaluate(petit_ref, petit_vol), m, tx))
    departs.sort(key=lambda d: -d[0])
    choisis = []
    for d in departs:
        if all(angle(d[1], c[1]) > DISTINCT_DEG for c in choisis):
            choisis.append(d)
            if len(choisis) == N_GROSSIER:
                break
    grossier = sorted((optimiser(petit_ref, petit_vol, tx, 1, 0.0, 2.0) for _, _, tx in choisis), key=lambda s: -s[0])
    distinctes = []
    for s in grossier:
        if all(angle(matrice(s[1]), matrice(d[1])) > 5 for d in distinctes):
            distinctes.append(s)
    fins = sorted((optimiser(reference, volume, tx, 2, 1.0, 1.0) for _, tx in distinctes[:N_FIN]), key=lambda s: -s[0])
    loin = lambda s: angle(matrice(s[1]), matrice(fins[0][1])) > AUTRE_DEG
    # au moins `N_FIN` solutions éloignées sont affinées : sans elles, l'avance ne dirait rien ; si l'une fait mieux, c'est elle qui est retenue
    fins = sorted(fins + [optimiser(reference, volume, tx, 2, 1.0, 1.0) for _, tx in [s for s in distinctes[N_FIN:] if loin(s)][:N_FIN]], key=lambda s: -s[0])
    autre = max((s[0] for s in fins if loin(s)), default=float("nan"))
    ncc, tx = optimiser(reference, volume, fins[0][1], 1, 0.5, 0.5)
    return ncc, tx, fins[0][0] - autre


def placer_reference(chemin, chemin_masque, dossier):
    defaut = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "atlas", "gholipour", "STA31.nii.gz")
    atlas = sitk.ReadImage(os.environ.get("MEDOXIDE_ATLAS", defaut), sitk.sitkFloat32)
    image, masque = sitk.ReadImage(chemin, sitk.sitkFloat32), sitk.ReadImage(chemin_masque) > 0
    masque.CopyInformation(image)
    if not sitk.GetArrayViewFromImage(masque).any():
        raise SystemExit("masque de la référence vide")
    t = sitk.TranslationTransform(3, (centre_de_masse(sitk.Cast(masque, sitk.sitkFloat32)) - centre_de_masse(atlas)).tolist())
    sitk.WriteImage(sitk.Resample(sitk.Mask(image, masque), atlas, t, sitk.sitkLinear, 0.0), f"{dossier}/s2s.nii.gz")


def main():
    if sys.argv[1] == "--reference":
        return placer_reference(*sys.argv[2:5])
    dossier, chemin, sortie = sys.argv[1:4]
    reference = sitk.ReadImage(f"{dossier}/s2s.nii.gz", sitk.sitkFloat32)  # déjà sur la grille de l'atlas
    volume = sitk.ReadImage(chemin, sitk.sitkFloat32)
    v = sitk.GetArrayViewFromImage(volume)
    if not np.isfinite(v).all() or v.max() <= 0 or v.max() == v.min():
        print("volume vide ou illisible\ncorrélation avec la référence nan")
        return
    ncc, tx, avance = placer(reference, volume)
    sitk.WriteImage(sitk.Resample(volume, reference, tx, sitk.sitkLinear, 0.0), sortie)
    print(f"avance sur la meilleure autre solution {avance:.3f}\ncorrélation avec la référence {ncc:.3f}")


if __name__ == "__main__":
    main()
