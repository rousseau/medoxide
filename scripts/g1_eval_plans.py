"""Critère 6 de G1 par plan (docs/ULF.md) : déplacements de blocs entre une image d'un plan et l'IRM 1,5 T du fantôme
posée rigidement, avant (u.nii.gz) et après la GNL (u_gnl.nii.gz) ; sorties de `ulf_gnl_plan` (ordre x, y, z du repère
des gradients, pas dans l'affine). Blocs comme `mo_phantom_deformation.py` (G0) : 24 mm tous les 8 mm, recherche
± 12 mm, pic de NCC > 0,6 ; RMS, P95 et maximum de |d| pour x ≤ 105 mm.

    python scripts/g1_eval_plans.py <reference.nii.gz> <dossier de paire> [<dossier de paire> …]
"""
import itertools
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import SimpleITK as sitk
from scipy import ndimage as ndi

N = 230  # grille de 1 mm, |x|, |y|, |z| < 115 mm
X_LIMITE = 105.0


def vers_1mm(chemin):
    img = nib.load(chemin)
    a = np.asarray(img.dataobj, dtype=np.float64)
    pas = np.abs(np.diag(img.affine)[:3])
    ax = np.arange(N) - N // 2
    g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), 0).astype(float)
    idx = g / pas[:, None, None, None] + (np.array(a.shape) // 2)[:, None, None, None]
    v = ndi.map_coordinates(a, idx, order=3, mode="constant", cval=0.0)
    return v / np.percentile(v[v > 0], 99)


def reference_1mm(chemin):
    """Référence ramenée à 1 mm sur une grille N³ centrée sur son barycentre (repère propre, axes du fichier)."""
    img = nib.load(chemin)
    a = np.asarray(img.dataobj, dtype=np.float64)
    pas = np.sqrt((img.affine[:3, :3] ** 2).sum(0))
    c = np.array(ndi.center_of_mass(a > np.percentile(a, 80)))
    ax = np.arange(N) - N // 2
    g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), 0).astype(float)
    idx = g / pas[:, None, None, None] + c[:, None, None, None]
    v = ndi.map_coordinates(a, idx, order=1, mode="constant", cval=0.0)
    return v / np.percentile(v[v > 0], 99)


def permutations_signees():
    for p in itertools.permutations(range(3)):
        for s in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for i in range(3):
                m[i, p[i]] = s[i]
            yield m


def appliquer(ref, m, t):
    """ref vue par la transformation x_ref = m x + t (mm, origine au centre)."""
    ax = np.arange(N) - N // 2
    g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3).astype(float)
    x = g @ m.T + t + N // 2
    return ndi.map_coordinates(ref, x.T, order=1, mode="constant", cval=0.0).reshape(N, N, N)


def poser(v, ref):
    """Recalage rigide de ref sur v : meilleure permutation signée (corrélation par FFT sur 4 mm), puis SimpleITK."""
    masque = (np.arange(N) - N // 2)[:, None, None] <= X_LIMITE
    vr = ndi.zoom(v * masque, 0.25, order=1)
    meilleur = None
    for m in permutations_signees():
        r = ndi.zoom(appliquer(ref, m, np.zeros(3)), 0.25, order=1)
        xc = np.fft.ifftn(np.fft.fftn(vr - vr.mean()) * np.conj(np.fft.fftn(r - r.mean()))).real
        i = np.unravel_index(np.argmax(xc), xc.shape)
        s = np.array([k if k <= n // 2 else k - n for k, n in zip(i, xc.shape)]) * 4.0
        score = xc[i] / (np.linalg.norm(vr - vr.mean()) * np.linalg.norm(r - r.mean()) + 1e-12)
        if meilleur is None or score > meilleur[0]:
            meilleur = (score, m, s)
    _, m, s = meilleur
    # affinage rigide : fixe = v, mobile = ref vue par m ; on cherche T telle que v(x) ≈ refm(T x)
    fixe = sitk.GetImageFromArray((v * masque).astype(np.float32))
    refm = appliquer(ref, m, -m @ s)
    mobile = sitk.GetImageFromArray(refm.astype(np.float32))
    for im in (fixe, mobile):
        im.SetOrigin([-(N // 2)] * 3)
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsCorrelation()
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(1.0, 1e-3, 200)
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(sitk.Euler3DTransform(), inPlace=False)
    tr = reg.Execute(fixe, mobile)
    out = sitk.Resample(mobile, fixe, tr, sitk.sitkLinear, 0.0)
    return sitk.GetArrayFromImage(out).astype(np.float64)


def block_shift(a, b, search):
    """Décalage d (voxels) tel que a(x) ≈ b(x − d), et NCC au pic (`mo_phantom_deformation.block_shift`)."""
    w = np.hanning(a.shape[0])
    w3 = w[:, None, None] * w[None, :, None] * w[None, None, :]
    a, b = (a - a.mean()) * w3, (b - b.mean()) * w3
    xc = np.fft.ifftn(np.fft.fftn(a) * np.conj(np.fft.fftn(b))).real
    n = a.shape[0]
    idx = np.indices(xc.shape)
    idx = np.where(idx > n // 2, idx - n, idx)
    xc[(np.abs(idx) > search).any(axis=0)] = -np.inf
    i = np.unravel_index(np.argmax(xc), xc.shape)
    d = []
    for ax in range(3):
        im, ip = list(i), list(i)
        im[ax], ip[ax] = (i[ax] - 1) % n, (i[ax] + 1) % n
        c0, cm, cp = xc[i], xc[tuple(im)], xc[tuple(ip)]
        frac = 0.5 * (cm - cp) / (cm - 2 * c0 + cp) if np.isfinite(cm) and np.isfinite(cp) and cm - 2 * c0 + cp < 0 else 0
        d.append((i[ax] if i[ax] <= n // 2 else i[ax] - n) + frac)
    return np.array(d), xc[i] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)


def deplacements(v, r, step=8, block=24, search=12):
    mask = r > 0.2
    h = block // 2
    sd_all = r[mask].std()
    out = []
    for c in np.argwhere(mask[::step, ::step, ::step]) * step:
        if (c - h < 0).any() or (c + h + 1 > np.array(v.shape)).any():
            continue
        if c[0] - N // 2 > X_LIMITE:
            continue
        sl = tuple(slice(x - h, x + h + 1) for x in c)
        if mask[sl].mean() < 0.5 or r[sl].std() < 0.25 * sd_all:
            continue
        d, pic = block_shift(v[sl], r[sl], search)
        if pic > 0.6:
            out.append(np.linalg.norm(d))
    return np.array(out)


def main():
    ref = reference_1mm(sys.argv[1])
    print("paire\timage\tblocs\tRMS_mm\tP95_mm\tmax_mm")
    for d in map(Path, sys.argv[2:]):
        res = {}
        for nom in ("u", "u_gnl"):
            v = vers_1mm(d / f"{nom}.nii.gz")
            r = poser(v, ref)
            e = deplacements(v, r)
            res[nom] = e
            print(f"{d.name}\t{nom}\t{len(e)}\t{np.sqrt((e ** 2).mean()):.3f}\t{np.percentile(e, 95):.3f}\t{e.max():.3f}",
                  flush=True)
        ok = np.sqrt((res["u_gnl"] ** 2).mean()) < np.sqrt((res["u"] ** 2).mean())
        print(f"{d.name}\tcritère\t{'tenu' if ok else 'NON TENU'}", flush=True)


if __name__ == "__main__":
    main()
