"""Diagnostics du critère 6 de G1 (docs/ULF.md, décision du 2026-12-07), sans toucher au critère.

(a) Sensibilité de la mesure par blocs (`g1_eval_plans.py`) : la référence posée sur l'image d'une paire est déformée
    par la GNL connue (l ≥ 2, modèle réel), r_d(q) = r(q − d(q)) ; on mesure les blocs entre r_d et r (la mesure doit
    retrouver |d|), puis on rapporte la mesure complète (pose + blocs) sur r_d.
(b) Signes des axes : « two-step » de |u| de la paire avec les 8 combinaisons de signes (d_s(r) = s · d(s · r)), puis la
    mesure complète.

    python scripts/g1_diag_c6.py <fmi> <modele.json> <reference.nii.gz> <dossier de paire>
"""
import itertools
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import g1_eval_plans as ev  # noqa: E402

fmi, modele, reference, paire = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
sys.path.insert(0, str(fmi / "jungle/lucile/distortion_correction/gnl_clean"))
from gnlcal.correct import correct_volume  # noqa: E402
from gnlcal.harmonics import displacement  # noqa: E402

model = json.loads(Path(modele).read_text())
d2 = displacement(model, l_min=2)
N = ev.N
ax = np.arange(N) - N // 2
g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3).astype(float)
d = d2(g)


def stats(e):
    return f"{len(e)}\t{np.sqrt((e ** 2).mean()):.3f}\t{np.percentile(e, 95):.3f}\t{e.max():.3f}"


ref = ev.reference_1mm(reference)
v = ev.vers_1mm(paire / "u.nii.gz")
r = ev.poser(v, ref)
masque = (r > 0.2).reshape(-1) & (g[:, 0] <= ev.X_LIMITE)
nd = np.linalg.norm(d, axis=1)[masque]
print(f"(a) |d| de la GNL (l ≥ 2) dans le fantôme posé, x ≤ 105 mm : RMS {np.sqrt((nd ** 2).mean()):.3f} mm, "
      f"P95 {np.percentile(nd, 95):.3f}, max {nd.max():.3f}", flush=True)
src = (g - d + N // 2).T
r_d = ndi.map_coordinates(r, src, order=3, mode="constant", cval=0.0).reshape(N, N, N)
print("(a)\tcomparaison\tblocs\tRMS_mm\tP95_mm\tmax_mm")
print(f"(a)\tr contre r (zéro attendu)\t{stats(ev.deplacements(r, r))}", flush=True)
print(f"(a)\tr_d contre r (|d| attendu)\t{stats(ev.deplacements(r_d, r))}", flush=True)
print(f"(a)\tr_d, mesure complète (pose comprise)\t{stats(ev.deplacements(r_d, ev.poser(r_d, ref)))}", flush=True)

img = nib.load(paire / "u.nii.gz")
u = np.asarray(img.dataobj, dtype=np.float64)
pas = np.abs(np.diag(img.affine)[:3])
print("(b)\tsignes\tblocs\tRMS_mm\tP95_mm\tmax_mm")
print(f"(b)\tsans GNL\t{stats(ev.deplacements(v, r))}", flush=True)
for s in itertools.product((1, -1), repeat=3):
    s = np.array(s, dtype=float)
    out, _, _ = correct_volume(u, pas, lambda p: s * d2(p * s))
    tmp = paire.parent / f"diag_{''.join('+' if x > 0 else '-' for x in s)}.nii.gz"
    nib.save(nib.Nifti1Image(out.astype(np.float32), img.affine), tmp)
    vs = ev.vers_1mm(tmp)
    print(f"(b)\t{''.join('+' if x > 0 else '-' for x in s)}\t{stats(ev.deplacements(vs, ev.poser(vs, ref)))}",
          flush=True)
    tmp.unlink()
