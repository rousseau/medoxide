"""Cas du critère 4 de G1 (docs/ULF.md) : correction « two-step » de `gnlcal.correct.correct_volume` (fmi `main`,
`jungle/lucile/distortion_correction/gnl_clean`), en float64.

- `synthetique` : image complexe lisse aléatoire, modèle synthétique (mêmes coefficients que `modele_synthetique` de
  `tests/gnl.rs`), plus des valeurs de `map_coordinates(order=3, mode="constant")` en des points aléatoires. Sans donnée
  privée : versionné dans `tests/donnees/`.
- `reel <modele.json> <etape1.h5> <plan> <pas0,pas1,pas2>` : u de l'étape 1 d'un plan (axes natifs), mis dans l'ordre
  (x, y, z), corrigé par le modèle réel. Privé : hors du dépôt.

    python scripts/cas_gnl_two_step.py <fmi> <sortie.h5> synthetique
    python scripts/cas_gnl_two_step.py <fmi> <sortie.h5> reel <modele.json> <etape1.h5> <plan> <pas> [l_min]
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage as ndi

fmi, sortie, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, str(fmi / "jungle/lucile/distortion_correction/gnl_clean"))
from gnlcal.correct import correct_volume  # noqa: E402
from gnlcal.harmonics import displacement, lm_indices  # noqa: E402


def array_to_scanner(plane):
    order = plane + ({"x", "y", "z"} - set(plane)).pop()
    return [order.index(c) for c in "xyz"]


with h5py.File(sortie, "w") as f:
    if mode == "synthetique":
        lm = lm_indices(4, 1)
        c = lambda g: [3.0 * np.sin((i + g) * 1.7) / l for i, (l, _) in enumerate(lm)]  # noqa: E731
        model = {"lm": lm, "l_max": 4, "r0_mm": 160.0, "gnl_coefficients_mm": {"x": c(0.3), "y": c(1.1), "z": c(2.9)}}
        rng = np.random.default_rng(1)
        forme, voxel = (24, 28, 20), np.array([2.0, 2.0, 4.5])
        img = ndi.gaussian_filter(rng.normal(size=forme), 1.5) + 1j * ndi.gaussian_filter(rng.normal(size=forme), 1.5)
        for l_min in (1, 2):
            out, det, _ = correct_volume(img, voxel, displacement(model, l_min=l_min))
            f[f"sortie_lmin{l_min}"], f[f"det_lmin{l_min}"] = out, det
        a = rng.random((9, 11, 7))
        x = rng.uniform(-1.5, np.array(a.shape) + 0.5, size=(500, 3))
        x[:3] = [[0, 0, 0], [8, 10, 6], [4, 5.5, 3.25]]  # coins et intérieur
        f["b3_volume"], f["b3_points"] = a, x
        f["b3_valeurs"] = ndi.map_coordinates(a, x.T, order=3, mode="constant", cval=0.0)
    else:
        modele, etape1, plan, pas = sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7]
        l_min = int(sys.argv[8]) if len(sys.argv) > 8 else 1
        model = json.loads(Path(modele).read_text())
        with h5py.File(etape1) as e:
            u = e["u"][()]
        perm = array_to_scanner(plan)
        img = np.transpose(u, perm)
        voxel = np.array([float(v) for v in pas.split(",")])[perm]
        out, det, _ = correct_volume(img, voxel, displacement(model, l_min=l_min))
        f[f"sortie_lmin{l_min}"], f[f"det_lmin{l_min}"] = out, det
        f.attrs.update(plan=plan, l_min=l_min)
    f["image"], f["voxel"] = img, voxel
