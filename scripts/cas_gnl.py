"""Cas de test de l'évaluation des harmoniques solides (G1 de medoxide-ulf, docs/ULF.md, critère 1), sans données
privées : points tirés dans une boule de 200 mm (graine fixe), l ≤ 4, R0 = 160 mm, valeurs de
`gnlcal.harmonics.solid_harmonics` (fmi `main`, scipy `sph_harm_y`), en float64.

    python scripts/cas_gnl.py <fmi> <sortie.h5> [n]
"""
import sys
from pathlib import Path

import h5py
import numpy as np

fmi, sortie = Path(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
sys.path.insert(0, str(fmi / "jungle/lucile/distortion_correction/gnl_clean"))
from gnlcal.harmonics import lm_indices, solid_harmonics  # noqa: E402

rng = np.random.default_rng(0)
u = rng.normal(size=(n, 3))
r = u / np.linalg.norm(u, axis=1, keepdims=True) * 200.0 * rng.random((n, 1)) ** (1 / 3)
r[0] = 0.0  # l'origine
lm = lm_indices(4)
with h5py.File(sortie, "w") as f:
    f["r_mm"] = r
    f["lm"] = np.array(lm, dtype=np.int64)
    f["s"] = solid_harmonics(r, lm, 160.0)
    f.attrs["r0_mm"] = 160.0
