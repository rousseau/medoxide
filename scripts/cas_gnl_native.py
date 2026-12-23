"""Cas du critère 2 de G1 (docs/ULF.md) : G⁻¹ sur la grille native des trois plans (géométrie de sub000), par
`mo_gnl.GnlNative` de fmi `g0/sr-gnl` @ bea9a12, en float64. Le fichier écrit dépend du modèle GNL (privé) : à garder
hors du dépôt (scratch, ou garage:dev-medoxide).

    python scripts/cas_gnl_native.py <fmi au commit g0/sr-gnl> <modele.json> <sortie.h5> [l_min] [x_max] [pas]
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

fmi, modele, sortie = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
l_min = int(sys.argv[4]) if len(sys.argv) > 4 else 2
x_max = float(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] != "none" else None
pas = int(sys.argv[6]) if len(sys.argv) > 6 else 5
sys.path.insert(0, str(fmi / "src"))
sys.path.insert(0, str(fmi / "jungle/francois/super_resolution"))
import mo_gnl  # noqa: E402

FORMES = {"yz": (230, 230, 320), "xy": (230, 230, 230), "zx": (230, 320, 230)}  # grilles natives étendues de G0
model = mo_gnl.load_model(modele)
with h5py.File(sortie, "w") as f:
    f.attrs.update(l_min=l_min, x_max=x_max if x_max is not None else np.nan, taper=20.0)
    for plan, forme in FORMES.items():
        gnl = mo_gnl.GnlNative(model, plan, l_min=l_min, x_max=x_max)
        g = torch.from_numpy(mo_gnl.native_points(forme)).double()
        gs = g[::pas, ::pas, ::pas].reshape(-1, 3)
        # la grille grossière couvre toute la grille native (comme dans R_p), pas seulement l'échantillon
        gnl._solve(*gnl._bbox(g.numpy()))
        sol = next(iter(gnl._cache.values()))
        r = gs + gnl._interp(sol["delta"], sol["axes"], gs)
        w = gnl._interp(sol["weight"], sol["axes"], gs)
        grp = f.create_group(plan)
        grp["forme"] = np.array(forme)
        grp["g"] = gs.numpy()
        grp["r"] = r.numpy()
        grp["poids"] = w.numpy()
        grp.attrs["part_sans_antecedent"] = float(((sol["det"] <= mo_gnl.DET_MIN) | (sol["resid"] >= 1e-3)).mean())
        print(plan, forme, len(gs), "points")
