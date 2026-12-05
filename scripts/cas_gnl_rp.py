"""Cas du critère 3 de G1 (docs/ULF.md) : R_p avec GNL, `mo_operators.FoldedResampler(..., gnl=GnlNative(...))` de fmi
`g0/sr-gnl` @ bea9a12 (float32, comme dans la SR de G0), recalage d'un sujet (fichier HDF5 de `scripts/recalage_h5.py`),
grille de référence étendue à 320 ; direct sur un u aléatoire, adjoint sur un v aléatoire (graines fixes). Dépend du
modèle GNL (privé) : à garder hors du dépôt.

    python scripts/cas_gnl_rp.py <fmi au commit g0/sr-gnl> <modele.json> <recalage.h5> <sortie.h5> [l_min] [x_max]
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

fmi, modele, recalage, sortie = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
l_min = int(sys.argv[5]) if len(sys.argv) > 5 else 2
x_max = float(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] != "none" else None
sys.path.insert(0, str(fmi / "src"))
sys.path.insert(0, str(fmi / "jungle/francois/super_resolution"))
import mo_gnl  # noqa: E402
from mo_operators import FoldedResampler  # noqa: E402

FOLD_AXIS = {"yz": 2, "zx": 1, "xy": None}  # mo_sr1mm.FOLD_AXIS

EXT = 320
REF = (230, 230, EXT)
model = mo_gnl.load_model(modele)
g = torch.Generator().manual_seed(0)
u = torch.rand(REF, generator=g)
with h5py.File(recalage) as rec, h5py.File(sortie, "w") as f:
    f.attrs.update(l_min=l_min, x_max=x_max if x_max is not None else np.nan, taper=20.0, ext=EXT)
    f["u"] = u.numpy()
    for plan in ("yz", "xy", "zx"):
        m = torch.tensor(rec[plan]["m"][()], dtype=torch.float32)
        t = torch.tensor(rec[plan]["t"][()], dtype=torch.float32)
        gnl = mo_gnl.GnlNative(model, plan, l_min=l_min, x_max=x_max)
        r = FoldedResampler(m, t, REF, FOLD_AXIS[plan], EXT, gnl=gnl)
        ru = r.forward(u)
        v = torch.rand(ru.shape, generator=g)
        grp = f.create_group(plan)
        grp["m"], grp["t"] = rec[plan]["m"][()], rec[plan]["t"][()]
        grp["ru"] = ru.numpy()
        grp["v"] = v.numpy()
        grp["rtv"] = r.adjoint(v).numpy()
        print(plan, tuple(ru.shape))
