"""Fichier de recalage de l'étape 2 de medoxide-ulf (docs/ULF.md, G5) à partir d'un recalage de fmi
(`registration_fine.pt`, `registration_warp.pt` : dictionnaire par plan avec `m`, `t` et éventuellement `warp`).

    python scripts/recalage_h5.py <registration_*.pt> <recalage.h5>

Un groupe par plan (yz, xy, zx) : `m` (3 × 3), `t` (3, mm), `deformation` (coefficients de `warp`, s'il y en a), en
float64 mais avec les valeurs que fmi utilise (`torch.tensor` de listes Python, donc arrondies en float32, comme dans
`mo_sr1mm.Plane`). Attribut `source_sha256` : empreinte du fichier de fmi.
"""

import hashlib
import sys

import h5py
import numpy as np
import torch


def main():
    source, sortie = sys.argv[1:3]
    reg = torch.load(source, weights_only=False)
    with open(source, "rb") as f:
        empreinte = hashlib.sha256(f.read()).hexdigest()
    with h5py.File(sortie, "w") as h:
        h.attrs["source_sha256"] = empreinte
        for plan in ("yz", "xy", "zx"):
            if plan not in reg:
                continue
            g = reg[plan]
            if "m" not in g:
                sys.exit(f"{plan} : recalage sans `m` (recalage rigide seul) non pris en charge")
            grp = h.create_group(plan)
            grp["m"] = torch.tensor(g["m"]).double().numpy()
            grp["t"] = torch.tensor(g["t"]).double().numpy()
            if "warp" in g:
                grp["deformation"] = torch.tensor(g["warp"], dtype=torch.float32).double().numpy()
            print(plan, "m", np.round(grp["m"][()], 4).tolist(), "déformation" if "warp" in g else "")


if __name__ == "__main__":
    main()
