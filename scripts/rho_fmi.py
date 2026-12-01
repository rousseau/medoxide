"""Tirages de ρ par fmi (`sr1mm_sim.sigma_hr_ratio`, estimateur à quatre réalisations du bruit) pour le critère G5.1 de
l'étape 2 de medoxide-ulf (docs/ULF.md). Le modèle de bruit du plan yz est reconstruit à partir d'un cas de
`scripts/cas_sr.py` (`profil_bruit`, lignes acquises et fenêtre tirées de `acq`).

    cd <fmi @ 904827d>/notebooks/francois/super_resolution
    PYTHONPATH=.:..:../../../src python <medoxide>/scripts/rho_fmi.py <cas.h5> <sortie.h5> [--n 200] [--graine 0]

Sortie : `tirages` (n valeurs de l'estimateur), attributs `n`, `graine`.
"""

import argparse

import h5py
import numpy as np
import torch

from sr1mm_sim import sigma_hr_ratio
from sr_common import utils_denoise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cas")
    p.add_argument("sortie")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--graine", type=int, default=0)
    a = p.parse_args()
    with h5py.File(a.cas) as f:
        g = f["plans/yz"]
        profil = torch.tensor(g["profil_bruit"][()], dtype=torch.float64)
        acq = torch.tensor(g["acq"][()], dtype=torch.float64)
    lignes = (acq != 0).any(dim=0)
    j, k = lignes.nonzero()[0].tolist()
    fenetre = acq[:, j, k]
    nm = utils_denoise.NoiseModel(profil, lignes, fenetre)
    torch.manual_seed(a.graine)
    tirages = []
    for i in range(a.n):
        tirages.append(sigma_hr_ratio(nm))
        if (i + 1) % 20 == 0:
            t = np.array(tirages)
            print(f"{i + 1} tirages : moyenne {t.mean():.6f}, écart-type {t.std(ddof=1):.2e}", flush=True)
    with h5py.File(a.sortie, "w") as h:
        h["tirages"] = np.array(tirages)
        h.attrs["n"] = a.n
        h.attrs["graine"] = a.graine


if __name__ == "__main__":
    main()
