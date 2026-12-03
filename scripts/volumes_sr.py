"""Volumes finaux d'une exécution de `mo_sr1mm.py` (fmi), lisibles par les tests de medoxide-ulf (G4.3, G4.4).

Lit `sr1mm_volumes_*.pt` et `sr1mm_*.csv` d'un dossier de sortie (stage2/<sujet>/) et écrit un HDF5 : volumes
`a1` et `a0.5` (yz+xy+zx, α = 1 et 0,5) en float32, écart aux données de chaque plan (α = 0,5) en attributs
`ecart_<plan>`.

Usage : python volumes_sr.py <dossier stage2/<sujet>> <sortie.h5>
"""
import csv
import glob
import sys

import h5py
import numpy as np
import torch


def main():
    dossier, sortie = sys.argv[1:3]
    (pt,) = glob.glob(f"{dossier}/sr1mm_volumes_*.pt")
    (tableau,) = glob.glob(f"{dossier}/sr1mm_*.csv")
    vols = torch.load(pt, weights_only=False)
    with h5py.File(sortie, "w") as f:
        for alpha in ("1", "0.5"):
            f.create_dataset(f"a{alpha}", data=vols[f"yz+xy+zx, α={alpha}"].float().numpy().astype(np.float32))
        for row in csv.DictReader(open(tableau)):
            if row["alpha"] == "0.5" and row["plans"] == "yz+xy+zx":
                f.attrs[f"ecart_{row['plan évalué']}"] = float(row["écart_tout"])
    print(sortie)


if __name__ == "__main__":
    main()
