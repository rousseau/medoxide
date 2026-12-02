"""Critère G6.5 de medoxide-ulf (docs/ULF.md), rapporté sans seuil : recalage calculé par `ulf_sr … calcul` contre
celui de fmi, et SR obtenue avec l'un et l'autre (même étape 1, celle de G5.3).

    python scripts/compare_g6.py <ulf_sr calcul/<sujet>> <ulf_sr G5.3/<sujet>> <recalage de fmi .h5>

Recalage : écart maximal (mm) des positions dans la référence, sur la grille native 230³ prise un point sur quatre,
par plan (déformation de lecture comprise). SR : écart relatif L2 des volumes (α = 1 et 0,5) ; écarts aux données de
chaque plan (`sr.tsv`).
"""

import csv
import sys
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np

ECHELLE = 115.0
EXPOSANTS = [(a, b, c) for a in range(4) for b in range(4) for c in range(4)
             if a + b + c <= 3 and (a, b, c) not in ((0, 0, 0), (1, 0, 0))]


def recalages(chemin):
    with h5py.File(chemin) as h:
        return {p: (h[p]["m"][()], h[p]["t"][()], h[p]["deformation"][()] if "deformation" in h[p] else np.zeros(0))
                for p in h}


def positions(m, t, c, g):
    s = g / ECHELLE
    d = sum(ci * s[:, 0] ** a * s[:, 1] ** b * s[:, 2] ** e for ci, (a, b, e) in zip(c, EXPOSANTS)) if len(c) else 0
    gp = g.copy()
    gp[:, 0] += d
    return gp @ np.asarray(m).T + np.asarray(t)


def ecarts(chemin):
    with open(chemin) as f:
        return {(r["plan"], r["alpha"]): float(r["valeur"]) for r in csv.DictReader(f, delimiter="\t")
                if r["grandeur"] == "ecart_aux_donnees"}


def main():
    calc, g5, fmi = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    a, b = recalages(calc / "recalage.h5"), recalages(fmi)
    ax = np.arange(0, 230, 4) - 115.0
    g = np.stack(np.meshgrid(ax, ax, ax, indexing="ij"), -1).reshape(-1, 3)
    for p in a:
        d = np.linalg.norm(positions(*a[p], g) - positions(*b[p], g), axis=1)
        print(f"recalage {p} : écart des positions max {d.max():.3f} mm, rms {np.sqrt((d ** 2).mean()):.3f} mm")
    for alpha in ("1", "0.5"):
        x = nib.load(calc / f"sr_a{alpha}.nii.gz").get_fdata()
        y = nib.load(g5 / f"sr_a{alpha}.nii.gz").get_fdata()
        print(f"SR α = {alpha} : écart relatif L2 au volume de G5.3 {np.linalg.norm(x - y) / np.linalg.norm(y):.3e}")
    ea, eb = ecarts(calc / "sr.tsv"), ecarts(g5 / "sr.tsv")
    for k in sorted(ea):
        print(f"écart aux données {k[0]}, α = {k[1]} : {ea[k]:.4f} (recalage de fmi {eb[k]:.4f}, "
              f"{100 * (ea[k] / eb[k] - 1):+.2f} %)")


if __name__ == "__main__":
    main()
