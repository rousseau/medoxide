"""Critère 5 de M1 (docs/ULF.md), rapporté sans seuil : effet du profil de bruit en miroir pour inv sur `ulf_sr`, à
étape 1 et recalage identiques (ceux de G5.3).

    python scripts/compare_m1.py <ulf_sr avec le miroir/<sujet>> <ulf_sr de G5.3/<sujet>>

Écart relatif L2 des volumes (α = 1 et 0,5) ; chaque grandeur de `sr.tsv` présente des deux côtés (écarts aux données
par plan, σ, gains…), avec son écart relatif.
"""

import csv
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


def grandeurs(chemin):
    with open(chemin) as f:
        return {(r["grandeur"], r.get("plan", ""), r.get("alpha", "")): r["valeur"]
                for r in csv.DictReader(f, delimiter="\t")}


def main():
    m1, g5 = Path(sys.argv[1]), Path(sys.argv[2])
    for alpha in ("1", "0.5"):
        x = nib.load(m1 / f"sr_a{alpha}.nii.gz").get_fdata()
        y = nib.load(g5 / f"sr_a{alpha}.nii.gz").get_fdata()
        print(f"SR α = {alpha} : écart relatif L2, miroir contre G5.3 {np.linalg.norm(x - y) / np.linalg.norm(y):.3e}")
    a, b = grandeurs(m1 / "sr.tsv"), grandeurs(g5 / "sr.tsv")
    for k in sorted(set(a) & set(b)):
        try:
            va, vb = float(a[k]), float(b[k])
        except ValueError:
            continue
        rel = f"{100 * (va / vb - 1):+.3f} %" if vb != 0 else "—"
        print(f"{k[0]} {k[1]} α={k[2]} : {va:.6g} (G5.3 {vb:.6g}, {rel})")


if __name__ == "__main__":
    main()
