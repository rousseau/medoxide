"""Critère (a) de S1.1 de medoxide-ulf (docs/ULF.md) : `medx ulf` (B) contre `ulf_sr` de main (A1), dispersion de
`ulf_sr` lui-même (A2 contre A1) ; seuil max(seuil fixe, 2 × dispersion). Rapportés sans seuil : A1 et C (`medx ulf` de
bout en bout) contre G6.5.

    python scripts/compare_s11.py <dossier du sujet (B, A1, A2, C)> <sorties de G6.5 pour ce sujet>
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
AX = np.arange(0, 230, 4) - 115.0
GRILLE = np.stack(np.meshgrid(AX, AX, AX, indexing="ij"), -1).reshape(-1, 3)


def recalages(d):
    with h5py.File(d / "recalage.h5") as h:
        return {p: (h[p]["m"][()], h[p]["t"][()], h[p]["deformation"][()] if "deformation" in h[p] else np.zeros(0))
                for p in h}


def positions(m, t, c):
    s = GRILLE / ECHELLE
    d = sum(ci * s[:, 0] ** a * s[:, 1] ** b * s[:, 2] ** e for ci, (a, b, e) in zip(c, EXPOSANTS)) if len(c) else 0
    gp = GRILLE.copy()
    gp[:, 0] += d
    return gp @ np.asarray(m).T + np.asarray(t)


def ecarts(d):
    with open(d / "sr.tsv") as f:
        return {(r["plan"], r["alpha"]): float(r["valeur"]) for r in csv.DictReader(f, delimiter="\t")
                if r["grandeur"] == "ecart_aux_donnees"}


def mesures(x, y):
    """Écarts de x à y : positions (mm, max par plan), volumes (L2 relatif), écarts aux données (relatif)."""
    m = {}
    a, b = recalages(x), recalages(y)
    for p in sorted(b):
        m[f"positions {p} (mm)"] = float(np.linalg.norm(positions(*a[p]) - positions(*b[p]), axis=1).max())
    for alpha in ("1", "0.5"):
        u = nib.load(x / f"sr_a{alpha}.nii.gz").get_fdata()
        v = nib.load(y / f"sr_a{alpha}.nii.gz").get_fdata()
        m[f"volume α = {alpha}"] = float(np.linalg.norm(u - v) / np.linalg.norm(v))
    ea, eb = ecarts(x), ecarts(y)
    for k in sorted(eb):
        m[f"écart aux données {k[0]} α = {k[1]}"] = abs(ea[k] / eb[k] - 1)
    return m


def main():
    o, g65 = Path(sys.argv[1]), Path(sys.argv[2])
    b, disp = mesures(o / "B", o / "A1"), mesures(o / "A2", o / "A1")
    tenus = 0
    print("Critère (a) : B (medx ulf) contre A1 (ulf_sr de main) ; seuil max(fixe, 2 × dispersion A2 − A1)")
    for k, v in b.items():
        fixe = 1e-4 if k.startswith("positions") else 1e-6
        seuil = max(fixe, 2 * disp[k])
        ok = v <= seuil
        tenus += ok
        print(f"  {k} : {v:.3e} (dispersion {disp[k]:.3e}, seuil {seuil:.3e}) {'tenu' if ok else 'NON TENU'}")
    print(f"  {tenus} mesures tenues sur {len(b)}")
    for nom in ("A1", "C"):
        if (o / nom / "sr.tsv").exists():
            print(f"{nom} contre G6.5 (sans seuil) :")
            for k, v in mesures(o / nom, g65).items():
                print(f"  {k} : {v:.3e}")


if __name__ == "__main__":
    main()
