"""Critère G5.3 de l'étape 2 de medoxide-ulf (docs/ULF.md) : volumes et écarts aux données de `ulf_sr` contre ceux de
fmi nourri par la même étape 1 de Rust (`g5_chaine.sh`, `volumes_sr.py`).

    python scripts/compare_g5.py <dossier ulf_sr/<sujet>> <fmi_rust/<sujet>.h5> --seuil <seuil G4.4 du sujet> \
        [--p1 <référence de P1 .h5>]

Critère : écart relatif L2 du volume (α = 0,5) ≤ seuil ; écart aux données de chaque plan (α = 0,5) à ± 0,5 % de fmi.
Avec --p1 : écart dû à l'étape 1 (fmi sur l'étape 1 de Rust contre la référence de P1), rapporté sans seuil.
"""

import argparse
import csv
import sys
from pathlib import Path

import h5py
import nibabel as nib
import numpy as np


def ecart(a, r):
    a, r = a.astype(np.float64), r.astype(np.float64)
    return float(np.linalg.norm(a - r) / np.linalg.norm(r))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("rust")
    p.add_argument("fmi")
    p.add_argument("--seuil", type=float, required=True)
    p.add_argument("--p1")
    a = p.parse_args()
    d = Path(a.rust)
    ecarts = {}
    with open(d / "sr.tsv") as f:
        for l in csv.DictReader(f, delimiter="\t"):
            if l["grandeur"] == "ecart_aux_donnees":
                ecarts[(l["plan"], float(l["alpha"]))] = float(l["valeur"])
    echecs = []
    with h5py.File(a.fmi) as f:
        for alpha in ("1", "0.5"):
            v = nib.load(d / f"sr_a{alpha}.nii.gz").get_fdata(dtype=np.float32)
            r = f[f"a{alpha}"][()]
            assert v.shape == r.shape, (v.shape, r.shape)
            e = ecart(v, r)
            ok = alpha != "0.5" or e <= a.seuil
            print(f"volume α = {alpha} : {e:.2e}" + (f" (seuil {a.seuil:.2e})" if alpha == "0.5" else "")
                  + ("" if ok else "  ÉCHEC"))
            if not ok:
                echecs.append(f"volume {e:.2e}")
        for plan in ("yz", "xy", "zx"):
            ref = float(f.attrs[f"ecart_{plan}"])
            e = ecarts[(plan, 0.5)]
            ok = ref * 0.995 <= e <= ref * 1.005
            print(f"écart aux données {plan} : {e:.4f} (fmi {ref:.4f}, {100 * (e / ref - 1):+.2f} %)" + ("" if ok else "  ÉCHEC"))
            if not ok:
                echecs.append(f"écart {plan}")
        if a.p1:
            with h5py.File(a.p1) as g:
                print(f"étape 1 de Rust contre celle de P1 (fmi) : volume α = 0,5 {ecart(f['a0.5'][()], g['a0.5'][()]):.2e}")
                for plan in ("yz", "xy", "zx"):
                    print(f"  écart aux données {plan} : {f.attrs[f'ecart_{plan}']:.4f} (P1 {g.attrs[f'ecart_{plan}']:.4f})")
    if echecs:
        sys.exit(f"G5.3 : {echecs}")
    print("G5.3 tenu")


if __name__ == "__main__":
    main()
