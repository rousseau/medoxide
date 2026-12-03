"""Sorties de l'étape 1 de fmi (`stage1/<sujet>/<plan>/outputs.npz` de P1 : `b0_hz`, `u`) au format de sortie de
`ulf_paire` (un fichier `<plan>.h5` par plan avec `b0_hz` et `u`), pour `ulf_sr --etape1` (docs/ULF.md, G5).

    python scripts/etape1_h5.py <dossier stage1/<sujet>> <dossier de sortie>
"""

import sys
from pathlib import Path

import h5py
import numpy as np


def main():
    source, sortie = Path(sys.argv[1]), Path(sys.argv[2])
    sortie.mkdir(parents=True, exist_ok=True)
    for plan in ("yz", "xy", "zx"):
        f = source / plan / "outputs.npz"
        if not f.exists():
            continue
        o = np.load(f)
        with h5py.File(sortie / f"{plan}.h5", "w") as h:
            h["b0_hz"] = o["b0_hz"].astype(np.float64)
            h["u"] = o["u"].astype(np.complex128)
        print(plan, o["b0_hz"].shape)


if __name__ == "__main__":
    main()
