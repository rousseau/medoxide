"""Sorties de `ulf_paire` (un `<plan>.h5` par plan : `b0_hz`, `u`, `b0_methode_b`) au format de l'étape 1 de P1
(`stage1/<sujet>/<plan>/outputs.npz` : `b0_hz`, `u` ; `inputs.npz` : `b0_warm_start`), pour nourrir `p1_etape2.py` de fmi
avec l'étape 1 de Rust (docs/ULF.md, G5.3).

    python scripts/etape1_npz.py <dossier des <plan>.h5> <dossier p1> <sujet>
"""

import sys
from pathlib import Path

import h5py
import numpy as np


def main():
    source, p1, sujet = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    for plan in ("yz", "xy", "zx"):
        with h5py.File(source / f"{plan}.h5") as f:
            b0, u, b0_b = f["b0_hz"][()], f["u"][()], f["b0_methode_b"][()]
        d = p1 / "stage1" / sujet / plan
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "outputs.npz", b0_hz=b0, u=u)
        np.savez(d / "inputs.npz", b0_warm_start=b0_b)
        print(plan, b0.shape, u.dtype)


if __name__ == "__main__":
    main()
