"""Critère 4 de « Information mutuelle dans medoxide » (docs/ULF.md) : étape 1 de Rust (`ulf_paire`, 5 graines, `--cout
lncc` et `--cout im`) contre fmi `im/robustesse` (5 vraies graines par méthode, `FMI_GRAINE_INIT=1`).

    python scripts/compare_im_e83.py <rust> <fmi>

- `<rust>/<plan>/<cout>/s<g>.h5` : sorties de `ulf_paire` (`b0_hz`) ;
- `<fmi>/runs/<plan>/<cout>/s<g>/outputs.npz` : sorties de fmi (`b0_hz`, `support`), calculs `1210-063202` (sub000) et
  `1210-063205` (subB) rapatriés de `garage:dev-fridge-magnet-imaging/calculs/`.

Dispersion entre graines : moyenne, dans le support de fmi, de l'écart type par voxel (ddof 0), comme `verdict.py`.
Écart RMS entre deux B0 : dans le même support. Règles (écrites avant le calcul) :
- contrôle LNCC : ‖moyenne Rust − moyenne fmi‖ ≤ plus grand écart RMS entre deux graines de fmi (LNCC) ; sinon arrêt ;
- IM : même règle ; dispersion Rust IM ≤ 1,5 × dispersion fmi IM ; médiane sur les plans de
  dispersion Rust IM / dispersion Rust LNCC ≤ 0,70.
"""
import itertools
import sys
from pathlib import Path

import h5py
import numpy as np

PLANS = ["sub000-yz", "sub000-xy", "subB-yz", "subB-xy"]
COUTS = ["lncc", "im"]


def rms(a, b, s):
    return float(np.sqrt(((a - b)[s] ** 2).mean()))


def main(rust, fmi):
    rust, fmi = Path(rust), Path(fmi)
    echecs, rapports_rust, rapports_fmi = [], [], []
    print("plan\tcoût\tgraines R/F\tdisp. Rust\tdisp. fmi\t|moy R − moy F|\tseuil (max RMS fmi)\tverdict")
    for p in PLANS:
        disp = {}
        for c in COUTS:
            fr = sorted((fmi / "runs" / p / c).glob("s*/outputs.npz"))
            rr = sorted((rust / p / c).glob("s*.h5"))
            if not fr or not rr:
                echecs.append(f"{p} {c} : sorties absentes (Rust {len(rr)}, fmi {len(fr)})")
                continue
            s = np.load(fr[0])["support"]
            bf = np.stack([np.load(f)["b0_hz"].astype(np.float64) for f in fr])
            br = np.stack([h5py.File(f)["b0_hz"][()].astype(np.float64) for f in rr])
            assert br.shape[1:] == bf.shape[1:], (p, c, br.shape, bf.shape)
            d_r, d_f = float(br.std(axis=0)[s].mean()), float(bf.std(axis=0)[s].mean())
            seuil = max(rms(a, b, s) for a, b in itertools.combinations(bf, 2))
            ecart = rms(br.mean(axis=0), bf.mean(axis=0), s)
            ok = ecart <= seuil
            if c == "im":
                ok = ok and d_r <= 1.5 * d_f
            disp[c] = (d_r, d_f)
            print(f"{p}\t{c}\t{len(rr)}/{len(fr)}\t{d_r:.2f} Hz\t{d_f:.2f} Hz\t{ecart:.2f} Hz\t{seuil:.2f} Hz\t"
                  f"{'tenu' if ok else 'NON tenu'}")
            if not ok:
                echecs.append(f"{p} {c}")
        if len(disp) == 2:
            rapports_rust.append(disp["im"][0] / disp["lncc"][0])
            rapports_fmi.append(disp["im"][1] / disp["lncc"][1])
    if rapports_rust:
        med = float(np.median(rapports_rust))
        print(f"\nrapport des dispersions IM / LNCC, Rust : {', '.join(f'{r:.2f}' for r in rapports_rust)} "
              f"(médiane {med:.2f}, seuil 0,70) ; fmi : {', '.join(f'{r:.2f}' for r in rapports_fmi)} "
              f"(médiane {float(np.median(rapports_fmi)):.2f})")
        if med > 0.70:
            echecs.append(f"rapport médian {med:.2f} > 0,70")
    print("\ncritère 4 : " + ("tenu" if not echecs else "NON tenu : " + " ; ".join(echecs)))


if __name__ == "__main__":
    main(*sys.argv[1:3])
