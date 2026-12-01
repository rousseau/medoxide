"""Référence PyTorch de l'exemple `profil_drunet` de medoxide-ulf : convolution 3 × 3 sans biais de chaque niveau du
DRUNet (64 à 512 canaux, coupes 232 × 320 divisées par 2 à chaque niveau), float32, réglages par défaut de PyTorch
(`cudnn.benchmark` désactivé, comme fmi).

    python scripts/profil_drunet.py [--lot 8] [--repetitions 5]
"""

import argparse
import time

import torch
import torch.nn.functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lot", type=int, default=8)
    p.add_argument("--repetitions", type=int, default=5)
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"PyTorch {torch.__version__}, {dev}, cudnn {torch.backends.cudnn.version()}, lot {a.lot}")

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for k in range(4):
            c, h, l = 64 << k, 232 >> k, 320 >> k
            x = torch.rand(a.lot, c, h, l, device=dev) * 2 - 1
            w = (torch.rand(c, c, 3, 3, device=dev) * 2 - 1) * (1 / (9 * c)) ** 0.5
            F.conv2d(x, w, padding=1)
            sync()
            t = time.perf_counter()
            for _ in range(a.repetitions):
                F.conv2d(x, w, padding=1)
            sync()
            s = (time.perf_counter() - t) / a.repetitions
            g = 2 * a.lot * h * l * c * c * 9 / 1e9
            n = 8 if k == 3 else 16
            print(f"niveau {k} conv 3×3 {c}→{c} {h}×{l} : {1e3 * s:.2f} ms × {n} = {1e3 * s * n:.1f} ms ({g / s:.0f} Gflop/s)")


if __name__ == "__main__":
    main()
