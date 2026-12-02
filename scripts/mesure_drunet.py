"""Durée du DRUNet de deepinv dans PyTorch (référence de fmi), mêmes mesures que l'exemple `mesure_drunet` de
medoxide-ulf : un lot de coupes 232 × 320 pour plusieurs tailles de lot, puis un débruitage 2,5D d'un volume
230 × 230 × 320 par lots de 8 (comme `utils_denoise.denoise_volume`). Poids aléatoires, float32, réglages par défaut de
PyTorch (`cudnn.benchmark` désactivé, comme fmi).

    python scripts/mesure_drunet.py [--lots 8,16,32] [--repetitions 5] [--sans-volume]
"""

import argparse
import time

import deepinv as dinv
import torch
import torch.nn.functional as F


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lots", default="8,16,32")
    p.add_argument("--repetitions", type=int, default=5)
    p.add_argument("--sans-volume", action="store_true")
    a = p.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = dinv.models.DRUNet(in_channels=1, out_channels=1, pretrained=None).to(dev).eval()
    print(f"PyTorch {torch.__version__}, {dev}, cudnn {torch.backends.cudnn.version()}")

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    with torch.no_grad():
        for b in (int(v) for v in a.lots.split(",")):
            x = torch.rand(b, 1, 232, 320, device=dev)
            m(x, 0.05)
            sync()
            t = time.perf_counter()
            for _ in range(a.repetitions):
                m(x, 0.05)
            sync()
            s = (time.perf_counter() - t) / a.repetitions
            print(f"lot de {b:>2} coupes : {s:.3f} s ({1e3 * s / b:.1f} ms par coupe ; 780 coupes : {780 * s / b:.0f} s)")
        if a.sans_volume:
            return
        v = torch.rand(230, 230, 320, device=dev)

        def volume():
            out = torch.zeros_like(v)
            for axe in (0, 1, 2):
                c = v.movedim(axe, 0).unsqueeze(1)
                h, w = c.shape[-2:]
                ph, pw = (-h) % 8, (-w) % 8
                c = F.pad(c, (0, pw, 0, ph), mode="reflect")
                d = torch.cat([m(c[i:i + 8], 0.05) for i in range(0, c.shape[0], 8)])
                out += d[:, 0, :h, :w].movedim(0, axe)
            return out / 3

        volume()
        sync()
        t = time.perf_counter()
        volume()
        sync()
        print(f"débruitage 2,5D (lots de 8, 780 coupes) : {time.perf_counter() - t:.1f} s")


if __name__ == "__main__":
    main()
