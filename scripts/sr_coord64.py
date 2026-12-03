"""Sensibilité de la super-résolution de référence à l'écart de Rust (docs/ULF.md, G4.4 amendé le 2026-11-30) :
`p1_etape2.py` de fmi @ 904827d, sans autre changement que les coordonnées d'échantillonnage de R_p (et de
l'initialisation) calculées en float64 au lieu de float32, puis converties en float32 pour `grid_sample` (ce que fait
`Reechantillonneur` de medoxide-ulf ; cause, établie en G2.1, d'un écart de 2e-5 par application).

    cd <fmi @ 904827d>/notebooks/francois/super_resolution
    MO_SUBJECT=<sujet> PYTHONPATH=.:..:../../../src python <medoxide>/scripts/sr_coord64.py <arguments de p1_etape2.py>
"""

import torch

import mo_operators
import p1_etape2
from mo_operators import readout_displacement


def _grid_f64(m, t, shape_out, shape_in, spacing_out=1.0, spacing_in=1.0, warp=None, warp_dense=None):
    """mo_operators._grid, calculs en float64."""
    dev = m.device
    so = spacing_out if isinstance(spacing_out, (tuple, list)) else (spacing_out,) * 3
    si = spacing_in if isinstance(spacing_in, (tuple, list)) else (spacing_in,) * 3
    axes = [(torch.arange(n, device=dev, dtype=torch.float64) - n // 2) * h for n, h in zip(shape_out, so)]
    g = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    if warp is not None:
        w = warp.double()
        dense = None if warp_dense is None else warp_dense.double()
        g = torch.cat([(g[..., 0] + readout_displacement(g, w, dense))[..., None], g[..., 1:]], dim=-1)
    x = g @ m.double().T + t.double()
    norm = [(x[..., i] / si[i] + shape_in[i] // 2) * 2 / (shape_in[i] - 1) - 1 for i in range(3)]
    return torch.stack([norm[2], norm[1], norm[0]], dim=-1)[None].float()


mo_operators._grid = _grid_f64

if __name__ == "__main__":
    p1_etape2.main()
