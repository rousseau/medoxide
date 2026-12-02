"""Cas de test du recalage des plans (docs/ULF.md, G6.1 et G6.2), en HDF5 lisible par Rust, depuis fmi @ 904827d
(`mo_register.py` : recalage rigide, puis `--kappa`).

    cd <fmi @ 904827d>/notebooks/francois/super_resolution
    MO_SUBJECT=<sujet> PYTHONPATH=.:..:../../../src python <medoxide>/scripts/cas_recalage.py \
        --sortie <cas.h5> [--dispositif cpu|cuda]

Entrées : les images `u` de la méthode jointe de `mo_joint` (`<OUT>/<plan>/cache/joint_none.pt`), celles que la
référence a recalées. Les sorties finales sont celles des fonctions de fmi (`register`, `register_readout_scale`)
appelées telles quelles ; la perte et son gradient sont recalculés avec les mêmes fonctions au premier palier
(flou 4 mm), pour isoler le rééchantillonnage et la NCC de l'optimiseur : pour G6.2 au point de départ, pour G6.1 en
un point hors des nœuds de la grille (départ décalé de `DECALAGE_MM`, angles `ANGLES_RAD` ; critère amendé le
2026-12-02, au départ toutes les positions tombent sur des nœuds où l'interpolation n'est pas dérivable).

Contenu :
- `u/<p>` (complexe, grille native), `iso/<p>` (|u| sur la grille isotrope 2 mm, `iso2mm`) ;
- `rigide/<p>` (p = xy, zx) : attributs `perm`, `flips`, `decalage` (voxels, translation entière choisie),
  `scores` (NCC des 8 retournements, ordre de `itertools.product`), `angles_deg`, `shift_mm`, `ncc`, `ncc_flips`,
  `perte_hors`, `grad_hors_angles`, `grad_hors_t` (point hors des nœuds), `secondes` ;
- `kappa` : attributs `kappa`, `perte0`, `grad0_log_k`, `secondes` ; `kappa/<p>` (p = yz, xy, zx) : `m` (3 × 3),
  `t`, attributs `angles_deg`, `shift_mm`, `ncc`, `grad0_angles`, `grad0_t` (absents pour yz).
"""

import argparse
import itertools
import math
import time

import h5py
import numpy as np
import torch

import mo_orientation as mo
import mo_register as R
from sr_common import utils_cpr

PLANS = ("yz", "xy", "zx")
DECALAGE_MM = (0.37, -0.53, 0.29)
ANGLES_RAD = (0.01, -0.008, 0.012)


def depart_rigide(ref, mov, perm):
    """Retournement choisi, scores des 8 retournements, et perte / gradient du palier à 4 mm hors des nœuds."""
    blur = utils_cpr.gaussian_blur_3d
    ref4, mov4 = blur(ref.double(), [2.0] * 3).float(), blur(mov.double(), [2.0] * 3).float()
    scores, best = [], None
    for flips in itertools.product((False, True), repeat=3):
        shift, score = mo.best_shift(ref4, mo.apply(mov4, perm, flips))
        scores.append(score)
        if best is None or score > best[0]:
            best = (score, flips, shift)
    _, flips, shift = best
    angles = torch.tensor(ANGLES_RAD, device=ref.device, dtype=torch.float32, requires_grad=True)
    t = torch.tensor([s * R.SPACING + d for s, d in zip(shift, DECALAGE_MM)], device=ref.device, dtype=torch.float32,
                     requires_grad=True)
    mask = ref4 > 0.1 * ref4.max()
    r = blur(ref.double(), [4.0 / R.SPACING] * 3).float()
    mv = blur(mov.double(), [4.0 / R.SPACING] * 3).float()
    loss = -R.ncc(r, R.resample_to_ref(mv, perm, flips, angles, t), mask)
    loss.backward()
    return flips, shift, scores, loss.item(), angles.grad.tolist(), t.grad.tolist()


def depart_kappa(vols, reg):
    """Perte et gradient de `register_readout_scale` au départ du palier à 4 mm."""
    device = vols["yz"].device
    blur = utils_cpr.gaussian_blur_3d
    log_k = torch.tensor(math.log(0.9), device=device, requires_grad=True)
    params = {p: (torch.tensor([math.radians(a) for a in reg[p]["angles_deg"]], device=device,
                               requires_grad=p != "yz"),
                  torch.tensor(reg[p]["shift_mm"], device=device, requires_grad=p != "yz")) for p in vols}

    def matrix(p):
        d = torch.diag(torch.stack([torch.exp(log_k), torch.ones((), device=device), torch.ones((), device=device)]))
        return R.rotation_matrix(params[p][0]) @ R.signed_permutation(reg[p]["perm"], reg[p]["flips"], device) @ d

    bl = {p: blur(v.double(), [4.0 / R.SPACING] * 3).float() for p, v in vols.items()}
    ref = R.warp_to_ref(bl["yz"], matrix("yz"), params["yz"][1])
    mask = (ref > 0.1 * ref.max()).detach()
    others = [p for p in vols if p != "yz"]
    loss = -sum(R.ncc(ref, R.warp_to_ref(bl[p], matrix(p), params[p][1]), mask) for p in others)
    loss.backward()
    grads = {p: (params[p][0].grad.tolist(), params[p][1].grad.tolist()) for p in others}
    return loss.item(), log_k.grad.item(), grads


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--sortie", required=True)
    a.add_argument("--dispositif", default="cuda" if torch.cuda.is_available() else "cpu")
    args = a.parse_args()
    device = torch.device(args.dispositif)
    torch.manual_seed(0)
    u = {p: R.joint_u(p, device) for p in PLANS}
    vols = {p: R.iso2mm(u[p]) for p in PLANS}
    with h5py.File(args.sortie, "w") as h:
        h.attrs["dispositif"] = args.dispositif
        for p in PLANS:
            h[f"u/{p}"] = u[p].cpu().numpy().astype(np.complex128)
            h[f"iso/{p}"] = vols[p].cpu().numpy()
        reg = {"yz": {"perm": (0, 1, 2), "flips": (False, False, False), "angles_deg": [0.0] * 3,
                      "shift_mm": [0.0] * 3, "ncc": 1.0}}
        for p in ("xy", "zx"):
            flips, shift, scores, perte0, ga, gt = depart_rigide(vols["yz"], vols[p], R.PERMS[p])
            t0 = time.time()
            reg[p] = R.register(vols["yz"], vols[p], R.PERMS[p])
            secondes = time.time() - t0
            assert tuple(reg[p]["flips"]) == tuple(flips)
            g = h.create_group(f"rigide/{p}")
            g.attrs.update(perm=list(R.PERMS[p]), flips=[int(f) for f in flips], decalage=list(shift),
                           scores=scores, angles_deg=reg[p]["angles_deg"], shift_mm=reg[p]["shift_mm"],
                           ncc=reg[p]["ncc"], ncc_flips=reg[p]["ncc_flips"], perte_hors=perte0,
                           grad_hors_angles=ga, grad_hors_t=gt, secondes=secondes)
            print(p, reg[p], f"{secondes:.1f} s", flush=True)
        perte0, g_logk, grads = depart_kappa(vols, reg)
        t0 = time.time()
        kappa, out = R.register_readout_scale(vols, reg)
        secondes = time.time() - t0
        g = h.create_group("kappa")
        g.attrs.update(kappa=kappa, perte0=perte0, grad0_log_k=g_logk, secondes=secondes)
        for p in PLANS:
            q = g.create_group(p)
            q["m"] = np.array(out[p]["m"], dtype=np.float64)
            q["t"] = np.array(out[p]["t"], dtype=np.float64)
            q.attrs.update(angles_deg=out[p]["angles_deg"], shift_mm=out[p]["shift_mm"], ncc=out[p]["ncc"])
            if p in grads:
                q.attrs.update(grad0_angles=grads[p][0], grad0_t=grads[p][1])
        print(f"κ = {kappa:.6f}, {secondes:.1f} s", flush=True)


if __name__ == "__main__":
    main()
