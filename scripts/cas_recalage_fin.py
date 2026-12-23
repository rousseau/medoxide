"""Cas de test du recalage fin (G6.3, `mo_register_fine.py`) et de la déformation de lecture (G6.4,
`mo_register_warp.py`) de fmi @ 904827d, en HDF5 lisible par Rust (docs/ULF.md, G6).

    cd <fmi @ 904827d>/notebooks/francois/super_resolution
    MO_SUBJECT=<sujet> PYTHONPATH=.:..:../../../src python <medoxide>/scripts/cas_recalage_fin.py \
        --etage fin|deformation --sortie <cas.h5> [--dispositif cpu|cuda]

Entrées, comme les scripts de fmi : `fin` part de `registration_kappa.pt` et de la SR `sr1mm_yz+xy+zx_k_f320i_p_a1`,
`deformation` de `registration_fine.pt` et de `sr1mm_yz+xy+zx_kr_f320i_p_w0.1_l0.05_a1` (dans `<OUT>`). Les plans sont
construits comme dans ces scripts (`Plane`, poids w_p, profil, `update_sensitivities` sur la SR de départ). La perte et
son gradient au départ (corrections nulles) sont recalculés avec les fonctions de fmi, avec une norme du bruit `n2`
tirée une fois (graine 0) et écrite ; `refine_plane` de fmi, appelé tel quel, tire la sienne (Adam y est insensible,
à ε près).

Avec `--reference <fichier .pt de fmi dans <OUT>>` (`registration_fine.pt`, `registration_warp.pt`), l'optimisation
n'est pas refaite : `m`, `t`, `warp` et les corrections sont lus dans ce fichier (une exécution antérieure de fmi, sur
la PGX, mêmes entrées) ; seuls la perte et le gradient au départ sont calculés (`secondes` : NaN). Sert à mesurer la
dispersion de fmi sans refaire ses heures d'optimisation sur CPU, et pour la déformation, que `mo_register_warp` ne
peut pas optimiser sur CUDA dans les 11 Go de la RTX.

Contenu : `u` (SR de départ, référence étendue) ; `plans/<p>` (plans recalés : xy, zx pour `fin` ; yz, xy, zx pour
`deformation`) : `y_reg`, `y_inv` (k-space BR, complex64), `temps`, `acq` (masque × fenêtre, BR), `b0_hr` (230³),
`e_reg`, `e_inv` (sensibilités après mise à jour, profil compris), `m0`, `t0` (recalage de départ), `poids` (W, BR ;
`deformation` seulement), attributs `axe_repli` (−1 : aucun), `ext`, `n2`, `perte0`, `grad0_rotation` (rad),
`grad0_translation`, `grad0_log_echelle`, `grad0_warp` (`deformation`), puis la sortie de fmi : `m`, `t`, `warp`,
attributs `rotation_deg`, `translation_mm`, `echelle_lecture`, `secondes`.
"""

import argparse
import os
import time

import h5py
import nibabel as nib
import numpy as np
import torch

import mo_register_fine as RF
import mo_register_warp as RW
from mo_joint import OUT
from mo_sr1mm import FOLD_AXIS, Plane, data_weight, update_sensitivities
from sr1mm_operators import LR_SHAPE, SCALE

# lignes de lecture par bloc : 16 dans fmi @ 904827d (PGX) ; 4 tient dans les 11 Go de la RTX (fmi l'a rendu réglable
# depuis, `--block 4`) ; le découpage ne change pas le calcul
RF.BLOCK = RW.BLOCK = int(os.environ.get("MEDOXIDE_ULF_BLOC", "4"))

# MEDOXIDE_ULF_FMI_RECALCUL=1 : le déplacement de lecture de fmi (`readout_displacement`, 18 monômes sur toute la
# grille native) passe par un point de contrôle : ses intermédiaires ne sont plus gardés pour l'autodiff mais
# recalculés à la rétropropagation, par les mêmes opérations (valeurs identiques). Sans cela, `mo_register_warp` ne
# tient pas dans les 11 Go de la RTX, quel que soit BLOCK.
if os.environ.get("MEDOXIDE_ULF_FMI_RECALCUL"):
    import torch.utils.checkpoint

    import mo_operators

    _deplacement = mo_operators.readout_displacement

    def _deplacement_recalcule(g, coeffs, dense=None):
        if not torch.is_grad_enabled():
            return _deplacement(g, coeffs, dense)
        return torch.utils.checkpoint.checkpoint(_deplacement, g, coeffs, dense, use_reentrant=False)

    mo_operators.readout_displacement = _deplacement_recalcule

DEPARTS = {
    "fin": ("registration_kappa.pt", "sr1mm_yz+xy+zx_k_f320i_p_a1", ("xy", "zx")),
    "deformation": ("registration_fine.pt", "sr1mm_yz+xy+zx_kr_f320i_p_w0.1_l0.05_a1", ("yz", "xy", "zx")),
}


def depart_fin(plane, u, n2):
    device = u.device
    dtheta = torch.zeros(3, device=device, requires_grad=True)
    dt = torch.zeros(3, device=device, requires_grad=True)
    logk = torch.zeros((), device=device, requires_grad=True)
    v, _, _ = RF.resample(u, plane, dtheta, dt, logk)
    op, total = plane.op, 0.0
    for a, s in ((0, 1), (1, -1)):
        x = v.to(op.dtype) * op.e[a]
        for idx in torch.arange(LR_SHAPE[0], device=device).split(RF.BLOCK):
            pred = op.acq[idx] * SCALE * RF.encode_block(op, x, s, idx)
            loss = (pred - plane.y[a].to(op.dtype)[idx]).abs().square().sum() / n2
            loss.backward(retain_graph=True)
            total += loss.item()
    return total, dtheta.grad.tolist(), dt.grad.tolist(), logk.grad.item(), None


def depart_deformation(plane, u, kw, n2, rigid):
    device = u.device
    dtheta = torch.zeros(3, device=device, requires_grad=rigid)
    dt = torch.zeros(3, device=device, requires_grad=rigid)
    logk = torch.zeros((), device=device, requires_grad=rigid)
    warp = torch.zeros(len(RW.WARP_EXPONENTS), device=device, requires_grad=True)
    op = plane.op
    with torch.no_grad():
        v, _, _ = RW.resample(u, plane, dtheta, dt, logk, warp)
        g, total = [], 0.0
        for a, s in ((0, 1), (1, -1)):
            pred = torch.cat([p for _, p in RW.predict_blocks(op, v, a, s, device)])
            r = pred - plane.y[a].to(op.dtype)
            g.append(kw(r))
            total += (torch.vdot(r.flatten(), g[-1].flatten()).real / n2).item()
    v, _, _ = RW.resample(u, plane, dtheta, dt, logk, warp)
    for a, s in ((0, 1), (1, -1)):
        for idx, pred in RW.predict_blocks(op, v, a, s, device):
            (2 * (torch.conj(g[a][idx]) * pred).real.sum() / n2).backward(retain_graph=True)
    (RW.BETA * warp.square().sum()).backward()
    z = [0.0, 0.0, 0.0]
    return (total, dtheta.grad.tolist() if rigid else z, dt.grad.tolist() if rigid else z,
            logk.grad.item() if rigid else 0.0, warp.grad.tolist())


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--etage", choices=tuple(DEPARTS), required=True)
    a.add_argument("--sortie", required=True)
    a.add_argument("--dispositif", default="cuda" if torch.cuda.is_available() else "cpu")
    a.add_argument("--reference", help="sortie de fmi à reprendre (dans <OUT>) au lieu d'optimiser")
    args = a.parse_args()
    device = torch.device(args.dispositif)
    fichier_reg, depart, recales = DEPARTS[args.etage]
    reg = torch.load(OUT / fichier_reg)
    ref = torch.load(OUT / args.reference) if args.reference else None
    u = torch.tensor(nib.load(OUT / f"{depart}.nii.gz").get_fdata(), device=device).float()
    planes = {n: Plane(n, device, reg, u.shape[2]) for n in ("yz", "xy", "zx")}
    sigma_ref = planes["yz"].sigma
    for pl in planes.values():
        pl.weight = sigma_ref / pl.sigma
        pl.use_profile = True
    with torch.no_grad():
        update_sensitivities(list(planes.values()), u)
    with h5py.File(args.sortie, "w") as h:
        h.attrs.update(dispositif=args.dispositif, etage=args.etage)
        h["u"] = u.cpu().numpy()
        for name in recales:
            pl, op = planes[name], planes[name].op
            torch.manual_seed(0)
            n2 = sum(pl.nm.sample_kspace(LR_SHAPE).abs().square().sum() for _ in range(2)).item()
            g = h.create_group(f"plans/{name}")
            g["y_reg"] = pl.y[0].cpu().numpy().astype(np.complex64)
            g["y_inv"] = pl.y[1].cpu().numpy().astype(np.complex64)
            g["temps"] = op.t.cpu().numpy()
            g["acq"] = op.acq.cpu().numpy()
            g["b0_hr"] = op.b0.cpu().numpy()
            g["e_reg"] = op.e[0].cpu().numpy()
            g["e_inv"] = op.e[1].cpu().numpy()
            r = pl.resampler
            g["m0"] = r.m.cpu().numpy().astype(np.float64)
            g["t0"] = r.t.cpu().numpy().astype(np.float64)
            fold = FOLD_AXIS[name] if u.shape[2] > 230 else None
            g.attrs.update(axe_repli=-1 if fold is None else fold, ext=u.shape[2], n2=n2)
            if args.etage == "fin":
                perte0, gr, gt, gk, gw = depart_fin(pl, u, n2)
                t0 = time.time()
                if ref is None:
                    m, t, corr = RF.refine_plane(pl, u)
                else:
                    m, t, corr = torch.tensor(ref[name]["m"]), torch.tensor(ref[name]["t"]), ref[name]["correction_fine"]
                warp = None
            else:
                kw = data_weight(pl, 0.1, device)
                g["poids"] = pl.weight_map.numpy().astype(np.float32)
                perte0, gr, gt, gk, gw = depart_deformation(pl, u, kw, n2, rigid=name != "yz")
                t0 = time.time()
                if ref is None:
                    m, t, warp, corr = RW.refine_plane(pl, u, kw, rigid=name != "yz")
                else:
                    r_ = ref[name]
                    m, t, warp = (torch.tensor(r_[k]) for k in ("m", "t", "warp"))
                    corr = r_["correction_warp"]
            secondes = time.time() - t0 if ref is None else float("nan")
            g.attrs.update(perte0=perte0, grad0_rotation=gr, grad0_translation=gt, grad0_log_echelle=gk,
                           rotation_deg=corr["rotation_deg"], translation_mm=corr["translation_mm"],
                           echelle_lecture=corr["echelle_lecture"], secondes=secondes)
            if gw is not None:
                g.attrs["grad0_warp"] = gw
            g["m"] = m.cpu().numpy().astype(np.float64)
            g["t"] = t.cpu().numpy().astype(np.float64)
            if warp is not None:
                g["warp"] = warp.cpu().numpy().astype(np.float64)
            print(name, corr, f"{secondes:.0f} s", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
