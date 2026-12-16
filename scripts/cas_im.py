"""Cas de test de l'information mutuelle (IM) locale de medoxide-ulf (docs/ULF.md, « Information mutuelle dans
medoxide », critères 1 et 2), en HDF5 lisible par Rust. Référence : le code de Robin dans fmi `main` (f14429b,
`fmi.methods.inr_joint_b0.utils` et `.losses`), appelé tel quel.

    PYTHONPATH=<fmi>/src <fmi>/.venv/bin/python scripts/cas_im.py fonction crates/medoxide-ulf/tests/donnees/im_fonction.h5
    PYTHONPATH=<fmi>/src <fmi>/.venv/bin/python scripts/cas_im.py terme crates/medoxide-ulf/tests/donnees/pertes_synthetique.h5 \
        crates/medoxide-ulf/tests/donnees/im_terme.h5

**fonction** (critère 1) : deux images réelles synthétiques a et b (b fonction non linéaire de a, décalée, bruitée),
un masque et un espacement. Pour chaque réglage (σ, classes, masse minimale) du groupe `reglage_<i>` :
- `bornes` (centiles 1 et 99 dans le masque, `torch.quantile`, comme `intensity_range` après la TF inverse) ;
- `fenetres/{debut, fin, masse, moment}` : les fenêtres (boîtes de `gaussian_windows`, poids résumés en float64) ;
- `valeur`, `grad_a`, `grad_b` : `local_mutual_information` en float64, avec les fenêtres de Robin recalculées en
  float64 (`fenetres_f64` : le seul changement est le type de la grille, `float32` en dur chez Robin) ;
- `ecart_pytorch_f32/{valeur, grad_a, grad_b}` : écart relatif au float64 du calcul de Robin tel quel en float32.

**terme** (critère 2) : sur le cas synthétique de P4 bis (k-space, temps, b0), terme B0
`pair_mi_loss(correct_pair(k_reg_n, k_inv_n, t, b0))` avec bornes et fenêtres de `make_pair_loss("mi", …)` (support
`object_support_mask`, fenêtres en float64 comme ci-dessus), valeur et ∂/∂b0, pour chaque réglage ; et le terme LNCC
`pair_lncc_loss` en contrôle (même modèle CPR). Les entrées restent dans `pertes_synthetique.h5`, qu'on ne recopie pas.
"""

import itertools
import sys

import h5py
import numpy as np
import torch

from fmi.methods.inr_joint_b0 import losses, utils

REGLAGES_FONCTION = [(25.0, 16, 2000.0), (12.0, 8, 300.0)]
REGLAGES_TERME = [(25.0, 16, 2000.0), (8.0, 16, 200.0)]


def fenetres_f64(mask, spacing_mm, sigma_mm, min_mass):
    """`utils.gaussian_windows` avec une grille en float64 (Robin : float32 en dur) ; même algorithme."""
    sigma_vox = [sigma_mm / s for s in spacing_mm]
    idx = torch.nonzero(mask)
    lo, hi = idx.min(dim=0).values.tolist(), idx.max(dim=0).values.tolist()
    centres = []
    for low, high, s in zip(lo, hi, sigma_vox):
        n_centres = int((high - low) // (1.5 * s)) + 1
        first = low + (high - low - (n_centres - 1) * 1.5 * s) / 2
        centres.append([first + i * 1.5 * s for i in range(n_centres)])
    windows = []
    for centre in itertools.product(*centres):
        box = tuple(slice(max(0, int(c - 2 * s)), min(n, int(c + 2 * s) + 1))
                    for c, s, n in zip(centre, sigma_vox, mask.shape))
        grids = torch.meshgrid(*[torch.arange(b.start, b.stop, dtype=torch.float64) for b in box], indexing="ij")
        dist2 = sum(((g - c) / s) ** 2 for g, c, s in zip(grids, centre, sigma_vox))
        weights = torch.exp(-0.5 * dist2) * mask[box]
        if weights.sum() >= min_mass:
            windows.append((box, weights))
    return windows


def bornes(img, mask):
    v = img[mask]
    return float(v.quantile(0.01)), float(v.quantile(0.99))


def ecart(a, r):
    a, r = a.detach().double().reshape(-1), r.detach().double().reshape(-1)
    den = r.norm()
    return float((a - r).norm() / den) if den > 0 else float((a - r).norm())


def ecrire_fenetres(g, windows, forme):
    """Boîtes (`debut`, `fin`, n × 3), masse Σw et moment Σw·(indice linéaire + 1) / Σw de chaque fenêtre (float64) :
    résumé des poids, assez pour les comparer à 1e-12 sans les écrire."""
    debut = np.array([[b.start for b in box] for box, _ in windows], dtype=np.int64)
    fin = np.array([[b.stop for b in box] for box, _ in windows], dtype=np.int64)
    lineaire = torch.arange(int(np.prod(forme)), dtype=torch.float64).reshape(forme) + 1
    masse = np.array([float(w.double().sum()) for _, w in windows])
    moment = np.array([float((w.double() * lineaire[box]).sum()) for box, w in windows]) / masse
    for nom, v in dict(debut=debut, fin=fin, masse=masse, moment=moment).items():
        g.create_dataset(nom, data=v)


def fonction(sortie):
    rng = np.random.default_rng(83)
    dims, espacement = (40, 36, 24), [3.0, 3.0, 5.0]
    x = np.stack(np.meshgrid(*[np.linspace(-1, 1, n) for n in dims], indexing="ij"))
    r2 = (x[0] / 0.8) ** 2 + (x[1] / 0.7) ** 2 + (x[2] / 0.75) ** 2
    masque = r2 < 1.0
    tissu = 0.5 + 0.3 * np.sin(3 * x[0]) * np.cos(2 * x[1]) + 0.2 * (np.sqrt(np.maximum(r2, 0)) < 0.5)
    a = np.where(masque, tissu, 0.02) + 0.03 * rng.standard_normal(dims)
    decale = np.roll(tissu, 2, axis=0)
    b = np.where(masque, 1.2 - decale ** 2, 0.05) + 0.04 * rng.standard_normal(dims)
    a, b, m = torch.tensor(np.abs(a)), torch.tensor(np.abs(b)), torch.tensor(masque)
    with h5py.File(sortie, "w") as f:
        for nom, v in dict(a=a.numpy(), b=b.numpy(), masque=masque.astype(np.uint8),
                           espacement_mm=np.asarray(espacement)).items():
            f.create_dataset(nom, data=v)
        for i, (sigma, classes, masse) in enumerate(REGLAGES_FONCTION):
            g = f.create_group(f"reglage_{i}")
            g.attrs["sigma_mm"], g.attrs["classes"], g.attrs["masse_min"] = sigma, classes, masse
            ranges = (bornes(a, m), bornes(b, m))
            g.create_dataset("bornes", data=np.array(ranges))
            robin = utils.gaussian_windows(m, espacement, sigma, min_mass=masse)
            w64 = fenetres_f64(m, espacement, sigma, masse)
            assert [w[0] for w in w64] == [w[0] for w in robin]
            ecrire_fenetres(g.create_group("fenetres"), w64, dims)
            a64, b64 = a.clone().requires_grad_(), b.clone().requires_grad_()
            mi = utils.local_mutual_information(a64, b64, ranges, w64, classes)
            ga, gb = torch.autograd.grad(mi, [a64, b64])
            g.create_dataset("valeur", data=mi.item())
            g.create_dataset("grad_a", data=ga.numpy())
            g.create_dataset("grad_b", data=gb.numpy())
            # Robin tel quel en float32
            a32, b32 = a.float().requires_grad_(), b.float().requires_grad_()
            mi32 = utils.local_mutual_information(a32, b32, (bornes(a.float(), m), bornes(b.float(), m)), robin, classes)
            ga32, gb32 = torch.autograd.grad(mi32, [a32, b32])
            e = g.create_group("ecart_pytorch_f32")
            e.create_dataset("valeur", data=abs(mi32.item() - mi.item()) / abs(mi.item()))
            e.create_dataset("grad_a", data=ecart(ga32, ga))
            e.create_dataset("grad_b", data=ecart(gb32, gb))
            print(f"σ {sigma:>4} mm, {classes} classes, masse {masse:>6} : {len(robin)} fenêtres, IM {mi.item():.12f}, "
                  f"écart f32 {e['valeur'][()]:.1e} {e['grad_a'][()]:.1e} {e['grad_b'][()]:.1e}")


def terme(entree, sortie):
    with h5py.File(entree) as f:
        k_reg, k_inv = torch.tensor(f["k_reg"][()]), torch.tensor(f["k_inv"][()])
        temps, espacement = f["temps"][()], [float(v) for v in f["espacement_mm"][()]]
        b0 = torch.tensor(f["b0"][()])
    dims = tuple(k_reg.shape)
    t = torch.tensor(np.broadcast_to(np.asarray(temps)[:, None, None], dims).copy())
    echelle = float(torch.maximum(utils.ifft(k_reg, normalize=True).abs().max(),
                                  utils.ifft(k_inv, normalize=True).abs().max()))
    kr, ki = k_reg / echelle, k_inv / echelle
    support = utils.object_support_mask(k_reg, k_inv)

    def calcul(kr, ki, t, b0, ranges, windows, classes):
        b = b0.clone().requires_grad_()
        c_reg, c_inv = losses.correct_pair(kr, ki, t, b)
        v = losses.pair_mi_loss(c_reg, c_inv, ranges, windows, classes) if windows is not None else \
            losses.pair_lncc_loss(c_reg, c_inv, [utils_lncc_sigma / h for h in espacement])
        (g,) = torch.autograd.grad(v, [b])
        return v, g

    utils_lncc_sigma = 4.0
    with h5py.File(sortie, "w") as f:
        f.create_dataset("echelle", data=echelle)
        f.create_dataset("masque_support", data=support.numpy().astype(np.uint8))
        v, g = calcul(kr, ki, t, b0, None, None, None)
        v32, g32 = calcul(kr.to(torch.complex64), ki.to(torch.complex64), t.float(), b0.float(), None, None, None)
        c = f.create_group("lncc")
        c.create_dataset("valeur", data=v.item())
        c.create_dataset("grad_b0", data=g.numpy())
        c.create_dataset("ecart_pytorch_f32/valeur", data=abs(v32.item() - v.item()) / abs(v.item()))
        c.create_dataset("ecart_pytorch_f32/grad_b0", data=ecart(g32, g))
        print(f"LNCC (contrôle) {v.item():+.12f}")
        for i, (sigma, classes, masse) in enumerate(REGLAGES_TERME):
            g_ = f.create_group(f"reglage_{i}")
            g_.attrs["sigma_mm"], g_.attrs["classes"], g_.attrs["masse_min"] = sigma, classes, masse
            ranges = (utils.intensity_range(kr, support), utils.intensity_range(ki, support))
            g_.create_dataset("bornes", data=np.array(ranges))
            robin = utils.gaussian_windows(support, espacement, sigma, min_mass=masse)
            w64 = fenetres_f64(support, espacement, sigma, masse)
            assert [w[0] for w in w64] == [w[0] for w in robin]
            ecrire_fenetres(g_.create_group("fenetres"), w64, dims)
            v, g = calcul(kr, ki, t, b0, ranges, w64, classes)
            k32 = (kr.to(torch.complex64), ki.to(torch.complex64))
            r32 = (utils.intensity_range(k32[0], support), utils.intensity_range(k32[1], support))
            v32, g32 = calcul(*k32, t.float(), b0.float(), r32, robin, classes)
            g_.create_dataset("valeur", data=v.item())
            g_.create_dataset("grad_b0", data=g.numpy())
            g_.create_dataset("ecart_pytorch_f32/valeur", data=abs(v32.item() - v.item()) / abs(v.item()))
            g_.create_dataset("ecart_pytorch_f32/grad_b0", data=ecart(g32, g))
            print(f"IM σ {sigma} mm, {classes} classes : {len(robin)} fenêtres, terme {v.item():+.12f}, "
                  f"écart f32 {g_['ecart_pytorch_f32/valeur'][()]:.1e} {g_['ecart_pytorch_f32/grad_b0'][()]:.1e}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "fonction":
        fonction(sys.argv[2])
    elif sys.argv[1] == "terme":
        terme(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
