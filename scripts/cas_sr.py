"""Cas de test de l'étape 2 de medoxide-ulf (super-résolution multi-plans, docs/ULF.md, critères G2 à G4), en HDF5
lisible par Rust, à partir de la référence de P1 (fmi @ 904827d, `p1_etape2.py` → `mo_sr1mm.py`).

    cd <fmi @ 904827d>/notebooks/francois/super_resolution
    MO_SUBJECT=<sujet> PYTHONPATH=.:..:../../../src python <medoxide>/scripts/cas_sr.py \
        --p1 <dossier p1 de l'étape 1> --recalage <registration_*.pt> --a-priori <poids DRUNet .pt> --sortie <cas.h5>

Reconstruit les trois plans comme `p1_etape2.py` (B0 et image de l'étape 1 de P1, finest32) et `mo_sr1mm.main` avec
les options de la référence (trois plans, grille étendue à 320 du côté inférieur, profil du récepteur, poids de zone à
plancher 0,1, a priori appris), dans le même ordre de tirages aléatoires (graine 0 : σ_hr en dépend). Sur GPU s'il y en
a un, comme la référence. Tout est écrit en float32 / complex64 (h5py : complexes en (r, i)).

Contenu :
- attributs : `sigma_ref`, `sigma_hr`, `rapport_hr`, `sigma_y`, `ext`, `plancher`, `lam`, `sigma_debut`, `sigma_fin`,
  `n_iter`, `n_cg`, `phase_mm` ;
- `plans/<p>/` (p = yz, xy, zx) : entrées `k_reg`, `k_inv` (fenêtrés, comme `ctx.k_reg`), `temps` (115), `acq`
  (masque × fenêtre, BR), `b0_br`, `b0_hr` (interpolé à 1 mm), `u_br` (|u| de l'étape 1), `profil_bruit`
  (`nm.profile`), `profil_lecture` (230, normalisé ; avec le miroir de inv, M1 : profil de reg, et
  `profil_lecture_inv` celui de inv), attributs `sigma`, `poids` (w_p), `axe_repli` (−1 : aucun) ;
  recalage `m` (3 × 3), `t` (3), `warp` (coefficients, absent sans déformation) ; poids de zone `w_zone` (BR) ;
  sensibilités initiales `e_reg`, `e_inv` (230³) ; vecteurs de test : `r_direct` = R_p(`u_test`),
  `r_adjoint` = R_pᵀ(`v_test`), `a_direct_reg|inv` = A_{p,a}(`r_direct`), `a_adjoint` = A_pᴴ(`y_test_reg`,
  `y_test_inv`) (somme des deux acquisitions), `k_test_reg|inv` = K_p appliqué à `y_test_*` ;
- `u_test` (grille de référence étendue), `v_test` (230³), `y_test_*` (BR) : vecteurs aléatoires (graine 1) ;
- `init` : initialisation (moyenne des R_p⁻¹ du zéro-remplissage), `masque` (support selon x) ;
- `hqs_0/` : première itération HQS : `gains` (gain global de chaque plan, ordre yz, xy, zx), `e_reg_<p>`,
  `e_inv_<p>` (sensibilités après mise à jour, profil compris), `second_membre` (masque · Aᴴ K y), attributs
  `sigma_k`, `alpha` ; `normal_test` = masque · AᴴKA(masque · `u_test`) ; `u_cg` (sortie du gradient conjugué),
  `z` (débruitage 2,5D de max(u_cg, 0) à σ_k) ;
- `drunet/` : un lot de 8 coupes de l'axe 0 de max(u_cg, 0) normalisé (`entree`, complété à un multiple de 8),
  attribut `sigma` ; sorties `sortie_a_priori` (poids affinés) et `sortie_gris` (poids gris de deepinv).
"""

import argparse
import math
import os
from pathlib import Path

import h5py
import numpy as np
import torch

import mo_data
import mo_sr1mm
import pnp_joint
from mo_operators import MultiPlaneOperator
from sr1mm_methods import m0_zero_fill_1mm
from sr1mm_operators import upsample_to_1mm
from sr1mm_prior import PAD, build_model, learned_prior
from sr1mm_sim import sigma_hr_ratio
from sr_common import RESULTS, dj, utils_denoise

PLANS = ("yz", "xy", "zx")
EXT, PLANCHER = 320, 0.1


def np32(x):
    x = x.detach().cpu()
    return (x.to(torch.complex64) if x.is_complex() else x.float()).numpy()


def profils_lecture(pl):
    """Profils de lecture (reg, inv) d'un plan : fmi @ 904827d n'en a qu'un, commun aux deux ; avec le correctif du
    miroir de inv (M1, fmi `ae6d2e7`), un par acquisition (`readout_profiles`)."""
    return getattr(pl, "readout_profiles", None) or (pl.readout_profile, pl.readout_profile)


def installer_etape1(p1):
    """Comme p1_etape2.py : B0 et image de l'étape 1 de P1 à la place de denoise_joint.run_pipeline."""
    etape1 = {}
    for plan in PLANS:
        o = np.load(Path(p1) / "stage1" / mo_data.SUBJECT / plan / "outputs.npz")
        i = np.load(Path(p1) / "stage1" / mo_data.SUBJECT / plan / "inputs.npz")
        b0, u = torch.tensor(o["b0_hz"]), torch.tensor(o["u"])
        d = RESULTS / "b0_sensitivity" / plan
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"b0": b0, "u": u, "seconds": None, "cfg": {"finest": 32}, "source": "P1"}, d / "finest32_s0.pt")
        etape1[plan] = {"b0": b0.double(), "u": u.to(torch.complex128), "b0_inr": torch.tensor(i["b0_warm_start"])}
    run_pipeline0 = dj.run_pipeline

    def run_pipeline(ctx, k_reg, k_inv, position, *a, **kw):
        if position == "none" and ctx.obj in etape1:
            return {k: v.to(k_reg.device) for k, v in etape1[ctx.obj].items()}
        return run_pipeline0(ctx, k_reg, k_inv, position, *a, **kw)

    dj.run_pipeline = run_pipeline
    mo_sr1mm.B0_FROM = "finest32"


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--p1", required=True)
    p.add_argument("--recalage", required=True)
    p.add_argument("--a-priori", required=True)
    p.add_argument("--sortie", required=True)
    args = p.parse_args()
    installer_etape1(args.p1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # même ordre que mo_sr1mm.main : graine, a priori, plans, poids, rapport σ_hr
    torch.manual_seed(0)
    reg = torch.load(args.recalage, weights_only=False)
    prior = learned_prior(device, args.a_priori)
    planes = mo_sr1mm.make_planes(list(PLANS), device, reg, EXT)
    for pl in planes.values():
        pl.use_profile = True
        pl.acq_used = mo_sr1mm.ACQ_WEIGHTS["both"]
    sigma_ref = planes["yz"].sigma
    for pl in planes.values():
        pl.weight = sigma_ref / pl.sigma
    ratio = sigma_hr_ratio(planes["yz"].nm)
    sel = [planes[n] for n in PLANS]
    init = sum(pl.resampler.to_ref(m0_zero_fill_1mm(mo_sr1mm.init_lr(pl, "both")).float()) for pl in sel) / len(sel)
    sigma_hr = sigma_ref / math.sqrt(2) * ratio / math.sqrt(len(sel))
    mask = mo_sr1mm.support_mask(init.shape, "inferior", device)
    kweights = {pl.name: mo_sr1mm.data_weight(pl, PLANCHER, device) for pl in sel}
    sigma_y = sigma_ref / sel[0].acq.square().mean().sqrt().item()

    gen = torch.Generator(device="cpu").manual_seed(1)
    u_test = torch.randn(init.shape, generator=gen).to(device)
    v_test = torch.randn((230, 230, 230), generator=gen).to(device)
    shape_br = sel[0].y[0].shape
    y_test = tuple(torch.complex(torch.randn(shape_br, generator=gen), torch.randn(shape_br, generator=gen))
                   .to(device).to(torch.complex64) for _ in range(2))

    Path(args.sortie).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.sortie, "w") as f:
        f.attrs.update({"sigma_ref": sigma_ref, "sigma_hr": sigma_hr, "rapport_hr": ratio, "sigma_y": sigma_y,
                        "ext": EXT, "plancher": PLANCHER, "lam": mo_sr1mm.LAM, "sigma_debut": mo_sr1mm.SIGMA_START,
                        "sigma_fin": mo_sr1mm.SIGMA_END, "n_iter": mo_sr1mm.N_ITER, "n_cg": mo_sr1mm.CG_ITER,
                        "phase_mm": mo_sr1mm.PHASE_MM})
        for nom, v in (("u_test", u_test), ("v_test", v_test), ("y_test_reg", y_test[0]), ("y_test_inv", y_test[1]),
                       ("init", init), ("masque", mask)):
            f.create_dataset(nom, data=np32(v))
        for pl in sel:
            g = f.create_group(f"plans/{pl.name}")
            r = pl.resampler
            g.attrs.update({"sigma": pl.sigma, "poids": pl.weight,
                            "axe_repli": -1 if r.fold_axis is None else r.fold_axis})
            entrees = {"k_reg": pl.y[0], "k_inv": pl.y[1], "temps": pl.ctx.time_array[:, 0, 0], "acq": pl.acq,
                       "b0_br": pl.b0_lr, "b0_hr": upsample_to_1mm(pl.b0_lr), "u_br": pl.u_lr.abs(),
                       "profil_bruit": pl.nm.profile, "profil_lecture": profils_lecture(pl)[0].flatten(),
                       "m": r.m, "t": r.t, "w_zone": pl.weight_map, "e_reg": pl.op.e[0], "e_inv": pl.op.e[1]}
            if hasattr(pl, "readout_profiles"):  # fmi avec le miroir de inv (M1) : un profil par acquisition
                entrees["profil_lecture_inv"] = pl.readout_profiles[1].flatten()
            if "warp" in reg[pl.name]:
                entrees["warp"] = torch.tensor(reg[pl.name]["warp"])
            for nom, v in entrees.items():
                g.create_dataset(nom, data=np32(v))
            ru = r.forward(u_test)
            a = pl.op.forward(ru)
            k = kweights[pl.name]
            tests = {"r_direct": ru, "r_adjoint": r.adjoint(v_test), "a_direct_reg": a[0], "a_direct_inv": a[1],
                     "a_adjoint": pl.op.adjoint(*y_test), "k_test_reg": k(y_test[0]), "k_test_inv": k(y_test[1])}
            for nom, v in tests.items():
                g.create_dataset(nom, data=np32(v))
            print(f"{pl.name} : entrées et vecteurs de test écrits", flush=True)

        # première itération de mo_sr1mm.pnp_multi
        h = f.create_group("hqs_0")
        mop = MultiPlaneOperator({pl.name: (pl.op, pl.resampler, pl.weight) for pl in sel}, kweights,
                                 {pl.name: pl.acq_used for pl in sel})
        z = init.float() * mask
        gains = mo_sr1mm.update_sensitivities(sel, z, True)
        rhs = mask * mop.adjoint({pl.name: pl.y for pl in sel})
        sigma_k = sigma_hr * mo_sr1mm.SIGMA_END * (mo_sr1mm.SIGMA_START / mo_sr1mm.SIGMA_END)
        alpha = mo_sr1mm.LAM * (sigma_y / sigma_k) ** 2
        u = pnp_joint.conjugate_gradient(lambda v: mask * mop.normal(mask * v) + alpha * v, rhs + alpha * z, z,
                                         mo_sr1mm.CG_ITER)
        zk = utils_denoise.denoise_volume(u.clamp(min=0), sigma_k, prior, mo_sr1mm.PRIOR_AXES).float()
        h.attrs.update({"sigma_k": sigma_k, "alpha": alpha})
        h.create_dataset("gains", data=np.array(gains, dtype=np.float32))
        for pl in sel:
            h.create_dataset(f"e_reg_{pl.name}", data=np32(pl.op.e[0]))
            h.create_dataset(f"e_inv_{pl.name}", data=np32(pl.op.e[1]))
        for nom, v in (("second_membre", rhs), ("normal_test", mask * mop.normal(mask * u_test)), ("u_cg", u),
                       ("z", zk)):
            h.create_dataset(nom, data=np32(v))
        print(f"première itération HQS : σ_k {sigma_k:.4g}, α {alpha:.4g}, gains {gains}", flush=True)

        # DRUNet seul, sur un lot de coupes (normalisation de utils_denoise._denoise_slices)
        x = u.clamp(min=0)
        q = x.abs().max().item()
        lot = (x / q).float()[100:108].unsqueeze(1)
        lot = torch.nn.functional.pad(lot, (0, -lot.shape[-1] % PAD, 0, -lot.shape[-2] % PAD), mode="reflect")
        s = sigma_k / q
        gris = build_model(device).eval()
        d = f.create_group("drunet")
        d.attrs["sigma"] = s
        d.create_dataset("entree", data=np32(lot))
        d.create_dataset("sortie_a_priori", data=np32(prior.fn(lot, s)))
        d.create_dataset("sortie_gris", data=np32(gris(lot, s)))
    print("écrit :", args.sortie, f"({os.path.getsize(args.sortie) / 1e9:.2f} Go)", flush=True)


if __name__ == "__main__":
    main()
