"""Agrégat de la matrice croisée F5.2.1 (docs/ROADMAP.md) après la campagne de Q3 (`f52_campagne.py`) : lignes medoxide, graines.

Ne recalcule aucune reconstruction ni segmentation : lit les poses et les volumes déjà écrits.

- **Q2** (concordance aux intersections, ne dépend que des poses, donc de la ligne) pour chaque ligne et chaque graine, sur les
  mêmes coupes pour toutes les lignes complètes (intersection des coupes présentes), NiftyMIC (ligne partielle) sur ses coupes de
  cette intersection. Lignes : `entete` ; `s2s_g<n>` et `s2v_g<n>` (medoxide aux défauts, `f52/medoxide_<m>_tous_g<n>/poses.tsv`) ;
  `nesvor_g<n>` (NeSVoR, graines 1 à 3 sur la machine de la campagne, `f52/nesvor_tous_g<n>/poses_nesvor.tsv`) ; `gsvr` (passe 1,
  `f52/gsvr_passe1/poses_gsvr.tsv`, poses telles que converties par `run_gsvr.py`) ; `svrtk`, `niftymic`
  et `nesvor_ancien` (poses calées des cases « × medoxide » de `f52_matrice.py`, dans `--banc`).
- **Déterminisme de SVRTK, de NiftyMIC et de GSVR** : deux passages complets (`f52/<outil>_passe1`, `_passe2`) comparés au bit
  (transformations par coupe et volume), et pour SVRTK au passage `--debug` antérieur. Ligne `niftymic_campagne` : poses du
  passage 1 de NiftyMIC (calées par `f52_q3q4.py croiser`).
- **Netteté S brute** (gradient moyen normalisé, comme `f52_matrice.py` ; pas à lissage égal) des volumes propres de chaque ligne.
- **Netteté S, parts** (descriptif) : mouvement = S(poses X, reconstr. medoxide) − S(medoxide, moyenne des graines) ; reconstruction =
  S(volume propre de X) − S(poses X, reconstr. medoxide), d'après `matrice.tsv` de `f52_matrice.py` ; `<sortie>/nettete_parts.tsv`.
- **Part « mouvement » de Q2** pour chaque concurrent X face à medoxide m (s2s, s2v) : Q2(poses X) − Q2(poses m), avec la moyenne
  des graines quand la ligne en a. Lecture pré-déclarée de F5.2.1 : part « nette » si sa médiane sur les sujets dépasse l'étendue
  entre graines de la ligne medoxide (ici l'étendue de Q2 entre graines, médiane sur les sujets ; le M1 de Dice demande Q3) et si
  son signe est le même sur au moins 4 sujets sur 6. Descriptif : moyenne, intervalle bootstrap à 95 % (10 000 tirages, graine 0),
  Wilcoxon apparié, correction de Holm sur la famille des comparaisons (par mesure). Une ligne partielle (NiftyMIC) est comparée aux lignes
  medoxide mesurées sur ses propres coupes.

Aucun identifiant de sujet dans le code. Sorties : `<sortie>/q2_lignes.tsv`, `<sortie>/q2_parts.tsv`, `<sortie>/determinisme.tsv`.

Usage : python scripts/f52_agregat.py --racine data/svr/jeu_reel_tru_haste --resultats data/svr/results --banc data/svr/banc/f52 \\
            --sortie data/svr/banc/f52/agregat --sujets sub-A sub-B …
"""

import argparse
import csv
import filecmp
import glob
import os
import sys

import nibabel as nib
import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f52_matrice import lire_calees, nettete, stacks_du_sujet  # noqa: E402
from intersection_consistency import Jeu, concordance, lire_poses  # noqa: E402

GRAINES = (1, 2, 3)
PARTIELLES = ("niftymic", "niftymic_campagne")


def lignes_du_sujet(f52, banc):
    """{ligne: (poses {(stack, coupe): M}, volume propre ou None)}."""
    lignes = {}
    for m in ("s2s", "s2v"):
        for g in GRAINES:
            d = f"{f52}/medoxide_{m}_tous_g{g}"
            if os.path.exists(f"{d}/poses.tsv"):
                lignes[f"{m}_g{g}"] = (f"{d}/poses.tsv", "noms", f"{d}/volume.nii.gz")
    for g in GRAINES:
        d = f"{f52}/nesvor_tous_g{g}"
        if os.path.exists(f"{d}/poses_nesvor.tsv"):
            lignes[f"nesvor_g{g}"] = (f"{d}/poses_nesvor.tsv", "indices", f"{d}/nesvor.nii.gz")
    if os.path.exists(f"{f52}/gsvr_passe1/poses_gsvr.tsv"):
        lignes["gsvr"] = (f"{f52}/gsvr_passe1/poses_gsvr.tsv", "noms", f"{f52}/gsvr_passe1/gsvr.nii.gz")
    for nom, case in (("svrtk", "svrtk"), ("niftymic", "niftymic"), ("nesvor_ancien", "nesvor"), ("niftymic_campagne", "niftymic_campagne")):
        f = f"{banc}/{case}__medoxide/poses_calees.tsv"
        if os.path.exists(f):
            propre = {"svrtk": f"{f52}/svrtk_passe1/svrtk.nii.gz", "niftymic_campagne": f"{f52}/niftymic_passe1/srr.nii.gz"}.get(nom)
            lignes[nom] = (f, "noms", propre)
    return lignes


def determinisme(f52, ancien, outil="svrtk"):
    """(transformations identiques passe1/passe2, volume identique, transformations identiques à l'ancien passage, nombre de
    fichiers de transformation) ; SVRTK : `transformation*.dof`, NiftyMIC : `motion_correction/*.tfm`, GSVR : `poses_gsvr.tsv`."""
    p1, p2 = f"{f52}/{outil}_passe1", f"{f52}/{outil}_passe2"
    motif, volume = {"svrtk": ("transformation*.dof", "svrtk.nii.gz"), "niftymic": ("motion_correction/*.tfm", "srr.nii.gz"),
                     "gsvr": ("poses_gsvr.tsv", "gsvr.nii.gz")}[outil]
    if not (os.path.exists(f"{p1}/{volume}") and os.path.exists(f"{p2}/{volume}")):
        return None
    dofs = sorted(os.path.relpath(f, p1) for f in glob.glob(f"{p1}/{motif}"))
    meme = len(dofs) > 0 and all(os.path.exists(f"{p2}/{d}") and filecmp.cmp(f"{p1}/{d}", f"{p2}/{d}", shallow=False) for d in dofs)
    meme = meme and len(glob.glob(f"{p2}/{motif}")) == len(dofs)
    v1 = np.asarray(nib.load(f"{p1}/{volume}").dataobj)
    v2 = np.asarray(nib.load(f"{p2}/{volume}").dataobj)
    vol = v1.shape == v2.shape and bool(np.array_equal(v1, v2))
    anc = None
    if os.path.isdir(ancien):
        anc = all(os.path.exists(f"{ancien}/{d}") and filecmp.cmp(f"{p1}/{d}", f"{ancien}/{d}", shallow=False) for d in dofs)
    ecart = float(np.max(np.abs(v1.astype(np.float64) - v2.astype(np.float64)))) if v1.shape == v2.shape else float("nan")
    return {"dof_identiques": int(meme), "volume_identique": int(vol), "ecart_max_volume": ecart,
            "dof_identiques_ancien": "n/a" if anc is None else int(anc), "dof": len(dofs)}


def holm(p):
    ordre = np.argsort(p)
    m, ajuste, courant = len(p), np.empty(len(p)), 0.0
    for rang, i in enumerate(ordre):
        courant = max(courant, min(1.0, (m - rang) * p[i]))
        ajuste[i] = courant
    return ajuste


def bootstrap(x, n=10000):
    rng = np.random.default_rng(0)
    moy = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(moy, 2.5)), float(np.percentile(moy, 97.5))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--racine", required=True)
    parser.add_argument("--resultats", required=True)
    parser.add_argument("--banc", required=True)
    parser.add_argument("--sortie", required=True)
    parser.add_argument("--sujets", nargs="+", required=True)
    args = parser.parse_args()
    os.makedirs(args.sortie, exist_ok=True)
    rangs, det = [], []
    for sujet in args.sujets:
        stacks, masques = stacks_du_sujet(args.racine, sujet)
        f52 = f"{args.resultats}/{sujet}/f52"
        lignes = lignes_du_sujet(f52, f"{args.banc}/{sujet}")
        poses = {}
        for nom, (f, style, _) in lignes.items():
            poses[nom] = lire_calees(f, stacks) if style == "noms" else lire_poses(f)
        completes = [set(p) for nom, p in poses.items() if nom not in PARTIELLES]
        communes = sorted(set.intersection(*completes))
        poses["entete"] = {k: np.eye(4) for k in communes}
        jeu = Jeu(stacks, masques)
        print(f"{sujet} : {len(communes)} coupes communes, lignes {', '.join(poses)}", flush=True)
        for nom, p in poses.items():
            coupes = [k for k in communes if k in p]
            toutes, sans0 = concordance(jeu, p, coupes), concordance(jeu, p, coupes, hors_stack=0)
            propre = lignes.get(nom, (None, None, None))[2]
            s = nettete(propre) if propre and os.path.exists(propre) else float("nan")
            r = {"sujet": sujet, "ligne": nom, "q2_toutes": float(toutes.mean()) if len(toutes) else float("nan"),
                 "q2_sans_stack0": float(sans0.mean()) if len(sans0) else float("nan"), "coupes": len(coupes), "nettete_propre": s}
            rangs.append(r)
            print(f"  {nom:14} Q2 {r['q2_toutes']:.4f} (sans stack 0 {r['q2_sans_stack0']:.4f}), {len(coupes)} coupes, S {s:.4f}", flush=True)
        # lignes medoxide sur les coupes de chaque ligne partielle : la part « mouvement » d'une ligne partielle se mesure à coupes égales
        for partielle in PARTIELLES:
            if partielle not in poses:
                continue
            coupes = [k for k in communes if k in poses[partielle]]
            for nom in [n for n in poses if n.startswith(("s2s_", "s2v_"))]:
                toutes = concordance(jeu, poses[nom], coupes)
                sans0 = concordance(jeu, poses[nom], coupes, hors_stack=0)
                rangs.append({"sujet": sujet, "ligne": f"{nom}@{partielle}", "q2_toutes": float(toutes.mean()) if len(toutes) else float("nan"),
                              "q2_sans_stack0": float(sans0.mean()) if len(sans0) else float("nan"), "coupes": len(coupes),
                              "nettete_propre": float("nan")})
        for outil, ancien in (("svrtk", f"{args.resultats}/{sujet}/svrtk_debug"), ("niftymic", ""), ("gsvr", "")):
            d = determinisme(f52, ancien, outil)
            if d:
                det.append({"sujet": sujet, "outil": outil, **d})
                print(f"  {outil} : {d}", flush=True)

    def ecrire(nom, champs, lignes):
        with open(f"{args.sortie}/{nom}", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=champs, delimiter="\t", extrasaction="ignore")
            w.writeheader()
            for r in lignes:
                w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    ecrire("q2_lignes.tsv", ["sujet", "ligne", "q2_toutes", "q2_sans_stack0", "coupes", "nettete_propre"], rangs)
    ecrire("determinisme.tsv", ["sujet", "outil", "dof", "dof_identiques", "volume_identique", "ecart_max_volume", "dof_identiques_ancien"], det)

    # parts « mouvement » de Q2
    q = {(r["sujet"], r["ligne"]): r for r in rangs}
    parts = []
    for mesure in ("q2_toutes", "q2_sans_stack0"):
        def val(sujet, famille, sur=""):
            if famille in ("s2s", "s2v", "nesvor"):
                v = [q[(sujet, f"{famille}_g{g}{sur}")][mesure] for g in GRAINES if (sujet, f"{famille}_g{g}{sur}") in q]
                return (float(np.mean(v)), float(np.max(v) - np.min(v))) if v else (float("nan"), float("nan"))
            return (q[(sujet, famille)][mesure], 0.0) if (sujet, famille) in q else (float("nan"), float("nan"))

        bloc = []
        for m in ("s2s", "s2v"):
            for x in ("svrtk", "nesvor", "niftymic", "niftymic_campagne", "gsvr"):
                delta, etendue = [], []
                for sujet in args.sujets:
                    vx, vm = val(sujet, x)[0], val(sujet, m, f"@{x}" if x in PARTIELLES else "")
                    if np.isfinite(vx) and np.isfinite(vm[0]):
                        delta.append(vx - vm[0])
                        etendue.append(vm[1])
                delta = np.array(delta)
                if not len(delta):
                    continue
                med, et = float(np.median(delta)), float(np.median(etendue))
                signe = int(max((delta > 0).sum(), (delta < 0).sum()))
                ic = bootstrap(delta)
                p = float(wilcoxon(delta).pvalue) if len(delta) >= 2 and np.any(delta != 0) else float("nan")
                bloc.append({"mesure": mesure, "concurrent": x, "medoxide": m, "sujets": len(delta), "mediane": med,
                             "moyenne": float(delta.mean()), "ic95_bas": ic[0], "ic95_haut": ic[1], "etendue_graines": et,
                             "meme_signe": signe, "nette": int(abs(med) > et and signe >= 4), "p_wilcoxon": p,
                             "detail": " ".join(f"{d:+.3f}" for d in delta)})
        ps = np.array([b["p_wilcoxon"] for b in bloc])
        for b, ph in zip(bloc, holm(np.nan_to_num(ps, nan=1.0))):
            b["p_holm"] = float(ph)
        parts += bloc
    ecrire("q2_parts.tsv", ["mesure", "concurrent", "medoxide", "sujets", "mediane", "moyenne", "ic95_bas", "ic95_haut",
                            "etendue_graines", "meme_signe", "nette", "p_wilcoxon", "p_holm", "detail"], parts)
    for b in parts:
        print(f"{b['mesure']:15} {b['concurrent']:9} − {b['medoxide']} : médiane {b['mediane']:+.3f} (étendue graines {b['etendue_graines']:.3f}), "
              f"même signe {b['meme_signe']}/{b['sujets']}, nette {b['nette']}, IC [{b['ic95_bas']:+.3f}, {b['ic95_haut']:+.3f}], "
              f"p Holm {b['p_holm']:.3f} ; {b['detail']}")

    # netteté S brute (non décisive, pas à lissage égal) : parts « mouvement » et « reconstruction » pour SVRTK et NeSVoR
    matrice = f"{args.banc}/matrice.tsv"
    if os.path.exists(matrice):
        croisee = {(r["sujet"], r["poses"], r["reconstruction"]): float(r["nettete"]) for r in csv.DictReader(open(matrice), delimiter="\t")}
        sorties = []
        for x in ("svrtk", "nesvor", "gsvr"):
            propre = {"svrtk": "svrtk", "nesvor": "nesvor_g1", "gsvr": "gsvr"}[x]
            for m in ("s2s", "s2v"):
                mouv, recon = [], []
                for sujet in args.sujets:
                    sm = [q[(sujet, f"{m}_g{g}")]["nettete_propre"] for g in GRAINES if (sujet, f"{m}_g{g}") in q]
                    sxm, sxx = croisee.get((sujet, x, "medoxide"), float("nan")), q.get((sujet, propre), {}).get("nettete_propre", float("nan"))
                    mouv.append(sxm - float(np.mean(sm)))
                    recon.append(sxx - sxm)
                for part, d in (("mouvement", np.array(mouv)), ("reconstruction", np.array(recon))):
                    if part == "reconstruction" and m == "s2v":
                        continue  # ne dépend pas de la ligne medoxide
                    sorties.append({"concurrent": x, "medoxide": m if part == "mouvement" else "-", "part": part,
                                    "mediane": float(np.median(d)), "meme_signe": int(max((d > 0).sum(), (d < 0).sum())),
                                    "detail": " ".join(f"{v:+.4f}" for v in d)})
        ecrire("nettete_parts.tsv", ["concurrent", "medoxide", "part", "mediane", "meme_signe", "detail"], sorties)
        for b in sorties:
            print(f"S {b['part']:14} {b['concurrent']:7} {b['medoxide']} : médiane {b['mediane']:+.4f}, même signe {b['meme_signe']}/6 ; {b['detail']}")


if __name__ == "__main__":
    main()
