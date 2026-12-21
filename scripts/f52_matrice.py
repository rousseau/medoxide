"""Matrice croisée « estimation du mouvement × reconstruction » de F5.2.1 (docs/ROADMAP.md), colonne « reconstruction de medoxide ».

Pour chaque sujet et chaque ligne (jeu de poses) dont les poses existent, reconstruit le volume aux poses figées
(`medx svr recon --poses-externes … --format …`, défauts de medoxide) dans `<sortie>/<sujet>/<poses>__medoxide/` :
`volume.nii.gz`, `poses_calees.tsv` (poses calées sur l'en-tête), `recon.log` (couverture, calage). Puis mesure :

- Q2, concordance aux intersections (`intersection_consistency.concordance`, comme `analyse_concordance_sujets.py`), sur toutes
  les paires et sur les paires sans le stack 0 ; elle ne dépend que des poses (donc de la ligne), mesurée sur les poses telles
  que lues (le calage global ne la change pas) ; une ligne partielle (NiftyMIC) est mesurée sur ses coupes ;
- la netteté S (gradient moyen normalisé, comme `evaluation_analyse.py`) du volume de chaque case, et celle du volume propre de
  l'outil (case « poses de X, reconstruction de X », reprise sans recalcul) ;
- la couverture et le critère « évaluable » (au moins 50 % des coupes à masque et 2 stacks).

Q3 (Dice BOUNTI entre replis et entre graines) et Q4 (trous dans le cerveau segmenté) demandent les calculs de la campagne
(`f52_campagne.py`) et la segmentation : ils ne sont pas mesurés ici.

Lignes : `entete` (poses d'en-tête, plancher), `svrtk`, `niftymic`, `nesvor`, `gsvr`, et `s2s`, `s2v` si leurs poses sont données.
Sources (relatives au dossier du sujet dans `--resultats`) : `svrtk` = dossier `svrtk_debug` (lecteur SVRTK), `niftymic` =
`poses_niftymic.tsv` (fichiers bruts non gardés : lecteur TSV), `nesvor` = dossier `nesvor/coupes`, `gsvr` = `f52/gsvr_passe1/poses_gsvr.tsv` (`run_gsvr.py`, lecteur TSV), `s2s=` et `s2v=` : fichiers
TSV passés par `--medoxide s2s=poses_….tsv s2v=…`. Aucun identifiant de sujet dans le code : sujets passés en arguments ;
tableau agrégé `<sortie>/matrice.tsv`.

Usage : python scripts/f52_matrice.py --racine data/svr/jeu_reel_tru_haste --resultats data/svr/results --sortie data/svr/banc/f52 \\
            --sujets sub-A sub-B … [--medoxide s2s=poses_s2s_defaut.tsv] [--medx target/release/medx]
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time

import nibabel as nib
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from intersection_consistency import Jeu, concordance  # noqa: E402

PLANS = ["trufiax", "truficor", "trufisag"]


def stacks_du_sujet(racine, sujet):
    """Stacks TRUFI de la première session et leurs masques fetalbet : run 1 axial, coronal, sagittal, puis les autres runs."""
    ses = sorted(d for d in os.listdir(f"{racine}/{sujet}") if d.startswith("ses-"))[0]
    anat = f"{racine}/{sujet}/{ses}/anat"
    cles = []
    for f in os.listdir(anat):
        m = re.match(rf"{sujet}_{ses}_acq-({'|'.join(PLANS)})_run-(\d+)_T2w\.nii\.gz$", f)
        if m:
            run = int(m.group(2))
            cles.append((int(run != 1), run * 10 + PLANS.index(m.group(1)), f"{sujet}_{ses}_acq-{m.group(1)}_run-{run}"))
    cles.sort()
    stacks = [f"{anat}/{c[2]}_T2w.nii.gz" for c in cles]
    masques = [f"{racine}/derivatives/medx-fetalbet/{sujet}/{ses}/anat/{c[2]}_desc-brain_mask.nii.gz" for c in cles]
    return stacks, masques


def nettete(chemin):
    v = np.asarray(nib.load(chemin).dataobj, dtype=np.float64)
    tissu = v > 0.05 * np.percentile(v[v > 0], 99.5)
    interieur = binary_erosion(tissu, iterations=3)
    g = np.sqrt(sum(np.gradient(gaussian_filter(v, 1.0), axis=a) ** 2 for a in range(3)))
    return float(g[interieur].mean() / np.median(v[interieur]))


def lignes_du_sujet(dossier, medoxide):
    """{ligne: (format, source)} des poses présentes pour un sujet."""
    lignes = {"entete": ("entete", None)}
    if os.path.exists(f"{dossier}/svrtk_debug/transformation0.dof"):
        lignes["svrtk"] = ("svrtk", f"{dossier}/svrtk_debug")
    if os.path.exists(f"{dossier}/poses_niftymic.tsv"):
        lignes["niftymic"] = ("tsv", f"{dossier}/poses_niftymic.tsv")
    if os.path.exists(f"{dossier}/nesvor/coupes/0.nii.gz"):
        lignes["nesvor"] = ("nesvor", f"{dossier}/nesvor/coupes")
    if os.path.exists(f"{dossier}/f52/gsvr_passe1/poses_gsvr.tsv"):
        lignes["gsvr"] = ("tsv", f"{dossier}/f52/gsvr_passe1/poses_gsvr.tsv")
    for nom, fichier in medoxide.items():
        if os.path.exists(f"{dossier}/{fichier}"):
            lignes[nom] = ("tsv", f"{dossier}/{fichier}")
    return lignes


def poses_identite(stacks, chemin):
    """Fichier TSV de poses d'en-tête (identité) pour toutes les coupes : la ligne « en-tête » passe par le même chemin que les autres."""
    with open(chemin, "w") as f:
        for s, st in enumerate(stacks):
            for k in range(nib.load(st).shape[2]):
                f.write(f"{s}\t{k}\t" + "\t".join(repr(float(v)) for v in np.eye(4).flatten(order="F")) + "\n")


def reconstruire(medx, stacks, masques, fmt, source, case):
    """Reconstruit la case si son volume manque ; rend (couverture, évaluable, calage) lus dans le journal."""
    os.makedirs(case, exist_ok=True)
    volume, journal = f"{case}/volume.nii.gz", f"{case}/recon.log"
    if not os.path.exists(volume):
        if fmt == "entete":
            source, fmt = f"{case}/poses_entete.tsv", "tsv"
            poses_identite(stacks, source)
        debut = time.time()
        r = subprocess.run([medx, "svr", "recon", "--input", *stacks, "--mask", *masques, "--output", volume,
                            "--poses", f"{case}/poses_calees.tsv", "--poses-externes", source, "--format", fmt],
                           capture_output=True, text=True)
        open(journal, "w").write(r.stderr + r.stdout + f"\ndurée {time.time() - debut:.0f} s, code {r.returncode}\n")
        if r.returncode != 0:
            print(f"  échec ({case}) : {r.stderr[-400:]}")
            return None
    texte = open(journal).read()
    m = re.search(r"(\d+) des (\d+) coupes à masque, (\d+) stack\(s\) ; case ([^;]+?) ; calage sur l'en-tête : ([\d.]+)°, ([\d.]+) mm", texte)
    if not m:
        return None
    return {"coupes": int(m.group(1)), "coupes_masque": int(m.group(2)), "piles": int(m.group(3)),
            "evaluable": int(m.group(4).startswith("évaluable")), "calage_deg": float(m.group(5)), "calage_mm": float(m.group(6))}


def lire_calees(chemin, stacks):
    """Poses {(stack, coupe): M} d'un fichier écrit par `medx svr recon --poses` (pile désignée par son nom de fichier)."""
    noms = {os.path.basename(c).removesuffix(".nii.gz"): i for i, c in enumerate(stacks)}
    poses = {}
    for ligne in open(chemin):
        c = ligne.rstrip("\n").split("\t")
        if len(c) == 18 and c[0] != "stack":
            poses[(noms[c[0]], int(c[1]))] = np.array([float(v) for v in c[2:]]).reshape(4, 4, order="F")
    return poses


def q2(stacks, masques, sources, partielles=("niftymic",)):
    """{ligne: (moyenne toutes paires, moyenne sans le stack 0, coupes)} : mêmes coupes pour toutes les lignes complètes
    (intersection des coupes présentes), une ligne partielle sur ses coupes de cette intersection ; en-tête sur l'intersection."""
    jeu = Jeu(stacks, masques)
    poses = {nom: lire_calees(f, stacks) for nom, f in sources.items() if f}
    completes = [set(p) for nom, p in poses.items() if nom not in partielles]
    communes = sorted(set.intersection(*completes)) if completes else []
    poses["entete"] = {k: np.eye(4) for k in communes}
    sortie = {}
    for nom, p in poses.items():
        coupes = [k for k in communes if k in p]
        toutes, sans0 = concordance(jeu, p, coupes), concordance(jeu, p, coupes, hors_stack=0)
        sortie[nom] = (float(toutes.mean()) if len(toutes) else float("nan"), float(sans0.mean()) if len(sans0) else float("nan"), len(coupes))
    return sortie


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--racine", required=True)
    parser.add_argument("--resultats", required=True)
    parser.add_argument("--sortie", required=True)
    parser.add_argument("--sujets", nargs="+", required=True)
    parser.add_argument("--medoxide", nargs="*", default=[], help="lignes de medoxide : nom=fichier.tsv (relatif au dossier du sujet)")
    parser.add_argument("--medx", default="target/release/medx")
    parser.add_argument("--sans-q2", action="store_true")
    args = parser.parse_args()
    medoxide = dict(a.split("=", 1) for a in args.medoxide)
    propres = {"svrtk": "svrtk.nii.gz", "nesvor": "nesvor/nesvor.nii.gz", "gsvr": "f52/gsvr_passe1/gsvr.nii.gz"}
    rangs = []
    for sujet in args.sujets:
        stacks, masques = stacks_du_sujet(args.racine, sujet)
        dossier = f"{args.resultats}/{sujet}"
        lignes = lignes_du_sujet(dossier, medoxide)
        print(f"{sujet} : lignes {', '.join(lignes)}")
        sources_q2 = {}
        for ligne, (fmt, source) in lignes.items():
            case = f"{args.sortie}/{sujet}/{ligne}__medoxide"
            c = reconstruire(args.medx, stacks, masques, fmt, source, case)
            if c is None:
                continue
            s = nettete(f"{case}/volume.nii.gz")
            rangs.append({"sujet": sujet, "poses": ligne, "reconstruction": "medoxide", **c, "nettete": s})
            print(f"  {ligne:9} × medoxide : {c['coupes']}/{c['coupes_masque']} coupes, {c['piles']} stacks, évaluable {c['evaluable']}, "
                  f"calage {c['calage_deg']:.2f}° {c['calage_mm']:.2f} mm, netteté {s:.4f}")
            sources_q2[ligne] = f"{case}/poses_calees.tsv" if ligne != "entete" else None
            propre = propres.get(ligne)
            if propre and os.path.exists(f"{dossier}/{propre}"):
                rangs.append({"sujet": sujet, "poses": ligne, "reconstruction": ligne, **c, "nettete": nettete(f"{dossier}/{propre}")})
        if not args.sans_q2:
            for ligne, (toutes, sans0, n) in q2(stacks, masques, sources_q2).items():
                print(f"  Q2 {ligne:9} : {toutes:.4f} (toutes paires), {sans0:.4f} (sans le stack 0), {n} coupes")
                for r in rangs:
                    if r["sujet"] == sujet and r["poses"] == ligne:
                        r["q2_toutes"], r["q2_sans_stack0"], r["q2_coupes"] = toutes, sans0, n
    os.makedirs(args.sortie, exist_ok=True)
    champs = ["sujet", "poses", "reconstruction", "coupes", "coupes_masque", "piles", "evaluable", "calage_deg", "calage_mm",
              "q2_toutes", "q2_sans_stack0", "q2_coupes", "nettete"]
    with open(f"{args.sortie}/matrice.tsv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=champs, delimiter="\t", extrasaction="ignore", restval="n/a")
        w.writeheader()
        for r in rangs:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{len(rangs)} cases écrites dans {args.sortie}/matrice.tsv")


if __name__ == "__main__":
    main()
