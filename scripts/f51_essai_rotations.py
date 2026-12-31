"""Essai de `--stack-rotation-search` sur des moitiés du pilote E116, comparé aux s2s du pilote (dossier seulement lu).

Deux questions, règles écrites avant le calcul :
- moitiés où la tête a tourné : la concordance aux intersections de la pile la plus mal placée augmente-t-elle, et les rotations entre piles suivent-elles la mesure directe
  (`medx svr align-stacks`) à 15° près ?
- moitié témoin, où rien n'est déplacé : poses et volume identiques octet pour octet au pilote. Sinon, code de retour 1.
Donne aussi durée et mémoire de chaque s2s, `--paralleles` à la fois. Aucune segmentation, aucun écart entre moitiés.

Usage : python scripts/f51_essai_rotations.py --pilote ~/scratch/e116 --sortie ~/scratch/e116-rotations --medx M --moities p01:1a p01:1b p03:1a p04:1a --temoins p02:1b
"""

import argparse
import csv
import filecmp
import json
import os
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import f51_moities as m


def rotations(chemin):
    """{pile: rotation médiane (matrice)} d'un fichier de poses : moyenne des rotations des coupes, projetée sur SO(3)."""
    par_pile = {}
    with open(chemin, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            M = np.array([[float(r[f"m{i}{j}"]) for j in range(3)] for i in range(3)])
            par_pile.setdefault(r["stack"], []).append(M)
    sortie = {}
    for pile, l in par_pile.items():
        u, _, vt = np.linalg.svd(np.sum(l, 0))
        sortie[pile] = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return sortie


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))


def concordance(chemin):
    """{pile: concordance médiane de ses coupes recalées}."""
    par_pile = {}
    with open(chemin, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["score_after"] != "n/a":
                par_pile.setdefault(r["stack"], []).append(float(r["score_after"]))
    return {p: statistics.median(v) for p, v in par_pile.items()}


def lancer(args, cle):
    code, nom = cle.split(":")
    indices = next(i for n, _, i in m.moities(args.pilote, code, 2) if n == nom)
    e, d = f"{args.pilote}/{code}/entrees", f"{args.sortie}/{code}_{nom}"
    if os.path.exists(f"{d}/volume.nii.gz"):
        return
    os.makedirs(d, exist_ok=True)
    piles, masques = [[f"{e}/{t}_{i}.nii.gz" for i in indices] for t in ("pile", "masque")]
    subprocess.run([args.medx, "svr", "align-stacks", "--input", *piles, "--mask", *masques, "--poses", f"{d}/depart.tsv"], check=True, stdout=open(f"{d}/depart.txt", "w"))
    cmd = m.commande(args, "s2s", d, piles, masques) + ["--stack-rotation-search"]
    code_retour, duree, memoire = m.executer(cmd, f"{d}/outil.log", 8 * 3600)
    if code_retour == 0:
        os.replace(f"{d}/en_cours.nii.gz", f"{d}/volume.nii.gz")
    with open(f"{d}/mesure.json", "w") as f:
        json.dump({"code_retour": code_retour, "secondes": round(duree, 1), "memoire_go": round(memoire, 2)}, f)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pilote", required=True)
    p.add_argument("--sortie", required=True)
    p.add_argument("--medx", required=True)
    p.add_argument("--moities", nargs="+", default=[])
    p.add_argument("--temoins", nargs="+", default=[])
    p.add_argument("--paralleles", type=int, default=5)
    p.set_defaults(epaisseur=2.2, memoire_docker=None)
    args = p.parse_args()
    cles = args.moities + args.temoins
    with ThreadPoolExecutor(args.paralleles) as x:
        list(x.map(lambda c: lancer(args, c), cles))
    bilan = 0
    for cle in cles:
        code, nom = cle.split(":")
        d, avant = f"{args.sortie}/{code}_{nom}", f"{args.pilote}/{code}/recon/s2s_{nom}"
        print(f"\n== {cle}{' (témoin)' if cle in args.temoins else ''}")
        for nom_d, x in (("pilote", avant), ("essai", d)):
            with open(f"{x}/mesure.json") as f:
                print(f"{nom_d} : {f.read()}")
        if not all(os.path.exists(f"{x}/volume.nii.gz") for x in (d, avant)):
            print("volume absent : pas de comparaison")
            bilan = 1
            continue
        if cle in args.temoins:
            for f in ("poses.tsv", "volume.nii.gz"):
                egal = filecmp.cmp(f"{avant}/{f}", f"{d}/{f}", shallow=False)
                print(f"{f} : {'identique' if egal else 'DIFFÉRENT'}")
                bilan |= not egal
            continue
        with open(f"{d}/depart.txt") as f:
            print(f.read().strip())
        directe, r0, r1 = (rotations(f) for f in (f"{d}/depart.tsv", f"{avant}/poses.tsv", f"{d}/poses.tsv"))
        c0, c1 = concordance(f"{avant}/qualite.tsv"), concordance(f"{d}/qualite.tsv")
        premiere = next(iter(directe))
        print("pile\tconcordance pilote\tconcordance essai\técart à la mesure directe, pilote (°)\tessai (°)")
        for q in directe:
            relatif = lambda r: r[premiere].T @ r[q]
            print(f"{q}\t{c0.get(q, float('nan')):.3f}\t{c1.get(q, float('nan')):.3f}\t{angle(relatif(directe), relatif(r0)):.1f}\t{angle(relatif(directe), relatif(r1)):.1f}")
    raise SystemExit(int(bilan))


if __name__ == "__main__":
    main()
