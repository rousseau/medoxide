"""Partir des poses prédites par SVoRT améliore-t-il la reconstruction des sujets très agités ?

SVoRT (Xu et al., MICCAI 2022 ; code MIT, poids CC-BY 4.0, doi 10.5281/zenodo.7486938) prédit la pose de chaque coupe sans partir de
l'en-tête. NeSVoR 0.5.0 l'emballe : `nesvor register --registration svort-only` applique le réseau puis, coupe par coupe, garde la pose
moyenne de la pile quand elle explique mieux la coupe (corrélation avec le volume que le réseau a reconstruit). Ce sont ces poses, au
format `nesvor` de medoxide, qui servent ici.

Cinq bras, pour tous les stacks et pour chaque repli (un stack mis de côté) :

- `entete`       : `medx svr recon` aux défauts (s2s), départ à l'en-tête, graines 1, 2 et 3 ;
- `svort`        : la même commande, avec `--poses-initiales` = poses de SVoRT, graines 1, 2 et 3 ;
- `entete_libre`, `svort_libre` : les deux mêmes sans l'a priori temporel (`--s2s-temporal-weight 0`), graines 1, 2 et 3 ;
- `svort_fige`   : poses de SVoRT sans affinage (dit ce que vaut le réseau seul).

Pourquoi les bras `libre` : l'a priori temporel tire chaque coupe vers ses voisines. Sur un fantôme à mouvement indépendant de ±7 mm
et ±7°, un balayage parti des poses VRAIES fait tomber la concordance de 0,99 à 0,64 avec le poids par défaut (0,01), et la garde à 0,99
sans lui. Un bon départ pourrait donc être défait par l'affinage par défaut, et le test conclurait à tort que SVoRT n'apporte rien.

Le volume jugé est refait de la même façon pour tous les bras, aux poses finales figées et calées sur l'en-tête (`--poses-externes`,
couverture minimale 1 comme l'exige le juge) : ni le repère ni la fin de la chaîne ne diffèrent d'un bras à l'autre.

Masques : tous les bras, SVoRT et Q2 lisent des copies réduites à la plus grande composante connexe (`<sortie>/<sujet>/masques/`, originaux
intacts). medx écarte déjà les îlots de lui-même, mais NeSVoR non : un îlot loin du cerveau décentre sa fenêtre de 128 mm, et le réseau verrait
un cerveau tronqué.

Mesures : Q2, concordance aux intersections, tous les stacks, mêmes coupes pour tous (`intersection_consistency.py`) ; juge, NCC moyenne
des coupes du stack mis de côté recalées contre le volume qui ne les a pas vues (`judge_a_volume_with_a_held_out_stack`) ; netteté.

Règle de décision, écrite avant toute mesure sur données réelles (`decision`), pour chaque candidat, moyennes sur les graines. Le candidat
`svort` est comparé à `entete` ; `svort_libre` l'est à `entete` ET à `entete_libre` (sinon un gain pourrait venir du seul retrait de l'a
priori), et le plus petit des deux écarts Δ compte :

- contrôle du réseau : sur chaque témoin (`--temoins`, sujets calmes), le Q2 de `svort_fige` dépasse celui de l'en-tête sans correction.
  Sinon le réseau (ou la conversion de ses poses) ne marche pas sur ces données, et le test ne conclut pas ;
- `gain` : sur chaque sujet agité, ΔQ2 dépasse l'étendue entre graines (la plus grande des bras comparés) ET Δjuge ≥ +0,01 ; et sur
  chaque témoin ΔQ2 et Δjuge ≥ −0,01 ;
- `perte` : Δjuge ≤ −0,01 sur un sujet agité ; `indécis` sinon.

Limites connues : Q2 est la quantité que s2s optimise (il dit si le départ mène à un meilleur optimum, pas que les poses sont justes) ; le
juge recale le stack mis de côté depuis l'en-tête, avec la même portée limitée. D'où l'exigence des deux ensemble.

Reprise : une sortie présente n'est pas refaite. Aucun identifiant de sujet dans le code.

Usage (avec un Python qui a numpy, scipy et nibabel) :
  python scripts/depart_svort.py --racine R --sortie S --sujets sub-A sub-B --temoins sub-C --medx M --bin-test T [--verifier | --plan]
"""

import argparse
import csv
import hashlib
import os
import re
import subprocess
import sys
import time

import nibabel as nib
import numpy as np
from scipy.ndimage import label

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

GRAINES = (1, 2, 3)
LIBRE = ["--s2s-temporal-weight", "0"]
#: bras affiné -> (part des poses de SVoRT, options de `medx svr recon`)
AFFINES = {"entete": (False, []), "svort": (True, []), "entete_libre": (False, LIBRE), "svort_libre": (True, LIBRE)}
#: candidat -> bras auxquels il doit être supérieur
CANDIDATS = {"svort": ("entete",), "svort_libre": ("entete", "entete_libre")}
POIDS_MD5 = "cccdb6071a6e050ed2b813371f629958"  # checkpoint_v2.pt, zenodo 7486938
SEUIL = 0.01


def lancer(commande, journal, **options):
    debut = time.time()
    with open(journal, "w") as f:
        code = subprocess.run(commande, stdout=f, stderr=subprocess.STDOUT, **options).returncode
        f.write(f"\ndurée {time.time() - debut:.0f} s, code {code}\n")
    return code


def plus_grande_composante(masque):
    """Comme `BrainMask` de medoxide-svr : 26 voisins, à taille égale la première rencontrée (ordre x, y, z)."""
    etiquettes, n = label(masque, structure=np.ones((3, 3, 3)))
    if n == 0:
        return np.zeros(masque.shape, dtype=bool)
    return etiquettes == 1 + np.argmax(np.bincount(etiquettes.ravel())[1:])


def entrees(args, sujet):
    """Stacks du sujet et chemins des copies nettoyées de leurs masques (écrites par `nettoyer_masques`)."""
    from f52_matrice import stacks_du_sujet

    stacks, masques = stacks_du_sujet(args.racine, sujet)
    return stacks, [f"{args.sortie}/{sujet}/masques/{os.path.basename(m)}" for m in masques]


def nettoyer_masques(args, sujet):
    from f52_matrice import stacks_du_sujet

    for original, copie in zip(stacks_du_sujet(args.racine, sujet)[1], entrees(args, sujet)[1]):
        image = nib.load(original)
        brut = np.asarray(image.dataobj) != 0  # même seuil que medx
        garde = plus_grande_composante(brut)
        if not garde.any():
            raise SystemExit(f"masque vide : {original}")
        entete = image.header.copy()
        entete.set_data_dtype(np.uint8)
        entete.set_slope_inter(1, 0)
        os.makedirs(os.path.dirname(copie), exist_ok=True)
        nib.save(nib.Nifti1Image(garde.astype(np.uint8), image.affine, entete), copie)
        etendue = max((np.ptp(np.nonzero(garde)[a]) + 1) * image.header.get_zooms()[a] for a in range(3))
        print(f"{sujet} {os.path.basename(copie)} : {brut.sum() - garde.sum()} voxels d'îlots écartés, étendue {etendue:.0f} mm", flush=True)


def commande_svort(args, stacks, masques, dossier):
    return [args.python_nesvor, "-m", "nesvor.cli.main", "register", "--input-stacks", *stacks, "--stack-masks", *masques,
            "--registration", "svort-only", "--svort-version", "v2", "--device", str(args.device_nesvor), "--verbose", "2",
            "--output-slices", dossier]


def commande_recon(args, stacks, masques, volume, poses, options):
    return [args.medx, "svr", "recon", "--input", *stacks, "--mask", *masques, "--output", volume, "--poses", poses, *options]


def taches(args, sujet):
    """[(nom, sortie attendue, commande, options de subprocess)], dans l'ordre des dépendances."""
    stacks, masques = entrees(args, sujet)
    n = len(stacks)
    if n < 3:
        raise SystemExit(f"{sujet} : {n} stacks, il en faut au moins 3")
    nesvor = {"cwd": args.nesvor, "env": {**os.environ, "PYTHONPATH": args.nesvor}}
    liste = []
    for config, gardes in [("tous", range(n))] + [(f"sans{h}", [i for i in range(n) if i != h]) for h in range(n)]:
        st, ma = [stacks[i] for i in gardes], [masques[i] for i in gardes]
        d = f"{args.sortie}/{sujet}/{config}"
        coupes = f"{d}/svort_coupes"
        liste.append((f"{config}/svort_coupes", f"{coupes}/0.nii.gz", commande_svort(args, st, ma, coupes), nesvor))
        fig = ["--poses-externes", coupes, "--format", "nesvor", "--min-stack-coverage", "1"]
        liste.append((f"{config}/svort_fige", f"{d}/svort_fige.nii.gz", commande_recon(args, st, ma, f"{d}/svort_fige.nii.gz", f"{d}/svort_fige.tsv", fig), {}))
        for g in GRAINES:
            for bras, (svort, options) in AFFINES.items():
                depart = ["--poses-initiales", coupes, "--format", "nesvor"] if svort else []
                b = f"{d}/{bras}_g{g}"
                liste.append((f"{config}/{bras}_g{g} (mouvement)", f"{b}_mouvement.tsv",
                              commande_recon(args, st, ma, f"{b}_defauts.nii.gz", f"{b}_mouvement.tsv", ["--motion", "s2s", "--s2s-seed", str(g), *options, *depart]), {}))
                liste.append((f"{config}/{bras}_g{g} (volume)", f"{b}.nii.gz",
                              commande_recon(args, st, ma, f"{b}.nii.gz", f"{b}.tsv", ["--poses-externes", f"{b}_mouvement.tsv", "--format", "tsv", "--min-stack-coverage", "1"]), {}))
    return liste


BRAS = [f"{b}_g{g}" for b in AFFINES for g in GRAINES] + ["svort_fige"]


def juger(args, sujet, h, volume):
    """NCC moyenne du stack `h` contre `volume` (relue si déjà mesurée)."""
    journal = f"{volume}.juge.log"
    if not os.path.exists(journal) or "code 0" not in open(journal).read():
        lancer([args.bin_test, "judge_a_volume_with_a_held_out_stack", "--ignored", "--nocapture"], journal,
               env={**os.environ, "MEDOXIDE_DONNEES_REELLES": args.racine, "MEDOXIDE_SUJET": sujet, "MEDOXIDE_STACK_TEST": str(h), "MEDOXIDE_VOLUME": volume})
    m = re.search(r"moyenne ([\d.]+)", open(journal).read())
    return float(m.group(1)) if m else float("nan")


def mesurer(args, sujet):
    """{bras: {q2, juge, nettete}} d'un sujet ; le bras `identite` (en-tête sans correction) n'a que Q2."""
    from f52_matrice import lire_calees, nettete
    from intersection_consistency import Jeu, concordance

    stacks, masques = entrees(args, sujet)
    d = f"{args.sortie}/{sujet}"
    poses = {b: lire_calees(f"{d}/tous/{b}.tsv", stacks) for b in BRAS}
    communes = sorted(set.intersection(*(set(p) for p in poses.values())))
    poses["identite"] = {k: np.eye(4) for k in communes}
    jeu = Jeu(stacks, masques)
    mesures = {b: {"q2": float(concordance(jeu, p, communes).mean())} for b, p in poses.items()}
    for b in BRAS:
        replis = [juger(args, sujet, h, f"{d}/sans{h}/{b}.nii.gz") for h in range(len(stacks))]
        mesures[b].update(juge=float(np.mean(replis)), nettete=nettete(f"{d}/tous/{b}.nii.gz"), replis=replis)
    return mesures


def resumer(mesures, candidat):
    """Plus petit écart (candidat moins référence) de Q2 et du juge, étendue de Q2 entre graines, contrôle du réseau, pour un sujet."""
    def valeurs(bras, mesure):
        return np.array([mesures[f"{bras}_g{g}"][mesure] for g in GRAINES])

    references = CANDIDATS[candidat]
    return {
        **{f"delta_{m}": float(min(valeurs(candidat, m).mean() - valeurs(r, m).mean() for r in references)) for m in ("q2", "juge")},
        "etendue_q2": float(max(np.ptp(valeurs(b, "q2")) for b in (candidat, *references))),
        "reseau_ok": bool(mesures["svort_fige"]["q2"] > mesures["identite"]["q2"]),
    }


def decision(agites, temoins):
    """Règle écrite en tête de fichier ; `agites` et `temoins` : listes de résumés (`resumer`). Une mesure manquante (NaN) ne conclut pas."""
    valeurs = [r[c] for r in agites + temoins for c in ("delta_q2", "etendue_q2", "delta_juge")]
    if not agites or not temoins or not np.all(np.isfinite(valeurs)):
        return "incomplet"
    if not all(t["reseau_ok"] for t in temoins):
        return "réseau inutilisable"
    if any(a["delta_juge"] <= -SEUIL for a in agites):
        return "perte"
    if all(a["delta_q2"] > a["etendue_q2"] and a["delta_juge"] >= SEUIL for a in agites) and all(
            t["delta_q2"] >= -SEUIL and t["delta_juge"] >= -SEUIL for t in temoins):
        return "gain"
    return "indécis"


def verifier(args):
    """Liste des prérequis manquants."""
    from f52_matrice import stacks_du_sujet

    manques = [f"{nom} absent : {c}" for nom, c in (("medx", args.medx), ("binaire de test", args.bin_test)) if not os.path.isfile(c)]
    if not os.path.isdir(args.nesvor):
        manques.append(f"NeSVoR absent : {args.nesvor}")
    if os.path.isfile(args.bin_test):
        # le juge ne sert qu'après toutes les reconstructions : un mauvais binaire doit se voir avant
        tests = subprocess.run([args.bin_test, "--list", "--ignored"], capture_output=True, text=True).stdout
        if "judge_a_volume_with_a_held_out_stack" not in tests:
            manques.append(f"{args.bin_test} ne contient pas le juge")
    if os.path.isfile(args.medx):
        aide = subprocess.run([args.medx, "svr", "recon", "--help"], capture_output=True, text=True).stdout
        if "--poses-initiales" not in aide:
            manques.append(f"{args.medx} ne connaît pas --poses-initiales (mauvaise branche)")
    poids = f"{args.nesvor}/nesvor/checkpoints/SVoRT_v2.pt"
    if not os.path.exists(poids):
        manques.append(f"poids absents : {poids}")
    elif hashlib.md5(open(poids, "rb").read()).hexdigest() != POIDS_MD5:
        manques.append(f"poids inattendus (MD5) : {poids}")
    r = subprocess.run([args.python_nesvor, "-c", "import nesvor.svort.inference"], capture_output=True, text=True, cwd=args.nesvor,
                       env={**os.environ, "PYTHONPATH": args.nesvor}) if os.path.exists(args.python_nesvor) else None
    if r is None or r.returncode:
        manques.append(f"NeSVoR non importable avec {args.python_nesvor}" + (f" : {r.stderr.strip()[-200:]}" if r else ""))
    for sujet in args.sujets + args.temoins:
        stacks, masques = stacks_du_sujet(args.racine, sujet)
        manques += [f"fichier absent : {f}" for f in stacks + masques if not os.path.exists(f)]
        if len(stacks) < 3:
            manques.append(f"{sujet} : {len(stacks)} stacks TRUFI (au moins 3)")
    return manques


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--racine", required=True)
    p.add_argument("--sortie", required=True)
    p.add_argument("--sujets", nargs="+", required=True, help="sujets très agités")
    p.add_argument("--temoins", nargs="+", required=True, help="sujets calmes")
    p.add_argument("--medx", required=True)
    p.add_argument("--bin-test", required=True, help="binaire de test de medoxide-svr (le juge)")
    p.add_argument("--nesvor", default="~/Exp/oxide/svr/NeSVoR-0.5.0")
    p.add_argument("--python-nesvor", default="~/Exp/oxide/svr/nesvor-env/bin/python")
    p.add_argument("--device-nesvor", type=int, default=-1, help="-1 : CPU")
    p.add_argument("--verifier", action="store_true", help="contrôle les prérequis et sort")
    p.add_argument("--plan", action="store_true", help="liste les calculs à faire et sort")
    args = p.parse_args()
    for c in ("racine", "sortie", "medx", "bin_test", "nesvor", "python_nesvor"):
        # abspath, pas realpath : l'interpréteur d'un environnement virtuel est un lien à ne pas suivre
        setattr(args, c, os.path.abspath(os.path.expanduser(getattr(args, c))))

    manques = verifier(args)
    print("\n".join(manques) or "prérequis : tout est en place")
    if args.verifier or manques:
        raise SystemExit(1 if manques else 0)

    tous = args.sujets + args.temoins
    for sujet in tous:
        if not args.plan:
            nettoyer_masques(args, sujet)
        for nom, attendu, commande, options in taches(args, sujet):
            if os.path.exists(attendu):
                continue
            if args.plan:
                print(f"{sujet} {nom}")
                continue
            os.makedirs(os.path.dirname(attendu), exist_ok=True)
            debut = time.time()
            journal = f"{args.sortie}/{sujet}/{re.sub(r'[^a-z0-9_]+', '_', nom)}.log"
            code = lancer(commande, journal, **options)
            print(f"{sujet} {nom} : code {code}, {time.time() - debut:.0f} s", flush=True)
            if code or not os.path.exists(attendu):
                raise SystemExit(f"échec, voir {journal}")
    if args.plan:
        return

    resumes = {}
    with open(f"{args.sortie}/mesures.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["sujet", "bras", "q2", "juge", "nettete", "juge_par_repli"])
        for sujet in tous:
            mesures = mesurer(args, sujet)
            for b, m in mesures.items():
                w.writerow([sujet, b, f"{m['q2']:.4f}", f"{m.get('juge', float('nan')):.4f}", f"{m.get('nettete', float('nan')):.4f}",
                            " ".join(f"{x:.4f}" for x in m.get("replis", []))])
            resumes[sujet] = {c: resumer(mesures, c) for c in CANDIDATS}
            print(sujet, resumes[sujet], flush=True)
    with open(f"{args.sortie}/verdict.txt", "w") as f:
        for c in CANDIDATS:
            ligne = f"{c} : {decision([resumes[s][c] for s in args.sujets], [resumes[s][c] for s in args.temoins])}"
            f.write(ligne + "\n")
            print(f"verdict {ligne}")


if __name__ == "__main__":
    main()
