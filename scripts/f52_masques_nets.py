"""Tableau d'E102 refait avec masques nettoyés (docs/ROADMAP.md, § F5.1.3) : reprise des segmentations inchangées et comparaison.

- `reprendre` : copie dans le nouveau paquet de `f52_q3q4.py` la référence placée sur l'atlas et les segmentations des volumes que le
  nettoyage des masques n'a pas changés (identiques au bit dans les deux paquets) ; les autres seront segmentés par `f52_q3q4.py mesurer`.
- `comparer` : agrégats de Q3 et Q4 avant et après (`q3_parts.tsv`, `q3_cases.tsv`, `q4_cases.tsv`), et lecture de F5.1.3 : une conclusion
  change si une part devient nette, cesse de l'être ou change de signe en restant nette, ou si une case franchit la tolérance de Q4.

Aucun identifiant de sujet dans le code. Lancé par `f52_lot_masques_nets.sh`.

Usage :
  python scripts/f52_masques_nets.py reprendre --avant P --apres P2 --sujets …
  python scripts/f52_masques_nets.py comparer  --avant P/agregat-reference --apres P2/agregat-reference --sortie S
"""

import argparse
import csv
import filecmp
import glob
import os
import shutil

import numpy as np

REFERENCE = ("s2s.nii.gz", "ref_vers_atlas.tfm", "masque.nii.gz")
REFAITS = ("nesvor", "niftymic")
TOLERANCE_Q4 = 0.1  # points de trous de plus que s2s (F1)


def lire(chemin):
    with open(chemin) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def ecrire(chemin, lignes):
    os.makedirs(os.path.dirname(os.path.abspath(chemin)), exist_ok=True)
    with open(chemin, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(lignes[0]), delimiter="\t")
        w.writeheader()
        w.writerows(lignes)


def reprendre(args):
    for sujet in args.sujets:
        avant, apres = f"{args.avant}/{sujet}", f"{args.apres}/{sujet}"
        if not filecmp.cmp(f"{avant}/full.nii.gz", f"{apres}/full.nii.gz", shallow=False):
            raise SystemExit(f"{sujet} : volume de référence différent entre les deux paquets, rien à reprendre")
        os.makedirs(f"{apres}/atlas", exist_ok=True)
        for nom in REFERENCE:
            shutil.copy(f"{avant}/atlas/{nom}", f"{apres}/atlas/{nom}")
        reprises, refaites = 0, 0
        for volume in sorted(glob.glob(f"{apres}/*_h[0-9].nii.gz")):
            nom = os.path.basename(volume).removesuffix(".nii.gz")
            ancien = f"{avant}/{nom}.nii.gz"
            fichiers = [f"{nom}.nii.gz", f"{nom}.reg.txt", f"seg_{nom}.nii.gz"]
            if (os.path.exists(ancien) and filecmp.cmp(ancien, volume, shallow=False)
                    and all(os.path.exists(f"{avant}/atlas/{f}") for f in fichiers)):
                for f in fichiers:
                    shutil.copy(f"{avant}/atlas/{f}", f"{apres}/atlas/{f}")
                reprises += 1
            else:
                refaites += 1
        print(f"{sujet} : {reprises} segmentations reprises, {refaites} volumes à segmenter", flush=True)


def lire_part(r):
    nette = r["nette"] == "1"
    return nette, (np.sign(float(r["mediane"])) if nette else 0)


def comparer(args):
    avant = {(r["part"], r["concurrent"]): r for r in lire(f"{args.avant}/q3_parts.tsv")}
    parts = []
    for (part, x), a in avant.items():
        if x not in REFAITS:
            continue
        b = next((r for r in lire(f"{args.apres}/q3_parts.tsv") if (r["part"], r["concurrent"]) == (part, x)), None)
        parts.append({"part": part, "concurrent": x, "sujets_avant": a["sujets"], "sujets_apres": b["sujets"] if b else 0,
                      "mediane_avant": a["mediane"], "mediane_apres": b["mediane"] if b else "n/a", "etendue_graines": a["etendue_graines"],
                      "nette_avant": a["nette"], "nette_apres": b["nette"] if b else "n/a",
                      "change": "absente" if b is None else int(lire_part(a) != lire_part(b))})
    ecrire(f"{args.sortie}/comparaison_q3_parts.tsv", parts)

    def cases(dossier, fichier, valeur):
        return {(r["sujet"], r["case"]): r for r in lire(f"{dossier}/{fichier}") if r[valeur] not in ("", "nan")}

    def concerne(case):
        return any(x in case for x in REFAITS)

    q3a, q3b = (cases(d, "q3_cases.tsv", "q3_dice_replis") for d in (args.avant, args.apres))
    lignes = [{"sujet": s, "case": c, "replis_avant": q3a.get((s, c), {}).get("replis_evaluables", "n/a"),
               "replis_apres": q3b.get((s, c), {}).get("replis_evaluables", "n/a"),
               "q3_avant": q3a.get((s, c), {}).get("q3_dice_replis", "n/a"), "q3_apres": q3b.get((s, c), {}).get("q3_dice_replis", "n/a")}
              for s, c in sorted(set(q3a) | set(q3b)) if concerne(c)]
    if lignes:
        ecrire(f"{args.sortie}/comparaison_q3_cases.tsv", lignes)

    def trous(dossier):
        """{(sujet, case): (trous, au-delà de la tolérance face à la moyenne des graines de s2s)}, cases évaluables seulement."""
        q4 = {k: float(r["trous_pct"]) for k, r in cases(dossier, "q4_cases.tsv", "trous_pct").items() if r["evaluable"] == "1"}
        out = {}
        for (s, c), v in q4.items():
            s2s = [q4[(s, g)] for g in ("s2s_g1", "s2s_g2", "s2s_g3") if (s, g) in q4]
            if s2s and concerne(c):
                out[(s, c)] = (v, int(v - float(np.mean(s2s)) > TOLERANCE_Q4))
        return out

    a, b = trous(args.avant), trous(args.apres)
    q4 = [{"sujet": s, "case": c, "trous_avant": f"{a[(s, c)][0]:.4f}" if (s, c) in a else "n/a",
           "trous_apres": f"{b[(s, c)][0]:.4f}" if (s, c) in b else "n/a", "hors_tolerance_avant": a.get((s, c), ("", "n/a"))[1],
           "hors_tolerance_apres": b.get((s, c), ("", "n/a"))[1],
           "change": int(a[(s, c)][1] != b[(s, c)][1]) if (s, c) in a and (s, c) in b else "absente"} for s, c in sorted(set(a) | set(b))]
    if q4:
        ecrire(f"{args.sortie}/comparaison_q4.tsv", q4)
    for f in ("comparaison_q3_parts.tsv", "comparaison_q3_cases.tsv", "comparaison_q4.tsv"):
        if os.path.exists(f"{args.sortie}/{f}"):
            with open(f"{args.sortie}/{f}") as t:
                print(f"--- {f}\n{t.read()}")
    changes = [f"{r['part']} {r['concurrent']}" for r in parts if r["change"] == 1] + [f"trous {r['sujet']} {r['case']}" for r in q4 if r["change"] == 1]
    print("conclusions changées (Q3 et Q4 ; pour Q2, comparer les deux agregat/q2_parts.tsv) : " + (", ".join(changes) if changes else "aucune"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sous = p.add_subparsers(dest="commande", required=True)
    for nom, fonction, dernier in (("reprendre", reprendre, "sujets"), ("comparer", comparer, "sortie")):
        q = sous.add_parser(nom)
        q.add_argument("--avant", required=True)
        q.add_argument("--apres", required=True)
        q.add_argument(f"--{dernier}", required=True, **({"nargs": "+"} if dernier == "sujets" else {}))
        q.set_defaults(fonction=fonction)
    args = p.parse_args()
    args.fonction(args)


if __name__ == "__main__":
    main()
