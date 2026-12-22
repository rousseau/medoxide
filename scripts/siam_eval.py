"""Évaluation de `medx siam` contre des segmentations de référence existantes (E129).

  python siam_eval.py lancer  <inventaire.tsv> <dossier> --medx <medx> [--device cuda] [--jeux pinc-haste,dhcp]
  python siam_eval.py mesurer <inventaire.tsv> <dossier>
  python siam_eval.py resumer <dossier>

Inventaire (local, hors git : il contient des chemins de sujets), tabulé, sans en-tête :
clé (anonyme), jeu, nomenclature de la référence (bounti, freesurfer ou -), image, référence (ou -), passages.
Un passage est un nom de PASSAGES ; plusieurs sont séparés par des virgules. `lancer` se reprend : un résultat déjà écrit
n'est pas refait. `mesurer` écrit `mesures.tsv` (une ligne par clé et passage) ; `resumer`, les tableaux agrégés, sans clé.

Règle d'échec, fixée avant toute mesure : code d'erreur de medx, ou Dice du masque < 0,90, ou volume du masque hors de
[0,75 ; 1,33] fois celui de la référence, ou un des cinq tissus cérébraux absent. Sans référence : tissu absent, ou plus
grande composante du masque < 95 % de son volume.

La référence est un autre réseau (BOUNTI, SuperSynth), pas une segmentation manuelle : un Dice est un accord entre deux
méthodes, pas une exactitude.
"""

import argparse
import csv
import os
import subprocess
import time
from collections import defaultdict

PASSAGES = {
    "base": ["--folds", "1"],
    "z1.2": ["--folds", "1", "--zoom", "1.2"],
    "z1.4": ["--folds", "1", "--zoom", "1.4"],
    "z2.0": ["--folds", "1", "--zoom", "2.0"],
    "f5": [],
    "lowres": ["--folds", "1", "--lowres"],
}
SIAM = {"GM": [1], "WM": [4], "Thal": [2], "Noyaux": [3], "Cervelet": [5]}
# Classes comparables à celles de SIAM. SIAM met le tronc cérébral dans la substance blanche.
REFERENCES = {
    "bounti": {"GM": [3, 4], "WM": [5, 6, 10], "Thal": [16, 17], "Noyaux": [14, 15], "Cervelet": [11, 12, 13]},
    # hippocampe et amygdale : substance grise ; noyau accumbens : noyaux profonds ; 77 : hypersignaux de la substance blanche
    "freesurfer": {
        "GM": [3, 42, 17, 18, 53, 54],
        "WM": [2, 41, 16, 77],
        "Thal": [10, 49],
        "Noyaux": [11, 12, 13, 26, 50, 51, 52, 58],
        "Cervelet": [7, 8, 46, 47],
    },
}


def lire(chemin):
    return [dict(zip(("cle", "jeu", "ref_type", "image", "ref", "passages"), l)) for l in csv.reader(open(chemin), delimiter="\t")]


def lancer(a):
    travail = [(l, p) for l in lire(a.inventaire) for p in l["passages"].split(",") if not a.jeux or l["jeu"] in a.jeux.split(",")]
    # le passage de base d'abord : un arrêt en route laisse le résultat principal
    travail.sort(key=lambda t: list(PASSAGES).index(t[1]))
    echecs = 0
    for l, p in travail:
        sortie = os.path.join(a.dossier, p, l["cle"] + ".nii.gz")
        if os.path.exists(sortie[: -len(".nii.gz")] + ".json"):
            continue
        os.makedirs(os.path.dirname(sortie), exist_ok=True)
        t = time.time()
        with open(sortie + ".log", "w") as journal:
            code = subprocess.call(
                [a.medx, "siam", "--input", l["image"], "--output", sortie, "--device", a.device, *PASSAGES[p]],
                stdout=journal,
                stderr=subprocess.STDOUT,
            )
        with open(os.path.join(a.dossier, "durees.tsv"), "a") as f:
            f.write(f"{l['cle']}\t{l['jeu']}\t{p}\t{a.device}\t{code}\t{time.time() - t:.1f}\n")
        print(l["cle"], p, "code", code, f"{time.time() - t:.0f} s", flush=True)
        echecs += code != 0
    raise SystemExit(1 if echecs else 0)


def dice(np, x, y):
    n = x.sum() + y.sum()
    return 2 * (x & y).sum() / n if n else float("nan")


def hd95(np, x, y, pas):
    """95e centile des distances entre surfaces, dans les deux sens (mm)."""
    from scipy import ndimage as nd

    bords = [m & ~nd.binary_erosion(m) for m in (x, y)]
    d = [nd.distance_transform_edt(~b, sampling=pas)[c] for b, c in ((bords[0], bords[1]), (bords[1], bords[0]))]
    return float(np.percentile(np.concatenate(d), 95))


def mesurer(a):
    import nibabel as nib
    import numpy as np
    from scipy import ndimage as nd

    champs = ["cle", "jeu", "passage", "echec", "dice_masque", "rapport_volume", "hd95_masque", "composante"]
    champs += [f"dice_{t}" for t in SIAM] + [f"rapport_{t}" for t in SIAM]
    lignes = []
    for l in lire(a.inventaire):
        for p in l["passages"].split(","):
            f = os.path.join(a.dossier, p, l["cle"] + ".nii.gz")
            m = {"cle": l["cle"], "jeu": l["jeu"], "passage": p, "echec": 1}
            if os.path.exists(f[: -len(".nii.gz")] + ".json"):
                im = nib.load(f)
                s = np.asarray(im.dataobj).astype(np.int16)
                masque = (s >= 1) & (s <= 5)
                etiq, n = nd.label(masque)
                m["composante"] = np.bincount(etiq.ravel())[1:].max() / masque.sum()
                echec = not all((s == v[0]).any() for v in SIAM.values())
                if l["ref"] == "-":
                    echec |= m["composante"] < 0.95
                else:
                    ref = nib.load(l["ref"])
                    if ref.shape != im.shape or not np.allclose(ref.affine, im.affine, atol=1e-2):
                        raise SystemExit(f"{l['cle']} : la référence n'est pas sur la grille de l'image")
                    r = np.asarray(ref.dataobj).astype(np.int32)
                    classes = REFERENCES[l["ref_type"]]
                    mr = np.isin(r, sum(classes.values(), []))
                    m["dice_masque"] = dice(np, masque, mr)
                    m["rapport_volume"] = masque.sum() / mr.sum()
                    m["hd95_masque"] = hd95(np, masque, mr, im.header.get_zooms()[:3])
                    for t, v in SIAM.items():
                        x, y = np.isin(s, v), np.isin(r, classes[t])
                        m[f"dice_{t}"], m[f"rapport_{t}"] = dice(np, x, y), x.sum() / max(1, y.sum())
                    echec |= m["dice_masque"] < 0.90 or not 0.75 <= m["rapport_volume"] <= 1.33
                m["echec"] = int(echec)
            lignes.append(m)
    with open(os.path.join(a.dossier, "mesures.tsv"), "w") as f:
        w = csv.DictWriter(f, champs, delimiter="\t", restval="")
        w.writeheader()
        w.writerows(lignes)


def resumer(a):
    import numpy as np

    groupes = defaultdict(list)
    lignes = list(csv.DictReader(open(os.path.join(a.dossier, "mesures.tsv")), delimiter="\t"))
    zoom = {l["cle"] for l in lignes if l["passage"] == "z1.4"}
    for l in lignes:
        groupes[l["jeu"], l["passage"]].append(l)
        if l["passage"] == "base" and l["cle"] in zoom:
            groupes[l["jeu"], "base (sous-ensemble du zoom)"].append(l)
    durees = defaultdict(list)
    for c, j, p, d, code, t in csv.reader(open(os.path.join(a.dossier, "durees.tsv")), delimiter="\t"):
        if code == "0":
            durees[j, p].append(float(t))
    champs = ["dice_masque", "rapport_volume", "hd95_masque", "composante"] + [f"dice_{t}" for t in SIAM]
    print("| Jeu | Passage | n | Échecs | Durée (s) | " + " | ".join(champs) + " |")
    print("|---" * (5 + len(champs)) + "|")
    for (j, p), g in sorted(groupes.items()):
        cases = []
        for c in champs:
            v = [float(l[c]) for l in g if l[c] not in ("", "nan")]
            cases.append(f"{np.median(v):.3f} ({np.min(v):.3f}–{np.max(v):.3f})" if v else "")
        t = durees[j, p]
        print(f"| {j} | {p} | {len(g)} | {sum(int(l['echec']) for l in g)} | {np.median(t):.0f} |" if t else f"| {j} | {p} | {len(g)} | {sum(int(l['echec']) for l in g)} | |", " | ".join(cases), "|")


if __name__ == "__main__":
    q = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = q.add_subparsers(required=True)
    x = s.add_parser("lancer")
    x.add_argument("inventaire")
    x.add_argument("dossier")
    x.add_argument("--medx", required=True)
    x.add_argument("--device", default="auto")
    x.add_argument("--jeux", help="jeux à traiter, séparés par des virgules (défaut : tous)")
    x.set_defaults(f=lancer)
    x = s.add_parser("mesurer")
    x.add_argument("inventaire")
    x.add_argument("dossier")
    x.set_defaults(f=mesurer)
    x = s.add_parser("resumer")
    x.add_argument("dossier")
    x.set_defaults(f=resumer)
    a = q.parse_args()
    a.f(a)
