"""Contrôle du départ des piles à grande rotation (`medx svr align-stacks`), règles C1a, C1b et C1c de F5.1.4, écrites avant le calcul.

Pour les quatre moitiés de chaque séance (deux découpages, `decoupages.tsv`), lance `align-stacks`, puis juge les piles qu'il a bougées par la corrélation (NCC) entre piles :
translations réglées sur les coupes paires d'une pile, NCC lue sur ses coupes impaires, et inversement, dans les deux sens de la paire (moyenne des quatre).
- C1a, par groupe, piles placées par rapport à la première du groupe (« moved », ou tournées dans un groupe à part) : NCC moyenne avec cette première pile, translation réajustée, en
  gain d'au moins 0,05 sur l'en-tête ; aucune paire du groupe ne perd plus de 0,05.
- C1b, toutes les paires d'une moitié, pose telle quelle : aucune ne perd plus de 0,05.
- C1c, par bloc de piles « recentered » du même déplacement : NCC moyenne telle quelle avec le groupe de la première pile en gain d'au moins 0,05 ; centre moyen des masques à moins de
  15 mm de celui de ce groupe.
C1a et C1c sont jugées par bloc, ce que l'outil déplace, et non par pile : deux piles déplacées ensemble ne gagnent rien entre elles (constaté au second contrôle).
Les piles ambiguës sont comptées, sans bloquer. N'affiche que des codes et des nombres ; les données ne sont que lues.

Code de retour : 0, règles tenues et au moins `--seances-min` séances où une pile bouge ; 2, règles tenues sur moins de séances ; 1 sinon.

Usage : python scripts/f51_controle_depart.py --travail T --medx M --sortie S --codes e01 e02 … --seances-min 2 [--paralleles 8]
"""

import argparse
import itertools
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # un processus par moitié, un fil chacun
    os.environ.setdefault(_v, "1")

import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter, map_coordinates  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GAIN_MIN, PERTE_MAX, CENTRE_MAX_MM = 0.05, 0.05, 15.0
N_POINTS, LISSAGE_MM = 5000, 1.5


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def charger(image, masque):
    im = nib.load(image)
    m = np.asarray(nib.load(masque).dataobj) > 0
    w = np.argwhere(m)
    x = (im.affine @ np.c_[w, np.ones(len(w))].T)[:3].T
    lisse = gaussian_filter(np.asarray(im.dataobj, np.float32) * m, LISSAGE_MM / np.array(im.header.get_zooms()[:3]))
    return {"inverse": np.linalg.inv(im.affine), "voxels": w, "points": x, "centre": x.mean(0), "image": lisse}


def tirer(pile, parite, graine):
    i = np.flatnonzero(pile["voxels"][:, 2] % 2 == parite)
    return np.random.default_rng(graine).choice(i, min(N_POINTS, len(i)), replace=False)


def ncc_pose(x, y, s, t):
    """NCC des points `s` de la pile `x`, portés dans la pile `y` par la transformation `t` (4 × 4, mm)."""
    p = (y["inverse"] @ t @ np.c_[x["points"][s], np.ones(len(s))].T)[:3]
    return ncc(map_coordinates(y["image"], p, order=1), x["image"][tuple(x["voxels"][s].T)])


def autour(x, y, r, t):
    """Rotation `r` autour du centre de `x`, amené sur le centre de `y` puis déplacé de `t` (cm)."""
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = y["centre"] + 10 * np.asarray(t) - r @ x["centre"]
    return m


def reajuster(x, y, s, r):
    """Meilleure translation à rotation fixée, réglée sur les points `s` : départs des centres superposés et de l'en-tête."""
    essais = [minimize(lambda t: -ncc_pose(x, y, s, autour(x, y, r, t)), t0, method="Powell", options={"xtol": 3e-3, "ftol": 1e-5})
              for t0 in (np.zeros(3), (x["centre"] - y["centre"]) / 10)]
    return autour(x, y, r, min(essais, key=lambda e: e.fun).x)


def juger(a, b, t):
    """(NCC telle quelle, NCC translation réajustée) de la paire, `t` portant les points de `a` dans `b`."""
    brute, ajustee = [], []
    for x, y, tx in ((a, b, t), (b, a, np.linalg.inv(t))):
        for parite in (0, 1):
            regle, juge = tirer(x, parite, 1), tirer(x, 1 - parite, 2)
            brute.append(ncc_pose(x, y, juge, tx))
            ajustee.append(ncc_pose(x, y, juge, reajuster(x, y, regle, tx[:3, :3])))
    return float(np.mean(brute)), float(np.mean(ajustee))


def lire_decisions(texte, piles):
    """{pile: (décision, groupe)}. Sans colonne « group » (anciennes versions) : les piles « unchanged » et « moved » suivent la première, les autres sont seules."""
    lignes = [l.split("\t") for l in texte.splitlines()]
    entete = next(l for l in lignes if l[0] == "stack")
    sortie = {}
    for l in lignes:
        if l[0] in piles:
            d = dict(zip(entete, l))
            sortie[l[0]] = d["decision"], d.get("group", "0" if d["decision"] in ("unchanged", "moved") else l[0])
    if set(sortie) != set(piles):
        raise SystemExit("sortie d'align-stacks incomplète")
    return sortie


def lire_poses(chemin, piles):
    """{pile: pose de départ}, la même pour toutes ses coupes."""
    poses = {}
    with open(chemin) as f:
        next(f)
        for ligne in f:
            c = ligne.rstrip("\n").split("\t")
            poses.setdefault(c[0], np.array(c[2:], float).reshape(4, 4, order="F"))
    if not set(piles) <= set(poses):
        raise SystemExit("poses incomplètes")
    return poses


def moitie(args, code, nom, indices):
    """Une moitié : décisions et, si une pile a bougé, mesures des règles."""
    e, base = f"{args.travail}/{code}/entrees", f"{args.sortie}/{code}_{nom}"
    piles = [f"pile_{i}" for i in indices]
    images, masques = [f"{e}/{p}.nii.gz" for p in piles], [f"{e}/masque_{i}.nii.gz" for i in indices]
    r = subprocess.run([args.medx, "svr", "align-stacks", "--input", *images, "--mask", *masques, "--poses", f"{base}.poses.tsv"], capture_output=True, text=True)
    with open(f"{base}.txt", "w") as f:
        f.write(r.stdout)
    if r.returncode != 0:
        return {"cle": f"{code} {nom}", "erreur": f"align-stacks, code {r.returncode}"}
    d = lire_decisions(r.stdout, piles)
    bilan = {"cle": f"{code} {nom}", "code": code, "ambigues": [p for p in piles if d[p][0] == "ambiguous"], "piles": [], "paires": []}
    poses = lire_poses(f"{base}.poses.tsv", piles)
    if all(np.array_equal(poses[p], np.eye(4)) for p in piles):
        return bilan
    x = {p: charger(i, m) for p, i, m in zip(piles, images, masques)}
    ancre = {q: piles[int(d[q][1])] if d[q][1].isdigit() else q for q in piles}  # première pile du groupe
    avant, apres = {}, {}
    for a, b in itertools.combinations(piles, 2):
        cle = frozenset((a, b))
        avant[cle], apres[cle] = juger(x[a], x[b], np.eye(4)), juger(x[a], x[b], np.linalg.inv(poses[b]) @ poses[a])
        bilan["paires"].append((f"{a[5:]}-{b[5:]}", avant[cle][0], apres[cle][0]))
    centre = {p: poses[p][:3, :3] @ x[p]["centre"] + poses[p][:3, 3] for p in piles}
    premier = [p for p in piles if d[p][1] == d[piles[0]][1]]
    ecart = lambda p, q, mode: apres[frozenset((p, q))][mode] - avant[frozenset((p, q))][mode]
    noter = lambda regle, bloc, gains, pires, loin=None: bilan["piles"].append(
        {"regle": regle, "pile": "+".join(q[5:] for q in bloc), "gain": float(np.mean(gains)), "pire": min(pires), "centre": loin})
    for a in dict.fromkeys(ancre.values()):
        groupe = [q for q in piles if ancre[q] == a]
        places = [q for q in groupe if not np.array_equal(poses[q], poses[a])]
        if places:
            noter("C1a", places, [ecart(q, a, 1) for q in places], [ecart(p, q, 1) for p, q in itertools.combinations(groupe, 2)])
    reste = [q for q in piles if d[q][0] == "recentered"]
    while reste:
        bloc = [q for q in reste if np.allclose(poses[ancre[q]], poses[ancre[reste[0]]], atol=1e-3)]
        reste = [q for q in reste if q not in bloc]
        gains = [ecart(p, q, 0) for p in bloc for q in premier]
        noter("C1c", bloc, gains, gains, float(np.linalg.norm(np.mean([centre[q] for q in bloc], 0) - np.mean([centre[q] for q in premier], 0))))
    return bilan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--travail", required=True)
    p.add_argument("--medx", required=True)
    p.add_argument("--sortie", required=True, help="dossier des sorties d'align-stacks")
    p.add_argument("--codes", nargs="+", required=True)
    p.add_argument("--seances-min", type=int, required=True, help="séances où une pile doit bouger pour que le contrôle soit concluant")
    p.add_argument("--paralleles", type=int, default=8)
    args = p.parse_args()
    if not all(re.fullmatch(r"[pe]\d{2}", c) for c in args.codes):
        raise SystemExit("codes attendus : p01, e01…")
    from f51_moities import moities

    args.medx, args.codes = os.path.abspath(args.medx), list(dict.fromkeys(args.codes))
    os.makedirs(args.sortie, exist_ok=True)
    taches = [(args, c, nom, indices) for c in args.codes for nom, _, indices in moities(args.travail, c, 2)]
    if len(taches) != 4 * len(args.codes):
        raise SystemExit(f"{len(taches)} moitiés au lieu de {4 * len(args.codes)}")
    with ProcessPoolExecutor(args.paralleles) as x:
        bilans = list(x.map(moitie, *zip(*taches)))

    erreurs = [b for b in bilans if "erreur" in b]
    bilans = [b for b in bilans if "erreur" not in b]
    print("moitié\tpiles\tgain de NCC\tpire paire\tcentre à celui de la 1re pile (mm)\trègle")
    c1a, c1c = [], []
    for b in bilans:
        for m in b["piles"]:
            # une comparaison avec NaN est fausse : une mesure absente ne tient pas la règle
            tenue = m["gain"] >= GAIN_MIN and (m["pire"] >= -PERTE_MAX if m["regle"] == "C1a" else m["centre"] < CENTRE_MAX_MM)
            (c1a if m["regle"] == "C1a" else c1c).append((tenue, m))
            centre = "" if m["centre"] is None else f"{m['centre']:.1f}"
            print(f"{b['cle']}\t{m['pile']}\t{m['gain']:+.3f}\t{m['pire']:+.3f}\t{centre}\t{m['regle']} {'tenue' if tenue else 'NON TENUE'}")
    c1b = [(apres - avant >= -PERTE_MAX, b["cle"], n, avant, apres) for b in bilans for n, avant, apres in b["paires"]]
    print("\nmoitié\tpaire\tNCC en-tête\tNCC départ\técart\trègle (pose telle quelle)")
    for ok, cle, n, avant, apres in c1b:
        print(f"{cle}\t{n}\t{avant:.3f}\t{apres:.3f}\t{apres - avant:+.3f}\t{'tenue' if ok else 'NON TENUE'}")
    print()
    pire = lambda l, f: f(l) if l else "aucun cas"
    print(f"C1a : {sum(t for t, _ in c1a)}/{len(c1a)} tenue ; " + pire(c1a, lambda l: f"plus petit gain {min(m['gain'] for _, m in l):+.3f}, pire paire {min(m['pire'] for _, m in l):+.3f}"))
    print(f"C1b : {sum(l[0] for l in c1b)}/{len(c1b)} tenue ; " + pire(c1b, lambda l: f"pire écart {min(x[4] - x[3] for x in l):+.3f}"))
    print(f"C1c : {sum(t for t, _ in c1c)}/{len(c1c)} tenue ; " + pire(c1c, lambda l: f"plus petit gain {min(m['gain'] for _, m in l):+.3f}, centre le plus loin {max(m['centre'] for _, m in l):.1f} mm"))
    seances = sorted({b["code"] for b in bilans if b["piles"]})
    ambigues = [f"{b['cle']} pile {q[5:]}" for b in bilans for q in b["ambigues"]]
    print(f"séances où une pile bouge : {len(seances)} ({', '.join(seances) or '-'}) ; minimum {args.seances_min}")
    print(f"piles ambiguës : {len(ambigues)} ({', '.join(ambigues) or '-'})")
    for b in erreurs:
        print(f"ÉCHEC {b['cle']} : {b['erreur']}")
    tenues = not erreurs and all(l[0] for l in c1a + c1b + c1c)
    print("verdict : " + ("règles NON TENUES" if not tenues else "règles tenues" if len(seances) >= args.seances_min else f"règles tenues, mais moins de {args.seances_min} séances où une pile bouge"))
    raise SystemExit(1 if not tenues else 0 if len(seances) >= args.seances_min else 2)


if __name__ == "__main__":
    main()
