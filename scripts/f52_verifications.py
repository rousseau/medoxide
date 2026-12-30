"""Trois vérifications avant les ablations par brique de F5.2 (docs/ROADMAP.md, § F5.1.2 ; critères écrits avant la mesure).

- `epaisseur` : la PSF de `medx svr recon` prend l'espacement entre coupes pour l'épaisseur (`--slice-thickness spacing`). Compte, par
  contraste et par champ, les piles dont `SliceThickness` s'écarte de `SpacingBetweenSlices` dans les `*_T2w.json` d'un dossier. Ne lit
  aucune image.
- `masques` : `medx` ne garde que la plus grande composante connexe (26 voisins) de chaque masque, les autres outils de la matrice ont
  reçu les masques bruts. Écrit une racine jumelle (`--jumelle` : stacks en liens symboliques, masques nettoyés par la même règle) et
  `masques.tsv`. Les fichiers d'origine ne sont jamais modifiés. `f52_campagne.py --racine <jumelle> --seulement …` relance les outils.
- `equite` : Q2 (concordance aux intersections, mêmes coupes pour toutes les lignes) de chaque outil avec masques bruts puis nettoyés,
  face à s2s (moyenne des graines) ; dit si l'avance de s2s reste nette au sens de F5.2.1. Un sujet dont aucun masque ne change garde
  ses poses d'origine.
- `volumes` : volume segmenté par BOUNTI de chaque case complète de la matrice (`f52_q3q4.py mesurer`, segmentations déjà écrites) :
  l'excès de volume de medoxide face à un outil X, V(s2s) / V(X), se factorise en une part « mouvement » V(s2s) / V(Xm) et une part
  « reconstruction » V(Xm) / V(X) (Xm : poses de X, reconstruction de medoxide) ; chemin inverse V(s2s) / V(s2s_X).

Aucun identifiant de sujet dans le code.

Usage :
  python scripts/f52_verifications.py epaisseur --racine <dossier de JSON> --sortie S
  python scripts/f52_verifications.py masques   --racine R --jumelle R2 --sujets …
  python scripts/f52_verifications.py equite    --racine R --resultats RES --jumelle R2 --resultats-net RES2 --sortie S --sujets … \\
                                                [--medx target/release/medx]
  python scripts/f52_verifications.py volumes   --paquet P --sortie S --sujets …
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
from collections import Counter

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

GRAINES = (1, 2, 3)
OUTILS = ("svrtk", "nesvor", "niftymic", "gsvr")
LABELS = [3, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 17]  # ceux de Q3 (evaluation_analyse.py)
ECART_MM = 0.05  # au-delà, épaisseur et espacement diffèrent
EXCES = 1.05  # excès de volume « retrouvé » : rapport médian d'au moins 5 %
CORRELATION_MIN = 0.9  # recalage sur la référence en dessous : case écartée des volumes, comme dans f52_q3q4.py


def ecrire(chemin, champs, lignes):
    os.makedirs(os.path.dirname(os.path.abspath(chemin)), exist_ok=True)
    with open(chemin, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=champs, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in lignes:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})


def afficher(chemin):
    with open(chemin) as f:
        print(f.read())


# --- épaisseur de coupe -------------------------------------------------------------------------------------------------------------


def contraste(nom):
    m = re.search(r"_acq-([a-z]+?)(?:ax|cor|sag)?(?:_|$)", nom.lower())
    return m.group(1) if m else "inconnu"


def lire_epaisseur(contenu):
    """(classe, épaisseur, espacement) d'un JSON ; classes : `egale`, `ecart`, `recouvrement` (épaisseur > espacement), `absente`."""
    e, p = contenu.get("SliceThickness"), contenu.get("SpacingBetweenSlices")
    if not all(isinstance(v, (int, float)) and np.isfinite(v) and v > 0 for v in (e, p)):
        return "absente", e, p
    if abs(e - p) <= ECART_MM:
        return "egale", e, p
    return ("ecart" if e < p else "recouvrement"), e, p


def epaisseur(args):
    compte = Counter()
    fichiers = sorted(glob.glob(f"{args.racine}/**/*_T2w.json", recursive=True))
    if not fichiers:
        raise SystemExit(f"aucun *_T2w.json sous {args.racine}")
    for f in fichiers:
        with open(f) as j:
            contenu = json.load(j)
        classe, e, p = lire_epaisseur(contenu)
        compte[(contraste(os.path.basename(f)), str(contenu.get("MagneticFieldStrength", "?")), classe, str(e), str(p))] += 1
    lignes = [dict(zip(("contraste", "champ_T", "classe", "epaisseur_mm", "espacement_mm"), k), piles=n) for k, n in sorted(compte.items())]
    ecrire(f"{args.sortie}/epaisseur.tsv", ["contraste", "champ_T", "classe", "epaisseur_mm", "espacement_mm", "piles"], lignes)
    for c in sorted({k[0] for k in compte}):
        total = sum(n for k, n in compte.items() if k[0] == c)
        par_classe = Counter()
        for k, n in compte.items():
            if k[0] == c:
                par_classe[k[2]] += n
        print(f"{c:12} {total:4d} piles : " + ", ".join(f"{cl} {n} ({100 * n / total:.1f} %)" for cl, n in par_classe.most_common()))


# --- équité des masques -------------------------------------------------------------------------------------------------------------


def plus_grande_composante(masque):
    """(masque nettoyé, nombre de composantes) : 26 voisins, comme `largest_component` de medoxide-svr."""
    from scipy.ndimage import label

    masque = np.asarray(masque) > 0
    etiquettes, n = label(masque, structure=np.ones((3, 3, 3), dtype=int))
    if n <= 1:
        return masque, n
    return etiquettes == int(np.argmax(np.bincount(etiquettes.ravel())[1:])) + 1, n


def masques(args):
    import nibabel as nib
    from f52_matrice import stacks_du_sujet

    if os.path.realpath(args.jumelle) == os.path.realpath(args.racine):
        raise SystemExit("--jumelle doit être un autre dossier que --racine")
    lignes = []
    for sujet in args.sujets:
        stacks, bruts = stacks_du_sujet(args.racine, sujet)
        for i, (st, ma) in enumerate(zip(stacks, bruts)):
            lien = os.path.join(args.jumelle, os.path.relpath(st, args.racine))
            cible = os.path.join(args.jumelle, os.path.relpath(ma, args.racine))
            os.makedirs(os.path.dirname(lien), exist_ok=True)
            os.makedirs(os.path.dirname(cible), exist_ok=True)
            if not os.path.lexists(lien):
                os.symlink(os.path.abspath(st), lien)
            img = nib.load(ma)
            brut = np.asarray(img.dataobj) > 0
            net, n = plus_grande_composante(brut)
            entete = img.header.copy()  # même qform et sform que le masque brut : les outils ITK lisent l'un, medoxide l'autre
            entete.set_data_dtype(np.uint8)
            nib.save(nib.Nifti1Image(net.astype(np.uint8), img.affine, entete), cible)
            coupes = lambda m: int(m.any(axis=(0, 1)).sum())
            lignes.append({"sujet": sujet, "pile": i, "composantes": n, "voxels": int(brut.sum()), "ecartes": int(brut.sum() - net.sum()),
                           "part_ecartee_pct": 100.0 * float(brut.sum() - net.sum()) / max(int(brut.sum()), 1),
                           "coupes": coupes(brut), "coupes_perdues": coupes(brut) - coupes(net)})
    ecrire(f"{args.jumelle}/masques.tsv", list(lignes[0]), lignes)
    changes = [s for s in args.sujets if any(r["sujet"] == s and r["ecartes"] for r in lignes)]
    print(f"{sum(1 for r in lignes if r['ecartes'])} masques sur {len(lignes)} ont des îlots ; sujets à relancer ({len(changes)}) :", file=sys.stderr)
    print(" ".join(changes))


def sujets_changes(jumelle):
    with open(f"{jumelle}/masques.tsv") as f:
        return {r["sujet"] for r in csv.DictReader(f, delimiter="\t") if int(r["ecartes"]) > 0}


def poses_outil(outil, resultats, cases, sujet, stacks, masq, medx):
    """Poses {(pile, coupe): M} d'un outil (volume complet, passe 1 ou graine 1) ; None si ses sorties manquent. Les `.dof` de SVRTK et
    les `.tfm` de NiftyMIC passent par le lecteur de medoxide (`medx svr recon --poses-externes`), comme dans la matrice."""
    from f52_matrice import lire_calees, reconstruire
    from intersection_consistency import lire_poses

    f52 = f"{resultats}/{sujet}/f52"
    if outil == "nesvor":
        f = f"{f52}/nesvor_tous_g1/poses_nesvor.tsv"
        return lire_poses(f) if os.path.exists(f) else None
    if outil == "gsvr":
        f = f"{f52}/gsvr_passe1/poses_gsvr.tsv"
        return lire_calees(f, stacks) if os.path.exists(f) else None
    volume, source = {"svrtk": ("svrtk.nii.gz", ""), "niftymic": ("srr.nii.gz", "/motion_correction")}[outil]
    if not os.path.exists(f"{f52}/{outil}_passe1/{volume}"):
        return None
    case = f"{cases}/{sujet}/{outil}__medoxide"
    if not os.path.exists(f"{case}/poses_calees.tsv"):
        reconstruire(medx, stacks, masq, outil, f"{f52}/{outil}_passe1{source}", case)
    f = f"{case}/poses_calees.tsv"
    return lire_calees(f, stacks) if os.path.exists(f) else None


def juger_equite(ecarts_brut, ecarts_net, etendue):
    """Verdict pour un outil. Écarts : Q2(outil) − Q2(s2s) par sujet, masques bruts puis nettoyés. `nette` : règle de F5.2.1 (médiane au-delà
    de l'étendue entre graines de s2s et même signe sur au moins 4 sujets) ; `a_refaire` : l'avance de s2s n'est plus nette, ou le
    nettoyage déplace l'écart médian de plus que cette étendue."""
    brut, net = np.asarray(ecarts_brut, float), np.asarray(ecarts_net, float)
    med_brut, med_net, effet = float(np.median(brut)), float(np.median(net)), float(np.median(net - brut))
    nette = med_net < 0 and abs(med_net) > etendue and int((net < 0).sum()) >= 4
    return {"sujets": len(net), "ecart_brut": med_brut, "ecart_net": med_net, "effet_masques": effet, "etendue_graines": etendue,
            "sujets_s2s_devant": int((net < 0).sum()), "avance_nette": int(nette),
            "a_refaire": int(not nette or abs(med_net - med_brut) > etendue)}


def equite(args):
    from f52_matrice import lire_calees, stacks_du_sujet
    from intersection_consistency import Jeu, concordance

    changes = sujets_changes(args.jumelle)
    q, manque = {}, []
    for sujet in args.sujets:
        stacks, bruts = stacks_du_sujet(args.racine, sujet)
        _, nets = stacks_du_sujet(args.jumelle, sujet)
        lignes = {}
        for g in GRAINES:
            f = f"{args.resultats}/{sujet}/f52/medoxide_s2s_tous_g{g}/poses.tsv"
            if os.path.exists(f):
                lignes[f"s2s_g{g}"] = lire_calees(f, stacks)
        if not lignes:
            raise SystemExit(f"poses de s2s absentes pour {sujet} dans {args.resultats}")
        for x in OUTILS:
            avant = poses_outil(x, args.resultats, f"{args.sortie}/cases/bruts", sujet, stacks, bruts, args.medx)
            apres = poses_outil(x, args.resultats_net, f"{args.sortie}/cases/nettoyes", sujet, stacks, nets, args.medx) if sujet in changes else avant
            if avant is None or apres is None:
                manque.append(f"{sujet} {x} ({'masques bruts' if avant is None else 'masques nettoyés'})")
                continue
            lignes[f"{x}_brut"], lignes[f"{x}_net"] = avant, apres
        # mêmes coupes pour toutes les lignes ; NiftyMIC, qui en rejette, est comparé à s2s sur les siennes
        communes = set.intersection(*[set(p) for n, p in lignes.items() if not n.startswith("niftymic")])
        nifty = [set(p) for n, p in lignes.items() if n.startswith("niftymic")]
        siennes = communes.intersection(*nifty) if nifty else set()
        for mesure, masq in (("masques_bruts", bruts), ("masques_nettoyes", nets)):
            jeu = Jeu(stacks, masq)

            def moyenne(p, coupes):
                v = concordance(jeu, p, sorted(coupes)) if coupes else []
                return float(np.mean(v)) if len(v) else float("nan")

            for n, p in lignes.items():
                q[(mesure, sujet, n)] = moyenne(p, siennes if n.startswith("niftymic") else communes)
                if n.startswith("s2s") and siennes:
                    q[(mesure, sujet, f"{n}@niftymic")] = moyenne(p, siennes)
        print(f"{sujet} : {len(communes)} coupes communes, {'îlots' if sujet in changes else 'masques inchangés'}", flush=True)

    verdicts = []
    for mesure in ("masques_bruts", "masques_nettoyes"):
        def s2s(sujet, sur=""):
            return [q[(mesure, sujet, f"s2s_g{g}{sur}")] for g in GRAINES if (mesure, sujet, f"s2s_g{g}{sur}") in q]

        etendue = float(np.median([max(s2s(s)) - min(s2s(s)) for s in args.sujets]))
        for x in OUTILS:
            sur = "@niftymic" if x == "niftymic" else ""
            triplets = [(q.get((mesure, s, f"{x}_brut"), np.nan), q.get((mesure, s, f"{x}_net"), np.nan), np.mean(s2s(s, sur) or [np.nan]))
                        for s in args.sujets]
            triplets = [t for t in triplets if np.all(np.isfinite(t))]
            if triplets:
                b, n, m = np.array(triplets).T
                verdicts.append({"mesure": mesure, "outil": x, **juger_equite(b - m, n - m, etendue)})
    ecrire(f"{args.sortie}/equite_q2.tsv", ["mesure", "sujet", "ligne", "q2"],
           [{"mesure": m, "sujet": s, "ligne": n, "q2": v} for (m, s, n), v in q.items()])
    ecrire(f"{args.sortie}/equite_verdicts.tsv", list(verdicts[0]) if verdicts else ["mesure"], verdicts)
    afficher(f"{args.sortie}/equite_verdicts.tsv")
    for m in manque:
        print(f"absent : {m}")


# --- volume segmenté ----------------------------------------------------------------------------------------------------------------


def volumes_cm3(chemin):
    """{étiquette: volume en cm³} d'une segmentation."""
    import nibabel as nib

    img = nib.load(chemin)
    seg = np.asarray(img.dataobj).astype(np.int32)
    voxel = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
    return {int(k): int(n) * voxel for k, n in zip(*np.unique(seg[seg > 0], return_counts=True))}


def attribuer(log_total, log_mouvement, log_reconstruction):
    """Lecture de l'excès de volume (critère écrit avant) à partir des rapports (log) par sujet."""
    total, mvt, rec = (float(np.median(v)) for v in (log_total, log_mouvement, log_reconstruction))
    if total < np.log(EXCES) or int((np.asarray(log_total) > 0).sum()) < len(log_total) - 1:
        return "excès non retrouvé"
    if rec >= 2 * abs(mvt):
        return "reconstruction"
    if mvt >= 2 * abs(rec):
        return "mouvement"
    return "partagé"


def volumes(args):
    v, ecartees, par_etiquette = {}, [], []
    for sujet in args.sujets:
        atlas = f"{args.paquet}/{sujet}/atlas"
        for f in sorted(glob.glob(f"{atlas}/seg_T*_h0.nii.gz")):
            case = re.fullmatch(r"seg_T(.+)_h0\.nii\.gz", os.path.basename(f)).group(1)
            try:
                with open(f"{atlas}/T{case}_h0.reg.txt") as r:
                    correlation = float(r.read().split()[-1])
            except (OSError, ValueError, IndexError):
                correlation = float("nan")
            if not correlation >= CORRELATION_MIN:
                ecartees.append(f"{sujet} {case} (corrélation {correlation:.3f})")
                continue
            vol = volumes_cm3(f)
            v[(sujet, case)] = {"total": sum(vol.values()), "hors_lcr": sum(vol.get(k, 0.0) for k in LABELS)}
            par_etiquette += [{"sujet": sujet, "case": case, "etiquette": k, "cm3": x} for k, x in sorted(vol.items())]
    ecrire(f"{args.sortie}/volumes_etiquettes.tsv", ["sujet", "case", "etiquette", "cm3"], par_etiquette)

    def s2s(sujet, mesure):
        x = [v[(sujet, f"s2s_g{g}")][mesure] for g in GRAINES if (sujet, f"s2s_g{g}") in v]
        return float(np.mean(x)) if x else None

    lignes = []
    for mesure in ("total", "hors_lcr"):
        for x in OUTILS:
            total, mvt, rec, inverse = [], [], [], []
            for sujet in args.sujets:
                m = s2s(sujet, mesure)
                if m is None:
                    continue
                if (sujet, x) in v and (sujet, f"{x}Xm") in v:
                    vx, vxm = v[(sujet, x)][mesure], v[(sujet, f"{x}Xm")][mesure]
                    total.append(np.log(m / vx))
                    mvt.append(np.log(m / vxm))
                    rec.append(np.log(vxm / vx))
                if (sujet, f"s2s_{x}") in v:
                    inverse.append(np.log(m / v[(sujet, f"s2s_{x}")][mesure]))
            if total:
                pct = lambda a: 100 * (float(np.exp(np.median(a))) - 1) if a else float("nan")
                lignes.append({"mesure": mesure, "outil": x, "sujets": len(total), "exces_total_pct": pct(total), "part_mouvement_pct": pct(mvt),
                               "part_reconstruction_pct": pct(rec), "reconstruction_poses_s2s_pct": pct(inverse),
                               "lecture": attribuer(total, mvt, rec), "detail_total_pct": " ".join(f"{100 * (np.exp(t) - 1):+.1f}" for t in total)})
    ecrire(f"{args.sortie}/volumes_parts.tsv", list(lignes[0]) if lignes else ["mesure"], lignes)
    afficher(f"{args.sortie}/volumes_parts.tsv")
    for e in ecartees:
        print(f"écartée : {e}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sous = parser.add_subparsers(dest="commande", required=True)
    options = {
        "epaisseur": (epaisseur, ["racine", "sortie"], False),
        "masques": (masques, ["racine", "jumelle"], True),
        "equite": (equite, ["racine", "resultats", "jumelle", "resultats-net", "sortie"], True),
        "volumes": (volumes, ["paquet", "sortie"], True),
    }
    for nom, (fonction, requis, sujets) in options.items():
        p = sous.add_parser(nom)
        for o in requis:
            p.add_argument(f"--{o}", required=True)
        if sujets:
            p.add_argument("--sujets", nargs="+", required=True)
        if nom == "equite":
            p.add_argument("--medx", default=os.path.abspath("target/release/medx"))
        p.set_defaults(fonction=fonction)
    args = parser.parse_args()
    args.fonction(args)


if __name__ == "__main__":
    main()
