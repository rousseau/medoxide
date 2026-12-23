"""Q3 et Q4 de la matrice croisée F5.2.1 (docs/ROADMAP.md) : Dice BOUNTI entre replis et entre graines, trous dans le cerveau segmenté.

Trois étapes, chacune sur la machine qui a ce qu'il faut :

- `croiser` (machine des résultats, CPU) : cases croisées par repli, poses de repli de SVRTK (`f52/svrtk_sans<k>`) et de NeSVoR
  (`f52/nesvor_sans<k>_g1/coupes` ; les graines de `nesvor svr` sont identiques au bit) reconstruites par medoxide aux poses figées
  (`medx svr recon --poses-externes`, défauts), sur les stacks du repli : `<banc>/<sujet>/replis/<x>_sans<k>__medoxide/`.
- `preparer` (machine des résultats) : un dossier par sujet au format de `analyse_reproductibilite_segmentation.py` :
  `full.nii.gz` (référence placée sur l'atlas : s2s graine 1, tous les stacks) et `<case>_h<k>.nii.gz` (repli sans le stack k) ;
  les volumes complets de chaque case y sont aussi, comme variante à un seul repli `T<case>_h0`, pour Q4. Plus l'atlas STA31.
- `mesurer` (machine GPU) : pour chaque sujet, `analyse_reproductibilite_segmentation.py` (orientation de la référence, recalage de
  chaque volume sur elle, BOUNTI, M1 entre graines de s2s et M2 entre replis), puis Q4 (fraction de voxels nuls dans le cerveau
  segmenté fermé, volumes complets, comme `evaluation_analyse.py`) et la corrélation de chaque recalage : `<sujet>/q4.tsv`.
- `agreger` (n'importe où) : `<sortie>/q3_cases.tsv`, `q3_parts.tsv`, `q4_cases.tsv` ; parts « mouvement » (Q(poses X, reconstr.
  medoxide) − Q(s2s)) et « reconstruction » (Q(X) − Q(poses X, reconstr. medoxide)), lecture pré-déclarée de F5.2.1 (médiane
  au-delà de l'étendue entre graines de s2s, ici l'étendue de Q3 entre ses 3 graines, et même signe sur au moins 4 sujets sur 6) ;
  M1 (Dice entre graines de s2s au même repli) est rapporté à part.

Cases : s2s_g1..3, s2v (medoxide aux défauts ; s2v identique au bit entre graines), svrtk, nesvor (graine 1), gsvr (passe 1 ;
`run_gsvr.py`, volume à fond remis à 0), et les croisées svrtkXm, nesvorXm, niftymicXm, gsvrXm ; NiftyMIC (passe 1 pour le volume complet ; son repli sans1 antérieur à la campagne est
repris) ; volume complet seulement : enteteXm. Aucun identifiant de sujet dans le code.

Usage :
  python scripts/f52_q3q4.py croiser  --racine R --resultats RES --banc B --sujets … [--medx target/release/medx]
  python scripts/f52_q3q4.py preparer --racine R --resultats RES --banc B --paquet P --sujets … [--atlas data/atlas/gholipour/STA31.nii.gz]
  python scripts/f52_q3q4.py mesurer  --paquet P --sujets … --bin <dossier de medx>
  python scripts/f52_q3q4.py agreger  --paquet P --sortie S --sujets … [--banc B : critère de couverture]
"""

import argparse
import csv
import glob
import itertools
import os
import re
import shutil
import subprocess
import sys

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)

GRAINES = ("s2s_g1", "s2s_g2", "s2s_g3")
# colonnes « poses de medoxide, reconstruction de X » (f52_colonnes.py) : <m>_<x>
CONCURRENTS = ("svrtk", "nesvor", "niftymic", "gsvr")
COLONNES = tuple(f"{m}_{x}" for m in ("s2s", "s2v") for x in CONCURRENTS)
REPLIS = GRAINES + ("s2v",) + CONCURRENTS + tuple(f"{x}Xm" for x in CONCURRENTS) + COLONNES
COMPLETS = REPLIS + ("enteteXm",)
LABELS = [3, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 17]  # ceux de Q3 (evaluation_analyse.py)


def croiser(args):
    from f52_matrice import reconstruire, stacks_du_sujet

    for sujet in args.sujets:
        stacks, masques = stacks_du_sujet(args.racine, sujet)
        f52 = f"{args.resultats}/{sujet}/f52"
        for k in range(len(stacks)):
            garde = [i for i in range(len(stacks)) if i != k]
            st, ma = [stacks[i] for i in garde], [masques[i] for i in garde]
            nifty = f"{f52}/niftymic_sans{k}/motion_correction"
            if not os.path.isdir(nifty):
                nifty = f"{args.resultats}/{sujet}/niftymic_sans{k}/motion_correction"  # repli calculé avant la campagne
            for x, fmt, source in (("svrtk", "svrtk", f"{f52}/svrtk_sans{k}"), ("nesvor", "nesvor", f"{f52}/nesvor_sans{k}_g1/coupes"),
                                   ("niftymic", "niftymic", nifty), ("gsvr", "tsv", f"{f52}/gsvr_sans{k}/poses_gsvr.tsv")):
                if not os.path.exists(source):
                    print(f"{sujet} {x} sans{k} : poses absentes ({source})", flush=True)
                    continue
                case = f"{args.banc}/{sujet}/replis/{x}_sans{k}__medoxide"
                c = reconstruire(args.medx, st, ma, fmt, source, case)
                print(f"{sujet} {x} sans{k} × medoxide : {c}", flush=True)
        # volume complet de NiftyMIC de la campagne (passe 1) : case croisée et poses calées (ligne Q2 de f52_agregat.py)
        source = f"{f52}/niftymic_passe1/motion_correction"
        if os.path.isdir(source):
            c = reconstruire(args.medx, stacks, masques, "niftymic", source, f"{args.banc}/{sujet}/niftymic_campagne__medoxide")
            print(f"{sujet} niftymic passe1 × medoxide : {c}", flush=True)


def sources(args, sujet):
    """{(case, repli ou None): volume} ; repli None = tous les stacks."""
    f52, banc = f"{args.resultats}/{sujet}/f52", f"{args.banc}/{sujet}"
    out = {}
    for nom in glob.glob(f"{f52}/*"):
        b = os.path.basename(nom)
        m = re.fullmatch(r"medoxide_(s2s|s2v)_(tous|sans\d)_g(\d)", b)
        if m and (m.group(1) == "s2s" or m.group(3) == "1"):
            case = f"s2s_g{m.group(3)}" if m.group(1) == "s2s" else "s2v"
            out[(case, None if m.group(2) == "tous" else int(m.group(2)[4:]))] = f"{nom}/volume.nii.gz"
        m = re.fullmatch(r"nesvor_(tous|sans\d)_g1", b)
        if m:
            out[("nesvor", None if m.group(1) == "tous" else int(m.group(1)[4:]))] = f"{nom}/nesvor.nii.gz"
        m = re.fullmatch(r"svrtk_(passe1|sans\d)", b)
        if m:
            out[("svrtk", None if m.group(1) == "passe1" else int(m.group(1)[4:]))] = f"{nom}/svrtk.nii.gz"
        m = re.fullmatch(r"gsvr_(passe1|sans\d)", b)
        if m:
            out[("gsvr", None if m.group(1) == "passe1" else int(m.group(1)[4:]))] = f"{nom}/gsvr.nii.gz"
        m = re.fullmatch(r"niftymic_(passe1|sans\d)", b)
        if m and os.path.exists(f"{nom}/srr.nii.gz"):
            out[("niftymic", None if m.group(1) == "passe1" else int(m.group(1)[4:]))] = f"{nom}/srr.nii.gz"
    for f in glob.glob(f"{args.resultats}/{sujet}/niftymic_sans[0-9]/srr.nii.gz"):  # repli calculé avant la campagne
        out.setdefault(("niftymic", int(re.search(r"sans(\d)", f).group(1))), f)
    for x in ("entete",) + CONCURRENTS:
        out[(f"{x}Xm", None)] = f"{banc}/{x}__medoxide/volume.nii.gz"
    for nom in glob.glob(f"{banc}/colonnes/*__*"):
        m = re.fullmatch(r"(s2s|s2v)_(tous|sans\d)__(svrtk|nesvor|niftymic|gsvr)", os.path.basename(nom))
        if m:
            out[(f"{m.group(1)}_{m.group(3)}", None if m.group(2) == "tous" else int(m.group(2)[4:]))] = f"{nom}/volume.nii.gz"
    for nom in glob.glob(f"{banc}/replis/*__medoxide"):
        m = re.fullmatch(r"(svrtk|nesvor|niftymic|gsvr)_sans(\d)__medoxide", os.path.basename(nom))
        if m:
            out[(f"{m.group(1)}Xm", int(m.group(2)))] = f"{nom}/volume.nii.gz"
    return {k: v for k, v in out.items() if os.path.exists(v)}


def preparer(args):
    os.makedirs(args.paquet, exist_ok=True)
    shutil.copy(args.atlas, f"{args.paquet}/STA31.nii.gz")
    for sujet in args.sujets:
        d = f"{args.paquet}/{sujet}"
        os.makedirs(d, exist_ok=True)
        src = sources(args, sujet)
        shutil.copy(src[("s2s_g1", None)], f"{d}/full.nii.gz")
        for (case, repli), chemin in sorted(src.items(), key=str):
            cible = f"{d}/T{case}_h0.nii.gz" if repli is None else f"{d}/{case}_h{repli}.nii.gz"
            shutil.copy(chemin, cible)
        print(f"{sujet} : {len(src)} volumes ({sum(1 for k in src if k[1] is None)} complets)", flush=True)


def mesurer(args):
    import nibabel as nib
    from scipy.ndimage import binary_closing

    env = {**os.environ, "MEDOXIDE_ATLAS": os.path.abspath(f"{args.paquet}/STA31.nii.gz")}
    for sujet in args.sujets:
        d = f"{args.paquet}/{sujet}"
        presentes = {re.sub(r"_h\d\.nii\.gz$", "", os.path.basename(f)) for f in glob.glob(f"{d}/*_h[0-9].nii.gz")}
        variantes = [v for v in list(REPLIS) + [f"T{c}" for c in COMPLETS] if v in presentes]
        print(f"== {sujet} : {len(variantes)} variantes", flush=True)
        r = subprocess.run([sys.executable, "-I", f"{SCRIPTS}/analyse_reproductibilite_segmentation.py", "--dossier", d,
                            "--variantes", *variantes, "--graines", *[g for g in GRAINES if g in presentes],
                            "--bin", os.path.abspath(args.bin)], env=env)
        if r.returncode != 0:
            print(f"{sujet} : échec ({r.returncode})", flush=True)
            continue
        A = f"{d}/atlas"
        lignes = ["case\ttrous_pct\tcorrelation_recalage"]
        for c in COMPLETS:
            fi, fs = f"{A}/T{c}_h0.nii.gz", f"{A}/seg_T{c}_h0.nii.gz"
            if not (os.path.exists(fi) and os.path.exists(fs)):
                continue
            zone = binary_closing(np.asarray(nib.load(fs).dataobj) > 0, iterations=4)
            im = np.asarray(nib.load(fi).dataobj)
            trous = 100 * ((im <= 0) & zone).sum() / max(zone.sum(), 1)
            reg = open(f"{A}/T{c}_h0.reg.txt").read().strip().split()[-1] if os.path.exists(f"{A}/T{c}_h0.reg.txt") else "n/a"
            lignes.append(f"{c}\t{trous:.4f}\t{reg}")
        open(f"{d}/q4.tsv", "w").write("\n".join(lignes) + "\n")
        print(open(f"{d}/q4.tsv").read(), flush=True)


def mesurer_independant(args):
    """Placement robuste (règle d'E102 du 14 décembre) : chaque volume `<case>_h<k>.nii.gz` du dossier du sujet est placé seul sur
    l'atlas (masque BOUNTI, `atlas_orientation_dense.py`, premier des trois meilleurs candidats dont la segmentation passe
    `controle_anatomique.controle`), sans passer par la référence. Sorties dans `<sujet>/atlas_indep/` : `seg_<case>_h<k>.nii.gz`
    (volumes placés seulement) et `placement.tsv` (candidat retenu, -1 = non placé)."""
    from controle_anatomique import controle

    medx = os.path.abspath(f"{args.bin}/medx")
    env = {**os.environ, "MEDOXIDE_ATLAS": os.path.abspath(f"{args.paquet}/STA31.nii.gz")}

    def lancer(cmd, journal):
        with open(journal, "w") as j:
            return subprocess.run(cmd, stdout=j, stderr=subprocess.STDOUT, env=env).returncode

    for sujet in args.sujets:
        d = f"{args.paquet}/{sujet}"
        indep = f"{d}/atlas_indep"
        os.makedirs(indep, exist_ok=True)
        tableau = f"{indep}/placement.tsv"
        faits = {}
        if os.path.exists(tableau):
            faits = {r["volume"]: r for r in csv.DictReader(open(tableau), delimiter="\t")}
        volumes = sorted(os.path.basename(f).removesuffix(".nii.gz") for f in glob.glob(f"{d}/*_h[0-9].nii.gz"))
        print(f"== {sujet} : {len(volumes)} volumes, placement indépendant", flush=True)
        for v in volumes:
            if v in faits:
                continue
            w = f"{indep}/{v}"
            os.makedirs(w, exist_ok=True)
            if not os.path.exists(f"{w}/masque.nii.gz"):
                lancer([medx, "bounti", "--input", f"{d}/{v}.nii.gz", "--output", f"{w}/seg_brut.nii.gz",
                        "--brain-mask", f"{w}/masque.nii.gz"], f"{w}/bet.log")
            if not os.path.exists(f"{w}/cand_0.nii.gz"):
                lancer([sys.executable, "-I", f"{SCRIPTS}/atlas_orientation_dense.py", f"{d}/{v}.nii.gz", f"{w}/masque.nii.gz", w],
                       f"{w}/dense.log")
            choisi = -1
            for k in range(3):
                c = f"{w}/cand_{k}.nii.gz"
                if not os.path.exists(c):
                    break
                if not os.path.exists(f"{w}/seg_cand_{k}.nii.gz"):
                    lancer([medx, "bounti", "--input", c, "--output", f"{w}/seg_cand_{k}.nii.gz"], f"{w}/seg_cand_{k}.log")
                if controle(f"{w}/seg_cand_{k}.nii.gz")[0]:
                    choisi = k
                    break
            if choisi >= 0:
                shutil.copy(f"{w}/seg_cand_{choisi}.nii.gz", f"{indep}/seg_{v}.nii.gz")
                shutil.copy(f"{w}/cand_{choisi}.nii.gz", f"{indep}/{v}.nii.gz")
            for f in glob.glob(f"{w}/cand_*.nii.gz"):  # candidats non retenus : place disque
                os.remove(f)
            faits[v] = {"volume": v, "candidat": str(choisi)}
            with open(tableau, "w") as t:
                t.write("volume\tcandidat\n" + "".join(f"{r['volume']}\t{r['candidat']}\n" for r in faits.values()))
            print(f"{v} : candidat {choisi}", flush=True)


def agreger(args):
    """Q3 et Q4 par case. Critère de couverture de F5.2.1 (c) : un repli d'un concurrent n'entre dans Q3 que si ses poses
    couvrent au moins 50 % des coupes à masque et 2 stacks (journal de la case croisée `<x>_sans<k>__medoxide`, `--banc`) ;
    il faut au moins 2 replis évaluables. Les parts comparent à s2s sur les mêmes replis."""
    import nibabel as nib

    def dice(a, b):
        return float(np.mean([2 * ((a == k) & (b == k)).sum() / max((a == k).sum() + (b == k).sum(), 1) for k in LABELS]))

    def evaluable(chemin):
        f = f"{chemin}/recon.log"
        if not (os.path.exists(f) and os.path.exists(f"{chemin}/volume.nii.gz")):
            return False
        return "; case évaluable" in open(f).read()

    def replis_valides(sujet, case, hs):
        x = case.removesuffix("Xm")
        if x not in CONCURRENTS or not args.banc:
            return hs
        return [h for h in hs if evaluable(f"{args.banc}/{sujet}/replis/{x}_sans{h}__medoxide")]

    def correlation(fichier):
        try:
            return float(open(fichier).read().split()[-1])
        except (OSError, ValueError, IndexError):
            return float("nan")

    q3, q4, details, segs_sujet = {}, {}, [], {}
    for sujet in args.sujets:
        A = f"{args.paquet}/{sujet}/{'atlas_indep' if args.protocole == 'independant' else 'atlas'}"
        segs = {}
        for f in glob.glob(f"{A}/seg_*_h[0-9].nii.gz"):
            m = re.fullmatch(r"seg_(.+)_h(\d)\.nii\.gz", os.path.basename(f))
            if m and not m.group(1).startswith("T"):
                segs[(m.group(1), int(m.group(2)))] = np.asarray(nib.load(f).dataobj).astype(np.int16)
        segs_sujet[sujet] = segs
        for case in REPLIS:
            tous = sorted(h for (c, h) in segs if c == case)
            hs = replis_valides(sujet, case, tous)
            paires = [dice(segs[(case, a)], segs[(case, b)]) for a, b in itertools.combinations(hs, 2)]
            faibles = sum(correlation(f"{A}/{case}_h{h}.reg.txt") < 0.9 for h in hs)
            details.append((sujet, case, len(tous), len(hs), faibles, float(np.mean(paires)) if paires else float("nan")))
            if paires:
                q3[(sujet, case)] = (float(np.mean(paires)), hs)
        m1 = [dice(segs[(a, h)], segs[(b, h)]) for h in sorted({h for (_, h) in segs})
              for a, b in itertools.combinations([g for g in GRAINES if (g, h) in segs], 2)]
        q3[(sujet, "M1_s2s")] = (float(np.mean(m1)) if m1 else float("nan"), [])
        f = f"{args.paquet}/{sujet}/q4.tsv"
        if os.path.exists(f):
            for r in csv.DictReader(open(f), delimiter="\t"):
                c = r["case"]
                ok = True
                if args.banc and c.startswith("niftymic"):  # volume complet de NiftyMIC : couverture du passage complet
                    ok = evaluable(f"{args.banc}/{sujet}/{'niftymic' if c == 'niftymicXm' else 'niftymic_campagne'}__medoxide")
                q4[(sujet, c)] = (float(r["trous_pct"]), r["correlation_recalage"], ok)
    os.makedirs(args.sortie, exist_ok=True)
    with open(f"{args.sortie}/q3_cases.tsv", "w") as f:
        f.write("sujet\tcase\treplis\treplis_evaluables\trecalages_sous_0.9\tq3_dice_replis\n")
        for d in details:
            f.write("\t".join(str(v) for v in d[:5]) + f"\t{d[5]:.4f}\n")
        for s in args.sujets:
            f.write(f"{s}\tM1_s2s\t\t\t\t{q3[(s, 'M1_s2s')][0]:.4f}\n")
    with open(f"{args.sortie}/q4_cases.tsv", "w") as f:
        f.write("sujet\tcase\ttrous_pct\tcorrelation_recalage\tevaluable\n")
        for (s, c), (v, reg, ok) in q4.items():
            f.write(f"{s}\t{c}\t{v:.4f}\t{reg}\t{int(ok)}\n")

    def s2s(s, hs):
        """Q3 de s2s (moyenne des graines) sur les replis hs."""
        segs = segs_sujet[s]
        v = [float(np.mean([dice(segs[(g, a)], segs[(g, b)]) for a, b in itertools.combinations(hs, 2)]))
             for g in GRAINES if all((g, h) in segs for h in hs)]
        return float(np.mean(v)) if v and len(hs) >= 2 else float("nan")

    def q(s, case):
        return q3.get((s, case), (float("nan"), []))

    # étendue entre graines : écart max − min de Q3 entre les trois graines de s2s, médiane sur les sujets (comme pour Q2)
    etendue = float(np.nanmedian([max(v) - min(v) for s in args.sujets
                                  if len(v := [q(s, g)[0] for g in GRAINES if (s, g) in q3]) >= 2]))
    lignes = ["part\tconcurrent\tsujets\tmediane\tetendue_graines\tmeme_signe\tnette\tdetail"]
    for x in CONCURRENTS:
        parts = {"mouvement": [], "reconstruction": [], "total": []}
        for s in args.sujets:
            (vx, hx), (vxm, hxm) = q(s, x), q(s, f"{x}Xm")
            hs = sorted(set(hx) & set(hxm)) if hx and hxm else (hxm or hx)
            if np.isfinite(vxm):
                parts["mouvement"].append(vxm - s2s(s, hxm))
            if np.isfinite(vx) and np.isfinite(vxm) and hx == hxm:
                parts["reconstruction"].append(vx - vxm)
            if np.isfinite(vx):
                parts["total"].append(vx - s2s(s, hx))
            del hs
        # chemin inverse (poses de medoxide s2s, reconstruction de X) : Q(s2s_x) − Q(s2s), mêmes replis
        parts["inverse_poses_m_reconstr_x"] = []
        for s in args.sujets:
            vi, hi = q(s, f"s2s_{x}")
            if np.isfinite(vi):
                parts["inverse_poses_m_reconstr_x"].append(vi - s2s(s, hi))
        for part, d in parts.items():
            d = np.array([v for v in d if np.isfinite(v)])
            if not len(d):
                continue
            med, signe = float(np.median(d)), int(max((d > 0).sum(), (d < 0).sum()))
            lignes.append(f"{part}\t{x}\t{len(d)}\t{med:+.4f}\t{etendue:.4f}\t{signe}\t{int(abs(med) > etendue and signe >= 4)}\t"
                          + " ".join(f"{v:+.4f}" for v in d))
    open(f"{args.sortie}/q3_parts.tsv", "w").write("\n".join(lignes) + "\n")
    print(open(f"{args.sortie}/q3_cases.tsv").read())
    print("\n".join(lignes))
    print(f"(étendue entre graines de Q3 de s2s, médiane sur les sujets : {etendue:.4f})")
    print(open(f"{args.sortie}/q4_cases.tsv").read())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("etape", choices=["croiser", "preparer", "mesurer", "mesurer-independant", "agreger"])
    p.add_argument("--protocole", choices=["reference", "independant"], default="reference",
                   help="agreger : segmentations du protocole par la référence (atlas/) ou du placement indépendant (atlas_indep/)")
    p.add_argument("--racine")
    p.add_argument("--resultats")
    p.add_argument("--banc")
    p.add_argument("--paquet")
    p.add_argument("--sortie")
    p.add_argument("--sujets", nargs="+", required=True)
    p.add_argument("--medx", default="target/release/medx")
    p.add_argument("--bin", default="target/release")
    p.add_argument("--atlas", default=os.path.join(SCRIPTS, "..", "data", "atlas", "gholipour", "STA31.nii.gz"))
    args = p.parse_args()
    {"croiser": croiser, "preparer": preparer, "mesurer": mesurer, "mesurer-independant": mesurer_independant,
     "agreger": agreger}[args.etape](args)


if __name__ == "__main__":
    main()
