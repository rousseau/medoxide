"""Profil néonatal, étape N2 : `medx svr recon` contre neosr sur des séances HASTE seule, jugés par la pile retirée.

Trois bras, chacun reconstruit **sans** la pile retirée, puis jugé sur les mêmes pixels par le juge de neosr
(`scripts/validate_holdout.py`, variante `nii:<étiquette>:<volume>`) :
  medx_defaut   réglages par défaut, masques `medx fetalbet` ;
  medx_corrige  `--slice-thickness auto --slice-timing auto`, masque de tête de neosr limité à sa région d'intérêt ;
  neosr         reconstruction par défaut de neosr, mouvement réestimé sans la pile.

Les images restent sur la machine qui les héberge. Les sorties par séance (journaux, volumes, tables du juge) vont dans
`--travail`, hors git ; seul `agrege` écrit un tableau sans identifiant, par clé anonyme.

  python neonatal_juge.py lance  --bids B --neosr N --medx M --fetalbet F --seances S.tsv --cles S03 S05 … --travail T
  python neonatal_juge.py complet (mêmes arguments)      # toutes les piles, pour regarder les volumes
  python neonatal_juge.py agrege --travail T --seances S.tsv

`S.tsv` : colonnes `cle`, `sub`, `ses`. Reprise : une passe déjà dans la table du juge n'est pas refaite.
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

SEUIL = 0.005
BRAS = ("medx_defaut", "medx_corrige", "neosr")


def seances(chemin):
    with open(chemin) as f:
        return {r["cle"]: (r["sub"].removeprefix("sub-"), r["ses"].removeprefix("ses-")) for r in csv.DictReader(f, delimiter="\t")}


def lignes(chemin):
    if not Path(chemin).exists():
        return []
    with open(chemin) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def masques_neosr(neosr, bids, sub, ses, retiree, dossier):
    """Masque de tête de neosr des piles restantes (au moins 5 coupes), limité à sa région d'intérêt : les pixels qu'il utilise."""
    sys.path.insert(0, str(neosr))
    import nibabel as nib
    import numpy as np
    from neosr.io import load_session
    from neosr.masks import in_grid, prepare_stacks, roi_grid

    piles = [s for s in load_session(bids, sub, ses) if not retiree or retiree not in s.name]
    prepare_stacks(piles)
    grille, _ = roi_grid(piles, 0.8)
    sorties = []
    for s in piles:
        if s.nz < 5:
            continue
        ijk = np.argwhere(s.mask)
        monde = ijk @ s.affine[:3, :3].T + s.affine[:3, 3]
        m = np.zeros(s.mask.shape, np.uint8)
        m[tuple(ijk[in_grid(grille, monde, margin_vox=1.0)].T)] = 1
        f = dossier / f"{s.name}_desc-tete_mask.nii.gz"
        nib.save(nib.Nifti1Image(m, nib.load(str(s.path)).affine), str(f))
        sorties.append((s.path, f))
    return sorties


def masques_fetalbet(racine, bids, sub, ses, retiree):
    """Masques `medx fetalbet` des piles restantes ; une pile au masque vide ou absent est écartée (medx la refuse)."""
    import nibabel as nib
    import numpy as np

    sorties, ecartees = [], []
    for nii in sorted((bids / f"sub-{sub}/ses-{ses}/anat").glob("*_T2w.nii*")):
        nom = nii.name.split(".nii")[0]
        if retiree in nom:
            continue
        base = nom.removesuffix("_T2w")
        trouves = list((racine / f"sub-{sub}/ses-{ses}/anat").glob(f"{base}_*mask.nii.gz"))
        if trouves and np.asarray(nib.load(str(trouves[0])).dataobj).any():
            sorties.append((nii, trouves[0]))
        else:
            ecartees.append(base.split("_acq-")[-1])
    return sorties, ecartees


def recon(medx, paires, volume, options, journal):
    if volume.exists():
        return True
    if len(paires) < 2:
        journal.write_text(f"moins de deux piles à masque non vide ({len(paires)})\n")
        return False
    provisoire = volume.with_name("en_cours_" + volume.name)
    cmd = [medx, "svr", "recon", "--input", *(p for p, _ in paires), "--mask", *(m for _, m in paires)]
    cmd += ["--output", provisoire, *options]
    with open(journal, "w") as f:
        code = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT).returncode
    if code == 0:
        provisoire.rename(volume)
    return code == 0


def lance(a):
    corr = seances(a.seances)
    table, domaines = a.travail / "juge.tsv", a.travail / "domaines.tsv"
    for cle in a.cles:
        sub, ses = corr[cle]
        t0 = time.time()
        d = a.travail / cle
        d.mkdir(parents=True, exist_ok=True)
        fb, ecartees = masques_fetalbet(a.fetalbet, a.bids, sub, ses, a.retiree)
        if ecartees:
            print(f"{cle} : masque fetalbet vide ou absent, pile écartée : {' '.join(ecartees)}", flush=True)
        ok = {
            "medx_defaut": recon(a.medx, fb, d / "medx_defaut.nii.gz", [], d / "medx_defaut.log"),
            "medx_corrige": recon(
                a.medx,
                masques_neosr(a.neosr, a.bids, sub, ses, a.retiree, d),
                d / "medx_corrige.nii.gz",
                ["--slice-thickness", "auto", "--slice-timing", "auto"],
                d / "medx_corrige.log",
            ),
        }
        for bras, reussi in ok.items():
            if not reussi:
                print(f"{cle} : {bras} en échec (voir le journal)", flush=True)
        print(f"{cle} : medx {time.time() - t0:.0f} s", flush=True)
        variantes = [f"nii:{b}:{d / (b + '.nii.gz')}" for b, reussi in ok.items() if reussi] + ["neosr"]
        for passe in range(a.passes):
            faites = {r["variant"] for r in lignes(table) if (r["participant"], r["session"], r["rep"]) == (sub, ses, str(passe))}
            if "neosr" in faites:
                continue
            t1 = time.time()
            # MPS plante parfois : un processus par passe, un second essai, puis le CPU
            for calcul in ("mps", "mps", "cpu"):
                cmd = [sys.executable, "scripts/validate_holdout.py", "--bids", a.bids, "--participant", sub, "--session", ses]
                cmd += ["--holdout", a.retiree, "--variants", *variantes, "--device", calcul, "--rep-start", passe]
                cmd += ["--out", table, "--domains", domaines, "--domains-without", "medx_defaut"]
                with open(d / f"juge_{passe}.log", "a") as f:
                    code = subprocess.run([str(c) for c in cmd], cwd=a.neosr, stdout=f, stderr=subprocess.STDOUT).returncode
                if code == 0:
                    break
            print(f"{cle} passe {passe} : {'ok' if code == 0 else 'ÉCHEC'} ({calcul}), {time.time() - t1:.0f} s", flush=True)
    print("fini", flush=True)


def complet(a):
    """Reconstruction « corrigée » avec **toutes** les piles, pour l'examen visuel : elle n'entre pas dans le juge."""
    corr = seances(a.seances)
    for cle in a.cles:
        d = a.travail / "complets" / cle
        d.mkdir(parents=True, exist_ok=True)
        paires = masques_neosr(a.neosr, a.bids, *corr[cle], None, d)
        options = ["--slice-thickness", "auto", "--slice-timing", "auto"]
        ok = recon(a.medx, paires, d / "medx_corrige_complet.nii.gz", options, d / "medx.log")
        print(f"{cle} : {'ok' if ok else 'ÉCHEC'}", flush=True)


def valeurs(rows, corr, domaine=None):
    """clé -> bras -> moyenne des passes du NCC médian par coupe ; et nombre de pixels jugés."""
    inverse = {v: k for k, v in corr.items()}
    par = defaultdict(lambda: defaultdict(dict))
    pixels = {}
    for r in rows:
        if domaine is None or r["domain"] == domaine:
            cle = inverse[(r["participant"], r["session"])]
            par[cle][r["variant"]][r["rep"]] = float(r["slice_ncc_median"])
            pixels[cle] = int(r["n_pixels"])
    return {c: {b: mean(p.values()) for b, p in v.items()} for c, v in sorted(par.items())}, pixels, par


def bilan(titre, v, pixels, n):
    print(f"\n### {titre}\n\n| Séance | medx défaut (a) | medx corrigé (b) | neosr (c) | (a) − (c) | (b) − (c) | pixels jugés |")
    print("|---|---|---|---|---|---|---|")
    ac, bc = {}, {}
    for cle, m in v.items():
        a, b, c = (m.get(x) for x in BRAS)
        if a is not None and c is not None:
            ac[cle] = a - c
        if b is not None and c is not None:
            bc[cle] = b - c
        f = lambda x, s="": "—" if x is None else f"{x:{s}.4f}"  # noqa: E731
        print(f"| {cle} | {f(a)} | {f(b)} | {f(c)} | {f(ac.get(cle), '+')} | {f(bc.get(cle), '+')} | {pixels[cle]} |")
    if ac:
        sous = sum(x < -SEUIL for x in ac.values())
        print(f"\nmédiane (a) − (c) : {median(ac.values()):+.4f} ({len(ac)} séances)")
        print(f"H1, (a) < (c) − {SEUIL} : {sous}/{n} (il en faut 10) : {'vraie' if sous >= 10 else 'fausse'}")
    if bc:
        print(f"\nmédiane (b) − (c) : {median(bc.values()):+.4f} ({len(bc)} séances)")
        bien = sum(x >= -SEUIL for x in bc.values())
        print(f"H3, (b) ≥ (c) − {SEUIL} : {bien}/{n} = {bien / n:.0%} (il faut 80 %) : {'vraie' if bien >= 0.8 * n else 'fausse'}")
    if ac and bc:
        ma, mb = median(ac.values()), median(bc.values())
        # réduire de moitié un écart négatif ; sans objet si (a) n'est pas derrière (c)
        h2 = "sans objet ((a) n'est pas derrière (c))" if ma >= 0 else ("vraie" if mb >= ma / 2 else "fausse")
        print(f"H2, écart médian réduit d'au moins moitié : {ma:+.4f} → {mb:+.4f} : {h2}")


def agrege(a):
    corr = seances(a.seances)
    v, pixels, par = valeurs(lignes(a.travail / "juge.tsv"), corr)
    bilan("Juge (règle de validate_holdout.py, pixels communs aux trois bras)", v, pixels, a.attendues)
    etendues = [max(p.values()) - min(p.values()) for b in par.values() for p in [b.get("neosr", {})] if len(p) > 1]
    if etendues:
        print(f"\nbruit : étendue de neosr entre passes, médiane {median(etendues):.4f}, maximum {max(etendues):.4f}")
    rows = lignes(a.travail / "domaines.tsv")
    for dom, titre in (
        ("interior", "Descriptif : pixels dont la PSF est entière dans les trois volumes"),
        ("common_reduced", "Descriptif : (b) et (c) seuls, pixels communs"),
        ("interior_reduced", "Descriptif : (b) et (c) seuls, PSF entière dans les deux volumes"),
    ):
        w, px, _ = valeurs(rows, corr, dom)
        if w:
            bilan(titre, w, px, a.attendues)
    print()
    secrets = {x for paire in corr.values() for x in paire if len(x) > 3}
    assert not secrets & set(re.findall(r"\w+", " ".join(v))), "identifiant dans le tableau agrégé"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="action", required=True)
    un, trois, deux = sp.add_parser("lance"), sp.add_parser("complet"), sp.add_parser("agrege")
    for p in (un, trois, deux):
        p.add_argument("--travail", type=Path, required=True)
        p.add_argument("--seances", type=Path, required=True)
    for n in ("bids", "neosr", "medx", "fetalbet"):
        for p in (un, trois):
            p.add_argument(f"--{n}", type=Path, required=True)
    for p in (un, trois):
        p.add_argument("--cles", nargs="+", required=True)
    un.add_argument("--retiree", default="hasteCor_run-1", help="partie du nom de la pile retirée")
    un.add_argument("--passes", type=int, default=3)
    deux.add_argument("--attendues", type=int, default=14, help="nombre de séances prévues (dénominateur)")
    a = ap.parse_args()
    a.travail = a.travail.expanduser().resolve()
    os.environ.setdefault("RAYON_NUM_THREADS", "4")
    {"lance": lance, "complet": complet, "agrege": agrege}[a.action](a)


if __name__ == "__main__":
    main()
