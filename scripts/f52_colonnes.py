"""Colonnes « poses de medoxide, reconstruction de X » de la matrice croisée F5.2.1 (docs/ROADMAP.md) : SVRTK, NeSVoR, NiftyMIC et
GSVR reconstruisent aux poses figées de medoxide.

Lignes : s2s (graine 1) et s2v (déterministe), poses de `<resultats>/<sujet>/f52/medoxide_<m>_<repli>_g1/poses.tsv` (campagne de
`f52_campagne.py`), sur tous les stacks (`tous`) et sur chaque repli (`sans<k>`). Cases : `<banc>/<sujet>/colonnes/<m>_<repli>__<x>/`
(`poses/` au format de X, `volume.nii.gz`, journal).

- `exporter` : `medx svr export-poses` vers le format de chaque outil (SVRTK : numérotation des coupes prise sur le passage `-debug`
  des mêmes stacks et du même masque, `f52/svrtk_passe1` ou `f52/svrtk_sans<k>`).
- `reconstruire --outil svrtk|nesvor|niftymic` : X reconstruit aux poses données, réglages par défaut sinon.
  SVRTK : `mirtk reconstruct … -transformations -no_registration` (Docker, comme `run_svrtk.py`) ; NeSVoR : `nesvor svr
  --input-slices --registration none --n-iter 1` (la première itération de sa SVR classique ne recale pas ; seule façon de figer les
  poses) ; NiftyMIC : `niftymic_reconstruct_volume_from_slices --dir-input-mc` (Docker amd64, aucun recalage) ; GSVR :
  `run_gsvr.py --poses-figees` (mode coupes, `motion_correction: False`), qui lit directement le TSV de medoxide (pas d'export).
  Un volume présent n'est pas recalculé.

Aucun identifiant de sujet dans le code.

Usage :
  python scripts/f52_colonnes.py exporter --racine R --resultats RES --banc B --sujets … [--medx target/release/medx]
  python scripts/f52_colonnes.py reconstruire --outil svrtk --racine R --banc B --sujets … [--image …] [--plateforme …]
"""

import argparse
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import nibabel as nib

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
from f52_matrice import stacks_du_sujet  # noqa: E402

LIGNES = ("s2s", "s2v")
OUTILS = ("svrtk", "nesvor", "niftymic", "gsvr")
SANS_EXPORT = ("gsvr",)  # lisent le TSV de medoxide


def replis(n):
    """[(nom, indices des stacks)] : tous les stacks, puis chaque stack retiré à son tour (comme `f52_campagne.py`)."""
    return [("tous", list(range(n)))] + [(f"sans{i}", [j for j in range(n) if j != i]) for i in range(n)]


def cases(args, sujet):
    """[(ligne, repli, indices, fichier de poses, dossier de base de la case)] du sujet."""
    stacks, _ = stacks_du_sujet(args.racine, sujet)
    out = []
    for m in LIGNES:
        for nom, indices in replis(len(stacks)):
            out.append((m, nom, indices, f"{args.resultats}/{sujet}/f52/medoxide_{m}_{nom}_g1/poses.tsv",
                        f"{args.banc}/{sujet}/colonnes/{m}_{nom}"))
    return out


def exporter(args):
    for sujet in args.sujets:
        stacks, masques = stacks_du_sujet(args.racine, sujet)
        for m, nom, indices, poses, base in cases(args, sujet):
            for x in args.outils:
                if x in SANS_EXPORT:
                    continue
                d = f"{base}__{x}/poses"
                if os.path.isdir(d) and os.listdir(d):
                    continue
                cmd = [args.medx, "svr", "export-poses", "--input", *[stacks[i] for i in indices],
                       "--mask", *[masques[i] for i in indices], "--poses", poses, "--format", x, "--output-dir", d]
                if x == "svrtk":
                    ref = f"{args.resultats}/{sujet}/f52/svrtk_{'passe1' if nom == 'tous' else nom}"
                    cmd += ["--svrtk-reference", ref]
                r = subprocess.run(cmd, capture_output=True, text=True)
                etat = "ok" if r.returncode == 0 else f"échec : {r.stderr.strip()[-300:]}"
                print(f"{sujet} {m} {nom} → {x} : {etat}", flush=True)


def svrtk(args, stacks, masques, indices, case):
    """SVRTK aux poses données : mêmes entrées que `run_svrtk.py` (masque du premier stack), plus `-transformations -no_registration`."""
    with tempfile.TemporaryDirectory(dir=case, prefix="entree_") as entree:
        noms = []
        for n, i in enumerate(indices):
            shutil.copy(stacks[i], f"{entree}/stack{n}.nii.gz")
            noms.append(f"/in/stack{n}.nii.gz")
        shutil.copy(masques[indices[0]], f"{entree}/masque.nii.gz")
        ep = [str(round(float(nib.load(stacks[i]).header.get_zooms()[2]), 4)) for i in indices]
        rec = " ".join(["mirtk", "reconstruct", "/out/volume.nii.gz", str(len(noms)), *noms, "-mask", "/in/masque.nii.gz",
                        "-thickness", *ep, "-resolution", "0.8", "-transformations", "/tr", "-no_registration"])
        uid = [] if platform.system() != "Linux" else ["--user", f"{os.getuid()}:{os.getgid()}"]
        cmd = ["docker", "run", "--rm", *uid, "--platform", args.plateforme, "-v", f"{os.path.abspath(entree)}:/in:ro",
               "-v", f"{os.path.abspath(case)}/poses:/tr:ro", "-v", f"{os.path.abspath(case)}:/out", args.image,
               "bash", "-lc", f"cd /out && {rec}"]
        r = subprocess.run(cmd, capture_output=True, text=True)
    open(f"{case}/reconstruction.log", "w").write(r.stdout[-20000:] + "\n" + r.stderr[-5000:])
    if r.returncode == 0:  # la sortie de SVRTK n'a qu'un qform : on écrit aussi le sform (comme run_svrtk.py)
        im = nib.load(f"{case}/volume.nii.gz")
        out = nib.Nifti1Image(im.get_fdata(dtype="float32"), im.affine)
        out.set_sform(im.affine, code=1)
        out.set_qform(im.affine, code=1)
        nib.save(out, f"{case}/volume.nii.gz")
    return r.returncode


def nesvor(args, stacks, masques, indices, case):
    cmd = [args.python_nesvor, "-m", "nesvor.cli.main", "svr", "--input-slices", os.path.abspath(f"{case}/poses"),
           "--registration", "none", "--n-iter", "1", "--output-resolution", "0.8", "--device", "-1",
           "--output-volume", os.path.abspath(f"{case}/volume.nii.gz")]
    r = subprocess.run(cmd, cwd=args.nesvor, env={**os.environ, "PYTHONPATH": args.nesvor}, capture_output=True, text=True)
    open(f"{case}/reconstruction.log", "w").write(r.stdout[-20000:] + "\n" + r.stderr[-5000:])
    return r.returncode


def niftymic(args, stacks, masques, indices, case):
    """Les stacks gardent leur nom (les `.tfm` portent le nom du stack, écrits par `medx svr export-poses`)."""
    with tempfile.TemporaryDirectory(dir=case, prefix="entree_") as entree:
        noms, noms_m = [], []
        for i in indices:
            nom = os.path.basename(stacks[i])
            shutil.copy(stacks[i], f"{entree}/{nom}")
            shutil.copy(masques[i], f"{entree}/{nom.removesuffix('.nii.gz')}_mask.nii.gz")
            noms.append(f"/in/{nom}")
            noms_m.append(f"/in/{nom.removesuffix('.nii.gz')}_mask.nii.gz")
        cmd = ["docker", "run", "--rm", "--platform", "linux/amd64", "-v", f"{os.path.abspath(entree)}:/in:ro",
               "-v", f"{os.path.abspath(case)}/poses:/mc:ro", "-v", f"{os.path.abspath(case)}:/out", "renbem/niftymic:latest",
               "niftymic_reconstruct_volume_from_slices", "--filenames", *noms, "--filenames-masks", *noms_m,
               "--dir-input-mc", "/mc", "--output", "/out/volume.nii.gz", "--use-masks-srr", "1"]
        r = subprocess.run(cmd, capture_output=True, text=True)
    open(f"{case}/reconstruction.log", "w").write(r.stdout[-20000:] + "\n" + r.stderr[-5000:])
    return r.returncode


def gsvr(args, stacks, masques, indices, case, poses):
    """GSVR aux poses figées de medoxide ; sorties de GSVR dans `<case>/gsvr/`, volume (fond à 0) copié en `volume.nii.gz`."""
    os.makedirs(case, exist_ok=True)
    cmd = [args.python_gsvr, "-I", "-W", "ignore", f"{SCRIPTS}/run_gsvr.py", "--gsvr", args.gsvr, "--stacks",
           *[stacks[i] for i in indices], "--masques", *[masques[i] for i in indices], "--sortie", f"{case}/gsvr",
           "--poses-figees", poses]
    r = subprocess.run(cmd, capture_output=True, text=True)
    open(f"{case}/reconstruction.log", "w").write(r.stdout[-20000:] + "\n" + r.stderr[-5000:])
    if r.returncode == 0:
        shutil.copy(f"{case}/gsvr/gsvr.nii.gz", f"{case}/volume.nii.gz")
    return r.returncode


def reconstruire(args):
    fonction = {"svrtk": svrtk, "nesvor": nesvor, "niftymic": niftymic, "gsvr": gsvr}[args.outil]
    for sujet in args.sujets:
        stacks, masques = stacks_du_sujet(args.racine, sujet)
        for m, nom, indices, poses, base in cases(args, sujet):
            case = f"{base}__{args.outil}"
            if os.path.exists(f"{case}/volume.nii.gz"):
                continue
            debut = time.time()
            if args.outil in SANS_EXPORT:
                if not os.path.exists(poses):
                    continue
                code = fonction(args, stacks, masques, indices, case, poses)
            elif not os.path.isdir(f"{case}/poses"):
                continue
            else:
                code = fonction(args, stacks, masques, indices, case)
            print(f"{time.strftime('%FT%T')} {sujet} {m} {nom} × {args.outil} : code {code}, {time.time() - debut:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("etape", choices=["exporter", "reconstruire"])
    p.add_argument("--racine", required=True)
    p.add_argument("--resultats")
    p.add_argument("--banc", required=True)
    p.add_argument("--sujets", nargs="+", required=True)
    p.add_argument("--outils", nargs="+", default=list(OUTILS))
    p.add_argument("--outil", choices=OUTILS)
    p.add_argument("--medx", default="target/release/medx")
    p.add_argument("--image", default="fetalsvrtk/svrtk:general_auto_arm")
    p.add_argument("--plateforme", default="linux/arm64")
    p.add_argument("--nesvor", default=os.path.expanduser("~/Exp/oxide/svr/NeSVoR-0.5.0"))
    p.add_argument("--python-nesvor", default=os.path.expanduser("~/Exp/oxide/svr/nesvor-env/bin/python"))
    p.add_argument("--gsvr", default=os.path.expanduser("~/Exp/oxide/svr/Gaussian-Primitives-for-Fast-SVR"))
    p.add_argument("--python-gsvr", default=os.path.expanduser("~/Exp/oxide/svr/gsvr-env/bin/python"))
    args = p.parse_args()
    (exporter if args.etape == "exporter" else reconstruire)(args)


if __name__ == "__main__":
    main()
