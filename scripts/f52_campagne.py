"""Campagne de calculs de F5.2.1, point (d) validé (docs/ROADMAP.md) : les poses et volumes qui manquent pour Q3 de la matrice croisée.

Parties (`--parties`, toutes par défaut), chacune sur les sujets donnés, sorties dans `<resultats>/<sujet>/f52/` :

- `svrtk-replis` : SVRTK `-debug` sur chaque repli (un stack retiré : `sans<i>`), pour avoir ses poses par coupe ;
- `svrtk-det` : SVRTK `-debug` deux fois sur tous les stacks (`passe1`, `passe2`) : déterminisme ;
- `niftymic-replis` : NiftyMIC avec `--write-motion-correction` sur les replis qui n'en ont pas (`sans<i>`) ;
- `niftymic-det` : NiftyMIC deux fois sur tous les stacks, avec ses transformations (`passe1`, `passe2`) ;
- `nesvor` : NeSVoR graines 1, 2 et 3 sur tous les stacks et sur chaque repli, toutes sur la machine de la campagne ;
- `gsvr` : GSVR (`run_gsvr.py`, GPU, réglages du dépôt) deux fois sur tous les stacks (`passe1`, `passe2` : déterminisme) et sur
  chaque repli (`sans<i>`) : volume, poses par coupe converties et contrôle de leur sens (E103, décision du 21 décembre 2026) ;
- `medoxide` : `medx svr recon` aux défauts (`--motion s2s` et `--motion s2v`), graines 1, 2 et 3 (`--s2s-seed`), tous les
  stacks et chaque repli : volume et poses.

`--seulement` ne garde que les tâches dont le nom correspond (`f52_verifications.py` : volumes complets seulement).
Chaque tâche est sautée si sa sortie existe (reprise sans perte) ; une tâche qui échoue est notée et la campagne continue.
Journal : une ligne par tâche (début, durée, code) dans `<resultats>/f52_campagne.log`. `--verifier` contrôle les
prérequis (images Docker, NeSVoR, exécution amd64 pour NiftyMIC) et sort ; `--plan` liste les tâches à faire sans rien lancer.

Outils (comme les passages déjà faits, voir `run_svrtk.py`, `run_niftymic.py`, `run_nesvor.py`) : SVRTK dans Docker
(`fetalsvrtk/svrtk:general_auto_arm` sur aarch64, `general_auto_amd` sur x86_64), NiftyMIC dans Docker (`renbem/niftymic`,
amd64 : émulé sur aarch64, des heures par passage), NeSVoR 0.5.0 lancé depuis ses sources (`--nesvor`, CPU). Aucun identifiant
de sujet dans le code : sujets passés en arguments.

Usage : python scripts/f52_campagne.py --racine data/svr/jeu_reel_tru_haste --resultats data/svr/results --sujets sub-A … \\
            [--parties svrtk-replis nesvor gsvr medoxide] [--nesvor ~/Exp/oxide/svr/NeSVoR-0.5.0] [--medx target/release/medx] [--plan | --verifier]
"""

import argparse
import os
import platform
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from f52_matrice import stacks_du_sujet  # noqa: E402

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
PARTIES = ["svrtk-replis", "svrtk-det", "niftymic-replis", "niftymic-det", "nesvor", "gsvr", "medoxide"]
# durées indicatives par tâche (s), mesurées sur les passages déjà faits (journaux de F2.5) ; NiftyMIC émulé : ordre de grandeur
DUREES = {"svrtk": 150, "niftymic-natif": 900, "niftymic-emule": 4 * 3600, "nesvor": 600, "gsvr": 200, "s2s": 420, "s2v": 340}


def replis(n):
    """Les replis d'un sujet à n stacks : chaque stack retiré à son tour."""
    return [(f"sans{i}", [j for j in range(n) if j != i]) for i in range(n)]


def taches(args, sujet):
    """Liste des tâches (nom, sortie attendue, commande, durée indicative) d'un sujet."""
    stacks, masques = stacks_du_sujet(args.racine, sujet)
    n = len(stacks)
    base = f"{args.resultats}/{sujet}"
    f52 = f"{base}/f52"
    py = [sys.executable, "-I"]
    emule = platform.machine() not in ("x86_64", "AMD64")
    image_svrtk = "fetalsvrtk/svrtk:general_auto_arm" if emule else "fetalsvrtk/svrtk:general_auto_amd"
    plateforme = "linux/arm64" if emule else "linux/amd64"
    sortie = []

    def svrtk(nom, indices):
        d = f"{f52}/svrtk_{nom}"
        sortie.append((f"svrtk {nom}", f"{d}/svrtk.nii.gz",
                       py + [f"{SCRIPTS}/run_svrtk.py", "--stacks", *[stacks[i] for i in indices], "--mask", masques[indices[0]],
                             "--sortie", d, "--debug", "--image", image_svrtk, "--plateforme", plateforme], DUREES["svrtk"]))

    def niftymic(nom, indices):
        d = f"{f52}/niftymic_{nom}"
        sortie.append((f"niftymic {nom}", f"{d}/srr.nii.gz",
                       py + [f"{SCRIPTS}/run_niftymic.py", "--stacks", *[stacks[i] for i in indices],
                             "--masques", *[masques[i] for i in indices], "--sortie", d, "--mouvement", "--delai-h", "8"],
                       DUREES["niftymic-emule" if emule else "niftymic-natif"]))

    def nesvor(nom, indices, graine):
        d = f"{f52}/nesvor_{nom}_g{graine}"
        sortie.append((f"nesvor {nom} graine {graine}", f"{d}/poses_nesvor.tsv",
                       [args.python_nesvor, "-I", f"{SCRIPTS}/run_nesvor.py", "--stacks", *[stacks[i] for i in indices],
                             "--masques", *[masques[i] for i in indices], "--sortie", d, "--nesvor", args.nesvor,
                             "--graine", str(graine)], DUREES["nesvor"]))

    def gsvr(nom, indices):
        d = f"{f52}/gsvr_{nom}"
        sortie.append((f"gsvr {nom}", f"{d}/poses_gsvr.tsv",
                       ["bash", "-c", f'mkdir -p "{d}" && "{args.python_gsvr}" -I -W ignore "{SCRIPTS}/run_gsvr.py" --gsvr "{args.gsvr}"'
                        + " --stacks " + " ".join(f'"{stacks[i]}"' for i in indices)
                        + " --masques " + " ".join(f'"{masques[i]}"' for i in indices)
                        + f' --sortie "{d}" > "{d}/gsvr.log" 2>&1'], DUREES["gsvr"]))

    def medoxide(nom, indices, mouvement, graine):
        d = f"{f52}/medoxide_{mouvement}_{nom}_g{graine}"
        sortie.append((f"medoxide {mouvement} {nom} graine {graine}", f"{d}/poses.tsv",
                       ["bash", "-c", f'mkdir -p "{d}" && "{args.medx}" svr recon --input '
                        + " ".join(f'"{stacks[i]}"' for i in indices) + " --mask " + " ".join(f'"{masques[i]}"' for i in indices)
                        + f' --motion {mouvement} --s2s-seed {graine} --output "{d}/volume.nii.gz" --poses "{d}/poses.tsv.tmp"'
                        + f' --quality "{d}/qualite.tsv" > "{d}/recon.log" 2>&1 && mv "{d}/poses.tsv.tmp" "{d}/poses.tsv"'],
                       DUREES[mouvement]))

    tous = ("tous", list(range(n)))
    if "svrtk-replis" in args.parties:
        for nom, indices in replis(n):
            svrtk(nom, indices)
    if "svrtk-det" in args.parties:
        svrtk("passe1", tous[1])
        svrtk("passe2", tous[1])
    if "niftymic-replis" in args.parties:
        for nom, indices in replis(n):
            if not os.path.exists(f"{base}/niftymic_{nom}/motion_correction"):
                niftymic(nom, indices)
    if "niftymic-det" in args.parties:
        niftymic("passe1", tous[1])
        niftymic("passe2", tous[1])
    if "nesvor" in args.parties:
        # les trois graines sur la même machine (décision du 3 décembre) : la graine 1 des passages antérieurs, faite sur une
        # autre machine, n'est pas reprise (NeSVoR n'est pas reproductible d'une machine à l'autre à graine égale)
        for nom, indices in [tous] + replis(n):
            for graine in (1, 2, 3):
                nesvor(nom, indices, graine)
    if "gsvr" in args.parties:
        gsvr("passe1", tous[1])
        gsvr("passe2", tous[1])
        for nom, indices in replis(n):
            gsvr(nom, indices)
    if "medoxide" in args.parties:
        for nom, indices in [tous] + replis(n):
            for mouvement in ("s2s", "s2v"):
                for graine in (1, 2, 3):
                    medoxide(nom, indices, mouvement, graine)
    return sortie


def verifier(args):
    """Prérequis des parties demandées ; rend la liste des manques."""
    manques = []
    images = subprocess.run(["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"], capture_output=True, text=True).stdout.split()
    emule = platform.machine() not in ("x86_64", "AMD64")
    if any(p.startswith("svrtk") for p in args.parties):
        attendue = "fetalsvrtk/svrtk:general_auto_arm" if emule else "fetalsvrtk/svrtk:general_auto_amd"
        if attendue not in images:
            manques.append(f"image Docker {attendue} absente (docker pull {attendue})")
    if any(p.startswith("niftymic") for p in args.parties):
        if "renbem/niftymic:latest" not in images:
            manques.append("image Docker renbem/niftymic:latest absente (docker pull renbem/niftymic:latest)")
        if emule and not any(os.path.exists(f"/proc/sys/fs/binfmt_misc/{n}") for n in ("qemu-x86_64", "x86_64")):
            manques.append("exécution amd64 impossible ici (pas de qemu-x86_64 dans binfmt_misc) : NiftyMIC sur une machine x86_64")
    if "nesvor" in args.parties:
        if not os.path.isdir(args.nesvor):
            manques.append(f"NeSVoR absent : {args.nesvor} (sources de NeSVoR 0.5.0 et son environnement)")
        else:
            r = subprocess.run([args.python_nesvor, "-c", "import nesvor"], cwd=args.nesvor, capture_output=True, text=True,
                               env={**os.environ, "PYTHONPATH": args.nesvor})
            if r.returncode != 0:
                manques.append(f"NeSVoR non importable depuis {args.nesvor} ({r.stderr.strip()[-200:]})")
    if "gsvr" in args.parties:
        r = subprocess.run([args.python_gsvr, "-c", "import torch, faiss, ants; assert torch.cuda.is_available()"],
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(f"{args.gsvr}/train.py"):
            manques.append(f"GSVR non utilisable ({args.gsvr}, {args.python_gsvr} : {r.stderr.strip()[-200:]})")
    if "medoxide" in args.parties and not os.path.exists(args.medx):
        manques.append(f"medx absent : {args.medx} (cargo build --release -p medx)")
    return manques


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--racine", required=True)
    parser.add_argument("--resultats", required=True)
    parser.add_argument("--sujets", nargs="+", required=True)
    parser.add_argument("--parties", nargs="+", default=PARTIES, choices=PARTIES)
    parser.add_argument("--nesvor", default=os.path.expanduser("~/Exp/oxide/svr/NeSVoR-0.5.0"))
    parser.add_argument("--python-nesvor", default=os.path.expanduser("~/Exp/oxide/svr/nesvor-env/bin/python"),
                        help="interpréteur de l'environnement de NeSVoR")
    parser.add_argument("--gsvr", default=os.path.expanduser("~/Exp/oxide/svr/Gaussian-Primitives-for-Fast-SVR"))
    parser.add_argument("--python-gsvr", default=os.path.expanduser("~/Exp/oxide/svr/gsvr-env/bin/python"),
                        help="interpréteur de l'environnement de GSVR")
    parser.add_argument("--medx", default=os.path.abspath("target/release/medx"))
    parser.add_argument("--seulement", default="", help="expression régulière sur le nom des tâches, par exemple '(passe1|tous graine 1)$'")
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--verifier", action="store_true")
    args = parser.parse_args()
    args.medx = os.path.abspath(args.medx)

    manques = verifier(args)
    if args.verifier or (manques and not args.plan):
        for m in manques:
            print(f"manque : {m}")
        if manques:
            raise SystemExit("prérequis manquants : rien n'est lancé (--parties pour ne garder que ce qui est prêt)")
        print("prérequis : tout est là")
        return

    a_faire = [(s, t) for s in args.sujets for t in taches(args, s) if re.search(args.seulement, t[0]) and not os.path.exists(t[1])]
    total = sum(t[3] for _, t in a_faire)
    print(f"{len(a_faire)} tâches à faire, durée indicative {total / 3600:.1f} h (séquentiel)")
    if args.plan:
        for s, (nom, sortie, _, d) in a_faire:
            print(f"  {s} {nom:32} ~{d / 60:.0f} min -> {sortie}")
        return
    journal = os.path.join(args.resultats, "f52_campagne.log")
    for s, (nom, sortie, commande, _) in a_faire:
        if os.path.exists(sortie):
            continue
        os.makedirs(os.path.dirname(sortie), exist_ok=True)
        debut = time.time()
        r = subprocess.run(commande, capture_output=True, text=True)
        ligne = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} {s} {nom} : code {r.returncode}, {time.time() - debut:.0f} s"
        print(ligne, flush=True)
        with open(journal, "a") as j:
            j.write(ligne + ("\n" if r.returncode == 0 else f" ; {(r.stdout + r.stderr)[-300:]!r}\n"))


if __name__ == "__main__":
    main()
