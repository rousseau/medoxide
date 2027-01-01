"""Reproductibilité entre deux moitiés disjointes de piles (docs/ROADMAP.md, § F5.1.4 ; protocole et règles écrits avant toute mesure).

Chaque séance a exactement six piles. Un découpage les répartit en deux moitiés de trois ; chaque outil reconstruit chaque moitié ; le
critère principal est l'écart relatif (APD) entre les volumes de plaque corticale des deux moitiés, segmentés par BOUNTI.

- `inventaire` : tableau des séances (id, sujet, âge, note, piles) depuis le paquet dHCP fœtal et ses tables ; ne lit aucune image.
- `tirer` : tirage à graine fixe, une séance par sujet ; pilote (jamais évalué) puis évaluation, stratifiée par tertile d'âge et note.
  Écrit `tirage.tsv`, seul fichier qui relie un code (`p01`, `e01`) à une séance : il reste sur la machine des données.
- `preparer` : `<travail>/<code>/entrees/` : copie des piles, JSON avec l'épaisseur vraie, masques `medx fetalbet` réduits à leur plus
  grande composante, volume de référence, et `decoupages.tsv` (choisi d'après les normales réelles, avant toute reconstruction).
- `reconstruire` : chaque outil sur chaque moitié ; une sortie déjà là, ou un échec déjà noté, n'est pas refait (`--reessayer`).
- `segmenter` : placement sur l'atlas par la référence, puis BOUNTI (`analyse_reproductibilite_segmentation.py`).
- `agreger` : `cas.tsv`, `volumes.tsv`, `apd.tsv`, `resume.tsv`, `comparaisons.tsv`, `durees.tsv`, sans identifiant.

Aucun identifiant de sujet dans le code ni dans les tableaux agrégés.

Usage : python scripts/f51_moities.py inventaire --paquet <dHCP> --sortie seances.tsv
        python scripts/f51_moities.py tirer --seances seances.tsv --travail T [--n-pilote 4] [--n-evaluation 60]
        python scripts/f51_moities.py preparer|reconstruire|segmenter --travail T --codes p01 … [--decoupages 1] [--outils s2s nesvor …]
        python scripts/f51_moities.py agreger --travail T --codes e01 … --sortie S
"""

import argparse
import csv
import glob
import hashlib
import itertools
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
from f52_verifications import afficher, ecrire, plus_grande_composante  # noqa: E402

GRAINE = 20270104
REFERENCE = "s2s"
OUTILS = ("s2s", "s2v", "svrtk", "nesvor", "niftymic", "gsvr")
VOLUMES = {"s2s": "volume.nii.gz", "s2v": "volume.nii.gz", "svrtk": "svrtk.nii.gz", "nesvor": "nesvor.nii.gz", "niftymic": "srr.nii.gz", "gsvr": "gsvr.nii.gz"}
# BOUNTI-19 ; `cortex` est le critère principal, le reste est secondaire
STRUCTURES = {"cortex": (3, 4), "substance_blanche": (5, 6), "ventricules": (7, 8), "cervelet": (11, 12, 13), "noyaux_gris": (14, 15, 16, 17), "tronc": (10,)}
LABELS = [3, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16, 17]  # ceux de Q3 (evaluation_analyse.py)
NOTE_HAUTE = 4.0
ANGLE_MIN = 30.0  # degrés : en deçà, s2s ne forme pas de paire
AVANCE_MIN = 0.05  # avance de NCC du placement retenu sur la meilleure solution à plus de 30° ; en deçà, il est ambigu. La corrélation elle-même n'exclut rien (F5.1.4)
SEG = "segmentation"  # « seg » : placements du 1er janvier 2027, faux (deux orientations de départ, référence non masquée)
PART_CERVELET = 0.005  # contrôle anatomique : 2 mL pour une tête de 400 mL, 0,5 mL pour une tête de 100 mL (22 SA)
PART_MIN = 0.5  # volume reconstruit (intensité > 0) rapporté à celui du masque : en deçà, l'outil a perdu l'essentiel du cerveau
MARGE = 0.5  # point d'APD : marge d'équivalence
N_BOOTSTRAP = 10000


def lire(chemin):
    with open(chemin, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


# --- inventaire et tirage -----------------------------------------------------------------------------------------------------------


def table_nda(chemin):
    """Table NDA : tabulée, première ligne = colonnes, deuxième = descriptions."""
    return lire(chemin)[1:]


def seance_de(texte):
    m = re.search(r"ses-?0*(\d+)", texte or "") or re.fullmatch(r"\s*0*(\d+)\s*", texte or "")
    return m.group(1) if m else None


def inventaire(args):
    def trouver(nom):
        f = sorted(glob.glob(f"{args.paquet}/**/{nom}", recursive=True))
        if len(f) != 1:
            raise SystemExit(f"{nom} : {len(f)} fichier(s) sous {args.paquet}, un attendu")
        return f[0]

    sujet = lambda r: r["src_subject_id"].strip().removeprefix("sub-")
    ages = {(sujet(r), seance_de(r["scan_validation"])): r["fscan_ga_at_scan"] for r in table_nda(trouver("fsi01.txt"))}
    notes = {(sujet(r), seance_de(r["comments_misc"])): r["t2_svr_qc"] for r in table_nda(trouver("fiqc01.txt"))}
    par_seance = {}
    for f in glob.glob(f"{args.paquet}/image03/**/*_rec-SVR_T2w.nii.gz", recursive=True):
        par_seance.setdefault("_".join(os.path.basename(f).split("_")[:2]), []).append(f)
    lignes = []
    for anat in sorted(glob.glob(f"{args.paquet}/image03/sub-*/ses-*/anat")):
        s, e = anat.split(os.sep)[-3:-1]
        piles = sorted(f for f in glob.glob(f"{anat}/*_T2w.nii.gz") if re.search(r"_run-\d+_T2w\.nii\.gz$", f) and "_rec-" not in os.path.basename(f))
        refs = par_seance.get(f"{s}_{e}", [])
        cle = (s.removeprefix("sub-"), seance_de(e))
        lignes.append({"id": f"{s}_{e}", "sujet": s, "age": ages.get(cle, ""), "note": notes.get(cle, ""), "n_piles": len(piles),
                       "piles": ";".join(piles), "reference": refs[0] if len(refs) == 1 else ""})
    ecrire(args.sortie, ["id", "sujet", "age", "note", "n_piles", "piles", "reference"], lignes)
    vides = {k: sum(not r[k] for r in lignes) for k in ("age", "note", "reference")}
    print(f"{len(lignes)} séances ; sans valeur : {vides} ; à six piles : {sum(r['n_piles'] == 6 for r in lignes)}")


def rang(graine, texte):
    """Ordre pseudo-aléatoire stable d'une version de Python à l'autre."""
    return hashlib.sha256(f"{graine}:{texte}".encode()).hexdigest()


def nombre(texte):
    try:
        v = float(texte)
        return v if np.isfinite(v) and v > 0 else None
    except (TypeError, ValueError):
        return None


def tirage(seances, n_pilote, n_evaluation, graine=GRAINE):
    """[(code, strate, séance)] : pilote (âge × note, à tour de rôle), puis évaluation proportionnelle aux strates tertile d'âge × note."""
    ok = [r for r in seances if int(r["n_piles"]) == 6 and nombre(r["age"]) and nombre(r["note"]) and r["reference"]]
    par_sujet = {}
    for r in sorted(ok, key=lambda r: rang(graine, r["id"])):
        par_sujet.setdefault(r["sujet"], r)
    libres = list(par_sujet.values())
    if len(libres) < n_pilote + n_evaluation:
        raise SystemExit(f"{len(libres)} sujets éligibles, {n_pilote + n_evaluation} demandés")
    ages = [nombre(r["age"]) for r in libres]
    mediane, (t1, t2) = float(np.median(ages)), np.quantile(ages, [1 / 3, 2 / 3])
    note = lambda r: "haute" if nombre(r["note"]) >= NOTE_HAUTE else "basse"
    sortie, pris = [], set()
    groupes = {}
    for r in libres:
        groupes.setdefault(("jeune" if nombre(r["age"]) <= mediane else "age", note(r)), []).append(r)
    files = [groupes[k] for k in sorted(groupes)]
    for i in range(n_pilote):
        g = files[i % len(files)]
        r = next(x for x in g if x["id"] not in pris)
        pris.add(r["id"])
        sortie.append((f"p{i + 1:02d}", "pilote", r))
    strates = {}
    for r in libres:
        if r["id"] not in pris:
            a = nombre(r["age"])
            strates.setdefault((1 if a <= t1 else 2 if a <= t2 else 3, note(r)), []).append(r)
    total = sum(map(len, strates.values()))
    # plus forts restes : effectifs proportionnels, somme exacte
    quotas = {k: n_evaluation * len(v) / total for k, v in strates.items()}
    effectifs = {k: int(q) for k, q in quotas.items()}
    for k in sorted(quotas, key=lambda k: (-(quotas[k] - effectifs[k]), k))[: n_evaluation - sum(effectifs.values())]:
        effectifs[k] += 1
    choisis = [(f"T{k[0]}-{k[1]}", r) for k in sorted(strates) for r in strates[k][: effectifs[k]]]
    # codes dans l'ordre pseudo-aléatoire : un arrêt en cours de route laisse un échantillon équilibré
    choisis.sort(key=lambda c: rang(graine + 1, c[1]["id"]))
    return sortie + [(f"e{i + 1:02d}", s, r) for i, (s, r) in enumerate(choisis)]


def tirer(args):
    chemin = f"{args.travail}/tirage.tsv"
    if os.path.exists(chemin):
        raise SystemExit(f"{chemin} existe : un tirage ne se refait pas")
    lignes = [{**r, "code": c, "strate": s} for c, s, r in tirage(lire(args.seances), args.n_pilote, args.n_evaluation)]
    ecrire(chemin, ["code", "strate", "id", "age", "note", "piles", "reference"], lignes)
    print(f"{len(lignes)} séances tirées ; strates : " + ", ".join(f"{s} {sum(r['strate'] == s for r in lignes)}" for s in sorted({r["strate"] for r in lignes})))


# --- découpages ---------------------------------------------------------------------------------------------------------------------


def normale(affine):
    n = np.cross(affine[:3, 0], affine[:3, 1])
    return n / np.linalg.norm(n)


def couverture(normales):
    """Information dans le plan sur la direction la moins bien résolue : λmin de Σ (I − n nᵀ). 0 : piles parallèles ; 2 : trois orthogonales."""
    n = np.asarray(normales)
    return float(np.linalg.eigvalsh(len(n) * np.eye(3) - n.T @ n)[0])


def angle_max(normales):
    return max(float(np.degrees(np.arccos(min(1.0, abs(float(a @ b)))))) for a, b in itertools.combinations(normales, 2))


def decoupages(normales, nombre_voulu=2):
    """Les meilleurs découpages 3 + 3 : [(score, moitié A, moitié B)], score = couverture de la moitié la moins bien servie, à 0,01 près
    (puis l'ordre des piles). La pile 0 est toujours dans la moitié A. Écarte ceux où une moitié n'a que des piles presque parallèles."""
    if len(normales) != 6:
        raise ValueError(f"{len(normales)} piles, six attendues")
    candidats = []
    for reste in itertools.combinations(range(1, 6), 2):
        a = (0, *reste)
        b = tuple(i for i in range(6) if i not in a)
        na, nb = [normales[i] for i in a], [normales[i] for i in b]
        if min(angle_max(na), angle_max(nb)) >= ANGLE_MIN:
            candidats.append((round(min(couverture(na), couverture(nb)), 2), a, b))
    return sorted(candidats, key=lambda c: (-c[0], c[1]))[:nombre_voulu]


# --- préparation --------------------------------------------------------------------------------------------------------------------


def preparer(args):
    import nibabel as nib

    lignes = {r["code"]: r for r in lire(f"{args.travail}/tirage.tsv")}
    for code in args.codes:
        d = f"{args.travail}/{code}/entrees"
        os.makedirs(d, exist_ok=True)
        normales = []
        for i, source in enumerate(lignes[code]["piles"].split(";")):
            pile, masque = f"{d}/pile_{i}.nii.gz", f"{d}/masque_{i}.nii.gz"
            if not os.path.exists(pile):
                shutil.copyfile(source, f"{pile}.tmp")
                os.replace(f"{pile}.tmp", pile)
            with open(f"{d}/pile_{i}.json", "w") as f:
                json.dump({"SliceThickness": args.epaisseur}, f)
            image = nib.load(pile)
            normales.append(normale(image.affine))
            if not os.path.exists(masque):
                brut = f"{d}/brut_{i}.nii.gz"
                if not os.path.exists(brut):
                    subprocess.run([args.medx_gpu, "fetalbet", "--input", pile, "--output", brut], check=True, stdout=subprocess.DEVNULL)
                im = nib.load(brut)
                net, _ = plus_grande_composante(im.dataobj)
                if not net.any():
                    raise SystemExit(f"{code} pile {i} : masque vide")
                entete = im.header.copy()
                entete.set_data_dtype(np.uint8)
                nib.save(nib.Nifti1Image(net.astype(np.uint8), im.affine, entete), f"{d}/net_{i}.nii.gz")
                os.replace(f"{d}/net_{i}.nii.gz", masque)
        if not os.path.exists(f"{d}/reference.nii.gz"):
            shutil.copyfile(lignes[code]["reference"], f"{d}/reference.nii.gz")
        choix = decoupages(normales)
        ecrire(f"{args.travail}/{code}/decoupages.tsv", ["decoupage", "score", "a", "b"],
               [{"decoupage": n + 1, "score": s, "a": ",".join(map(str, a)), "b": ",".join(map(str, b))} for n, (s, a, b) in enumerate(choix)])
        print(f"{code} : {len(choix)} découpage(s), scores {[c[0] for c in choix]}", flush=True)


def moities(travail, code, n_decoupages):
    """[(étiquette, repli 0 à 3, indices des piles)] : 1a = 0, 1b = 1, 2a = 2, 2b = 3."""
    sortie = []
    for r in lire(f"{travail}/{code}/decoupages.tsv")[:n_decoupages]:
        for j, m in enumerate("ab"):
            sortie.append((f"{r['decoupage']}{m}", 2 * (int(r["decoupage"]) - 1) + j, [int(i) for i in r[m].split(",")]))
    return sortie


# --- reconstructions ----------------------------------------------------------------------------------------------------------------


def conteneur(d):
    """Nom Docker d'une reconstruction, unique sur la machine."""
    return "f51-" + hashlib.sha256(os.path.abspath(d).encode()).hexdigest()[:16]


def commande(args, outil, d, piles, masques):
    docker = ["--conteneur", conteneur(d), *(["--memoire", args.memoire_docker] if args.memoire_docker else [])]
    ep, py = ["--epaisseur", str(args.epaisseur)], [sys.executable, "-I", "-W", "ignore"]
    arm = platform.machine() not in ("x86_64", "AMD64")
    if outil in ("s2s", "s2v"):
        return [args.medx, "svr", "recon", "--input", *piles, "--mask", *masques, "--motion", outil, "--stack-rotation-search", "--s2s-seed", "1", "--slice-thickness", "auto",
                "--output", f"{d}/en_cours.nii.gz", "--poses", f"{d}/poses.tsv", "--quality", f"{d}/qualite.tsv"]
    if outil == "svrtk":
        return py + [f"{SCRIPTS}/run_svrtk.py", "--stacks", *piles, "--mask", masques[0], "--sortie", d, *ep, *docker, "--image",
                     f"fetalsvrtk/svrtk:general_auto_{'arm' if arm else 'amd'}", "--plateforme", f"linux/{'arm64' if arm else 'amd64'}"]
    if outil == "nesvor":
        return [args.python_nesvor, "-I", f"{SCRIPTS}/run_nesvor.py", "--stacks", *piles, "--masques", *masques, "--sortie", d, "--nesvor", args.nesvor, *ep]
    if outil == "niftymic":
        return py + [f"{SCRIPTS}/run_niftymic.py", "--stacks", *piles, "--masques", *masques, "--sortie", d, "--resolution", "0.8", "--delai-h", str(args.delai_h), *ep, *docker]
    return [args.python_gsvr, "-I", "-W", "ignore", f"{SCRIPTS}/run_gsvr.py", "--gsvr", args.gsvr, "--stacks", *piles, "--masques", *masques, "--sortie", d, *ep]


def lisible(chemin):
    """Le volume existe, se lit en entier et n'est pas constant."""
    import nibabel as nib

    try:
        v = np.asarray(nib.load(chemin).dataobj)
        return bool(np.isfinite(v).all() and v.max() > v.min())
    except Exception:  # fichier absent, tronqué ou illisible
        return False


def ml_non_nuls(chemin):
    import nibabel as nib

    im = nib.load(chemin)
    return float((np.asarray(im.dataobj) > 0).sum() * abs(np.linalg.det(im.affine[:3, :3])) / 1000)


def part_reconstruite(args, code, outil, nom):
    """Volume non nul de la reconstruction rapporté à la médiane des masques de ses piles (sert seulement à repérer un volume presque vide)."""
    indices = next(i for n, _, i in moities(args.travail, code, args.decoupages) if n == nom)
    masque = statistics.median(ml_non_nuls(f"{args.travail}/{code}/entrees/masque_{i}.nii.gz") for i in indices)
    return ml_non_nuls(f"{args.travail}/{code}/recon/{outil}_{nom}/{VOLUMES[outil]}") / masque


def executer(cmd, journal, delai_s):
    """(code, secondes, pic de mémoire en Go du processus et de ses enfants attendus ; ne voit pas l'intérieur d'un conteneur)."""
    debut = time.time()
    with open(journal, "w") as j:
        p = subprocess.Popen(cmd, stdout=j, stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            pid, etat, usage = os.wait4(p.pid, os.WNOHANG)
            if pid:
                p.returncode = os.waitstatus_to_exitcode(etat)
                return p.returncode, time.time() - debut, usage.ru_maxrss / 1e6
            if time.time() - debut > delai_s:
                os.killpg(p.pid, 15)
                time.sleep(2)
                try:
                    os.killpg(p.pid, 9)
                except ProcessLookupError:
                    pass
                _, _, usage = os.wait4(p.pid, 0)
                p.returncode = 124
                return 124, time.time() - debut, usage.ru_maxrss / 1e6
            time.sleep(0.2)


def reconstruire_une(args, code, outil, nom, indices):
    e, d = f"{args.travail}/{code}/entrees", f"{args.travail}/{code}/recon/{outil}_{nom}"
    volume, echec = f"{d}/{VOLUMES[outil]}", f"{d}/echec.txt"
    if os.path.exists(volume) or (os.path.exists(echec) and not args.reessayer):
        return
    os.makedirs(d, exist_ok=True)
    cmd = commande(args, outil, d, [f"{e}/pile_{i}.nii.gz" for i in indices], [f"{e}/masque_{i}.nii.gz" for i in indices])
    code_retour, duree, memoire = executer(cmd, f"{d}/outil.log", args.delai_h * 3600)
    if outil in ("svrtk", "niftymic") and code_retour != 0:  # délai dépassé : arrêter le client Docker n'arrête pas toujours le conteneur
        subprocess.run(["docker", "kill", conteneur(d)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if outil in ("s2s", "s2v") and code_retour == 0 and os.path.exists(f"{d}/en_cours.nii.gz"):
        os.replace(f"{d}/en_cours.nii.gz", volume)
    ok = lisible(volume)
    if ok:
        if os.path.exists(echec):
            os.remove(echec)
    else:
        if os.path.exists(volume):
            os.replace(volume, f"{volume}.illisible")
        with open(echec, "w") as f:
            f.write(f"code {code_retour}, {duree:.0f} s\n")
    with open(f"{d}/mesure.json", "w") as f:
        json.dump({"code_retour": code_retour, "secondes": round(duree, 1), "memoire_go": round(memoire, 2), "machine": platform.node(), "ok": ok}, f)
    print(f"{time.strftime('%FT%T')} {code} {outil} {nom} : {'ok' if ok else 'ÉCHEC'}, code {code_retour}, {duree:.0f} s", flush=True)


def reconstruire(args):
    """Toutes les reconstructions, `--paralleles` à la fois (les durées par reconstruction ne se comparent alors plus entre elles)."""
    a_faire = [(code, outil, nom, indices) for code in args.codes
               for (nom, _, indices), outil in itertools.product(moities(args.travail, code, args.decoupages), args.outils)]
    with ThreadPoolExecutor(args.paralleles) as executeur:
        for f in [executeur.submit(reconstruire_une, args, *r) for r in a_faire]:
            f.result()


# --- segmentation -------------------------------------------------------------------------------------------------------------------


def segmenter(args):
    env = {**os.environ, "MEDOXIDE_ATLAS": os.path.abspath(args.atlas)}
    for code in args.codes:
        d = f"{args.travail}/{code}/{SEG}"
        os.makedirs(d, exist_ok=True)
        shutil.copyfile(f"{args.travail}/{code}/entrees/reference.nii.gz", f"{d}/full.nii.gz")
        presents = []
        for outil in args.outils:
            for nom, h, _ in moities(args.travail, code, args.decoupages):
                source = f"{args.travail}/{code}/recon/{outil}_{nom}/{VOLUMES[outil]}"
                if os.path.exists(source) and part_reconstruite(args, code, outil, nom) >= PART_MIN:
                    shutil.copyfile(source, f"{d}/{outil}_h{h}.nii.gz")
                    presents.append(outil)
        variantes = sorted(set(presents))
        if not variantes:
            print(f"{code} : aucun volume", flush=True)
            continue
        r = subprocess.run([sys.executable, "-I", f"{SCRIPTS}/analyse_reproductibilite_segmentation.py", "--dossier", d, "--dense", "--variantes", *variantes, "--bin", os.path.dirname(os.path.abspath(args.medx_gpu))], env=env)
        print(f"{code} : segmentation, code {r.returncode}", flush=True)


# --- mesures et statistiques --------------------------------------------------------------------------------------------------------


def apd(a, b):
    """Écart relatif (%) de deux volumes : |a − b| rapporté à leur moyenne."""
    return 200.0 * abs(a - b) / (a + b)


def dice(a, b):
    return float(np.mean([2 * ((a == k) & (b == k)).sum() / max((a == k).sum() + (b == k).sum(), 1) for k in LABELS]))


def icc21(x):
    """ICC(2,1), accord absolu, mesures simples ; `x` : sujets × mesures."""
    x = np.asarray(x, float)
    n, k = x.shape
    m = x.mean()
    msr = k * ((x.mean(1) - m) ** 2).sum() / (n - 1)
    msc = n * ((x.mean(0) - m) ** 2).sum() / (k - 1)
    mse = ((x - x.mean(1, keepdims=True) - x.mean(0) + m) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def intervalle(valeurs, graine=GRAINE):
    """IC à 95 % de la moyenne, bootstrap percentile sur les sujets."""
    v = np.asarray(valeurs, float)
    tirages = np.random.default_rng(graine).integers(0, len(v), (N_BOOTSTRAP, len(v)))
    return tuple(float(q) for q in np.quantile(v[tirages].mean(1), [0.025, 0.975]))


def holm(p):
    """Valeurs p corrigées par Holm, dans l'ordre d'entrée."""
    ordre, corrigees, courant = np.argsort(p), [0.0] * len(p), 0.0
    for r, i in enumerate(ordre):
        courant = max(courant, min(1.0, (len(p) - r) * p[i]))
        corrigees[i] = courant
    return corrigees


def verdict(bas, haut):
    """Lecture écrite d'avance de l'IC de (APD outil − APD s2s). Une différence nette mais contenue dans la marge est dite négligeable."""
    if -MARGE <= bas and haut <= MARGE:
        return "équivalent"
    if bas > 0:
        return "s2s plus reproductible"
    if haut < 0:
        return "s2s moins reproductible"
    return "indécis"


def cas(args, code, outil, nom, h):
    """(statut, segmentation ou None, volumes en mL) d'une moitié."""
    import nibabel as nib
    from controle_anatomique import controle

    A, vides = f"{args.travail}/{code}/{SEG}/atlas", (None, {})
    if not os.path.exists(f"{args.travail}/{code}/recon/{outil}_{nom}/{VOLUMES[outil]}"):
        if not os.path.exists(f"{args.travail}/{code}/recon/{outil}_{nom}/echec.txt"):
            return ("non calculé", *vides)
        return ("pas de volume", *vides)
    if part_reconstruite(args, code, outil, nom) < PART_MIN:
        return ("volume incomplet", *vides)
    seg, journal = f"{A}/seg_{outil}_h{h}.nii.gz", f"{A}/{outil}_h{h}.reg.txt"
    if not os.path.exists(journal):
        return ("non segmenté", *vides)
    try:
        with open(journal) as f:
            texte = f.read()
        correlation = float(texte.split("corrélation avec la référence")[1])
        avance = float(texte.split("avance sur la meilleure autre solution")[1].split()[0]) if correlation == correlation else float("nan")
    except (ValueError, IndexError):  # le placement s'est arrêté en route : à relancer, pas un échec de l'outil
        return ("non segmenté", *vides)
    if not avance >= AVANCE_MIN:
        return ("placement ambigu", *vides)
    if not os.path.exists(seg):
        return ("non segmenté", *vides)
    if not controle(seg, PART_CERVELET)[0]:
        return ("contrôle anatomique", *vides)
    im = nib.load(seg)
    s = np.asarray(im.dataobj).astype(np.int16)
    ml = float(np.prod(im.header.get_zooms()[:3])) / 1000
    v = {k: float(np.isin(s, e).sum()) * ml for k, e in STRUCTURES.items()}
    return ("ok", s, v) if v["cortex"] > 0 else ("cortex vide", *vides)


def comparer(par_code, outils, codes):
    """Critère principal : {code: {(outil, découpage): APD}} → une ligne par outil face à s2s, sur les découpages évaluables pour les deux."""
    from scipy.stats import wilcoxon

    lignes = []
    for o in [o for o in outils if o != REFERENCE]:
        d, gagne, s2s_seul, outil_seul = [], 0, 0, 0
        for c in codes:
            a = par_code[c]
            communs = [k for (x, k) in a if x == o and (REFERENCE, k) in a]
            if communs:
                e = statistics.mean(a[(o, k)] - a[(REFERENCE, k)] for k in communs)
                d.append(e)
                gagne += e > 0
            else:  # séance hors comparaison : dite à part, pour qu'un échec n'avantage personne en silence
                presents = {x for (x, _) in a}
                s2s_seul += REFERENCE in presents and o not in presents
                outil_seul += o in presents and REFERENCE not in presents
        if len(d) < 2:
            continue
        bas, haut = intervalle(d)
        p = float(wilcoxon(d).pvalue) if np.any(np.asarray(d) != 0) else 1.0
        lignes.append({"outil": o, "seances": len(d), "difference_moyenne": float(np.mean(d)), "ic_bas": bas, "ic_haut": haut, "mediane": float(np.median(d)),
                       "p_wilcoxon": p, "s2s_meilleur": gagne, "s2s_seul_evaluable": s2s_seul, "outil_seul_evaluable": outil_seul, "verdict": verdict(bas, haut)})
    for r, p in zip(lignes, holm([r["p_wilcoxon"] for r in lignes])):
        r["p_holm"] = p
    return lignes


def agreger(args):
    details, volumes, ecarts, durees = [], [], [], []
    par_code, dices = {c: {} for c in args.codes}, {}
    for code in args.codes:
        for outil in args.outils:
            faits = {}
            for nom, h, _ in moities(args.travail, code, args.decoupages):
                statut, seg, v = cas(args, code, outil, nom, h)
                details.append({"code": code, "outil": outil, "moitie": nom, "statut": statut})
                mesure = f"{args.travail}/{code}/recon/{outil}_{nom}/mesure.json"
                if os.path.exists(mesure):
                    with open(mesure) as f:
                        durees.append({"code": code, "outil": outil, "moitie": nom, **json.load(f)})
                if statut == "ok":
                    faits[nom] = (seg, v)
                    volumes += [{"code": code, "outil": outil, "moitie": nom, "structure": k, "ml": x} for k, x in v.items()]
            for n in sorted({nom[0] for nom in faits}):
                if f"{n}a" not in faits or f"{n}b" not in faits:
                    continue
                (sa, va), (sb, vb) = faits[f"{n}a"], faits[f"{n}b"]
                par_code[code][(outil, n)] = apd(va["cortex"], vb["cortex"])
                dices[(code, outil, n)] = dice(sa, sb)
                for k in STRUCTURES:
                    if va[k] + vb[k] > 0:
                        ecarts.append({"code": code, "outil": outil, "decoupage": n, "structure": k, "a_ml": va[k], "b_ml": vb[k], "apd_pct": apd(va[k], vb[k])})
    manque = [r for r in details if r["statut"] in ("non calculé", "non segmenté")]
    if manque and not args.partiel:
        raise SystemExit(f"{len(manque)} moitié(s) non calculée(s) ou non segmentée(s), par exemple {manque[0]} : ce ne sont pas des échecs d'outil (--partiel pour passer outre)")
    resume = []
    for outil, k in itertools.product(args.outils, STRUCTURES):
        e = [r for r in ecarts if r["outil"] == outil and r["structure"] == k]
        if not e:
            continue
        parc = [statistics.mean(r["apd_pct"] for r in e if r["code"] == c) for c in sorted({r["code"] for r in e})]
        x = np.array([[r["a_ml"], r["b_ml"]] for r in e if r["decoupage"] == "1"])
        diff = np.array([200 * (r["a_ml"] - r["b_ml"]) / (r["a_ml"] + r["b_ml"]) for r in e])
        cd = [v for (c, o, n), v in dices.items() if o == outil]
        resume.append({"outil": outil, "structure": k, "seances": len(parc), "apd_moyen": float(np.mean(parc)), "apd_ecart_type": float(np.std(parc, ddof=1)) if len(parc) > 1 else float("nan"),
                       "apd_median": float(np.median(parc)), "icc21": icc21(x) if len(x) > 2 else float("nan"), "rc_pct": 1.96 * float(np.sqrt(np.mean(diff**2))),
                       "volume_moyen_ml": float(np.mean([(r["a_ml"] + r["b_ml"]) / 2 for r in e])), "dice_moyen": float(np.mean(cd))})
    comparaisons = comparer(par_code, args.outils, args.codes)
    S = args.sortie
    ecrire(f"{S}/cas.tsv", ["code", "outil", "moitie", "statut"], details)
    ecrire(f"{S}/volumes.tsv", ["code", "outil", "moitie", "structure", "ml"], volumes)
    ecrire(f"{S}/apd.tsv", ["code", "outil", "decoupage", "structure", "a_ml", "b_ml", "apd_pct"], ecarts)
    ecrire(f"{S}/durees.tsv", ["code", "outil", "moitie", "machine", "ok", "code_retour", "secondes", "memoire_go"], durees)
    ecrire(f"{S}/resume.tsv", ["outil", "structure", "seances", "apd_moyen", "apd_ecart_type", "apd_median", "icc21", "rc_pct", "volume_moyen_ml", "dice_moyen"], resume)
    if args.pilote:
        # le pilote ne sert qu'aux durées et à la faisabilité : ses écarts entre outils ne sont ni testés ni affichés
        print("pilote : comparaisons entre outils non écrites (F5.1.4)")
    else:
        ecrire(f"{S}/comparaisons.tsv", ["outil", "seances", "difference_moyenne", "ic_bas", "ic_haut", "mediane", "p_wilcoxon", "p_holm", "s2s_meilleur", "s2s_seul_evaluable", "outil_seul_evaluable", "verdict"], comparaisons)
        afficher(f"{S}/comparaisons.tsv")
    for o in args.outils:
        st = [r["statut"] for r in details if r["outil"] == o]
        t = [r["secondes"] for r in durees if r["outil"] == o and r["ok"]]
        print(f"{o:9} {st.count('ok')}/{len(st)} moitiés évaluables ; durée médiane {statistics.median(t) / 60 if t else float('nan'):.1f} min ; "
              + ", ".join(f"{s} {st.count(s)}" for s in sorted(set(st)) if s != "ok"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("etape", choices=["inventaire", "tirer", "preparer", "reconstruire", "segmenter", "agreger"])
    p.add_argument("--paquet")
    p.add_argument("--seances")
    p.add_argument("--travail")
    p.add_argument("--sortie")
    p.add_argument("--codes", nargs="+")
    p.add_argument("--outils", nargs="+", default=list(OUTILS), choices=OUTILS)
    p.add_argument("--decoupages", type=int, default=2, choices=(1, 2))
    p.add_argument("--n-pilote", type=int, default=4)
    p.add_argument("--n-evaluation", type=int, default=60)
    p.add_argument("--epaisseur", type=float, default=2.2, help="épaisseur de coupe vraie (mm)")
    p.add_argument("--paralleles", type=int, default=1, help="reconstruire : nombre de reconstructions à la fois")
    p.add_argument("--delai-h", type=float, default=8.0, help="durée maximale d'une reconstruction")
    p.add_argument("--memoire-docker", help="plafond de mémoire de SVRTK et de NiftyMIC, par exemple 40g")
    p.add_argument("--reessayer", action="store_true", help="relance les échecs déjà notés")
    p.add_argument("--pilote", action="store_true", help="agreger : durées et faisabilité seulement, aucune comparaison entre outils")
    p.add_argument("--partiel", action="store_true", help="agreger : accepte des moitiés pas encore calculées")
    p.add_argument("--medx", default="target/release/medx")
    p.add_argument("--medx-gpu", help="medx pour fetalbet et bounti (défaut : --medx)")
    p.add_argument("--atlas", default=os.path.join(SCRIPTS, "..", "data", "atlas", "gholipour", "STA31.nii.gz"))
    p.add_argument("--nesvor", default=os.path.expanduser("~/Exp/oxide/svr/NeSVoR-0.5.0"))
    p.add_argument("--python-nesvor", default=os.path.expanduser("~/Exp/oxide/svr/nesvor-env/bin/python"))
    p.add_argument("--gsvr", default=os.path.expanduser("~/Exp/oxide/svr/Gaussian-Primitives-for-Fast-SVR"))
    p.add_argument("--python-gsvr", default=os.path.expanduser("~/Exp/oxide/svr/gsvr-env/bin/python"))
    args = p.parse_args()
    requis = {"inventaire": ("paquet", "sortie"), "tirer": ("seances", "travail"), "agreger": ("travail", "codes", "sortie")}.get(args.etape, ("travail", "codes"))
    for r in requis:
        if not getattr(args, r):
            p.error(f"{args.etape} : --{r} requis")
    args.medx = os.path.abspath(args.medx)
    args.medx_gpu = os.path.abspath(args.medx_gpu or args.medx)
    {"inventaire": inventaire, "tirer": tirer, "preparer": preparer, "reconstruire": reconstruire, "segmenter": segmenter, "agreger": agreger}[args.etape](args)


if __name__ == "__main__":
    main()
