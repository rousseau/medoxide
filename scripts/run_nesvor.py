"""Lance NeSVoR (`nesvor svr`, paramètres par défaut, SANS SVoRT) sur des stacks NIfTI et convertit les coupes recalées en poses au format de medoxide.

Décision du projet : NeSVoR aux réglages par défaut, mais `--registration stack` (recalage stack-à-stack) et non `svort` : SVoRT replace les coupes dans un repère d'atlas, ce qui
rendrait les poses incomparables à celles des autres méthodes. Seuls changements : sortie 0,8 mm (comme SVRTK et medoxide), CPU (`--device -1`), graine fixée, export des coupes.

Conversion (`--valider` la vérifie sans recalage) : NeSVoR n'écrit que les coupes à masque non vide, dans l'ordre des stacks puis des coupes, chacune avec sa propre affine ; son axe x est
inversé par rapport à l'en-tête (colonne 0 de la rotation de signe opposé) si cet en-tête est de déterminant négatif (Marseille), et gardé sinon (dHCP). Pour chaque coupe, centre et rotation normalisée sont comparés à ceux de l'en-tête : M = [R_n·diag(±1,1,1)·R_h⁻¹ | c_n − R·c_h],
transformation monde appliquée APRÈS l'affine d'en-tête (même convention que `poses_*.tsv`). Format : `stack, coupe, 16 valeurs de M` (ordre colonne). Le repère de sortie de NeSVoR peut différer de celui de
medoxide : on ne compare que des quantités indépendantes du repère (concordance aux intersections).

Pixels presque carrés : NeSVoR refuse des coupes dont les deux tailles de pixel diffèrent de 0,001 mm ou plus (dHCP fœtal : 1,0959 × 1,0933 mm). Dans ce cas seulement, il reçoit des copies
dont l'en-tête porte la moyenne géométrique des deux tailles : intensités non rééchantillonnées, centre de chaque coupe et aire du pixel inchangés (donc pas de biais de volume), déformation
dans le plan de la moitié de l'écart relatif (0,12 % ici). Au-delà de 1 % d'écart, le script refuse. Les poses sont toujours calculées contre l'en-tête d'origine.

À lancer avec l'interpréteur de l'environnement de NeSVoR (il relance NeSVoR avec le même interpréteur), par exemple
`~/Exp/oxide/svr/nesvor-env/bin/python scripts/run_nesvor.py …`.

Usage : python scripts/run_nesvor.py --stacks s0 s1 s2 --masques m0 m1 m2 --sortie dossier/ [--nesvor ~/Sync-Exp/NeSVoR-0.5.0] [--poses poses_nesvor.tsv]
        python scripts/run_nesvor.py --valider --stacks ... --masques ... --coupes dossier_de_coupes_sans_recalage
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

import nibabel as nib
import numpy as np

SYMETRIE_X = np.diag([-1.0, 1.0, 1.0])


def centre_et_rotation(affine, forme, k):
    """Centre monde de la coupe `k` et rotation (colonnes normalisées) d'une affine."""
    nx, ny = forme[:2]
    centre = (affine @ np.array([(nx - 1) / 2, (ny - 1) / 2, k, 1.0]))[:3]
    return centre, affine[:3, :3] / np.linalg.norm(affine[:3, :3], axis=0)


def poses_depuis_coupes(chemins_stacks, chemins_masques, dossier_coupes):
    """Poses (stack, coupe) -> M 4x4 à partir des coupes écrites par NeSVoR ; refuse un nombre de coupes inattendu."""
    poses = {}
    n = 0
    for s, (cs, cm) in enumerate(zip(chemins_stacks, chemins_masques)):
        stack = nib.load(cs)
        masque = nib.load(cm).get_fdata() > 0
        for k in range(stack.shape[2]):
            if not masque[:, :, k].any():
                continue
            fichier = os.path.join(dossier_coupes, f"{n}.nii.gz")
            if not os.path.exists(fichier):
                raise SystemExit(f"coupe {n} absente : NeSVoR a écarté des coupes que le masque ne laisse pas prévoir")
            coupe = nib.load(fichier)
            ch, rh = centre_et_rotation(stack.affine, stack.shape, k)
            cn, rn = centre_et_rotation(coupe.affine, coupe.shape, 0)
            # NeSVoR ne retourne l'axe x que si l'en-tête est de déterminant négatif (image_utils.affine2transformation)
            r = rn @ (SYMETRIE_X if np.linalg.det(rh) < 0 else np.eye(3)) @ np.linalg.inv(rh)
            if np.linalg.det(r) < 0:
                raise SystemExit(f"stack {s}, coupe {k} : la pose est une réflexion, convention d'axe inattendue")
            m = np.eye(4)
            m[:3, :3] = r
            m[:3, 3] = cn - r @ ch
            poses[(s, k)] = m
            n += 1
    sup = [f for f in os.listdir(dossier_coupes) if f.endswith(".nii.gz") and not f.startswith("mask_")]
    if len(sup) != n:
        raise SystemExit(f"{len(sup)} coupes écrites par NeSVoR, {n} attendues")
    return poses


def pixels_carres(chemin_stack, chemin_masque, dossier, n):
    """Chemins à donner à NeSVoR : ceux d'origine si les pixels sont carrés pour lui, sinon des copies à l'en-tête corrigé."""
    stack = nib.load(chemin_stack)
    rx, ry = np.linalg.norm(stack.affine[:3, :2], axis=0)
    if abs(rx - ry) < 9.9e-4:  # la tolérance de NeSVoR est 1e-3
        return chemin_stack, chemin_masque
    if abs(rx - ry) > 0.01 * min(rx, ry):
        raise SystemExit(f"{os.path.basename(chemin_stack)} : pixels de {rx:.4f} x {ry:.4f} mm, trop loin du carré pour corriger l'en-tête")
    cote = np.sqrt(rx * ry)
    milieu = np.array([(stack.shape[0] - 1) / 2, (stack.shape[1] - 1) / 2, 0.0])
    affine = stack.affine.copy()
    affine[:3, :3] = stack.affine[:3, :3] @ np.diag([cote / rx, cote / ry, 1.0])
    affine[:3, 3] += (stack.affine[:3, :3] - affine[:3, :3]) @ milieu
    os.makedirs(dossier, exist_ok=True)
    sorties = []
    for nom, chemin in (("pile", chemin_stack), ("masque", chemin_masque)):
        sorties.append(os.path.join(dossier, f"{nom}_{n}.nii.gz"))
        nib.save(nib.Nifti1Image(nib.load(chemin).get_fdata(dtype=np.float32), affine), sorties[-1])
    print(f"{os.path.basename(chemin_stack)} : pixels de {rx:.4f} x {ry:.4f} mm donnés à NeSVoR comme carrés de {cote:.4f} mm")
    return tuple(sorties)


def deviation(m):
    """Translation (mm) et angle (°) d'une matrice rigide."""
    return float(np.linalg.norm(m[:3, 3])), float(np.degrees(np.arccos(np.clip((np.trace(m[:3, :3]) - 1) / 2, -1, 1))))


def ecrire_poses(poses, chemin):
    with open(chemin, "w") as f:
        f.write("\n".join(f"{s}\t{k}\t" + "\t".join(repr(float(v)) for v in m.flatten(order="F")) for (s, k), m in sorted(poses.items())))


parser = argparse.ArgumentParser()
parser.add_argument("--stacks", nargs="+", required=True)
parser.add_argument("--masques", nargs="+", required=True)
parser.add_argument("--sortie", help="dossier de sortie (volume nesvor.nii.gz, coupes, journal)")
parser.add_argument("--nesvor", default=os.path.expanduser("~/Sync-Exp/NeSVoR-0.5.0"), help="dépôt NeSVoR (lancé depuis les sources)")
parser.add_argument("--poses", help="fichier de poses à écrire (défaut : <sortie>/poses_nesvor.tsv)")
parser.add_argument("--graine", type=int, default=1, help="graine de NeSVoR (--seed) ; 1 par défaut, celle des passages déjà faits")
parser.add_argument("--epaisseur", type=float, help="épaisseur de coupe (mm) de tous les stacks ; défaut : l'espacement de l'en-tête, faux si les coupes se recouvrent ou s'écartent")
parser.add_argument("--valider", action="store_true", help="vérifie la conversion sur des coupes écrites SANS recalage (`nesvor register --registration none`) : M doit être l'identité")
parser.add_argument("--coupes", help="avec --valider : dossier de coupes écrites sans recalage")
args = parser.parse_args()
assert len(args.stacks) == len(args.masques)
stacks = [os.path.abspath(c) for c in args.stacks]
masques = [os.path.abspath(c) for c in args.masques]

if args.valider:
    poses = poses_depuis_coupes(stacks, masques, args.coupes)
    ecarts = np.array([deviation(m) for m in poses.values()])
    print(f"{len(poses)} coupes ; écart maximal à l'identité : {ecarts[:, 0].max():.2e} mm, {ecarts[:, 1].max():.2e} °")
    raise SystemExit(0 if ecarts[:, 0].max() < 1e-3 and ecarts[:, 1].max() < 1e-3 else 1)

sortie = os.path.abspath(args.sortie)
os.makedirs(os.path.join(sortie, "coupes"), exist_ok=True)
carres = [pixels_carres(st, ma, os.path.join(sortie, "entree"), n) for n, (st, ma) in enumerate(zip(stacks, masques))]
commande = [
    sys.executable, "-m", "nesvor.cli.main", "svr",
    "--input-stacks", *[c[0] for c in carres], "--stack-masks", *[c[1] for c in carres],
    "--registration", "stack", "--output-resolution", "0.8", "--device", "-1", "--seed", str(args.graine),
    "--output-volume", os.path.join(sortie, "nesvor.nii.gz"), "--output-slices", os.path.join(sortie, "coupes"),
]
if args.epaisseur:
    commande += ["--thicknesses", *[str(args.epaisseur)] * len(stacks)]
debut = time.time()
resultat = subprocess.run(commande, cwd=os.path.abspath(args.nesvor), env={**os.environ, "PYTHONPATH": os.path.abspath(args.nesvor)}, capture_output=True, text=True)
duree = time.time() - debut
shutil.rmtree(os.path.join(sortie, "entree"), ignore_errors=True)
open(os.path.join(sortie, "nesvor.log"), "w").write(resultat.stdout + "\n" + resultat.stderr)
print(f"NeSVoR : code de retour {resultat.returncode}, {duree:.0f} s")
if resultat.returncode != 0:
    print(resultat.stderr[-2000:])
    raise SystemExit(1)
poses = poses_depuis_coupes(stacks, masques, os.path.join(sortie, "coupes"))
ecrire_poses(poses, args.poses or os.path.join(sortie, "poses_nesvor.tsv"))
print(f"{len(poses)} poses écrites")
