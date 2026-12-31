"""Lance GSVR (primitives gaussiennes, Dannecker et al., MIDL 2026, Apache-2.0) sur des stacks NIfTI et leurs masques, aux réglages
par défaut du dépôt (`configs/config_subjects_real.yaml`) sauf les chemins et l'espacement de sortie (0,8 mm, comme SVRTK et NeSVoR).

À lancer avec l'interpréteur de l'environnement de GSVR (`~/Exp/oxide/svr/gsvr-env`), sources dans `--gsvr`. Enveloppe, sans
modifier le dépôt :
- **recherche des k plus proches voisins** : le dépôt appelle `faiss.GpuIndexFlatL2` (recherche exacte), absent de faiss-cpu, et il
  n'existe pas de roue faiss-gpu pour Linux aarch64 ; elle est remplacée ici par une recherche exacte en torch sur le GPU, par
  blocs (mêmes voisins aux égalités de distance près) ;
- **mesures** : durée, pic de mémoire GPU allouée par torch (`torch.cuda.max_memory_allocated` ; nvidia-smi ne donne pas la mémoire
  de la GB10) ;
- **mini-lots** : la configuration fixe `mini_batch_size: 500000`, mais `train.py` exige au moins autant de voxels dans les
  masques (sinon `AssertionError`, essai du 21 déc. 2026 : 332 906 voxels sur un sujet de développement) ; par défaut ici, lot entier (`null`,
  valeur par défaut du code d'après le commentaire de la configuration), `--mini-lot N` pour découper ;
- **volume** : GSVR remplit le fond (hors de son masque de reconstruction) par le minimum d'intensité des stacks, pas par 0 ;
  `<sortie>/gsvr.nii.gz` est le même volume, fond remis à 0 (voxels égaux à la valeur du coin, qui est ce fond), pour que la
  netteté et les trous (Q4) se mesurent comme pour les autres outils ; le volume d'origine est gardé à côté ;
- **poses par coupe** (`<sortie>/poses_gsvr.tsv`, format de `medx svr recon --poses`, pile désignée par son nom) : GSVR place le
  voxel `x` (monde, mm, affine nibabel) de la coupe `s` en `R_s (x − c_s) + t_s + c_s`, `c_s = A (nx/2, ny/2, k)` (centre de la
  coupe, `utils.load_data`), `R_s` du quaternion `rotation_mc[s]` (w, x, y, z), `t_s = translation_mc[s]`, coupes numérotées
  pile par pile sur toutes les coupes (`fused_motion_correction_kernel`). C'est un mouvement de la coupe vers le volume dans le
  repère monde, composé après l'affine : la pose medoxide est `M_s = T(c_s + t_s) · R_s · T(−c_s)`. Seules les coupes à masque non
  vide sont écrites (les autres n'ont reçu aucun gradient). Paramètres bruts gardés dans `mouvement_brut.npz` ;
- **contrôle du sens** (`<sortie>/convention.tsv`) : NCC coupe-volume (pixels de masque de chaque coupe contre le volume de GSVR
  échantillonné, trilinéaire) pour `M`, l'identité et `M⁻¹` ; part des coupes où `M` l'emporte sur les deux (test 4 de F5.2.1) ;
- **poses figées** (`--poses-figees fichier.tsv`, colonnes « poses de medoxide, reconstruction de GSVR ») : chaque coupe présente
  est écrite en NIfTI d'une coupe, affine `M · A · T(0, 0, k)`, avec son masque (`<sortie>/coupes/<n>.nii.gz`, `mask_<n>.nii.gz`),
  et GSVR tourne en mode coupes (`subject.slices_dir`, prévu pour les sorties de SVoRT) avec `motion_correction: False` (poses
  figées, prévu par le dépôt) ; mise à l'échelle et pondération par coupe restent actives, comme le rejet robuste de SVRTK.

Usage : gsvr-env/bin/python scripts/run_gsvr.py --stacks s0 s1 s2 --masques m0 m1 m2 --sortie dossier/ [--poses-figees poses.tsv]
            [--gsvr ~/Exp/oxide/svr/Gaussian-Primitives-for-Fast-SVR]
"""

import argparse
import json
import os
import sys
import time

import nibabel as nib
import numpy as np
import torch
import yaml
from scipy.ndimage import map_coordinates


def nom_de_pile(chemin):
    return os.path.basename(chemin).removesuffix(".nii.gz").removesuffix(".nii")


def rotation(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def poses_gsvr(stacks, masques, quats, trans):
    """{(nom de pile, coupe): M} des coupes à masque non vide, depuis les paramètres de GSVR (convention en tête du fichier)."""
    poses, s = {}, 0
    for st, ma in zip(stacks, masques):
        im = nib.load(st)
        A, (nx, ny, nz) = im.affine, im.shape[:3]
        m = np.asarray(nib.load(ma).dataobj).reshape(im.shape[:3]) > 0
        for k in range(nz):
            if m[:, :, k].any():
                c = (A @ [nx / 2.0, ny / 2.0, k, 1.0])[:3]
                M = np.eye(4)
                M[:3, :3] = rotation(quats[s + k])
                M[:3, 3] = c + trans[s + k] - M[:3, :3] @ c
                poses[(nom_de_pile(st), k)] = M
        s += nz
    return poses


def ecrire_poses(poses, chemin):
    with open(chemin, "w") as f:
        f.write("stack\tslice\t" + "\t".join(f"m{i}{j}" for j in range(4) for i in range(4)) + "\n")
        for (nom, k), M in poses.items():
            f.write(f"{nom}\t{k}\t" + "\t".join(repr(float(v)) for v in M.flatten(order="F")) + "\n")


def lire_poses(chemin, stacks):
    """{(indice de pile, coupe): M} d'un fichier au format de `medx svr recon --poses` (pile par son nom ou son indice)."""
    noms = [nom_de_pile(s) for s in stacks]
    poses = {}
    for ligne in open(chemin):
        c = ligne.rstrip("\n").split("\t")
        if len(c) != 18 or c[0] == "stack":
            continue
        s = noms.index(c[0]) if c[0] in noms else int(c[0])
        poses[(s, int(c[1]))] = np.array([float(v) for v in c[2:]]).reshape(4, 4, order="F")
    return poses


def controle_sens(stacks, masques, poses, volume):
    """NCC coupe-volume de M, de l'identité et de M⁻¹ ; rend les lignes du tableau, la part des coupes où M gagne, leur nombre."""
    vol = nib.load(volume)
    V, inv_v = np.asarray(vol.dataobj, dtype=np.float64), np.linalg.inv(vol.affine)

    def ncc(a, b):
        a, b = a - a.mean(), b - b.mean()
        d = np.sqrt((a * a).sum() * (b * b).sum())
        return float((a * b).sum() / d) if d > 0 else float("nan")

    lignes, gagne, n = [], 0, 0
    for st, ma in zip(stacks, masques):
        im = nib.load(st)
        I = np.asarray(im.dataobj, dtype=np.float64).reshape(im.shape[:3])
        m = np.asarray(nib.load(ma).dataobj).reshape(im.shape[:3]) > 0
        for k in range(im.shape[2]):
            M = poses.get((nom_de_pile(st), k))
            if M is None:
                continue
            ij = np.argwhere(m[:, :, k])
            if len(ij) < 100:
                continue
            x = im.affine @ np.column_stack([ij, np.full(len(ij), k), np.ones(len(ij))]).T
            val = I[ij[:, 0], ij[:, 1], k]
            r = {}
            for nom, T in (("M", M), ("identite", np.eye(4)), ("inverse", np.linalg.inv(M))):
                r[nom] = ncc(val, map_coordinates(V, (inv_v @ T @ x)[:3], order=1, cval=0.0))
            lignes.append(f"{nom_de_pile(st)}\t{k}\t{r['M']:.4f}\t{r['identite']:.4f}\t{r['inverse']:.4f}")
            n += 1
            gagne += int(r["M"] > r["identite"] and r["M"] > r["inverse"])
    return lignes, (gagne / n if n else float("nan")), n


parser = argparse.ArgumentParser()
parser.add_argument("--stacks", nargs="+", required=True)
parser.add_argument("--masques", nargs="+", required=True)
parser.add_argument("--sortie", required=True)
parser.add_argument("--gsvr", default=os.path.expanduser("~/Exp/oxide/svr/Gaussian-Primitives-for-Fast-SVR"))
parser.add_argument("--espacement", type=float, default=0.8)
parser.add_argument("--mini-lot", type=int, default=None, help="mini_batch_size de GSVR ; défaut : lot entier")
parser.add_argument("--epaisseur", type=float, help="épaisseur de coupe (mm) de tous les stacks ; défaut : l'espacement de l'en-tête, faux si les coupes se recouvrent ou s'écartent")
parser.add_argument("--poses-figees", help="poses medoxide (TSV) : GSVR reconstruit à ces poses, sans recalage")
args = parser.parse_args()
assert len(args.stacks) == len(args.masques)
stacks = [os.path.abspath(s) for s in args.stacks]
masques = [os.path.abspath(m) for m in args.masques]
sys.path.insert(0, args.gsvr)

import faiss  # noqa: E402


class IndexExactTorch:
    """Remplace `faiss.GpuIndexFlatL2` : recherche exacte des k plus proches voisins (distance L2) en torch, par blocs."""

    def __init__(self, *_args, **_kwargs):
        self.base = None

    def reset(self):
        self.base = None

    def add(self, x):
        self.base = x.detach()

    def search(self, q, k, bloc=65536):
        q = q.detach()
        d_out, i_out = [], []
        for debut in range(0, q.shape[0], bloc):
            d = torch.cdist(q[debut:debut + bloc].float(), self.base.float())
            dk, ik = torch.topk(d, k, dim=1, largest=False)
            d_out.append(dk ** 2)
            i_out.append(ik)
        return torch.cat(d_out), torch.cat(i_out)


faiss.GpuIndexFlatL2 = IndexExactTorch
faiss.StandardGpuResources = lambda *a, **k: None
faiss.GpuIndexFlatConfig = lambda *a, **k: None

import gsvr as module_gsvr  # noqa: E402
import train as module_train  # noqa: E402

modeles = []
_init = module_gsvr.GaussianSVR.__init__


def _init_garde(self, *a, **k):
    _init(self, *a, **k)
    modeles.append(self)


module_gsvr.GaussianSVR.__init__ = _init_garde
module_train.GaussianSVR = module_gsvr.GaussianSVR

with open(os.path.join(args.gsvr, "configs", "config_subjects_real.yaml")) as f:
    cfg = yaml.safe_load(f)
sortie = os.path.abspath(args.sortie)
os.makedirs(sortie, exist_ok=True)
epaisseurs = [args.epaisseur or round(float(nib.load(s).header.get_zooms()[2]), 4) for s in stacks]
cfg["data"]["reconstruction"]["spacing"] = [args.espacement] * 3
cfg["data"]["subject"]["name"] = "gsvr"
cfg["gsvr"]["mini_batch_size"] = args.mini_lot
if args.poses_figees:
    figees = lire_poses(args.poses_figees, stacks)
    dossier = f"{sortie}/coupes"
    os.makedirs(dossier, exist_ok=True)
    ep_coupes = []
    for n, ((s, k), M) in enumerate(sorted(figees.items())):
        im = nib.load(stacks[s])
        T = np.eye(4)
        T[2, 3] = k
        A = M @ im.affine @ T
        donnees = np.asarray(im.dataobj, dtype=np.float32).reshape(im.shape[:3])[:, :, k:k + 1]
        masque = (np.asarray(nib.load(masques[s]).dataobj).reshape(im.shape[:3])[:, :, k:k + 1] > 0).astype(np.uint8)
        nib.save(nib.Nifti1Image(donnees, A), f"{dossier}/{n}.nii.gz")
        nib.save(nib.Nifti1Image(masque, A), f"{dossier}/mask_{n}.nii.gz")
        ep_coupes.append(epaisseurs[s])
    cfg["data"]["subject"].pop("input_stacks", None)
    cfg["data"]["subject"].pop("input_masks", None)
    cfg["data"]["subject"]["slices_dir"] = dossier
    cfg["data"]["subject"]["slice_thickness"] = ep_coupes
    cfg["gsvr"]["motion_correction"] = False
    print(f"poses figées : {len(figees)} coupes écrites dans {dossier}")
else:
    cfg["data"]["subject"]["input_stacks"] = stacks
    cfg["data"]["subject"]["input_masks"] = masques
    cfg["data"]["subject"]["slice_thickness"] = epaisseurs
with open(f"{sortie}/config.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

torch.cuda.reset_peak_memory_stats()
debut = time.time()
cwd = os.getcwd()
os.chdir(args.gsvr)  # le dépôt lit ses fichiers relativement à son dossier
try:
    module_train.train(cfg_data=cfg["data"], cfg_gsvr=cfg["gsvr"], output_root=sortie, cfg_vis=cfg.get("visualization"))
finally:
    os.chdir(cwd)
duree = time.time() - debut
pic = torch.cuda.max_memory_allocated() / 2**30
volumes = sorted(f for f in os.listdir(sortie) if f.startswith("reconstruction") and f.endswith(".nii.gz"))
mesures = {"duree_s": round(duree, 1), "pic_memoire_gpu_gio": round(pic, 2), "volumes": volumes,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "poses_figees": bool(args.poses_figees)}

# volume, fond remis à 0
brut = nib.load(f"{sortie}/{volumes[-1]}")
v = np.asarray(brut.dataobj, dtype=np.float32)
fond = v[0, 0, 0]
mesures["fond_remis_a_0"] = float(fond)
mesures["voxels_de_fond"] = int((v == fond).sum())
v[v == fond] = 0.0
nib.save(nib.Nifti1Image(v, brut.affine), f"{sortie}/volume_tmp.nii.gz")

if modeles and not args.poses_figees:
    m = modeles[-1]
    quats = m.rotation_mc.detach().cpu().numpy().astype(np.float64)
    trans = m.translation_mc.detach().cpu().numpy().astype(np.float64)
    np.savez(f"{sortie}/mouvement_brut.npz", rotation_mc=quats, translation_mc=trans)
    poses = poses_gsvr(stacks, masques, quats, trans)
    ecrire_poses(poses, f"{sortie}/poses_tmp.tsv")
    lignes, part, n = controle_sens(stacks, masques, poses, f"{sortie}/volume_tmp.nii.gz")
    with open(f"{sortie}/convention.tsv", "w") as f:
        f.write("stack\tslice\tncc_M\tncc_identite\tncc_inverse\n" + "\n".join(lignes) + "\n")
    med = [float(np.nanmedian([float(ligne.split("\t")[c]) for ligne in lignes])) for c in (2, 3, 4)]
    mesures.update({"coupes_posees": len(poses), "controle_sens_coupes": n, "controle_sens_part_M": round(part, 4),
                    "ncc_mediane_M": round(med[0], 4), "ncc_mediane_identite": round(med[1], 4),
                    "ncc_mediane_inverse": round(med[2], 4)})
    print(f"poses : {len(poses)} coupes ; M l'emporte sur l'identité et l'inverse sur {100 * part:.0f} % des {n} coupes")
json.dump(mesures, open(f"{sortie}/mesures.json", "w"), indent=1)
# derniers écrits : gsvr.nii.gz, puis poses_gsvr.tsv, marquent un passage complet
os.replace(f"{sortie}/volume_tmp.nii.gz", f"{sortie}/gsvr.nii.gz")
if os.path.exists(f"{sortie}/poses_tmp.tsv"):
    os.replace(f"{sortie}/poses_tmp.tsv", f"{sortie}/poses_gsvr.tsv")
print(f"GSVR : {duree:.0f} s, pic de mémoire GPU {pic:.2f} Gio, sorties {volumes}")
