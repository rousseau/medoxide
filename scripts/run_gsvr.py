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
- **paramètres de mouvement** : `rotation_mc`, `translation_mc` (repère normalisé du modèle, non converti) écrits dans
  `<sortie>/mouvement_brut.npz` ; leur conversion en poses de medoxide reste à faire.

Usage : gsvr-env/bin/python scripts/run_gsvr.py --stacks s0 s1 s2 --masques m0 m1 m2 --sortie dossier/ [--gsvr ~/Exp/oxide/svr/Gaussian-Primitives-for-Fast-SVR]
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

parser = argparse.ArgumentParser()
parser.add_argument("--stacks", nargs="+", required=True)
parser.add_argument("--masques", nargs="+", required=True)
parser.add_argument("--sortie", required=True)
parser.add_argument("--gsvr", default=os.path.expanduser("~/Exp/oxide/svr/Gaussian-Primitives-for-Fast-SVR"))
parser.add_argument("--espacement", type=float, default=0.8)
parser.add_argument("--mini-lot", type=int, default=None, help="mini_batch_size de GSVR ; défaut : lot entier")
args = parser.parse_args()
assert len(args.stacks) == len(args.masques)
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
cfg["data"]["reconstruction"]["spacing"] = [args.espacement] * 3
cfg["data"]["subject"]["input_stacks"] = [os.path.abspath(s) for s in args.stacks]
cfg["data"]["subject"]["input_masks"] = [os.path.abspath(m) for m in args.masques]
cfg["data"]["subject"]["slice_thickness"] = [round(float(nib.load(s).header.get_zooms()[2]), 4) for s in args.stacks]
cfg["data"]["subject"]["name"] = "gsvr"
cfg["gsvr"]["mini_batch_size"] = args.mini_lot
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
if modeles:
    m = modeles[-1]
    brut = {k: getattr(m, k).detach().cpu().numpy() for k in ("rotation_mc", "translation_mc") if hasattr(m, k)}
    np.savez(f"{sortie}/mouvement_brut.npz", **brut)
volumes = sorted(f for f in os.listdir(sortie) if f.endswith(".nii.gz"))
mesures = {"duree_s": round(duree, 1), "pic_memoire_gpu_gio": round(pic, 2), "volumes": volumes,
           "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0)}
json.dump(mesures, open(f"{sortie}/mesures.json", "w"), indent=1)
print(f"GSVR : {duree:.0f} s, pic de mémoire GPU {pic:.2f} Gio, sorties {volumes}")
