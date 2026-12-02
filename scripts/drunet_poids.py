"""Convertit un `state_dict` de `deepinv.models.DRUNet` (un canal) en safetensors pour medoxide-ulf (`drunet.rs`).

Le lecteur PyTorch de `burn-store` 0.22 refuse les archives des versions récentes de PyTorch (enregistrement zip64 de
fin d'archive) : les poids passent donc une fois par ce script. Noms et valeurs des tenseurs inchangés (`float32`) ; le
SHA-256 du fichier d'origine est gardé dans les métadonnées. Sortie déterministe : même entrée, même empreinte.

Usage : python drunet_poids.py <poids.pt> <sortie.safetensors> [--sha256 <empreinte attendue de l'entrée>]
Les poids affinés de l'a priori ne sont jamais publiés (docs/ULF.md) : la sortie reste hors du dépôt.
"""
import argparse
import hashlib

import torch
from safetensors.torch import save_file


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("entree")
    p.add_argument("sortie")
    p.add_argument("--sha256", help="empreinte attendue du fichier d'entrée")
    a = p.parse_args()
    with open(a.entree, "rb") as f:
        empreinte = hashlib.sha256(f.read()).hexdigest()
    if a.sha256 and empreinte != a.sha256:
        raise SystemExit(f"{a.entree} : SHA-256 {empreinte}, attendu {a.sha256}")
    sd = torch.load(a.entree, map_location="cpu", weights_only=True)
    tenseurs = {k: v.detach().to(torch.float32).contiguous() for k, v in sd.items()}
    save_file(tenseurs, a.sortie, metadata={"source_sha256": empreinte})
    with open(a.sortie, "rb") as f:
        print(f"{a.sortie} : {len(tenseurs)} tenseurs, SHA-256 {hashlib.sha256(f.read()).hexdigest()}")


if __name__ == "__main__":
    main()
