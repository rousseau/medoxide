# medx siam : tissus de la tête, tout contraste

Segmente une image 3D de la tête en huit tissus et en tire le masque du cerveau, avec
[SIAM](https://github.com/romainVala/SIAM) v0.4 (Valabregue et al., [arXiv 2605.02737](https://arxiv.org/abs/2605.02737)),
un nnU-Net entraîné sur des images synthétiques : il accepte tout contraste.

SIAM est un **moteur externe et facultatif**. Les autres commandes de `medx` n'en ont pas besoin, et medoxide se compile et se
teste sans Python.

```bash
medx siam --input image.nii.gz --output tissus.nii.gz --brain-mask masque.nii.gz
medx siam --bids /chemin/jeu --participant 01 --session 1   # toutes les T2w de la session
```

## Premier usage

`medx` crée un environnement Python isolé dans `~/.cache/medoxide/siam/` (environ 6 Go avec PyTorch), avec
[`uv`](https://docs.astral.sh/uv/) s'il est installé, sinon avec Python 3.12 ou 3.13. Les versions de tous les paquets sont
fixées. Les poids (4,1 Go pour les tissus) sont ensuite téléchargés depuis
[Hugging Face](https://huggingface.co/RomainValabregue/siam-model-v04), et ceux des tissus vérifiés par SHA-256. La variable
`SIAM_MODEL_DIR` les met dans un autre dossier, qui peut être celui d'une installation existante de SIAM.

Le code de SIAM est sous licence Apache 2.0. Ses poids n'ont pas de licence déclarée : medoxide ne les redistribue pas.

## Options

| Option | Rôle |
|---|---|
| `--lowres` | Premier étage seul, à 1 mm, au lieu de la cascade 1 mm puis 0,5 mm. |
| `--folds` | Nombre de réseaux moyennés, de 1 à 5 ; 0 (défaut) : les cinq. |
| `--regions` | Régions en plus des tissus, un modèle par région : `none` (défaut), `all`, ou une liste séparée par des virgules parmi `CSF`, `GM_AssN`, `GM_allen`, `WM`, `Cereb`, `deep_nuclei`, `Thal`, `Head`, `Skull`, `Lesion`. |
| `--zoom` | Facteur appliqué à la taille des voxels déclarée au réseau : une tête de nouveau-né, plus petite que celles de l'entraînement, paraît plus grande avec 1,4. 0 (défaut) : aucun ; −1 : ramène les voxels à la résolution du modèle. |
| `--save-proba` | Écrit aussi les probabilités de chaque tissu (4D). |
| `--device` | `auto` (défaut) : `cuda` si un GPU NVIDIA a 12 Go libres, sinon `mps` (GPU Apple), sinon `cpu`. |

La résolution des sorties est toujours celle de l'image d'entrée.

## Sorties

| Fichier BIDS (`derivatives/medx-siam/sub-X/ses-Y/anat/`) | Contenu |
|---|---|
| `…_desc-siam_dseg.nii.gz` et `.tsv` | Étiquettes et leur table. |
| `…_desc-siam_dseg.json` | Réglages, machine utilisée, durée. |
| `…_desc-siam_mask.nii.gz` | Masque du cerveau. |
| `…_desc-siam_probseg.nii.gz` | Probabilités (`--save-proba`). |
| `…_desc-siam<Région>_dseg.nii.gz` et `.json` | Une région, sur une grille recadrée, et ses étiquettes (`--regions`). |

Étiquettes : 1 substance grise, 2 thalamus, 3 noyaux profonds, 4 substance blanche, 5 cervelet, 6 liquide cérébro-spinal,
7 crâne, 8 reste de la tête. Le masque du cerveau réunit les étiquettes 1 à 5. Le liquide n'y est pas : les **ventricules sont
donc des trous** du masque. Le tronc cérébral est dans la substance blanche.
