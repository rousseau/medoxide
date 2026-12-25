#!/usr/bin/env bash
# Un tour de référence de Spinloop reconstruit de bout en bout (docs/ULF.md, « Tour de Spinloop ») : étape 1 par paire,
# recalage des trois plans, SR PnP-HQS avec l'a priori DRUNet, puis la non-linéarité des gradients (G1) sur le volume.
# Lancé par `spinloop_recon.tour run` (Spinloop) à travers `lance` :
#
#   lance rtx oxide/medoxide -b <branche> --vers garage:<bucket>/<nom>/calculs --nom <nom> -- \
#       '[ULF_TOUR_COUT=lncc|im] [ULF_TOUR_CHAMP_Y=joint|polynomial] [ULF_TOUR_POLYNOME=yz,yx] [ULF_TOUR_GNL="--gnl-sha256 … --gnl-signes …"]
#        [ULF_TOUR_SANS_A_PRIORI=1] bash scripts/ulf_tour.sh garage:<bucket>/<nom>/tour [cuda|wgpu]'
#
# Le dossier Garage du tour contient `ismrmrd/` (six fichiers au format fmi écrits par `spinloop_recon.tour export` ;
# plan et polarité lus dans les fichiers), `tour.json`, et selon le cas `etape1_polynome/<plan>.h5` (champ polynomial
# des paires lues en y, `spinloop_recon.tour polynomial`) et `gnl/<sha256>.json` (modèle GNL privé, ADR 0035 de
# Spinloop : désigné par son empreinte). Sorties dans $SORTIE : `etape1/<plan>.h5` (l'étape 1 utilisée), `sr/`
# (`sr_a<α>.nii.gz`, `sr_a<α>_gnl.nii.gz`, `sr.tsv`, `recalage.h5`) et les journaux.
#
# ULF_TOUR_ORIENTATION (défaut PLI ; « aucune » : affine identité) : sens du sujet le long des axes de la grille, pour l'affine RAS+ des volumes (`ulf_sr
# --orientation`) ; sans elle, affine identité.
# ULF_TOUR_COUT=lncc (défaut) | im : coût des termes B0 de l'étape 1 (`ulf_paire --cout`, docs/ULF.md, « Information
# mutuelle dans medoxide ») ; avec im, σ 25 mm et 16 classes.
# ULF_TOUR_CHAMP_Y=joint (défaut) : l'étape 1 de medoxide pour tous les plans (`ulf_paire --champ-joint 32`, le réglage
# de la SR de P1). polynomial : les plans de ULF_TOUR_POLYNOME prennent `etape1_polynome/<plan>.h5`.
# L'a priori : poids affinés de la référence P1 (privés, jamais publiés), convertis par `drunet_poids.py` avec le Python
# de fmi ; ULF_TOUR_SANS_A_PRIORI=1 : débruiteur identité.
set -euo pipefail
SOURCE=${1:?dossier Garage du tour}
DISPOSITIF=${2:-cuda}
SORTIE=${SORTIE:?SORTIE non défini (lancer par lance)}
CHAMP_Y=${ULF_TOUR_CHAMP_Y:-joint}
COUT=${ULF_TOUR_COUT:-lncc}
case $COUT in lncc|im) ;; *) echo "ULF_TOUR_COUT : lncc ou im" >&2; exit 2 ;; esac
S=$PWD
ENTREES=$(mktemp -d "${TMPDIR:-/tmp}/ulf-tour-XXXXXX")
# Seul le dossier temporaire de ce script est effacé : le fichier d'a priori y est écrit (plus bas), et un
# MEDOXIDE_ULF_A_PRIORI déjà défini par l'appelant désigne un fichier qui ne nous appartient pas.
trap 'rm -rf "$ENTREES"' EXIT

rclone copy "$SOURCE" "$ENTREES"
cp "$ENTREES/tour.json" "$SORTIE/"
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
    export PATH="$HOME/.local/bin:$PATH"
    export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
FEATURES=()
[ "$DISPOSITIF" = cuda ] && FEATURES=(--features cuda)
cargo build --release -q -p medoxide-ulf --example ulf_paire --example ulf_sr "${FEATURES[@]}"
X=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/examples

A_PRIORI=()
if [ "${ULF_TOUR_SANS_A_PRIORI:-0}" = 1 ]; then
    A_PRIORI=(--sans-a-priori)
else
    PY=$HOME/Exp/fridge-magnet-imaging/.venv/bin/python
    rclone copy garage:dev-fridge-magnet-imaging/references-p1/prior_drunet_1mm_hype.pt "$ENTREES/"
    export MEDOXIDE_ULF_A_PRIORI=$ENTREES/a_priori.safetensors
    $PY "$S/scripts/drunet_poids.py" "$ENTREES/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"
fi

# Étape 1 : medoxide pour chaque paire, sauf les plans pris dans le champ polynomial
E=$SORTIE/etape1
mkdir -p "$E"
POLY=",${ULF_TOUR_POLYNOME:-},"
for reg in "$ENTREES"/ismrmrd/*.reg.h5; do
    o=$(basename "$reg" .reg.h5)
    plan=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['pairs'][sys.argv[2]]['plane'])" \
        "$ENTREES/tour.json" "$o")
    if [ "$CHAMP_Y" = polynomial ] && [[ "$POLY" == *",$plan,"* ]]; then
        cp "$ENTREES/etape1_polynome/$plan.h5" "$E/$plan.h5"
        echo "== $o ($plan) : champ polynomial de Spinloop"
        continue
    fi
    echo "== $o ($plan) : ulf_paire, coût $COUT"
    "$X/ulf_paire" "$reg" "$ENTREES/ismrmrd/$o.inv.h5" "$E/$plan.h5" --dispositif "$DISPOSITIF" --graine 0 \
        --champ-joint 32 --cout "$COUT" > "$SORTIE/etape1_$plan.log" 2>&1 || { echo "ÉCHEC ulf_paire $o"; exit 1; }
    tail -1 "$SORTIE/etape1_$plan.log"
done

# Étape 2 : recalage calculé, SR, puis GNL sur le volume
GNL=()
if [ -n "${ULF_TOUR_GNL:-}" ]; then
    MODELE=$(ls "$ENTREES"/gnl/*.json)
    # shellcheck disable=SC2206 # options séparées par des espaces
    GNL=(--gnl "$MODELE" $ULF_TOUR_GNL)
fi
mkdir -p "$SORTIE/sr"
ORIENTATION=()
[ "${ULF_TOUR_ORIENTATION:-PLI}" != aucune ] && ORIENTATION=(--orientation "${ULF_TOUR_ORIENTATION:-PLI}")
"$X/ulf_sr" "$ENTREES/ismrmrd" calcul "$SORTIE/sr" --etape1 "$E" --dispositif "$DISPOSITIF" "${A_PRIORI[@]}" \
    "${GNL[@]}" "${ORIENTATION[@]}" 2>&1 | tee "$SORTIE/sr/journal.txt" | grep -v "SR, itération" || { echo "ÉCHEC ulf_sr"; exit 1; }
echo "tour reconstruit dans $SORTIE"
