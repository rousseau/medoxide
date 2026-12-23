#!/usr/bin/env bash
# SR d'un tour déjà reconstruit par `ulf_tour.sh`, avec et sans attache robuste (`ulf_sr --robuste`), sur la même étape 1
# et le même recalage : seule l'attache change. Lancé à travers `lance` :
#
#   lance pgx oxide/medoxide -b <branche> --vers garage:<bucket>/<nom>/calculs --nom <nom> -- \
#       '[ULF_TOUR_GNL="--gnl-sha256 … --gnl-signes …"] [ULF_ROBUSTE_C=2] bash scripts/ulf_sr_robuste.sh \
#        garage:<bucket>/<nom>/tour garage:<bucket>/<nom>/calculs/<calcul du tour>/sortie [cuda|wgpu]'
#
# ULF_SR_MODES (défaut « moindres_carres robuste ») : les SR à faire, parmi moindres_carres, robuste, exclue ;
# ULF_SR_EXCLURE (ex. « zx:reg ») : l'acquisition que le mode exclue écarte de l'attache (`ulf_sr --exclure`).
# Entrées : le dossier Garage du tour (`ismrmrd/`, `gnl/`) et la sortie du calcul `ulf_tour.sh` (`etape1/<plan>.h5`,
# `sr/recalage.h5`). Sorties dans $SORTIE : `moindres_carres/` et `robuste/` (volumes, `sr.tsv`, journal ; `robuste/`
# a aussi `facteurs_robustes.h5`).
set -euo pipefail
TOUR=${1:?dossier Garage du tour}
CALCUL=${2:?sortie Garage du calcul ulf_tour.sh}
DISPOSITIF=${3:-cuda}
SORTIE=${SORTIE:?SORTIE non défini (lancer par lance)}
S=$PWD
ENTREES=$(mktemp -d "${TMPDIR:-/tmp}/ulf-robuste-XXXXXX")
trap 'rm -rf "$ENTREES"' EXIT

rclone copy "$TOUR" "$ENTREES/tour"
rclone copy "$CALCUL/etape1" "$ENTREES/etape1"
rclone copy "$CALCUL/sr/recalage.h5" "$ENTREES/"
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
    export PATH="$HOME/.local/bin:$PATH"
    export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
FEATURES=()
[ "$DISPOSITIF" = cuda ] && FEATURES=(--features cuda)
cargo build --release -q -p medoxide-ulf --example ulf_sr "${FEATURES[@]}"
X=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/examples

PY=$HOME/Exp/fridge-magnet-imaging/.venv/bin/python
rclone copy garage:dev-fridge-magnet-imaging/references-p1/prior_drunet_1mm_hype.pt "$ENTREES/"
export MEDOXIDE_ULF_A_PRIORI=$ENTREES/a_priori.safetensors
$PY "$S/scripts/drunet_poids.py" "$ENTREES/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"

GNL=()
if [ -n "${ULF_TOUR_GNL:-}" ]; then
    # shellcheck disable=SC2206 # options séparées par des espaces
    GNL=(--gnl "$(ls "$ENTREES"/tour/gnl/*.json)" $ULF_TOUR_GNL)
fi
for mode in ${ULF_SR_MODES:-moindres_carres robuste}; do
    ROBUSTE=()
    [ "$mode" = robuste ] && ROBUSTE=(--robuste "${ULF_ROBUSTE_C:-2}")
    [ "$mode" = exclue ] && ROBUSTE=(--exclure "${ULF_SR_EXCLURE:?ULF_SR_EXCLURE pour le mode exclue}")
    mkdir -p "$SORTIE/$mode"
    echo "== $mode"
    "$X/ulf_sr" "$ENTREES/tour/ismrmrd" "$ENTREES/recalage.h5" "$SORTIE/$mode" --etape1 "$ENTREES/etape1" \
        --dispositif "$DISPOSITIF" --orientation "${ULF_TOUR_ORIENTATION:-PLI}" "${GNL[@]}" "${ROBUSTE[@]}" 2>&1 \
        | tee "$SORTIE/$mode/journal.txt" | grep -v "SR, itération" || { echo "ÉCHEC ulf_sr $mode"; exit 1; }
done
echo "fini dans $SORTIE"
