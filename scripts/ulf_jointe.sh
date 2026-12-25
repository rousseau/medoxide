#!/usr/bin/env bash
# Reconstruction jointe de plusieurs contrastes d'un même sujet (docs/ULF.md, « J ») à partir des calculs de
# `scripts/ulf_tour.sh` (J0), lancée à travers `lance` :
#
#   lance rtx oxide/medoxide -b <branche> --vers garage:<bucket>/<nom>/calculs --nom <nom> -- \
#       '[ULF_JOINTE_ATTENTE_MIN=10] [ULF_JOINTE_GNL="--gnl-signes … --gnl-sans-lineaire"] [ULF_JOINTE_SANS_A_PRIORI=1]
#        bash scripts/ulf_jointe.sh cuda <sujet>=<contraste>@garage:<dossier>,<contraste>@garage:<dossier> …'
#
# Chaque <dossier> est celui d'un tour (`<dossier>/tour/` : `ismrmrd/`, `gnl/<sha256>.json` ; `<dossier>/calculs/<id>/` :
# sorties de `ulf_tour.sh`). Le dernier calcul dont `sr/recalage.h5` existe sert de J0 ; s'il n'y en a pas encore, le
# script attend (jusqu'à 12 h). Le premier contraste d'un sujet est la référence. Les sujets passent l'un après l'autre,
# sorties dans $SORTIE/<sujet>/.
#
# ULF_JOINTE_OPTIONS : options de plus pour `ulf_jointe` (ex. « --pas-j1 0 » : témoin, SR avec les champs de l'étape 1 ;
# « --depart-j1 projete » : premier départ de J1 ; « --lr-j1 3:0.3 »).
# ULF_JOINTE_ORIENTATION (défaut PLI ; « aucune » : identité) : affine RAS+ des volumes (`ulf_jointe --orientation`).
# ULF_JOINTE_PAQUETS (défaut « 8000000 3000000 1000000 ») : tailles des tenseurs intermédiaires essayées l'une après
# l'autre (MEDOXIDE_ULF_PAQUET_ELEMENTS) tant que le GPU manque de mémoire.
# ULF_JOINTE_ATTENTE_MIN (défaut 0) : avant chaque sujet, attendre que le GPU n'ait aucun processus de calcul
# (nvidia-smi) pendant autant de minutes de suite : un seul calcul de tour tient dans sa mémoire.
set -euo pipefail
DISPOSITIF=${1:?cuda, wgpu ou cpu}
shift
[ $# -ge 1 ] || { echo "au moins un sujet"; exit 1; }
SORTIE=${SORTIE:?SORTIE non défini (lancer par lance)}
ATTENTE_MIN=${ULF_JOINTE_ATTENTE_MIN:-0}
S=$PWD
ENTREES=$(mktemp -d "${TMPDIR:-/tmp}/ulf-jointe-XXXXXX")
# Seul le dossier temporaire de ce script est effacé : le fichier d'a priori y est écrit (plus bas), et un
# MEDOXIDE_ULF_A_PRIORI déjà défini par l'appelant désigne un fichier qui ne nous appartient pas.
trap 'rm -rf "$ENTREES"' EXIT

if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
    export PATH="$HOME/.local/bin:$PATH"
    export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
FEATURES=()
[ "$DISPOSITIF" = cuda ] && FEATURES=(--features cuda)
cargo build --release -q -p medoxide-ulf --example ulf_jointe "${FEATURES[@]}"
X=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/examples

A_PRIORI=()
if [ "${ULF_JOINTE_SANS_A_PRIORI:-0}" = 1 ]; then
    A_PRIORI=(--sans-a-priori)
else
    PY=$HOME/Exp/fridge-magnet-imaging/.venv/bin/python
    rclone copy garage:dev-fridge-magnet-imaging/references-p1/prior_drunet_1mm_hype.pt "$ENTREES/"
    export MEDOXIDE_ULF_A_PRIORI=$ENTREES/a_priori.safetensors
    $PY "$S/scripts/drunet_poids.py" "$ENTREES/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"
fi

attendre_gpu() {  # aucun autre calcul pendant ATTENTE_MIN minutes de suite
    [ "$ATTENTE_MIN" -gt 0 ] || return 0
    local calme=0
    echo "$(date -u +%FT%TZ) attente : aucun autre calcul pendant $ATTENTE_MIN min"
    while [ "$calme" -lt "$ATTENTE_MIN" ]; do
        # occupé : un processus calcule sur le GPU (une session job-* qui dort ne compte pas)
        autres=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)
        if [ -n "$autres" ]; then calme=0; else calme=$((calme + 1)); fi
        sleep 60
    done
    echo "$(date -u +%FT%TZ) machine libre"
}

dernier_j0() {  # <dossier Garage> : dernier calcul fini (sr/recalage.h5), attend jusqu'à 12 h
    local fin=$((SECONDS + 12 * 3600)) id
    # tour jamais envoyé : aucun J0 ne viendra, échec tout de suite
    [ -n "$(rclone lsf "$1/tour/tour.json" 2>/dev/null)" ] || { echo "pas de tour dans $1" >&2; return 1; }
    while :; do
        id=""
        for d in $(rclone lsf --dirs-only "$1/calculs" 2>/dev/null | sort -r); do
            if [ -n "$(rclone lsf "$1/calculs/${d}sr/recalage.h5" 2>/dev/null)" ]; then id=${d%/}; break; fi
        done
        [ -n "$id" ] && { echo "$id"; return 0; }
        [ "$SECONDS" -lt "$fin" ] || return 1
        sleep 120
    done
}

ORIENTATION=()
[ "${ULF_JOINTE_ORIENTATION:-PLI}" != aucune ] && ORIENTATION=(--orientation "${ULF_JOINTE_ORIENTATION:-PLI}")

echec=0
for sujet_spec in "$@"; do
    sujet=${sujet_spec%%=*}
    IFS=, read -r -a contrastes <<< "${sujet_spec#*=}"
    echo "== $sujet"
    TOURS=()
    GNL=()
    for c in "${contrastes[@]}"; do
        nom=${c%%@*}
        base=${c#*@}
        id=$(dernier_j0 "$base") || { echo "ÉCHEC $sujet : aucun J0 fini dans $base/calculs"; echec=1; continue 2; }
        echo "$nom : J0 = $base/calculs/$id"
        d=$ENTREES/$sujet/$nom
        mkdir -p "$d"
        rclone copy "$base/tour" "$d/tour" --include "ismrmrd/**" --include "gnl/**" --include "tour.json"
        rclone copy "$base/calculs/$id" "$d/j0" --include "sr/recalage.h5" --include "sr/sr_a1.nii.gz" \
            --include "etape1/**"
        TOURS+=(--tour "$nom:$d/tour/ismrmrd:$d/j0")
        if [ -n "${ULF_JOINTE_GNL:-}" ] && [ ${#GNL[@]} -eq 0 ] && ls "$d"/tour/gnl/*.json >/dev/null 2>&1; then
            modele=$(ls "$d"/tour/gnl/*.json | head -1)
            sha=$(basename "$modele" .json)
            # shellcheck disable=SC2206 # options séparées par des espaces
            GNL=(--gnl "$modele" --gnl-sha256 "$sha" $ULF_JOINTE_GNL)
        fi
    done
    attendre_gpu
    mkdir -p "$SORTIE/$sujet"
    # mémoire du GPU : paquets plus petits à chaque échec par manque de mémoire
    ok=0
    # shellcheck disable=SC2086 # ULF_JOINTE_OPTIONS : options séparées par des espaces
    for budget in ${ULF_JOINTE_PAQUETS:-8000000 3000000 1000000}; do
        echo "$(date -u +%FT%TZ) ulf_jointe $sujet, paquets de $budget éléments"
        if MEDOXIDE_ULF_PAQUET_ELEMENTS=$budget "$X/ulf_jointe" "$SORTIE/$sujet" "${TOURS[@]}" \
            --dispositif "$DISPOSITIF" "${A_PRIORI[@]}" "${GNL[@]}" "${ORIENTATION[@]}" ${ULF_JOINTE_OPTIONS:-} > "$SORTIE/$sujet/journal.txt" 2>&1; then
            ok=1
        fi
        grep -v "SR, itération" "$SORTIE/$sujet/journal.txt" | tail -40
        [ "$ok" = 1 ] && break
        grep -q "out of device memory" "$SORTIE/$sujet/journal.txt" || break
        mv "$SORTIE/$sujet/journal.txt" "$SORTIE/$sujet/journal-echec-$budget.txt"
    done
    [ "$ok" = 1 ] || { echo "ÉCHEC ulf_jointe $sujet"; echec=1; }
done
exit $echec
