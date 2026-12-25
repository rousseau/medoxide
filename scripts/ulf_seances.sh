#!/usr/bin/env bash
# SR de plusieurs séances d'un même sujet (docs/ULF.md, MS) : poses des séances sur la référence, SR témoin de la
# référence seule, puis SR de toutes les séances, au même code. Lancé à travers `lance` :
#
#   lance pgx oxide/medoxide -b <branche> --vers garage:<bucket>/<nom>/calculs --nom <nom> -- \
#       '[ULF_SEANCES_GNL="--gnl-sha256 … --gnl-signes …"] [ULF_SEANCES_SANS_TEMOIN=1] \
#        bash scripts/ulf_seances.sh <réf>=<tour>,<chaîne> <séance>=<tour>,<chaîne> … [cuda|wgpu]'
#
# Chaque séance : <tour>, le dossier Garage du tour (`ismrmrd/`, `gnl/<sha256>.json`), et <chaîne>, le dossier Garage
# de sa chaîne J0 (`ulf_tour.sh` : `etape1/<plan>.h5`, `sr/recalage.h5`, `sr/sr_a1.nii.gz`). La première est la
# référence ; son modèle GNL sert au volume final. Sorties dans $SORTIE : `poses/<séance>.txt` (+ `.json`), `temoin/`
# (référence seule) et `seances/` (toutes), chacun avec `sr_a<α>[_gnl].nii.gz`, `sr.tsv`, `poses.tsv`, journal.
set -euo pipefail
SORTIE=${SORTIE:?SORTIE non défini (lancer par lance)}
DISPOSITIF=cuda
SEANCES=()
for a in "$@"; do
    case "$a" in
    cuda | wgpu | cpu) DISPOSITIF=$a ;;
    *=*,*) SEANCES+=("$a") ;;
    *) echo "argument inattendu : $a" >&2; exit 2 ;;
    esac
done
[ "${#SEANCES[@]}" -ge 1 ] || { echo "au moins une séance <nom>=<tour>,<chaîne>" >&2; exit 2; }
S=$PWD
ENTREES=$(mktemp -d "${TMPDIR:-/tmp}/ulf-seances-XXXXXX")
# Seul le dossier temporaire de ce script est effacé : le fichier d'a priori y est écrit (plus bas), et un
# MEDOXIDE_ULF_A_PRIORI déjà défini par l'appelant désigne un fichier qui ne nous appartient pas.
trap 'rm -rf "$ENTREES"' EXIT

if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
    export PATH="$HOME/.local/bin:$PATH"
    export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
FEATURES=()
[ "$DISPOSITIF" = cuda ] && FEATURES=(--features cuda)
cargo build --release -q -p medoxide-ulf --example ulf_sr_seances "${FEATURES[@]}"
X=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/examples

PY=$HOME/Exp/fridge-magnet-imaging/.venv/bin/python
export MEDOXIDE_ULF_A_PRIORI=$ENTREES/a_priori.safetensors
rclone copy garage:dev-fridge-magnet-imaging/references-p1/prior_drunet_1mm_hype.pt "$ENTREES/"
$PY "$S/scripts/drunet_poids.py" "$ENTREES/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"

pose_py() {
    if command -v uv > /dev/null; then
        uv run --no-project -q --with SimpleITK --with nibabel --with numpy python "$@"
    else
        $PY "$@"
    fi
}

mkdir -p "$SORTIE/poses"
ARGS=()
REF=""
for s in "${SEANCES[@]}"; do
    nom=${s%%=*}
    reste=${s#*=}
    tour=${reste%%,*}
    chaine=${reste#*,}
    d=$ENTREES/$nom
    mkdir -p "$d"
    rclone copy "$tour/ismrmrd" "$d/ismrmrd"
    rclone copy "$chaine/etape1" "$d/etape1"
    rclone copy "$chaine/sr/recalage.h5" "$d/"
    rclone copy "$chaine/sr/sr_a1.nii.gz" "$d/"
    if [ -z "$REF" ]; then
        REF=$nom
        rclone copy "$tour/gnl" "$ENTREES/gnl" || true
        ARGS+=(--seance "$nom=$d/ismrmrd,$d/recalage.h5,$d/etape1")
        echo "== référence $nom"
    else
        echo "== pose $nom → $REF"
        pose_py "$S/scripts/pose_seance.py" "$ENTREES/$REF/sr_a1.nii.gz" "$d/sr_a1.nii.gz" "$SORTIE/poses/$nom.txt" \
            > "$SORTIE/poses/$nom.log" 2>&1 || { echo "ÉCHEC pose $nom"; cat "$SORTIE/poses/$nom.log"; exit 1; }
        grep -E '"(rotation_deg|correlation_in_object)"' "$SORTIE/poses/$nom.log" || true
        ARGS+=(--seance "$nom=$d/ismrmrd,$d/recalage.h5,$d/etape1,$SORTIE/poses/$nom.txt")
    fi
done

GNL=()
if [ -n "${ULF_SEANCES_GNL:-}" ]; then
    MODELE=$(ls "$ENTREES"/gnl/*.json)
    # shellcheck disable=SC2206 # options séparées par des espaces
    GNL=(--gnl "$MODELE" $ULF_SEANCES_GNL)
fi
ORIENTATION=()
[ "${ULF_SEANCES_ORIENTATION:-PLI}" != aucune ] && ORIENTATION=(--orientation "${ULF_SEANCES_ORIENTATION:-PLI}")

sr() {
    local o=$1
    shift
    mkdir -p "$SORTIE/$o"
    echo "== SR $o : $*"
    /usr/bin/time -v "$X/ulf_sr_seances" "$SORTIE/$o" "$@" --dispositif "$DISPOSITIF" "${GNL[@]}" "${ORIENTATION[@]}" \
        > "$SORTIE/$o/journal.txt" 2> "$SORTIE/$o/time.txt" || { echo "ÉCHEC SR $o"; tail -20 "$SORTIE/$o/journal.txt" "$SORTIE/$o/time.txt"; exit 1; }
    grep -E "écart aux données|total" "$SORTIE/$o/journal.txt" | tail -40
    grep -E "Maximum resident|Elapsed" "$SORTIE/$o/time.txt" || true
}
[ "${ULF_SEANCES_SANS_TEMOIN:-0}" = 1 ] || sr temoin "${ARGS[0]}" "${ARGS[1]}"
sr seances "${ARGS[@]}"
echo "SR multi-séances dans $SORTIE"
