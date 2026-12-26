#!/usr/bin/env bash
# `medx ulf` sur une séance Spinloop importée, copiée sur Garage (docs/ULF.md, S1.3), à travers `lance` :
#
#   lance pgx oxide/medoxide -b main --vers garage:<bucket>/<nom> --nom <nom> -- \
#       'bash scripts/ulf_seance.sh garage:spinloop/exams/<…>/ses-<…> [cuda|wgpu]'
#
# La séance (`manifest.json`, `acq-NN_<slug>/raw.h5`) est copiée telle quelle ; medx ulf n'en garde que les
# acquisitions au contrat multiplane-1. Sortie dans $SORTIE/ulf : le dossier de `medx ulf` (sr_a1.nii.gz, sr_a0.5.nii.gz,
# sr.tsv, recalage.h5, etape1/, provenance.json), que guioxide ouvre dans le profil ULF. Journal dans $SORTIE/ulf.log.
# L'a priori : poids affinés de la référence P1 (privés, jamais publiés), convertis par `drunet_poids.py` avec le Python
# de fmi ; ULF_SEANCE_SANS_A_PRIORI=1 : débruiteur identité.
# Sur la RTX (11 Go), étape 1 et recalage dans un même processus manquent de mémoire : préférer la PGX.
set -euo pipefail
SOURCE=${1:?dossier Garage de la séance}
DISPOSITIF=${2:-cuda}
SORTIE=${SORTIE:?SORTIE non défini (lancer par lance)}
case $DISPOSITIF in cuda|wgpu) ;; *) echo "dispositif : cuda ou wgpu" >&2; exit 2 ;; esac
S=$PWD
ENTREES=$(mktemp -d "${TMPDIR:-/tmp}/ulf-seance-XXXXXX")
# Seul le dossier temporaire de ce script est effacé : le fichier d'a priori y est écrit, et un MEDOXIDE_ULF_A_PRIORI
# déjà défini par l'appelant désigne un fichier qui ne nous appartient pas.
trap 'rm -rf "$ENTREES"' EXIT

SEANCE=$ENTREES/$(basename "$SOURCE")
rclone copy "$SOURCE" "$SEANCE"
[ -f "$SEANCE/manifest.json" ] || { echo "$SOURCE : pas de manifest.json, pas une séance Spinloop importée" >&2; exit 1; }
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
    export PATH="$HOME/.local/bin:$PATH"
    export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
FEATURES=()
[ "$DISPOSITIF" = cuda ] && FEATURES=(--features cuda)
cargo build --release -q -p medx "${FEATURES[@]}"
X=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release

A_PRIORI=()
if [ "${ULF_SEANCE_SANS_A_PRIORI:-0}" = 1 ]; then
    A_PRIORI=(--no-prior)
else
    PY=$HOME/Exp/fridge-magnet-imaging/.venv/bin/python
    rclone copy garage:dev-fridge-magnet-imaging/references-p1/prior_drunet_1mm_hype.pt "$ENTREES/"
    "$PY" "$S/scripts/drunet_poids.py" "$ENTREES/prior_drunet_1mm_hype.pt" "$ENTREES/a_priori.safetensors"
    A_PRIORI=(--weights "$ENTREES/a_priori.safetensors")
fi
"$X/medx" ulf "$SEANCE" -o "$SORTIE/ulf" --device "$DISPOSITIF" "${A_PRIORI[@]}" > "$SORTIE/ulf.log" 2>&1 \
    || { tail -20 "$SORTIE/ulf.log"; echo "ÉCHEC medx ulf"; exit 1; }
tail -3 "$SORTIE/ulf.log"
echo "séance reconstruite dans $SORTIE/ulf"
