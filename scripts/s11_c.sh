#!/usr/bin/env bash
# S1.1 de medoxide-ulf (docs/ULF.md), exécution C seule : `medx ulf` de bout en bout (étape 1 calculée, graine 0, sans
# déformation) sur une machine CUDA, chronométrée ; comparée à G6.5 par scripts/compare_s11.py ensuite.
#
#   lance rtx oxide/medoxide -b ulf/medx-ulf --vers garage:dev-fridge-magnet-imaging/calculs --nom s11-c -- \
#       'MEDOXIDE_ULF_S11=<sujet> [ETAPE1=<dossier>] bash scripts/s11_c.sh'
#
# ETAPE1 : reprise depuis l'étape 1 d'une exécution précédente (`--stage1`), dans un nouveau processus. Sur la RTX
# (11 Go), l'étape 1 puis le recalage dans un même processus manquent de mémoire (docs/ULF.md, S1.1).
set -euo pipefail
S=$PWD
SUJ=${MEDOXIDE_ULF_S11:?MEDOXIDE_ULF_S11 non défini}
C=$HOME/Exp/fridge-magnet-imaging
PY=$C/.venv/bin/python
G=garage:dev-fridge-magnet-imaging/references-p1
TRAVAIL=$(dirname "$SORTIE")/travail
mkdir -p "$TRAVAIL"
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
  export PATH="$HOME/.local/bin:$PATH"
  export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
X=$(cargo metadata --format-version 1 --no-deps | $PY -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release
cargo build -q --release -p medx --features cuda
export MEDOXIDE_ULF_A_PRIORI=$TRAVAIL/a_priori.safetensors
rclone copy $G/prior_drunet_1mm_hype.pt "$TRAVAIL/"
$PY "$S/scripts/drunet_poids.py" "$TRAVAIL/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"
I=$TRAVAIL/ismrmrd
mkdir -p "$I"
for p in yz xy zx; do for a in reg inv; do
  ln -sf "$(ls "$C"/jungle/francois/26101[39]-*"$SUJ"*ES000_${p}_${a}.h5)" "$I/${p}_${a}.h5"
done; done
O=$SORTIE/$SUJ
mkdir -p "$O"
echo "== C : medx ulf de bout en bout ($(date -u +%FT%TZ), $(hostname))"
REPRISE=()
[ -n "${ETAPE1:-}" ] && REPRISE=(--stage1 "$ETAPE1")
/usr/bin/time -v "$X/medx" ulf "$I" -o "$O/C" --no-deformation --device cuda "${REPRISE[@]}" > "$O/C.journal" 2> "$O/C.temps" \
  || echo "ÉCHEC C"
echo "== fin ($(date -u +%FT%TZ))"
rm -rf "$TRAVAIL"
