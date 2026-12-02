#!/usr/bin/env bash
# G6.3 et G6.4 de medoxide-ulf (docs/ULF.md) sur la RTX : cas de fmi sur CUDA (`cas_recalage_fin.sh`), comparaison
# avec Rust (`cas_recalage_fin`), puis cas de fmi sur CPU et comparaison avec la dispersion de fmi. Les cas (≈ 1 Go
# chacun) sont effacés à la fin ; les journaux restent.
#
#   lance rtx oxide/medoxide -b ulf/g6-recalage --vers garage:dev-fridge-magnet-imaging/calculs --nom g6-fin -- \
#       'MEDOXIDE_ULF_RECALAGE=<sujet>:<dossier>,… bash scripts/g6_fin.sh'
set -uo pipefail
: "${SORTIE:?}"
export ETAGES="${ETAGES:-fin deformation}"
trap 'rm -f "$SORTIE"/*.h5' EXIT
comparer() {
  for f in "$SORTIE"/*_cuda.h5; do
    echo "== Rust $(basename "$f") $1"
    if [ -n "$1" ]; then
      cargo run -q --release -p medoxide-ulf --features cuda --example cas_recalage_fin -- "$f" \
        --dispersion "${f%_cuda.h5}_cpu.h5" --dispositif cuda
    else
      cargo run -q --release -p medoxide-ulf --features cuda --example cas_recalage_fin -- "$f" --dispositif cuda
    fi
  done
}
DISPOSITIFS=cuda bash scripts/cas_recalage_fin.sh || { echo "ÉCHEC fmi CUDA"; exit 1; }
comparer ""
DISPOSITIFS=cpu bash scripts/cas_recalage_fin.sh || { echo "ÉCHEC fmi CPU"; exit 1; }
comparer dispersion
