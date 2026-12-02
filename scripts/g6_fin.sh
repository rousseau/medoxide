#!/usr/bin/env bash
# G6.3 et G6.4 de medoxide-ulf (docs/ULF.md) sur la RTX, avec `cas_recalage_fin.sh` et l'exemple `cas_recalage_fin` :
# 1. recalage fin : fmi sur CUDA, comparaison avec Rust ;
# 2. déformation : fmi sur CPU (sur CUDA, `mo_register_warp` dépasse les 11 Go de la RTX), comparaison avec Rust
#    (seuils fixes : pas de dispersion CPU–CUDA de fmi mesurable ici) ;
# 3. recalage fin : fmi sur CPU, comparaison avec la dispersion de fmi.
# Les cas (≈ 1 Go chacun) sont effacés à la fin ; les journaux restent.
#
#   lance rtx oxide/medoxide -b ulf/g6-recalage --vers garage:dev-fridge-magnet-imaging/calculs --nom g6-fin -- \
#       'MEDOXIDE_ULF_RECALAGE=<sujet>:<dossier>,… bash scripts/g6_fin.sh'
set -uo pipefail
: "${SORTIE:?}"
trap 'rm -f "$SORTIE"/*.h5' EXIT
cargo build -q --release -p medoxide-ulf --features cuda --example cas_recalage_fin

# comparer <motif des cas de référence> [<suffixe du cas de dispersion>]
comparer() {
  for f in "$SORTIE"/$1; do
    [ -e "$f" ] || continue
    echo "== Rust $(basename "$f") ${2:-}"
    if [ -n "${2:-}" ]; then
      cargo run -q --release -p medoxide-ulf --features cuda --example cas_recalage_fin -- "$f" \
        --dispersion "${f%_cuda.h5}_$2.h5" --dispositif cuda
    else
      cargo run -q --release -p medoxide-ulf --features cuda --example cas_recalage_fin -- "$f" --dispositif cuda
    fi
  done
}
ETAGES=fin DISPOSITIFS=cuda bash scripts/cas_recalage_fin.sh || echo "ÉCHEC fmi fin CUDA"
comparer "*_fin_cuda.h5"
ETAGES=deformation DISPOSITIFS=cpu bash scripts/cas_recalage_fin.sh || echo "ÉCHEC fmi déformation CPU"
comparer "*_deformation_cpu.h5"
ETAGES=fin DISPOSITIFS=cpu bash scripts/cas_recalage_fin.sh || echo "ÉCHEC fmi fin CPU"
comparer "*_fin_cuda.h5" cpu
