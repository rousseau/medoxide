#!/usr/bin/env bash
# G6.3 et G6.4 de medoxide-ulf (docs/ULF.md), second déroulé sur la RTX : l'optimisation de fmi n'est pas refaite sur
# CPU (plus d'une journée pour la déformation) ; ses sorties sont celles de la PGX (`registration_fine.pt`,
# `registration_warp.pt`, mêmes entrées), reprises par `cas_recalage_fin.sh` avec REFERENCE=1, qui ne recalcule que
# la perte et le gradient au départ.
# 1. recalage fin : Rust contre fmi CUDA de la RTX (cas `<sujet>_fin_cuda.h5` de G6_GARDE), dispersion de fmi =
#    cas repris (gradient au départ sur CPU, sortie de la PGX) ;
# 2. déformation : Rust contre la sortie de la PGX, gradient au départ de fmi sur CUDA (repli CPU), dispersion du
#    gradient au départ = même cas sur CPU.
#
#   lance rtx oxide/medoxide -b ulf/g6-recalage --vers garage:dev-fridge-magnet-imaging/calculs --nom g6-fin2 -- \
#       'MEDOXIDE_ULF_RECALAGE=<sujet>:<dossier>,… G6_GARDE=<dossier des cas fin_cuda> bash scripts/g6_fin2.sh'
set -uo pipefail
: "${SORTIE:?}" "${G6_GARDE:?}"
# les cas repris sont aussi gardés (liens) dans G6_GARDE, pour rejouer Rust sans refaire fmi
trap 'cp -l "$SORTIE"/*_ref_*.h5 "$G6_GARDE"/ 2>/dev/null; rm -f "$SORTIE"/*.h5' EXIT
cargo build -q --release -p medoxide-ulf --features cuda --example cas_recalage_fin
rust() { cargo run -q --release -p medoxide-ulf --features cuda --example cas_recalage_fin -- "$@" --dispositif cuda; }

REFERENCE=1 ETAGES=fin DISPOSITIFS=cpu bash scripts/cas_recalage_fin.sh || echo "ÉCHEC fmi fin repris, CPU"
for f in "$SORTIE"/*_fin_ref_cpu.h5; do
  [ -e "$f" ] || continue
  s=$(basename "$f" _fin_ref_cpu.h5)
  echo "== Rust $s fin (contre fmi CUDA de la RTX ; dispersion : gradient CPU, sortie de la PGX)"
  rust "$G6_GARDE/${s}_fin_cuda.h5" --dispersion "$f"
done
REFERENCE=1 ETAGES=deformation DISPOSITIFS=cuda bash scripts/cas_recalage_fin.sh || echo "ÉCHEC fmi déformation repris, CUDA"
REFERENCE=1 ETAGES=deformation DISPOSITIFS=cpu bash scripts/cas_recalage_fin.sh || echo "ÉCHEC fmi déformation repris, CPU"
for f in "$SORTIE"/*_deformation_ref_cpu.h5; do
  [ -e "$f" ] || continue
  c="${f%_cpu.h5}_cuda.h5"
  echo "== Rust $(basename "$f" _ref_cpu.h5) déformation (contre la sortie de la PGX)"
  if [ -e "$c" ]; then rust "$c" --dispersion "$f"; else rust "$f"; fi
done
