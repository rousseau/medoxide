#!/usr/bin/env bash
# Lot « grandes rotations E116 » : cinq s2s du pilote refaits côte à côte avec `--stack-rotation-search` (voir f51_essai_rotations.py).
# Le dossier du pilote n'est que lu. Usage : MEMOIRE=20G bash scripts/f51_essai_rotations.sh
set -euo pipefail
S=$HOME/scratch/e116-rotations
ICI=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$S/bin"
cargo build --release --locked -p medx
cp "${CARGO_TARGET_DIR:-target}/release/medx" "$S/bin/medx"
systemd-run --user --scope -q -p MemoryMax="${MEMOIRE:-20G}" -p MemorySwapMax=0 -p OOMPolicy=continue \
  "${PY:-python3}" -I -W ignore "$ICI/f51_essai_rotations.py" --pilote "$HOME/scratch/e116" --sortie "$S" --medx "$S/bin/medx" \
  --moities p01:1a p01:1b p03:1a p04:1a --temoins p02:1b --paralleles 5
