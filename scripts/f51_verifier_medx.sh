#!/usr/bin/env bash
# Refait les s2s de séances du pilote avec le medx de cette branche, PARALLELES à la fois, et compare poses et volumes octet pour
# octet à ceux du pilote (~/scratch/e116, seulement lu). Usage : PARALLELES=4 MEMOIRE=20G bash scripts/f51_verifier_medx.sh p01 p02
set -euo pipefail
R=$HOME/scratch/e116; V=$HOME/scratch/e116-memoire
ICI=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$V/bin/cpu"
cargo build --release --locked -p medx
cp "${CARGO_TARGET_DIR:-target}/release/medx" "$V/bin/cpu/medx"
for c in "$@"; do
  mkdir -p "$V/$c"
  ln -sfn "$R/$c/entrees" "$V/$c/entrees"
  cp "$R/$c/decoupages.tsv" "$V/$c/"
done
TRAVAIL=$V DECOUPAGES=1 OUTILS=s2s bash "$ICI/f51_lot_moities.sh" cpu "$@"
bilan=0
for c in "$@"; do for m in 1a 1b; do
  d=recon/s2s_$m
  echo "$c $m : avant $(cat "$R/$c/$d/mesure.json") ; après $(cat "$V/$c/$d/mesure.json")"
  for f in volume.nii.gz poses.tsv; do
    if cmp "$R/$c/$d/$f" "$V/$c/$d/$f"; then echo "$c $m $f : identique"; else echo "$c $m $f : DIFFÉRENT"; bilan=1; fi
  done
done; done
exit $bilan
