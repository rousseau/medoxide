#!/usr/bin/env bash
# G1 de medoxide-ulf (docs/ULF.md), critère 6 par plan : paires 3D reg/inv `yzx` des séances fantôme Spinloop du 27/11
# (garage:spinloop/exams/phantom/promri-170-90), étape 1 puis contrôle « two-step » (`ulf_gnl_plan`).
#
#   lance rtx oxide/medoxide -b ulf/gnl --vers garage:dev-fridge-magnet-imaging/calculs --nom g1-plans -- \
#       'MEDOXIDE_ULF_GNL=<modele.json> bash scripts/g1_plans.sh'
set -euo pipefail
M=${MEDOXIDE_ULF_GNL:?MEDOXIDE_ULF_GNL non défini}
B=garage:spinloop/exams/phantom/promri-170-90
PAIRES="T0715:acq-07_a2-read-pos:T0715:acq-08_a2-read-neg
T0753:acq-02_o1-t1w-inter-pos:T0753:acq-03_o1-t1w-inter-neg
T0753:acq-04_o1-t2w-inter-pos:T0753:acq-05_o1-t2w-inter-neg
T0824:acq-02_t1-o1-t2w-pos:T0824:acq-03_t1-o1-t2w-neg
T1143:acq-05_t2wa16:T1217:acq-01_t2wa16-neg"
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
  export PATH="$HOME/.local/bin:$PATH"
  export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
cargo build -q --release -p medoxide-ulf --features cuda --example ulf_gnl_plan
X=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release/examples
D=$(mktemp -d)
trap 'rm -rf "$D"' EXIT
for p in $PAIRES; do
  IFS=: read -r s1 a1 s2 a2 <<< "$p"
  rclone copy "$B/ses-20261127$s1/$a1/raw.h5" "$D/$s1-$a1/"
  rclone copy "$B/ses-20261127$s2/$a2/raw.h5" "$D/$s2-$a2/"
  nom="$s1-${a1#acq-??_}"
  echo "== $nom ($(date -u +%FT%TZ))"
  "$X/ulf_gnl_plan" "$D/$s1-$a1/raw.h5" "$D/$s2-$a2/raw.h5" "$SORTIE/$nom" --gnl "$M" --dispositif cuda \
    > "$SORTIE/$nom.journal" 2>&1 || echo "ÉCHEC $nom"
  tail -6 "$SORTIE/$nom.journal"
done
