#!/usr/bin/env bash
# E83, paire mixte de la séance fantôme Spinloop du 27/11 (T0753) : étape 1 seule (`ulf_paire`, f32, CUDA, graine 0),
# T1w pos (acq-02) + T2w neg (acq-05), en `--cout im` et en `--cout lncc` ; plus la référence de même contraste T1w pos +
# T1w neg (acq-02 + acq-03) en LNCC, contre laquelle E83 juge le B0 de la paire mixte (critère (c)).
#
#   lance rtx oxide/medoxide -b ulf/tour-cout --vers garage:dev-fridge-magnet-imaging/calculs --nom e83-mixte -- \
#       'bash scripts/e83_mixte.sh'
#
# Sorties dans $SORTIE : `mixte-im.h5`, `mixte-lncc.h5`, `t1t1-lncc.h5` et leurs journaux.
set -euo pipefail
B=garage:spinloop/exams/phantom/promri-170-90/ses-20261127T0753
D=$(mktemp -d)
trap 'rm -rf "$D"' EXIT
for a in acq-02_o1-t1w-inter-pos acq-03_o1-t1w-inter-neg acq-05_o1-t2w-inter-neg; do
  rclone copy "$B/$a/raw.h5" "$D/$a/"
done
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
  export PATH="$HOME/.local/bin:$PATH"
  export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
cargo build -q --release -p medoxide-ulf --features cuda --example ulf_paire
X=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release/examples
lancer() { # nom reg inv cout
  echo "== $1 ($(date -u +%FT%TZ))"
  "$X/ulf_paire" "$D/$2/raw.h5" "$D/$3/raw.h5" "$SORTIE/$1.h5" --dispositif cuda --graine 0 --cout "$4" \
    > "$SORTIE/$1.journal" 2>&1 || echo "ÉCHEC $1"
  tail -1 "$SORTIE/$1.journal"
}
lancer mixte-im acq-02_o1-t1w-inter-pos acq-05_o1-t2w-inter-neg im
lancer mixte-lncc acq-02_o1-t1w-inter-pos acq-05_o1-t2w-inter-neg lncc
lancer t1t1-lncc acq-02_o1-t1w-inter-pos acq-03_o1-t1w-inter-neg lncc
