#!/usr/bin/env bash
# Durée du DRUNet sur la RTX (docs/ULF.md) : Burn tel quel, avec autotune, avec autotune + fusion, puis PyTorch
# (deepinv, environnement de fmi).
#
#   lance rtx oxide/medoxide -b <branche> --vers garage:dev-fridge-magnet-imaging/calculs --nom mesure-drunet -- \
#       'bash scripts/mesure_drunet.sh'
set -euo pipefail
PY=$HOME/Exp/fridge-magnet-imaging/.venv/bin/python
for f in cuda cuda,autotune cuda,autotune,fusion; do
  echo "== Burn, options $f"
  cargo run -q --release -p medoxide-ulf --features "$f" --example mesure_drunet -- --dispositif cuda \
    || echo "ÉCHEC $f"
done
echo "== PyTorch"
$PY scripts/mesure_drunet.py || echo "ÉCHEC PyTorch"
