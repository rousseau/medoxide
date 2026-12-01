#!/usr/bin/env bash
# Profil du DRUNet par couche sur la RTX (docs/ULF.md) : Burn tel quel et avec autotune (exemple `profil_drunet`),
# puis la convolution 3 × 3 de chaque niveau dans PyTorch.
#
#   lance rtx oxide/medoxide -b <branche> --vers garage:dev-fridge-magnet-imaging/calculs --nom profil-drunet -- \
#       'bash scripts/profil_drunet.sh'
set -euo pipefail
PY=$HOME/Exp/fridge-magnet-imaging/.venv/bin/python
for f in cuda cuda,autotune; do
  echo "== Burn, options $f"
  cargo run -q --release -p medoxide-ulf --features "$f" --example profil_drunet -- --dispositif cuda \
    || echo "ÉCHEC $f"
done
echo "== PyTorch"
$PY scripts/profil_drunet.py || echo "ÉCHEC PyTorch"
