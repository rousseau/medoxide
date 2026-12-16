#!/usr/bin/env bash
# Critère 4 de « Information mutuelle dans medoxide » (docs/ULF.md) : étape 1 de bout en bout (`ulf_paire`, f32, CUDA)
# sur quatre plans (sub000 et subB, yz et xy), 5 graines, `--cout lncc` puis `--cout im`. Sorties :
# `$SORTIE/<plan>/<cout>/s<g>.h5` et `.journal` ; jugées par `scripts/compare_im_e83.py` contre fmi `im/robustesse`.
#
#   lance rtx oxide/medoxide -b ulf/info-mutuelle --vers garage:dev-fridge-magnet-imaging/calculs --nom im-e83 -- \
#       'bash scripts/e83_im.sh [<dossier des fichiers 26101[39]-*>]'
#
# Fichiers : ceux de fmi `im/robustesse` (`paires.py`), dans `jungle/francois` du clone de fridge-magnet-imaging.
set -euo pipefail
F=${1:-}
for d in "$F" "$HOME/fridge-magnet-imaging/jungle/francois" "$HOME/Exp/fridge-magnet-imaging/jungle/francois"; do
  if [ -n "$d" ] && compgen -G "$d/26101[39]-*_ES000_*_reg.h5" > /dev/null; then F=$d; break; fi
done
compgen -G "$F/26101[39]-*_ES000_*_reg.h5" > /dev/null || { echo "fichiers 26101[39]-* introuvables" >&2; exit 1; }
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
  export PATH="$HOME/.local/bin:$PATH"
  export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
cargo build -q --release -p medoxide-ulf --features cuda --example ulf_paire
X=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release/examples
declare -A SUJET=([sub000]=sub000 [subB]=sub002)
for p in sub000-yz sub000-xy subB-yz subB-xy; do
  s=${p%-*} plan=${p#*-}
  reg=$(ls "$F"/26101[39]-*"${SUJET[$s]}"*_ES000_"${plan}"_reg.h5 | head -1)
  inv=$(ls "$F"/26101[39]-*"${SUJET[$s]}"*_ES000_"${plan}"_inv.h5 | head -1)
  for c in lncc im; do
    mkdir -p "$SORTIE/$p/$c"
    for g in 0 1 2 3 4; do
      echo "== $p $c graine $g ($(date -u +%FT%TZ))"
      "$X/ulf_paire" "$reg" "$inv" "$SORTIE/$p/$c/s$g.h5" --dispositif cuda --graine "$g" --cout "$c" \
        > "$SORTIE/$p/$c/s$g.journal" 2>&1 || echo "ÉCHEC $p $c $g"
      tail -1 "$SORTIE/$p/$c/s$g.journal"
    done
  done
done
