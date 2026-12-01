#!/bin/bash
# Étape 1 de l'ULF (`ulf_paire`) sur toutes les paires d'un dossier Garage, pour un calcul lancé par `lance` (voir
# docs/ULF.md, P6) : rapatrie les paires `<nom>.reg.h5` / `<nom>.inv.h5` (format fmi, écrites par exemple par
# `spinloop_recon.ulf_pairs export`) en local, compile `ulf_paire`, puis écrit `<nom>.medoxide-g<graine>.h5` et son
# journal dans $SORTIE pour chaque graine. Les entrées locales sont effacées à la fin.
#
#     lance rtx|pgx oxide/medoxide -b <branche> --vers garage:<bucket>/calculs -- \
#         'bash scripts/ulf_paires.sh garage:<bucket>/<dossier des paires> [cuda|wgpu|cpu] [graines...]'
#
# Options de plus pour `ulf_paire` dans ULF_PAIRE_OPTIONS (par exemple `--champ-joint 32`, le réglage finest32 de P1).
# Sans graine : 0. Sans dispositif : cuda (compilé avec `--features cuda`). RTX 2080 Ti (11 Go), 2026-11-30 : 115 × 115 × 22
# en 80 s, 115 × 115 × 45 en 150 s, 2D en 40 s ; 230 × 115 × 45 (lecture suréchantillonnée) manque de mémoire GPU. PGX
# (GB10), 2026-12-01 : 2D en 87 s (produits matriciels en f64 contre le TF32, docs/ULF.md).
set -euo pipefail
SOURCE=${1:?dossier Garage des paires}
DISPOSITIF=${2:-cuda}
shift $(( $# >= 2 ? 2 : 1 ))
GRAINES=("${@:-0}")
SORTIE=${SORTIE:?SORTIE non défini (lancer par lance)}
ENTREES=$(mktemp -d "${TMPDIR:-/tmp}/ulf-paires-XXXXXX")
trap 'rm -rf "$ENTREES"' EXIT

rclone copy "$SOURCE" "$ENTREES" --include "*.reg.h5" --include "*.inv.h5" --include "*.pair.json"
# Linux aarch64 (PGX) : cmake de ~/.local/bin, liaison CUDA par lld (README)
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
    export PATH="$HOME/.local/bin:$PATH"
    export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
# shellcheck disable=SC2206 # options séparées par des espaces
OPTIONS=(${ULF_PAIRE_OPTIONS:-})
FEATURES=()
[ "$DISPOSITIF" = cuda ] && FEATURES=(--features cuda)
cargo build --release -q -p medoxide-ulf --example ulf_paire "${FEATURES[@]}"
BIN=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/examples/ulf_paire

n=0
for reg in "$ENTREES"/*.reg.h5; do
    nom=$(basename "$reg" .reg.h5)
    inv="$ENTREES/$nom.inv.h5"
    [ -f "$inv" ] || { echo "$nom : pas de $nom.inv.h5, sautée"; continue; }
    for g in "${GRAINES[@]}"; do
        echo "== $nom, graine $g"
        if "$BIN" "$reg" "$inv" "$SORTIE/$nom.medoxide-g$g.h5" --dispositif "$DISPOSITIF" --graine "$g" \
            "${OPTIONS[@]}" \
            > "$SORTIE/$nom.medoxide-g$g.log" 2>&1; then
            tail -1 "$SORTIE/$nom.medoxide-g$g.log"
            n=$((n + 1))
        else
            echo "$nom, graine $g : échec (voir $nom.medoxide-g$g.log)"
        fi
    done
done
echo "$n reconstructions dans $SORTIE"
