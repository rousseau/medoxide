#!/usr/bin/env bash
# Lot des trois vérifications de F5.1.2 (docs/ROADMAP.md) : épaisseur de coupe, équité des masques, volume segmenté (f52_verifications.py).
#
# Usage : bash scripts/f52_lot_verifications.sh principal sub-A sub-B …   machine des résultats de la matrice (CPU, et GPU pour GSVR)
#         bash scripts/f52_lot_verifications.sh niftymic  sub-A sub-B …   machine x86_64 (Docker, CPU) ; sorties dans $SORTIE/results
#         bash scripts/f52_lot_verifications.sh fin       sub-A sub-B …   machine des résultats, après rapatriement de NIFTYMIC_NET
#
# Variables : DONNEES, MEDX, PY ; JSON_REMOTE (remote rclone du dossier BIDS dont lire les *_T2w.json, facultatif) ;
#             NIFTYMIC_NET (partie fin : remote rclone ou dossier du `results` de la partie niftymic).
# Reprise sans perte : une sortie déjà là n'est pas recalculée. Rien n'est écrit dans les dossiers de la matrice E102.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,11p' "$0" >&2; exit 2; }
partie=$1; shift
ICI=$(cd "$(dirname "$0")" && pwd)
DONNEES=${DONNEES:-$HOME/Exp/oxide/medoxide/data/svr}
B=$DONNEES/banc/f52
R=$DONNEES/jeu_reel_tru_haste
V=${VERIF:-$B/verifications}
MEDX=${MEDX:-$B/medx}
PY=${PY:-python3}
etape() { echo "== $(date -u +%FT%TZ) $*"; }
verif() { "$PY" -I -W ignore "$ICI/f52_verifications.py" "$@"; }
equite() {
  verif equite --racine "$R" --resultats "$DONNEES/results" --jumelle "$V/jumelle" --resultats-net "$V/results" --sortie "$V" \
    --medx "$MEDX" --sujets "$@"
}
relancer() { # <dossier des résultats> <parties séparées par des espaces> sujets…
  local res=$1 parties=$2; shift 2
  [ $# -ge 1 ] || { echo "aucun masque à îlots : rien à relancer"; return 0; }
  # shellcheck disable=SC2086
  "$PY" -I -W ignore "$ICI/f52_campagne.py" --racine "$V/jumelle" --resultats "$res" --parties $parties \
    --seulement '(passe1|tous graine 1)$' --medx "$MEDX" --sujets "$@"
}

case "$partie" in
  principal)
    mkdir -p "$V"
    if [ -n "${JSON_REMOTE:-}" ]; then
      etape "1. épaisseur de coupe (JSON seulement, aucune image)"
      json=$(mktemp -d); trap 'rm -rf "$json"' EXIT
      rclone copy "$JSON_REMOTE" "$json" --include '*_T2w.json'
      verif epaisseur --racine "$json" --sortie "$V"
    fi
    etape "2. volume segmenté (segmentations de la matrice, déjà écrites)"
    verif volumes --paquet "$B/q3q4" --sortie "$V" --sujets "$@"
    etape "3. masques nettoyés"
    changes=$(verif masques --racine "$R" --jumelle "$V/jumelle" --sujets "$@")
    etape "4. SVRTK, NeSVoR et GSVR sur masques nettoyés : ${changes:-aucun sujet}"
    # shellcheck disable=SC2086
    relancer "$V/results" "svrtk-det nesvor gsvr" $changes
    etape "5. équité (sans NiftyMIC, relancé à part)"
    equite "$@"
    ;;
  niftymic)
    V=${SORTIE:?dossier de sortie}
    changes=$(verif masques --racine "$R" --jumelle "$V/jumelle" --sujets "$@")
    etape "NiftyMIC sur masques nettoyés : ${changes:-aucun sujet}"
    # shellcheck disable=SC2086
    relancer "$V/results" niftymic-det $changes
    rm -rf "$V/jumelle/sub-"* # liens vers les stacks : inutiles hors de cette machine
    ;;
  fin)
    rclone copy "${NIFTYMIC_NET:?remote ou dossier du results de la partie niftymic}" "$V/results"
    equite "$@"
    ;;
  *) echo "partie inconnue : $partie" >&2; exit 2 ;;
esac
etape "fin"
