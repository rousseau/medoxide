#!/usr/bin/env bash
# Lot GSVR de la matrice croisée F5.2.1 (E103, décision du 21 décembre 2026 : GSVR inclus dans la matrice), en un seul calcul GPU :
#   1. GSVR sur tous les stacks (deux passes : déterminisme) et sur chaque repli (f52_campagne.py --parties gsvr) ;
#   2. colonnes « poses de medoxide (s2s graine 1, s2v), reconstruction de GSVR », tous stacks et replis (f52_colonnes.py) ;
#   3. ligne GSVR × reconstruction de medoxide, volume complet (f52_matrice.py, réécrit matrice.tsv) et replis (f52_q3q4.py croiser) ;
#   4. segmentation BOUNTI des nouveaux volumes et Q3/Q4 (f52_q3q4.py preparer, mesurer, agreger ; protocole par la référence) ;
#   5. agrégat Q2, déterminisme et netteté (f52_agregat.py).
# Les sorties déjà là ne sont pas recalculées ; tableaux agrégés antérieurs copiés dans <banc>/avant-gsvr-<date>/ avant réécriture.
#
# Usage : bash scripts/f52_lot_gsvr.sh sub-A sub-B …   (variables : DONNEES, MEDX, BIN_CUDA, PY)
set -euo pipefail
[ $# -ge 1 ] || { echo "usage : $0 sujet…" >&2; exit 2; }
ICI=$(cd "$(dirname "$0")" && pwd)
DONNEES=${DONNEES:-$HOME/Exp/oxide/medoxide/data/svr}
R=$DONNEES/jeu_reel_tru_haste
RES=$DONNEES/results
B=$DONNEES/banc/f52
MEDX=${MEDX:-$B/medx}
BIN_CUDA=${BIN_CUDA:-$B/bin-cuda}
PY=${PY:-python3}
etape() { echo "== $(date -u +%FT%TZ) $*"; }

sauve=$B/avant-gsvr-$(date -u +%Y%m%d-%H%M%S)
mkdir -p "$sauve"
cp -a "$B/matrice.tsv" "$B/agregat" "$B/q3q4/agregat-reference" "$sauve/" 2>/dev/null || true
for s in "$@"; do [ -f "$B/q3q4/$s/q4.tsv" ] && mkdir -p "$sauve/q3q4/$s" && cp -a "$B/q3q4/$s/q4.tsv" "$B/q3q4/$s/reproductibilite.tsv" "$sauve/q3q4/$s/" 2>/dev/null || true; done

etape "1. GSVR, tous stacks et replis"
$PY -I -W ignore "$ICI/f52_campagne.py" --racine "$R" --resultats "$RES" --sujets "$@" --parties gsvr --medx "$MEDX"
etape "2. colonnes poses medoxide × GSVR"
$PY -I -W ignore "$ICI/f52_colonnes.py" reconstruire --outil gsvr --racine "$R" --resultats "$RES" --banc "$B" --sujets "$@"
etape "3a. matrice (ligne GSVR × medoxide, Q2, netteté)"
$PY -I -W ignore "$ICI/f52_matrice.py" --racine "$R" --resultats "$RES" --sortie "$B" --sujets "$@" --medx "$MEDX"
etape "3b. replis GSVR × medoxide"
$PY -I -W ignore "$ICI/f52_q3q4.py" croiser --racine "$R" --resultats "$RES" --banc "$B" --sujets "$@" --medx "$MEDX"
etape "4. BOUNTI, Q3 et Q4"
$PY -I -W ignore "$ICI/f52_q3q4.py" preparer --racine "$R" --resultats "$RES" --banc "$B" --paquet "$B/q3q4" \
  --atlas "$DONNEES/../atlas/gholipour/STA31.nii.gz" --sujets "$@"
$PY -I -W ignore "$ICI/f52_q3q4.py" mesurer --paquet "$B/q3q4" --bin "$BIN_CUDA" --sujets "$@"
$PY -I -W ignore "$ICI/f52_q3q4.py" agreger --paquet "$B/q3q4" --banc "$B" --sortie "$B/q3q4/agregat-reference" --sujets "$@"
etape "5. agrégat Q2"
$PY -I -W ignore "$ICI/f52_agregat.py" --racine "$R" --resultats "$RES" --banc "$B" --sortie "$B/agregat" --sujets "$@"
etape "fin"
