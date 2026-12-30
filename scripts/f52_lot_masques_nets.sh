#!/usr/bin/env bash
# Tableau d'E102 refait avec masques nettoyés pour NeSVoR et NiftyMIC (docs/ROADMAP.md, § F5.1.3, règles écrites avant la mesure).
#
# Usage : bash scripts/f52_lot_masques_nets.sh entrees  sub-A …   machine des résultats : poses de medoxide au format NiftyMIC vers $ENTREES (copie)
#         bash scripts/f52_lot_masques_nets.sh nesvor   sub-A …   machine des résultats (CPU) : NeSVoR sur chaque repli
#         bash scripts/f52_lot_masques_nets.sh niftymic sub-A …   machine x86_64 (Docker, CPU) : NiftyMIC sur chaque repli, puis aux poses de
#                                                                medoxide ; sorties dans $SORTIE
#         bash scripts/f52_lot_masques_nets.sh fin      sub-A …   machine des résultats (GPU pour BOUNTI) : croisements, Q2, Q3, Q4, comparaison
#
# Variables : DONNEES, MEDX, BIN_CUDA, PY ; ENTREES (remote rclone des poses) ; NIFTYMIC_NET (partie fin : remote rclone ou dossier des sorties
# de la partie niftymic).
#
# Repris sans recalcul : volumes complets sur masques nettoyés (f52_lot_verifications.sh, E114), lignes s2s et s2v (medoxide nettoie toujours ses
# masques) et colonnes « poses de medoxide, reconstruction de NeSVoR » (`medx svr export-poses` écrit des masques déjà nettoyés).
# Tout est écrit dans $BANC/masques-nets ; rien n'est changé dans les dossiers d'E102 et d'E114. Une sortie déjà là n'est pas recalculée.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,18p' "$0" >&2; exit 2; }
partie=$1; shift
ICI=$(cd "$(dirname "$0")" && pwd)
DONNEES=${DONNEES:-$HOME/Exp/oxide/medoxide/data/svr}
B=${BANC:-$DONNEES/banc/f52}
R=$DONNEES/jeu_reel_tru_haste
RES=$DONNEES/results
V=$B/verifications
N=$B/masques-nets
MEDX=${MEDX:-$B/medx}
BIN_CUDA=${BIN_CUDA:-$B/bin-cuda}
PY=${PY:-python3}
etape() { echo "== $(date -u +%FT%TZ) $*"; }
script() { local s=$1; shift; "$PY" -I -W ignore "$ICI/$s" "$@"; }
lier() { # <cible existante> <lien> : ne remplace jamais une sortie déjà là
  [ -e "$1" ] || { echo "absent : $1" >&2; return 1; }
  mkdir -p "$(dirname "$2")"
  [ -e "$2" ] || ln -s "$(realpath "$1")" "$2"
}
arbre() { # sorties reprises, en liens
  local s f x
  for s in "$@"; do
    for f in "$RES/$s"/f52/medoxide_*; do lier "$f" "$N/results/$s/f52/$(basename "$f")"; done
    for x in nesvor_tous_g1 niftymic_passe1 svrtk_passe1 gsvr_passe1; do lier "$V/results/$s/f52/$x" "$N/results/$s/f52/$x"; done
    lier "$V/results/$s/f52/nesvor_tous_g1" "$N/results/$s/nesvor" # chemin lu par f52_matrice.py
    for f in "$B/$s"/colonnes/*__nesvor; do lier "$f" "$N/banc/$s/colonnes/$(basename "$f")"; done
    lier "$V/cases/nettoyes/$s/svrtk__medoxide" "$N/banc/$s/svrtk__medoxide"
    # niftymic : même volume complet sous les deux noms lus par f52_q3q4.py et f52_agregat.py ; sans volume (trop peu de coupes gardées), pas de
    # lien, pour que rien ne soit écrit chez E114
    if [ -e "$V/cases/nettoyes/$s/niftymic__medoxide/volume.nii.gz" ]; then
      for x in niftymic niftymic_campagne; do lier "$V/cases/nettoyes/$s/niftymic__medoxide" "$N/banc/$s/${x}__medoxide"; done
    else
      echo "$s : pas de reconstruction aux poses de NiftyMIC (volume complet)"
    fi
  done
}

case "$partie" in
  entrees)
    : "${ENTREES:?remote rclone des poses}"
    for s in "$@"; do
      rclone copy "$B/$s/colonnes" "$ENTREES/$s/colonnes" --include '*__niftymic/poses/**'
    done
    ;;
  nesvor)
    etape "NeSVoR sur chaque repli, masques nettoyés"
    arbre "$@"
    script f52_campagne.py --racine "$V/jumelle" --resultats "$N/results" --parties nesvor --seulement 'sans[0-9] graine 1$' --medx "$MEDX" --sujets "$@"
    ;;
  niftymic)
    N=${SORTIE:?dossier de sortie}
    script f52_verifications.py masques --racine "$R" --jumelle "$N/jumelle" --sujets "$@"
    etape "NiftyMIC sur chaque repli, masques nettoyés"
    script f52_campagne.py --racine "$N/jumelle" --resultats "$N/results" --parties niftymic-replis --sujets "$@"
    etape "NiftyMIC aux poses de medoxide, masques nettoyés"
    rclone copy "${ENTREES:?remote rclone des poses}" "$N/banc"
    script f52_colonnes.py reconstruire --outil niftymic --racine "$N/jumelle" --resultats "$N/results" --banc "$N/banc" --sujets "$@"
    rm -rf "$N/jumelle/sub-"* # liens vers les stacks : inutiles hors de cette machine
    ;;
  fin)
    rclone copy "${NIFTYMIC_NET:?remote ou dossier des sorties de la partie niftymic}/results" "$N/results"
    rclone copy "$NIFTYMIC_NET/banc" "$N/banc"
    arbre "$@"
    J=$V/jumelle
    etape "1. poses de X, reconstruction de medoxide (volume complet, puis replis)"
    script f52_matrice.py --racine "$J" --resultats "$N/results" --sortie "$N/banc" --sujets "$@" --medx "$MEDX"
    script f52_q3q4.py croiser --racine "$J" --resultats "$N/results" --banc "$N/banc" --sujets "$@" --medx "$MEDX"
    etape "2. Q2, coupes communes : masques nettoyés, puis bruts comme dans E102"
    script f52_agregat.py --racine "$J" --resultats "$N/results" --banc "$N/banc" --sortie "$N/agregat" --sujets "$@"
    script f52_agregat.py --racine "$R" --resultats "$N/results" --banc "$N/banc" --sortie "$N/agregat-masques-bruts" --sujets "$@"
    etape "3. BOUNTI, Q3 et Q4"
    script f52_q3q4.py preparer --racine "$J" --resultats "$N/results" --banc "$N/banc" --paquet "$N/q3q4" --atlas "$B/q3q4/STA31.nii.gz" --sujets "$@"
    script f52_masques_nets.py reprendre --avant "$B/q3q4" --apres "$N/q3q4" --sujets "$@"
    script f52_q3q4.py mesurer --paquet "$N/q3q4" --bin "$BIN_CUDA" --sujets "$@"
    script f52_q3q4.py agreger --paquet "$N/q3q4" --banc "$N/banc" --sortie "$N/q3q4/agregat-reference" --sujets "$@"
    script f52_verifications.py volumes --paquet "$N/q3q4" --sortie "$N/volumes" --sujets "$@"
    etape "4. avant et après"
    script f52_masques_nets.py comparer --avant "$B/q3q4/agregat-reference" --apres "$N/q3q4/agregat-reference" --sortie "$N"
    ;;
  *) echo "partie inconnue : $partie" >&2; exit 2 ;;
esac
etape "fin"
