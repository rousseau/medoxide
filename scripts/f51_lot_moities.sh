#!/usr/bin/env bash
# Reproductibilité entre deux moitiés de piles, dHCP fœtal (docs/ROADMAP.md, § F5.1.4, règles écrites avant la mesure).
#
# Usage : bash scripts/f51_lot_moities.sh preparer code…   machine des données (GPU) : tirage si absent, copies, masques, découpages ;
#                                                          entrées de NiftyMIC vers $ECHANGE
#         bash scripts/f51_lot_moities.sh cpu      code…   machine des données (CPU) : s2s, s2v, SVRTK, NeSVoR
#         bash scripts/f51_lot_moities.sh gsvr     code…   machine des données (GPU) : GSVR
#         bash scripts/f51_lot_moities.sh niftymic code…   machine x86_64 (Docker, CPU) ; volumes vers $ECHANGE, entrées effacées à la fin
#         bash scripts/f51_lot_moities.sh segmenter code…  machine des données (GPU) : volumes de NiftyMIC, placement, BOUNTI ; aucun tableau (tranche d'une étude en cours)
#         bash scripts/f51_lot_moities.sh fin      code…   machine des données (GPU) : volumes de NiftyMIC, BOUNTI, tableaux, purge de $ECHANGE
#
# Variables : PAQUET (dHCP, lecture seule), TRAVAIL (dossier local), ECHANGE (remote rclone, codes seulement, jamais d'identifiant),
#             DECOUPAGES (1 ou 2), PILOTE (1 : aucune comparaison entre outils), PY, MEMOIRE (plafond par partie, conteneurs Docker compris, ex. 40G), ATLAS,
#             PARALLELES (reconstructions CPU à la fois ; le plafond MEMOIRE vaut pour leur total, sauf Docker : par conteneur),
#             SANS_ECHANGE (preparer, 1 : rien n'est copié vers $ECHANGE), OUTILS (partie cpu, défaut « s2s s2v svrtk nesvor »), REESSAYER (1 : refaire aussi les reconstructions notées en échec).
# Une sortie déjà là n'est pas recalculée. Compile medx deux fois (CPU et CUDA) dans la partie `preparer`, une seule fois par étude.
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,18p' "$0" >&2; exit 2; }
partie=$1; shift
for c in "$@"; do [[ $c =~ ^[pe][0-9]{2}$ ]] || { echo "code inattendu : $c" >&2; exit 2; }; done
ICI=$(cd "$(dirname "$0")" && pwd)
T=${TRAVAIL:-$HOME/scratch/e116}
ECHANGE=${ECHANGE:-garage:dev-oxide/e116}
DECOUPAGES=${DECOUPAGES:-2}
PY=${PY:-python3}
MEMOIRE=${MEMOIRE:-}
ATLAS=${ATLAS:-$HOME/Exp/oxide/medoxide/data/atlas/gholipour/STA31.nii.gz}
etape() { echo "== $(date -u +%FT%TZ) $*"; }
moities() { "$PY" -I -W ignore "$ICI/f51_moities.py" "$@"; }
communs=(--travail "$T" --medx "$T/bin/cpu/medx" --medx-gpu "$T/bin/cuda/medx" --atlas "$ATLAS" --decoupages "$DECOUPAGES")
[ "${REESSAYER:-0}" != 1 ] || communs+=(--reessayer)
[ -z "$MEMOIRE" ] || communs+=(--memoire-docker "$MEMOIRE") # Docker échappe au plafond de systemd-run
plafonner() { # un dépassement tue le processus fautif, pas les autres calculs de la machine
  if [ -n "$MEMOIRE" ]; then
    systemd-run --user --scope -q -p MemoryMax="$MEMOIRE" -p MemorySwapMax=0 -p OOMPolicy=continue "$@"
  else
    "$@"
  fi
}

case "$partie" in
  preparer)
    if [ ! -x "$T/bin/cuda/medx" ]; then
      etape "compilation (CPU puis CUDA)"
      mkdir -p "$T/bin/cpu" "$T/bin/cuda"
      cible=${CARGO_TARGET_DIR:-target}
      cargo build --release --locked -p medx
      cp "$cible/release/medx" "$T/bin/cpu/medx"
      # sous Linux aarch64, la liaison avec CUDA exige lld (README)
      if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"; fi
      cargo build --release --locked -p medx --features cuda
      cp "$cible/release/medx" "$T/bin/cuda/medx"
      git rev-parse HEAD > "$T/bin/commit.txt"
    fi
    if [ ! -e "$T/tirage.tsv" ]; then
      etape "inventaire et tirage"
      moities inventaire --paquet "${PAQUET:?dossier du paquet dHCP}" --sortie "$T/seances.tsv"
      moities tirer --seances "$T/seances.tsv" --travail "$T"
    fi
    etape "copies, masques, découpages"
    moities preparer "${communs[@]}" --codes "$@"
    [ "${SANS_ECHANGE:-0}" = 1 ] || for c in "$@"; do
      rclone copy "$T/$c" "$ECHANGE/entrees/$c" --include 'decoupages.tsv' --include 'entrees/pile_*' --include 'entrees/masque_*'
    done
    ;;
  cpu)
    read -ra outils <<< "${OUTILS:-s2s s2v svrtk nesvor}"
    etape "${outils[*]}"
    plafonner "$PY" -I -W ignore "$ICI/f51_moities.py" reconstruire "${communs[@]}" --paralleles "${PARALLELES:-1}" --outils "${outils[@]}" --codes "$@"
    ;;
  gsvr)
    etape "GSVR"
    moities reconstruire "${communs[@]}" --outils gsvr --codes "$@"
    ;;
  niftymic)
    trap 'rm -rf "${T:?}"/[pe][0-9][0-9]/entrees "${T:?}"/[pe][0-9][0-9]/recon/niftymic_*/entree' EXIT # les données restent sur la machine d'origine
    for c in "$@"; do rclone copy "$ECHANGE/entrees/$c" "$T/$c"; done
    etape "NiftyMIC"
    moities reconstruire "${communs[@]}" --paralleles "${PARALLELES:-1}" --outils niftymic --codes "$@"
    for c in "$@"; do
      rclone copy "$T/$c/recon" "$ECHANGE/niftymic/$c/recon" --include 'niftymic_*/{srr.nii.gz,mesure.json,echec.txt,outil.log,niftymic.log}'
    done
    ;;
  segmenter | fin)
    for c in "$@"; do rclone copy "$ECHANGE/niftymic/$c/recon" "$T/$c/recon"; done
    etape "placement et BOUNTI"
    moities segmenter "${communs[@]}" --codes "$@"
    if [ "$partie" = segmenter ]; then etape "fin"; exit 0; fi
    etape "tableaux"
    options=(); nom=evaluation
    if [ "${PILOTE:-0}" = 1 ]; then options+=(--pilote); nom=pilote; fi
    moities agreger "${communs[@]}" --sortie "$T/tableaux-$nom" ${options[@]+"${options[@]}"} --codes "$@"
    for c in "$@"; do rclone purge "$ECHANGE/entrees/$c"; rclone purge "$ECHANGE/niftymic/$c"; done
    ;;
  *) echo "partie inconnue : $partie" >&2; exit 2 ;;
esac
etape "fin"
