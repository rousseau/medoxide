#!/usr/bin/env bash
# G6.5 de medoxide-ulf (docs/ULF.md), sur la RTX : `ulf_sr … calcul` (recalage calculé par `recalage::recaler`) depuis
# l'étape 1 de Rust de G5.3, contre la SR de G5.3 (même étape 1, recalage de fmi) ; écarts rapportés sans seuil.
#
#   lance rtx oxide/medoxide -b ulf/g6-recalage --vers garage:dev-fridge-magnet-imaging/calculs --nom g6-chaine -- \
#       'MEDOXIDE_ULF_G6=<sujet>:fin,<sujet>:deformation G5=garage:…/calculs/<calcul g5_chaine> bash scripts/g6_chaine.sh'
#
# MEDOXIDE_ULF_G6 : <sujet>:<fin|deformation> (dernier étage de la référence ; identifiants hors dépôt).
set -euo pipefail
S=$PWD
C=$HOME/Exp/fridge-magnet-imaging
PY=$C/.venv/bin/python
G=garage:dev-fridge-magnet-imaging/references-p1
X=$(cargo metadata --format-version 1 --no-deps | $PY -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release/examples
export MEDOXIDE_ULF_A_PRIORI=$SORTIE/a_priori.safetensors
cargo build -q --release -p medoxide-ulf --features cuda --example ulf_sr
rclone copy $G/prior_drunet_1mm_hype.pt "$SORTIE/"
$PY "$S/scripts/drunet_poids.py" "$SORTIE/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"

for paire in ${MEDOXIDE_ULF_G6//,/ }; do
  SUJ=${paire%%:*}
  ETAGE=${paire#*:}
  I=$SORTIE/ismrmrd/$SUJ
  mkdir -p "$I"
  for p in yz xy zx; do for a in reg inv; do
    ln -sf "$(ls "$C"/jungle/francois/26101[39]-*"$SUJ"*ES000_${p}_${a}.h5)" "$I/${p}_${a}.h5"
  done; done
  rclone copy "$G5/etape1_rust/$SUJ/" "$SORTIE/etape1/$SUJ/" --include "*.h5"
  rclone copy "$G5/ulf_sr/$SUJ/" "$SORTIE/g5/$SUJ/"
  rclone copy "$G5/recalage/$SUJ.h5" "$SORTIE/recalage_fmi/"
  OPT=""
  [ "$ETAGE" = fin ] && OPT=--sans-deformation
  echo "== $SUJ : ulf_sr calcul ($ETAGE)"
  mkdir -p "$SORTIE/ulf_sr/$SUJ"
  "$X/ulf_sr" "$I" calcul "$SORTIE/ulf_sr/$SUJ" --etape1 "$SORTIE/etape1/$SUJ" --dispositif cuda $OPT 2>&1 \
    | tee "$SORTIE/ulf_sr/$SUJ/journal.txt" | grep -v "SR, itération" || echo "ÉCHEC ulf_sr $SUJ"
  $PY "$S/scripts/compare_g6.py" "$SORTIE/ulf_sr/$SUJ" "$SORTIE/g5/$SUJ" "$SORTIE/recalage_fmi/$SUJ.h5" \
    | tee "$SORTIE/ulf_sr/$SUJ/comparaison.txt" || echo "ÉCHEC comparaison $SUJ"
done
rm -rf "$SORTIE/ismrmrd" "$SORTIE/etape1" "$SORTIE/g5" "$SORTIE/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"
