#!/usr/bin/env bash
# DRUNet en im2col (docs/ULF.md, profil du DRUNet) sur la RTX : G4.4 / G5.3 repris sur les entrées d'un calcul
# `g5_chaine.sh` déjà fait (étape 1 de Rust, recalage, volumes de fmi), puis durée du DRUNet (`mesure_drunet`).
#
#   lance rtx oxide/medoxide -b <branche> --vers garage:dev-fridge-magnet-imaging/calculs --nom g5-im2col -- \
#       'G5=<dossier sortie du calcul g5_chaine> MEDOXIDE_ULF_SR=<sujet>:<seuil G4.4>,<sujet>:<seuil> bash scripts/g5_im2col.sh'
set -euo pipefail
S=$PWD
C=$HOME/Exp/fridge-magnet-imaging
PY=$C/.venv/bin/python
G=garage:dev-fridge-magnet-imaging/references-p1
X=$(cargo metadata --format-version 1 --no-deps | $PY -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release/examples
export MEDOXIDE_ULF_A_PRIORI=$SORTIE/a_priori.safetensors

cargo build -q --release -p medoxide-ulf --features cuda --example ulf_sr --example mesure_drunet
rclone copy $G/prior_drunet_1mm_hype.pt "$SORTIE/"
$PY "$S/scripts/drunet_poids.py" "$SORTIE/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"

for paire in ${MEDOXIDE_ULF_SR//,/ }; do
  SUJ=${paire%%:*}
  SEUIL=${paire#*:}
  I=$SORTIE/ismrmrd/$SUJ
  mkdir -p "$I" "$SORTIE/ulf_sr/$SUJ"
  for p in yz xy zx; do for a in reg inv; do
    ln -sf "$(ls "$C"/jungle/francois/26101[39]-*"$SUJ"*ES000_${p}_${a}.h5)" "$I/${p}_${a}.h5"
  done; done
  echo "== $SUJ : ulf_sr sur l'étape 1 de Rust (DRUNet en im2col)"
  "$X/ulf_sr" "$I" "$G5/recalage/$SUJ.h5" "$SORTIE/ulf_sr/$SUJ" --etape1 "$G5/etape1_rust/$SUJ" --dispositif cuda 2>&1 \
    | tee "$SORTIE/ulf_sr/$SUJ/journal.txt" | grep -E "itération|total" || echo "ÉCHEC ulf_sr $SUJ"
  echo "== $SUJ : comparaison à fmi"
  $PY "$S/scripts/compare_g5.py" "$SORTIE/ulf_sr/$SUJ" "$G5/fmi_rust/$SUJ.h5" --seuil "$SEUIL" || true
done

echo "== durée du DRUNet"
"$X/mesure_drunet" --dispositif cuda || echo "ÉCHEC mesure"
rm -rf "$SORTIE/ismrmrd" "$SORTIE/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"
