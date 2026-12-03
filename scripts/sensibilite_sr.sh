#!/usr/bin/env bash
# Étape 2 de medoxide-ulf (docs/ULF.md) sur la RTX :
# 1. G4.4 amendé : deux exécutions de la référence (p1_etape2.py de fmi @ 904827d) avec les coordonnées de R_p en
#    float64 (sr_coord64.py), par sujet ;
# 2. G2.3 et durée de G4.1 sur CUDA : tests `sr_cas` de medoxide-ulf sur les cas de `cas_sr.sh` (dossier CAS).
#
#   lance rtx oxide/medoxide -b <branche> --vers garage:dev-fridge-magnet-imaging/calculs --nom sr-sensibilite -- \
#       'MEDOXIDE_ULF_SR=<sujet>:registration_fine.pt,<sujet>:registration_warp.pt CAS=<dossier des cas .h5> \
#        bash scripts/sensibilite_sr.sh'
set -euo pipefail
S=$PWD
C=$HOME/Exp/fridge-magnet-imaging
PY=$C/.venv/bin/python
REF=904827d1fe27e73f3c6c66b2231048d09fb4ec85
G=garage:dev-fridge-magnet-imaging/references-p1
J1=garage:spinloop/references/1120-093150-fridge-magnet-imaging-p1-etape1/p1

echo "== mesures Rust sur CUDA (G2.3, durée de G4.1)"
MEDOXIDE_ULF_CUDA=1 MEDOXIDE_ULF_SR_CAS="$CAS" cargo test -q --release -p medoxide-ulf --features cuda --test sr_cas \
  -- --nocapture --test-threads 1 comme_fmi_sur_les_cas_de_p1 g4_gradient_conjugue 2>&1 | grep -vE "^\s*$" || echo "ÉCHEC tests Rust"

W=$SORTIE/fmi
mkdir -p "$W"
git -C "$C" fetch -q origin "$REF"
git -C "$C" archive "$REF" notebooks src | tar -x -C "$W"
cd "$W/notebooks/francois/super_resolution"
export PYTHONPATH=.:..:$W/src
rclone copy $J1/stage1/ "$SORTIE/p1/stage1/" --include "inputs.npz" --include "outputs.npz"
rclone copy $G/prior_drunet_1mm_hype.pt "$SORTIE/"
PRIOR=$SORTIE/prior_drunet_1mm_hype.pt
for f in "$C"/jungle/francois/26101[39]-*.h5; do ln -sf "$f" ..; done

for paire in ${MEDOXIDE_ULF_SR//,/ }; do
  SUJ=${paire%%:*}
  REC=${paire#*:}
  O=$(MO_SUBJECT=$SUJ $PY -c 'import mo_joint; print(mo_joint.OUT)')
  mkdir -p "$O"
  rclone copy "$G/$SUJ/$REC" "$O/"
  for k in 1 2; do
    echo "== $SUJ : référence, coordonnées de R_p en float64, exécution $k"
    rm -f "$O"/*_p1*
    MO_SUBJECT=$SUJ $PY "$S/scripts/sr_coord64.py" --p1 "$SORTIE/p1" --registration "$REC" --prior "$PRIOR" \
      --out "$SORTIE/coord64/$k"
  done
done
rm -rf "$SORTIE/p1" "$PRIOR" "$W"
