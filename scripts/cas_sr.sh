#!/usr/bin/env bash
# Étape 2 de medoxide-ulf (docs/ULF.md, critères G2 à G4) : cas de test (cas_sr.py) et enveloppes de la référence
# (G4.3 : deux exécutions sans a priori ; G4.4 : trois exécutions avec a priori), par sujet, sur la RTX.
# Référence : fmi @ 904827d (p1_etape2.py → mo_sr1mm.py), étape 1 de P1, a priori DRUNet affiné de P1.
#
#   lance rtx oxide/medoxide -b ulf/etape2-conception --vers garage:dev-fridge-magnet-imaging/calculs --nom sr-cas -- \
#       'MEDOXIDE_ULF_SR=<sujet>:registration_fine.pt,<sujet>:registration_warp.pt bash scripts/cas_sr.sh'
#
# FMI_MIROIR=1 : fmi corrigé du miroir de inv (M1, `fmi_miroir.sh`). N_AVEC, N_SANS : nombre d'exécutions de la
# référence avec et sans a priori (3 et 2 par défaut ; 0 : aucune).
# MEDOXIDE_ULF_SR : <sujet>:<recalage> séparés par des virgules (identifiants hors dépôt). Sorties dans $SORTIE :
# cas/<sujet>.h5, enveloppe/{avec,sans}_a_priori/<k>/stage2/<sujet>/ (volumes, tableau et provenance de p1_etape2.py).
set -euo pipefail
S=$PWD                                 # medoxide de ce commit
C=$HOME/Exp/fridge-magnet-imaging      # clone de fmi de la machine : .h5 bruts et environnement Python
PY=$C/.venv/bin/python
REF=904827d1fe27e73f3c6c66b2231048d09fb4ec85  # branche p4/b0-base-lisse supprimée depuis : récupéré par SHA
G=garage:dev-fridge-magnet-imaging/references-p1
J1=garage:spinloop/references/1120-093150-fridge-magnet-imaging-p1-etape1/p1

# fmi de la référence, extrait sans toucher au clone (fetch du seul commit, sans branche)
W=$SORTIE/fmi
mkdir -p "$W"
git -C "$C" fetch -q origin "$REF"
git -C "$C" archive "$REF" notebooks src | tar -x -C "$W"
[ -n "${FMI_MIROIR:-}" ] && bash "$S/scripts/fmi_miroir.sh" "$W" "$C"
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
  echo "== $SUJ : cas de test"
  MO_SUBJECT=$SUJ $PY "$S/scripts/cas_sr.py" --p1 "$SORTIE/p1" --recalage "$O/$REC" --a-priori "$PRIOR" \
    --sortie "$SORTIE/cas/$SUJ.h5"
  for k in $(seq 1 "${N_AVEC:-3}"); do
    echo "== $SUJ : référence avec a priori, exécution $k"
    rm -f "$O"/*_p1*
    MO_SUBJECT=$SUJ $PY p1_etape2.py --p1 "$SORTIE/p1" --registration "$REC" --prior "$PRIOR" \
      --out "$SORTIE/enveloppe/avec_a_priori/$k"
  done
  for k in $(seq 1 "${N_SANS:-2}"); do
    echo "== $SUJ : référence sans a priori, exécution $k"
    rm -f "$O"/*_p1*
    MO_SUBJECT=$SUJ $PY p1_etape2.py --p1 "$SORTIE/p1" --registration "$REC" --prior "$PRIOR" \
      --out "$SORTIE/enveloppe/sans_a_priori/$k" --no-prior
  done
done
rm -rf "$SORTIE/p1" "$PRIOR" "$W"
