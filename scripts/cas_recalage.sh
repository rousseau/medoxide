#!/usr/bin/env bash
# Recalage des plans de medoxide-ulf (docs/ULF.md, G6.1 et G6.2) : cas de test de fmi @ 904827d (`cas_recalage.py`),
# sur CPU puis sur CUDA, pour mesurer la dispersion de fmi lui-même (règle des seuils de G6), par sujet, sur la RTX.
#
#   lance rtx oxide/medoxide -b ulf/g6-recalage --vers garage:dev-fridge-magnet-imaging/calculs --nom g6-cas -- \
#       'MEDOXIDE_ULF_RECALAGE=<sujet>:<dossier>,… bash scripts/cas_recalage.sh'
#
# MEDOXIDE_ULF_RECALAGE : <sujet>:<dossier des sorties de mo_joint sous results-pgx/super_resolution/> séparés par des
# virgules (identifiants hors dépôt). Sorties dans $SORTIE : <sujet>_cpu.h5, <sujet>_cuda.h5.
set -euo pipefail
S=$PWD                                 # medoxide de ce commit
C=$HOME/Exp/fridge-magnet-imaging      # clone de fmi de la machine : environnement Python
PY=$C/.venv/bin/python
REF=904827d1fe27e73f3c6c66b2231048d09fb4ec85
G=garage:dev-fridge-magnet-imaging/results-pgx/super_resolution

W=$SORTIE/fmi
mkdir -p "$W"
git -C "$C" fetch -q origin "$REF"
git -C "$C" archive "$REF" notebooks src | tar -x -C "$W"
cd "$W/notebooks/francois/super_resolution"
export PYTHONPATH=.:..:$W/src

for paire in ${MEDOXIDE_ULF_RECALAGE//,/ }; do
  SUJ=${paire%%:*}
  DOS=${paire#*:}
  O=$(MO_SUBJECT=$SUJ $PY -c 'import mo_joint; print(mo_joint.OUT)')
  for p in yz xy zx; do
    rclone copy "$G/$DOS/$p/cache/joint_none.pt" "$O/$p/cache/"
  done
  for d in cpu cuda; do
    echo "== $SUJ : $d"
    MO_SUBJECT=$SUJ $PY "$S/scripts/cas_recalage.py" --dispositif $d --sortie "$SORTIE/${SUJ}_$d.h5"
  done
done
rm -rf "$W"
