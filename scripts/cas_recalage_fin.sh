#!/usr/bin/env bash
# Recalage fin (G6.3) et déformation de lecture (G6.4) de medoxide-ulf (docs/ULF.md) : cas de test de fmi @ 904827d
# (`cas_recalage_fin.py`), sur CUDA puis sur CPU (dispersion de fmi, règle des seuils de G6), par sujet, sur la RTX.
#
#   lance rtx oxide/medoxide -b ulf/g6-recalage --vers garage:dev-fridge-magnet-imaging/calculs --nom g6-fin -- \
#       'MEDOXIDE_ULF_RECALAGE=<sujet>:<dossier>,… ETAGES="fin deformation" DISPOSITIFS="cuda cpu" \
#        bash scripts/cas_recalage_fin.sh'
#
# MEDOXIDE_ULF_RECALAGE : <sujet>:<dossier des sorties de fmi sous results-pgx/super_resolution/> (identifiants hors
# dépôt). ETAGES : fin, deformation (deformation : sujets dont la référence a une déformation). Sorties dans $SORTIE :
# <sujet>_<étage>_<dispositif>.h5. REFERENCE=1 : sorties de fmi reprises de Garage (`registration_fine.pt`,
# `registration_warp.pt` de la PGX) au lieu d'optimiser (`cas_recalage_fin.py --reference`) ; fichiers
# <sujet>_<étage>_ref_<dispositif>.h5. FMI_MIROIR=1 : fmi corrigé du miroir de inv (M1, `fmi_miroir.sh`).
set -euo pipefail
S=$PWD
C=$HOME/Exp/fridge-magnet-imaging
PY=$C/.venv/bin/python
REF=904827d1fe27e73f3c6c66b2231048d09fb4ec85
G=garage:dev-fridge-magnet-imaging/results-pgx/super_resolution

W=${SORTIE:?}/fmi
mkdir -p "$W"
trap 'rm -rf "$W"' EXIT
git -C "$C" fetch -q origin "$REF"
git -C "$C" archive "$REF" notebooks src | tar -x -C "$W"
[ -n "${FMI_MIROIR:-}" ] && bash "$S/scripts/fmi_miroir.sh" "$W" "$C"
cd "$W/notebooks/francois/super_resolution"
export PYTHONPATH=.:..:$W/src
for f in "$C"/jungle/francois/26101[39]-*.h5; do ln -sf "$f" ..; done

for paire in ${MEDOXIDE_ULF_RECALAGE//,/ }; do
  SUJ=${paire%%:*}
  DOS=${paire#*:}
  O=$(MO_SUBJECT=$SUJ $PY -c 'import mo_joint; print(mo_joint.OUT)')
  for p in yz xy zx; do
    rclone copy "$G/$DOS/$p/cache/" "$O/$p/cache/" --include joint_none.pt --include inr_none.pt
  done
  rclone copy "$G/$DOS/" "$O/" --include "registration_kappa.pt" --include "registration_fine.pt" --include "registration_warp.pt" \
    --include "sr1mm_yz+xy+zx_k_f320i_p_a1.nii.gz" --include "sr1mm_yz+xy+zx_kr_f320i_p_w0.1_l0.05_a1.nii.gz"
  for e in ${ETAGES:-fin}; do
    if [ "$e" = deformation ] && [ ! -e "$O/sr1mm_yz+xy+zx_kr_f320i_p_w0.1_l0.05_a1.nii.gz" ]; then
      echo "== $SUJ : pas de SR de départ pour la déformation (référence sans déformation), étage sauté"
      continue
    fi
    for d in ${DISPOSITIFS:-cuda cpu}; do
      if [ -n "${REFERENCE:-}" ]; then
        [ $e = fin ] && R=registration_fine.pt || R=registration_warp.pt
        echo "== $SUJ : $e, $d, sortie de fmi reprise de $R"
        MO_SUBJECT=$SUJ $PY "$S/scripts/cas_recalage_fin.py" --etage $e --dispositif $d --reference $R \
          --sortie "$SORTIE/${SUJ}_${e}_ref_$d.h5"
      else
        echo "== $SUJ : $e, $d"
        MO_SUBJECT=$SUJ $PY "$S/scripts/cas_recalage_fin.py" --etage $e --dispositif $d \
          --sortie "$SORTIE/${SUJ}_${e}_$d.h5"
      fi
    done
  done
done
rm -rf "$W"
