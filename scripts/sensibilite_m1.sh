#!/usr/bin/env bash
# M1 de medoxide-ulf (docs/ULF.md), critère 5 : sensibilité de la chaîne de fmi corrigé du miroir à l'écart de Rust,
# mesurée comme pour G4.4 amendé (`sr_coord64.py` : coordonnées de R_p en float64), sur la même étape 1 que `m1.sh`
# (étape 1 de Rust de G5.3, recalage de fmi), contre la sortie de fmi corrigé de `m1.sh` (`fmi_vol/<sujet>.h5`).
#
#   lance rtx oxide/medoxide -b ulf/profil-miroir --vers garage:dev-fridge-magnet-imaging/calculs --nom m1-sensibilite \
#       -- 'MEDOXIDE_ULF_SR=<sujet>:registration_fine.pt,… G5=garage:…/calculs/<calcul g5_chaine> \
#           M1=garage:…/calculs/<calcul m1> bash scripts/sensibilite_m1.sh'
#
# Sorties dans $SORTIE : coord64/<sujet>.h5 (volumes, format de `volumes_sr.py`) et, dans le journal, l'écart relatif
# L2 du volume à fmi corrigé (α = 1 et 0,5) et les écarts aux données.
set -uo pipefail
: "${SORTIE:?}" "${MEDOXIDE_ULF_SR:?}" "${G5:?}" "${M1:?}"
S=$PWD
C=$HOME/Exp/fridge-magnet-imaging
PY=$C/.venv/bin/python
REF=904827d1fe27e73f3c6c66b2231048d09fb4ec85
G=garage:dev-fridge-magnet-imaging/references-p1
W=$SORTIE/fmi_src
trap 'rm -rf "$W" "$SORTIE/etape1_rust" "$SORTIE/p1rust" "$SORTIE/brut" "$SORTIE/m1" "$SORTIE/prior_drunet_1mm_hype.pt"' EXIT

mkdir -p "$W" "$SORTIE/coord64"
git -C "$C" fetch -q origin "$REF"
git -C "$C" archive "$REF" notebooks src | tar -x -C "$W"
bash "$S/scripts/fmi_miroir.sh" "$W" "$C"
for f in "$C"/jungle/francois/26101[39]-*.h5; do ln -sf "$f" "$W/notebooks/francois/"; done
rclone copy $G/prior_drunet_1mm_hype.pt "$SORTIE/"

for paire in ${MEDOXIDE_ULF_SR//,/ }; do
  SUJ=${paire%%:*}
  REC=${paire#*:}
  E=$SORTIE/etape1_rust/$SUJ
  rclone copy "$G5/etape1_rust/$SUJ/" "$E/" --include "*.h5"
  rclone copy "$M1/fmi_vol/$SUJ.h5" "$SORTIE/m1/"
  rm -rf "$SORTIE/p1rust"
  $PY "$S/scripts/etape1_npz.py" "$E" "$SORTIE/p1rust" "$SUJ"
  echo "== $SUJ : fmi corrigé, coordonnées de R_p en float64"
  (
    cd "$W/notebooks/francois/super_resolution"
    export PYTHONPATH=.:..:$W/src
    O=$(MO_SUBJECT=$SUJ $PY -c 'import mo_joint; print(mo_joint.OUT)')
    mkdir -p "$O"
    rclone copy "$G/$SUJ/$REC" "$O/"
    rm -f "$O"/*_p1*
    MO_SUBJECT=$SUJ $PY "$S/scripts/sr_coord64.py" --p1 "$SORTIE/p1rust" --registration "$REC" \
      --prior "$SORTIE/prior_drunet_1mm_hype.pt" --out "$SORTIE/brut" 2>&1 | grep -v "itération"
  ) || echo "ÉCHEC fmi $SUJ"
  $PY "$S/scripts/volumes_sr.py" "$SORTIE/brut/stage2/$SUJ" "$SORTIE/coord64/$SUJ.h5" || echo "ÉCHEC volumes $SUJ"
  echo "== $SUJ : sensibilité (float64 contre fmi corrigé de M1)"
  $PY - "$SORTIE/coord64/$SUJ.h5" "$SORTIE/m1/$SUJ.h5" <<'EOF' || echo "ÉCHEC comparaison $SUJ"
import sys
import h5py
import numpy as np
with h5py.File(sys.argv[1]) as a, h5py.File(sys.argv[2]) as r:
    for k in ("a1", "a0.5"):
        x, y = a[k][()].astype(np.float64), r[k][()].astype(np.float64)
        e = np.linalg.norm(x - y) / np.linalg.norm(y)
        print(f"volume {k} : {e:.3e} (3 × : {3 * e:.3e})")
    for p in ("yz", "xy", "zx"):
        print(f"écart aux données {p} : {a.attrs[f'ecart_{p}']:.4f} (fmi {r.attrs[f'ecart_{p}']:.4f})")
EOF
done
