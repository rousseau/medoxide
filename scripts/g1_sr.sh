#!/usr/bin/env bash
# G1 de medoxide-ulf (docs/ULF.md), critère 5 : SR de sub000 avec GNL (l ≥ 2, x_max = 105 mm), étape 1 de P1 et recalage
# fin de fmi (`registration_fine.pt` de P1), par `medx ulf --stage1 --registration --gnl`, contre la SR de G0 avec les
# mêmes entrées (calcul 1125-225405-fridge-magnet-imaging-g0-gnl-x105, `sr1mm_…_gnl2x105_a1`).
#
#   lance pgx oxide/medoxide -b ulf/gnl --vers garage:dev-fridge-magnet-imaging/calculs --nom g1-sr -- \
#       'MEDOXIDE_ULF_GNL=<modele.json> bash scripts/g1_sr.sh'
set -euo pipefail
S=$PWD
M=${MEDOXIDE_ULF_GNL:?MEDOXIDE_ULF_GNL non défini}
SUJ=sub000
C=$HOME/Exp/fridge-magnet-imaging
PY=$C/.venv/bin/python
G=garage:dev-fridge-magnet-imaging/references-p1
J1=garage:spinloop/references/1120-093150-fridge-magnet-imaging-p1-etape1/p1/stage1
G0=garage:dev-fridge-magnet-imaging/calculs/1125-225405-fridge-magnet-imaging-g0-gnl-x105/$SUJ
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
  export PATH="$HOME/.local/bin:$PATH"
  export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
cargo build -q --release -p medx --features cuda
X=$(cargo metadata --format-version 1 --no-deps | $PY -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release
T=$(dirname "$SORTIE")/travail
mkdir -p "$T/ismrmrd" "$T/rec"
export MEDOXIDE_ULF_A_PRIORI=$T/a_priori.safetensors
rclone copy $G/prior_drunet_1mm_hype.pt "$T/"
$PY "$S/scripts/drunet_poids.py" "$T/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"
for p in yz xy zx; do for a in reg inv; do
  ln -sf "$(ls "$C"/jungle/francois/26101[39]-*"$SUJ"*ES000_${p}_${a}.h5)" "$T/ismrmrd/${p}_${a}.h5"
done; done
rclone copy "$J1/$SUJ/" "$T/stage1/" --include "*/outputs.npz"
$PY "$S/scripts/etape1_h5.py" "$T/stage1" "$T/etape1"
rclone copy "$G/$SUJ/registration_fine.pt" "$T/rec/"
$PY "$S/scripts/recalage_h5.py" "$T/rec/registration_fine.pt" "$T/rec/recalage.h5"
rclone copy "$G0/" "$T/g0/" --include "sr1mm_*_gnl2x105_a1.nii.gz"
echo "== medx ulf --gnl ($(date -u +%FT%TZ))"
/usr/bin/time -v "$X/medx" ulf "$T/ismrmrd" -o "$SORTIE/$SUJ" --stage1 "$T/etape1" --registration "$T/rec/recalage.h5" \
  --no-deformation --gnl "$M" --gnl-lmin 2 --gnl-xmax 105 --device cuda > "$SORTIE/$SUJ.journal" 2> "$SORTIE/$SUJ.temps" \
  || echo "ÉCHEC medx ulf"
echo "== comparaison ($(date -u +%FT%TZ))"
$PY - "$SORTIE/$SUJ/sr_a1.nii.gz" "$T"/g0/sr1mm_*_gnl2x105_a1.nii.gz <<'PY' | tee "$SORTIE/comparaison.txt"
import sys
import nibabel as nib
import numpy as np
a, b = (nib.load(p).get_fdata() for p in sys.argv[1:3])
print(f"SR avec GNL, α = 1 : écart relatif L2 à G0 {np.linalg.norm(a - b) / np.linalg.norm(b):.3e} ; formes {a.shape} {b.shape}")
PY
grep "ecart_aux_donnees" "$SORTIE/$SUJ/sr.tsv" | tee -a "$SORTIE/comparaison.txt"
rm -rf "$T" "$SORTIE/$SUJ/etape1"
