#!/usr/bin/env bash
# S1.1 de medoxide-ulf (docs/ULF.md) : `medx ulf` contre `ulf_sr` de main, sur la PGX (CUDA).
#
#   lance pgx oxide/medoxide -b ulf/medx-ulf --vers garage:dev-fridge-magnet-imaging/calculs --nom s11-essai -- \
#       'MEDOXIDE_ULF_S11=<sujet> G5=garage:…/calculs/<calcul g5_chaine> bash scripts/s11_essai.sh'
#
# 1. B : `medx ulf --stage1 <étape 1 de G5.3> --no-deformation` (seul sur le GPU, chronométré) ;
# 2. A1, A2 : `ulf_sr <dossier> calcul … --etape1 … --sans-deformation` de main (REF_MAIN), en même temps ;
# 3. C : `medx ulf` de bout en bout (étape 1 calculée, graine 0, sans déformation), seul, chronométré.
# Critère (a) : B contre A1, dispersion A2 contre A1 (scripts/compare_s11.py) ; C et A1 contre G6.5 rapportés.
# MEDOXIDE_ULF_S11 : identifiant du sujet (hors dépôt). G65 : calcul de G6.5 (défaut ci-dessous).
set -euo pipefail
S=$PWD
SUJ=${MEDOXIDE_ULF_S11:?MEDOXIDE_ULF_S11 non défini}
REF_MAIN=${REF_MAIN:-a97c0cd}
G65=${G65:-garage:dev-fridge-magnet-imaging/calculs/1202-110934-medoxide-g6-chaine}
C=$HOME/Exp/fridge-magnet-imaging
PY=$C/.venv/bin/python
G=garage:dev-fridge-magnet-imaging/references-p1
TRAVAIL=$(dirname "$SORTIE")/travail
mkdir -p "$TRAVAIL"
if [ "$(uname -s)-$(uname -m)" = Linux-aarch64 ]; then
  export PATH="$HOME/.local/bin:$PATH"
  export RUSTFLAGS="${RUSTFLAGS:--C link-arg=-fuse-ld=lld}"
fi
X=$(cargo metadata --format-version 1 --no-deps | $PY -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release

# ulf_sr de main, dans un worktree à part ; binaire mis de côté (même dossier cible que la branche)
git worktree add --detach "$TRAVAIL/main" "$REF_MAIN"
(cd "$TRAVAIL/main" && cargo build -q --release -p medoxide-ulf --features cuda --example ulf_sr)
cp "$X/examples/ulf_sr" "$TRAVAIL/ulf_sr_main"
git worktree remove --force "$TRAVAIL/main"
cargo build -q --release -p medx --features cuda
cp "$X/medx" "$TRAVAIL/medx"

export MEDOXIDE_ULF_A_PRIORI=$TRAVAIL/a_priori.safetensors
rclone copy $G/prior_drunet_1mm_hype.pt "$TRAVAIL/"
$PY "$S/scripts/drunet_poids.py" "$TRAVAIL/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"
I=$TRAVAIL/ismrmrd
mkdir -p "$I"
for p in yz xy zx; do for a in reg inv; do
  ln -sf "$(ls "$C"/jungle/francois/26101[39]-*"$SUJ"*ES000_${p}_${a}.h5)" "$I/${p}_${a}.h5"
done; done
rclone copy "$G5/etape1_rust/$SUJ/" "$TRAVAIL/etape1/" --include "*.h5"
rclone copy "$G65/ulf_sr/$SUJ/" "$TRAVAIL/g65/"

O=$SORTIE/$SUJ
mkdir -p "$O"
echo "== B : medx ulf --stage1 ($(date -u +%FT%TZ))"
/usr/bin/time -v "$TRAVAIL/medx" ulf "$I" -o "$O/B" --stage1 "$TRAVAIL/etape1" --no-deformation --device cuda \
  > "$O/B.journal" 2> "$O/B.temps" || echo "ÉCHEC B"
echo "== A1, A2 : ulf_sr de $REF_MAIN ($(date -u +%FT%TZ))"
for r in A1 A2; do
  mkdir -p "$O/$r"
  "$TRAVAIL/ulf_sr_main" "$I" calcul "$O/$r" --etape1 "$TRAVAIL/etape1" --dispositif cuda --sans-deformation \
    > "$O/$r.journal" 2>&1 &
done
wait
echo "== C : medx ulf de bout en bout ($(date -u +%FT%TZ))"
/usr/bin/time -v "$TRAVAIL/medx" ulf "$I" -o "$O/C" --no-deformation --device cuda \
  > "$O/C.journal" 2> "$O/C.temps" || echo "ÉCHEC C"
echo "== fin ($(date -u +%FT%TZ))"
rm -rf "$O/C/etape1" "$O/B/etape1"   # copies de l'étape 1 (B) ou recalculables (C) : gardées hors de Garage
$PY "$S/scripts/compare_s11.py" "$O" "$TRAVAIL/g65" | tee "$O/comparaison.txt" || echo "ÉCHEC comparaison"
rm -rf "$TRAVAIL"
