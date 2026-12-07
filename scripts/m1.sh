#!/usr/bin/env bash
# M1 de medoxide-ulf (docs/ULF.md) : profil de bruit en miroir pour inv, contre fmi @ 904827d corrigé du miroir
# (`fmi_miroir.sh`), sur la RTX :
# 1. cas de fmi corrigé (`cas_sr.sh`, sans enveloppe) et tirages de ρ (`rho_fmi.py`) ;
# 2. critères 1 et 2 : `tests/sr_g5.rs` (G5.1 sur CPU en `f64`, G5.2 sur CUDA) et `tests/sr_cas.rs` (G3 sur CUDA) ;
# 3. critère 3 : recalage fin, fmi corrigé sur CUDA contre Rust (`cas_recalage_fin.sh`, seuils fixes) ;
# 4. critère 5 : sur l'étape 1 de Rust de G5.3 et le recalage de fmi, `ulf_sr` contre `p1_etape2.py` de fmi corrigé
#    (`compare_g5.py`, seuils de G4.4 amendés) et contre `ulf_sr` de G5.3 (effet du miroir, sans seuil).
#
#   lance rtx oxide/medoxide -b ulf/profil-miroir --vers garage:dev-fridge-magnet-imaging/calculs --nom m1 -- \
#       'MEDOXIDE_ULF_SR=<sujet>:registration_fine.pt,… MEDOXIDE_ULF_RECALAGE=<sujet>:<dossier>,… \
#        SEUILS=<sujet>:<seuil G4.4>,… G5=garage:…/calculs/<calcul g5_chaine> bash scripts/m1.sh'
#
# Identifiants hors dépôt : MEDOXIDE_ULF_SR (comme `cas_sr.sh`), MEDOXIDE_ULF_RECALAGE (comme `cas_recalage_fin.sh`),
# SEUILS (seuil de G4.4 du sujet). Sorties dans $SORTIE : cas/, rho/, recalage_fin/ (journaux), ulf_sr/<sujet>/,
# fmi/<sujet>.h5, comparaisons.
set -uo pipefail
: "${SORTIE:?}" "${MEDOXIDE_ULF_SR:?}" "${MEDOXIDE_ULF_RECALAGE:?}" "${SEUILS:?}" "${G5:?}"
S=$PWD
C=$HOME/Exp/fridge-magnet-imaging
PY=$C/.venv/bin/python
REF=904827d1fe27e73f3c6c66b2231048d09fb4ec85
G=garage:dev-fridge-magnet-imaging/references-p1
J1=garage:spinloop/references/1120-093150-fridge-magnet-imaging-p1-etape1/p1
X=$(cargo metadata --format-version 1 --no-deps | $PY -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release/examples
export MEDOXIDE_ULF_A_PRIORI=$SORTIE/a_priori.safetensors
trap 'rm -rf "$SORTIE/fmi_src" "$SORTIE/g5" "$SORTIE/p1rust" "$SORTIE/rec_pt" "$SORTIE/ismrmrd" "$SORTIE/fmi_brut" \
  "$SORTIE/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI" "$SORTIE"/*.h5 "$SORTIE"/fmi' EXIT
cargo build -q --release -p medoxide-ulf --features cuda --example ulf_sr --example cas_recalage_fin

echo "== 1. cas de fmi corrigé"
FMI_MIROIR=1 N_AVEC=0 N_SANS=0 bash scripts/cas_sr.sh || echo "ÉCHEC cas_sr"

# fmi corrigé, extrait une fois pour ρ et la chaîne
W=$SORTIE/fmi_src
mkdir -p "$W"
git -C "$C" fetch -q origin "$REF"
git -C "$C" archive "$REF" notebooks src | tar -x -C "$W"
bash "$S/scripts/fmi_miroir.sh" "$W" "$C"
for f in "$C"/jungle/francois/26101[39]-*.h5; do ln -sf "$f" "$W/notebooks/francois/"; done
mkdir -p "$SORTIE/rho"
for f in "$SORTIE"/cas/*.h5; do
  echo "== ρ de fmi corrigé, $(basename "$f" .h5)"
  (cd "$W/notebooks/francois/super_resolution" && PYTHONPATH=.:..:$W/src \
    $PY "$S/scripts/rho_fmi.py" "$f" "$SORTIE/rho/$(basename "$f")") || echo "ÉCHEC ρ"
done

echo "== 2. critères 1 et 2 (G5.1, G5.2, G3)"
for paire in ${MEDOXIDE_ULF_SR//,/ }; do
  SUJ=${paire%%:*}
  D=$SORTIE/g5/$SUJ
  mkdir -p "$D/ismrmrd" "$SORTIE/p1/$SUJ"
  for p in yz xy zx; do for a in reg inv; do
    ln -sf "$(ls "$C"/jungle/francois/26101[39]-*"$SUJ"*ES000_${p}_${a}.h5)" "$D/ismrmrd/${p}_${a}.h5"
  done; done
  rclone copy "$G5/recalage/$SUJ.h5" "$SORTIE/g5_rec/"
  cp "$SORTIE/g5_rec/$SUJ.h5" "$D/recalage.h5"
  rclone copy "$J1/stage1/$SUJ/" "$SORTIE/p1/$SUJ/" --include "outputs.npz"
  $PY "$S/scripts/etape1_h5.py" "$SORTIE/p1/$SUJ" "$D/etape1_p1"
done
rm -rf "$SORTIE/p1"
export MEDOXIDE_ULF_G5=$SORTIE/g5 MEDOXIDE_ULF_SR_CAS=$SORTIE/cas MEDOXIDE_ULF_RHO=$SORTIE/rho
cargo test -q --release -p medoxide-ulf --features cuda --test sr_g5 -- --nocapture --test-threads 1 \
  g5_1_modele_de_bruit_comme_fmi 2>&1 | grep -vE "^\s*$" || echo "ÉCHEC G5.1"
MEDOXIDE_ULF_CUDA=1 cargo test -q --release -p medoxide-ulf --features cuda --test sr_g5 -- --nocapture \
  --test-threads 1 g5_2_assemblage_comme_fmi 2>&1 | grep -vE "^\s*$" || echo "ÉCHEC G5.2"
MEDOXIDE_ULF_CUDA=1 cargo test -q --release -p medoxide-ulf --features cuda --test sr_cas -- --nocapture \
  --test-threads 1 g3_comme_fmi_sur_les_cas_de_p1 2>&1 | grep -vE "^\s*$" || echo "ÉCHEC G3"
unset MEDOXIDE_ULF_G5 MEDOXIDE_ULF_SR_CAS MEDOXIDE_ULF_RHO

echo "== 3. critère 3 : recalage fin"
FMI_MIROIR=1 ETAGES=fin DISPOSITIFS=cuda bash scripts/cas_recalage_fin.sh || echo "ÉCHEC fmi fin"
for f in "$SORTIE"/*_fin_cuda.h5; do
  [ -e "$f" ] || continue
  echo "== Rust $(basename "$f" .h5)"
  "$X/cas_recalage_fin" "$f" --dispositif cuda || echo "ÉCHEC Rust fin"
done
rm -f "$SORTIE"/*.h5

echo "== 4. critère 5 : chaîne"
rclone copy $G/prior_drunet_1mm_hype.pt "$SORTIE/"
$PY "$S/scripts/drunet_poids.py" "$SORTIE/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"
for paire in ${MEDOXIDE_ULF_SR//,/ }; do
  SUJ=${paire%%:*}
  REC=${paire#*:}
  SEUIL=$(echo "$SEUILS" | tr , '\n' | grep "^$SUJ:" | cut -d: -f2)
  I=$SORTIE/g5/$SUJ/ismrmrd
  E=$SORTIE/etape1_rust/$SUJ
  rclone copy "$G5/etape1_rust/$SUJ/" "$E/" --include "*.h5"
  rclone copy "$G/$SUJ/$REC" "$SORTIE/rec_pt/$SUJ/"
  rclone copy "$G5/ulf_sr/$SUJ/" "$SORTIE/g5_ulf_sr/$SUJ/"
  echo "== $SUJ : ulf_sr (miroir)"
  mkdir -p "$SORTIE/ulf_sr/$SUJ"
  "$X/ulf_sr" "$I" "$SORTIE/g5_rec/$SUJ.h5" "$SORTIE/ulf_sr/$SUJ" --etape1 "$E" --dispositif cuda 2>&1 \
    | tee "$SORTIE/ulf_sr/$SUJ/journal.txt" | grep -v "SR, itération" || echo "ÉCHEC ulf_sr $SUJ"
  echo "== $SUJ : fmi corrigé sur la même étape 1"
  $PY "$S/scripts/etape1_npz.py" "$E" "$SORTIE/p1rust" "$SUJ"
  (
    cd "$W/notebooks/francois/super_resolution"
    export PYTHONPATH=.:..:$W/src
    O=$(MO_SUBJECT=$SUJ $PY -c 'import mo_joint; print(mo_joint.OUT)')
    mkdir -p "$O"
    cp "$SORTIE/rec_pt/$SUJ/$REC" "$O/"
    rm -f "$O"/*_p1*
    MO_SUBJECT=$SUJ $PY p1_etape2.py --p1 "$SORTIE/p1rust" --registration "$REC" \
      --prior "$SORTIE/prior_drunet_1mm_hype.pt" --out "$SORTIE/fmi_brut"
  ) || echo "ÉCHEC fmi $SUJ"
  mkdir -p "$SORTIE/fmi_vol"
  $PY "$S/scripts/volumes_sr.py" "$SORTIE/fmi_brut/stage2/$SUJ" "$SORTIE/fmi_vol/$SUJ.h5" || echo "ÉCHEC volumes fmi"
  echo "== $SUJ : Rust contre fmi corrigé (seuil de G4.4 : $SEUIL)"
  $PY "$S/scripts/compare_g5.py" "$SORTIE/ulf_sr/$SUJ" "$SORTIE/fmi_vol/$SUJ.h5" --seuil "$SEUIL" \
    || echo "NON TENU ou ÉCHEC comparaison $SUJ"
  echo "== $SUJ : effet du miroir (ulf_sr contre ulf_sr de G5.3)"
  $PY "$S/scripts/compare_m1.py" "$SORTIE/ulf_sr/$SUJ" "$SORTIE/g5_ulf_sr/$SUJ" || echo "ÉCHEC effet $SUJ"
done
rm -rf "$SORTIE/etape1_rust" "$SORTIE/g5_ulf_sr" "$SORTIE/g5_rec"
