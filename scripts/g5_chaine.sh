#!/usr/bin/env bash
# Étape 2 de medoxide-ulf (docs/ULF.md) sur la RTX :
# 1. G4.1 relancé seul sur CUDA (cas de `cas_sr.sh`, dossier Garage CAS_GARAGE) ;
# 2. G5.3 : étape 1 de Rust (`ulf_paire`, graine 0) une fois par plan ; la même sortie nourrit fmi (`p1_etape2.py` @
#    904827d) et `ulf_sr --etape1` ; puis `ulf_sr` sans `--etape1` (étape 1 calculée dans la chaîne) ; durées.
#
#   lance rtx oxide/medoxide -b <branche> --vers garage:dev-fridge-magnet-imaging/calculs --nom g5-chaine -- \
#       'MEDOXIDE_ULF_SR=<sujet>:registration_fine.pt,<sujet>:registration_warp.pt \
#        CAS_GARAGE=garage:dev-fridge-magnet-imaging/calculs/<calcul cas_sr>/cas bash scripts/g5_chaine.sh'
# (sans CAS_GARAGE : G4.1 sauté)
#
# Sorties dans $SORTIE : etape1_rust/<sujet>/<plan>.h5, ulf_sr/<sujet>/ (sr_a*.nii.gz, sr.tsv, journal),
# ulf_sr_complet/<sujet>/, fmi_rust/<sujet>.h5 (volumes et écarts de fmi, `volumes_sr.py`), recalage/<sujet>.h5.
set -euo pipefail
S=$PWD
C=$HOME/Exp/fridge-magnet-imaging
PY=$C/.venv/bin/python
REF=904827d1fe27e73f3c6c66b2231048d09fb4ec85
G=garage:dev-fridge-magnet-imaging/references-p1
# dossier cible de cargo (partagé entre les calculs par `lance`, pas forcément $S/target)
X=$(cargo metadata --format-version 1 --no-deps | $PY -c 'import json, sys; print(json.load(sys.stdin)["target_directory"])')/release/examples
export MEDOXIDE_ULF_A_PRIORI=$SORTIE/a_priori.safetensors

cargo build -q --release -p medoxide-ulf --features cuda --example ulf_paire --example ulf_sr

if [ -n "${CAS_GARAGE:-}" ]; then
  echo "== G4.1 seul sur CUDA"
  rclone copy "$CAS_GARAGE" "$SORTIE/cas/"
  MEDOXIDE_ULF_CUDA=1 MEDOXIDE_ULF_SR_CAS="$SORTIE/cas" cargo test -q --release -p medoxide-ulf --features cuda \
    --test sr_cas -- --nocapture --test-threads 1 g4_gradient_conjugue 2>&1 | grep -vE "^\s*$" || echo "ÉCHEC G4.1"
  rm -rf "$SORTIE/cas"
fi

rclone copy $G/prior_drunet_1mm_hype.pt "$SORTIE/"
$PY "$S/scripts/drunet_poids.py" "$SORTIE/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI"

W=$SORTIE/fmi
mkdir -p "$W"
git -C "$C" fetch -q origin "$REF"
git -C "$C" archive "$REF" notebooks src | tar -x -C "$W"
for f in "$C"/jungle/francois/26101[39]-*.h5; do ln -sf "$f" "$W/notebooks/francois/"; done

for paire in ${MEDOXIDE_ULF_SR//,/ }; do
  SUJ=${paire%%:*}
  REC=${paire#*:}
  I=$SORTIE/ismrmrd/$SUJ
  mkdir -p "$I" "$SORTIE/recalage" "$SORTIE/etape1_rust/$SUJ"
  for p in yz xy zx; do for a in reg inv; do
    ln -sf "$(ls "$C"/jungle/francois/26101[39]-*"$SUJ"*ES000_${p}_${a}.h5)" "$I/${p}_${a}.h5"
  done; done
  rclone copy "$G/$SUJ/$REC" "$SORTIE/rec_pt/$SUJ/"
  $PY "$S/scripts/recalage_h5.py" "$SORTIE/rec_pt/$SUJ/$REC" "$SORTIE/recalage/$SUJ.h5"

  for p in yz xy zx; do
    echo "== $SUJ : étape 1 de Rust, plan $p"
    "$X/ulf_paire" "$I/${p}_reg.h5" "$I/${p}_inv.h5" "$SORTIE/etape1_rust/$SUJ/$p.h5" --dispositif cuda --graine 0 \
      > "$SORTIE/etape1_rust/$SUJ/$p.log" 2>&1
    tail -1 "$SORTIE/etape1_rust/$SUJ/$p.log"
  done

  echo "== $SUJ : ulf_sr sur l'étape 1 de Rust"
  mkdir -p "$SORTIE/ulf_sr/$SUJ"
  "$X/ulf_sr" "$I" "$SORTIE/recalage/$SUJ.h5" "$SORTIE/ulf_sr/$SUJ" --etape1 "$SORTIE/etape1_rust/$SUJ" \
    --dispositif cuda 2>&1 | tee "$SORTIE/ulf_sr/$SUJ/journal.txt" || echo "ÉCHEC ulf_sr $SUJ"

  echo "== $SUJ : fmi sur l'étape 1 de Rust"
  $PY "$S/scripts/etape1_npz.py" "$SORTIE/etape1_rust/$SUJ" "$SORTIE/p1rust" "$SUJ"
  (
    cd "$W/notebooks/francois/super_resolution"
    export PYTHONPATH=.:..:$W/src
    O=$(MO_SUBJECT=$SUJ $PY -c 'import mo_joint; print(mo_joint.OUT)')
    mkdir -p "$O"
    cp "$SORTIE/rec_pt/$SUJ/$REC" "$O/"
    rm -f "$O"/*_p1*
    MO_SUBJECT=$SUJ $PY p1_etape2.py --p1 "$SORTIE/p1rust" --registration "$REC" \
      --prior "$SORTIE/prior_drunet_1mm_hype.pt" --out "$SORTIE/fmi_rust_brut"
  ) || echo "ÉCHEC fmi $SUJ"
  mkdir -p "$SORTIE/fmi_rust"
  $PY "$S/scripts/volumes_sr.py" "$SORTIE/fmi_rust_brut/stage2/$SUJ" "$SORTIE/fmi_rust/$SUJ.h5"

  echo "== $SUJ : ulf_sr de bout en bout (étape 1 calculée)"
  mkdir -p "$SORTIE/ulf_sr_complet/$SUJ"
  "$X/ulf_sr" "$I" "$SORTIE/recalage/$SUJ.h5" "$SORTIE/ulf_sr_complet/$SUJ" --dispositif cuda --graine 0 2>&1 \
    | tee "$SORTIE/ulf_sr_complet/$SUJ/journal.txt" || echo "ÉCHEC ulf_sr complet $SUJ"
done
rm -rf "$W" "$SORTIE/p1rust" "$SORTIE/rec_pt" "$SORTIE/prior_drunet_1mm_hype.pt" "$MEDOXIDE_ULF_A_PRIORI" "$SORTIE/ismrmrd"
