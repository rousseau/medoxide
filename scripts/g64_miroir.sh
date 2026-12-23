#!/usr/bin/env bash
# G6.4 (déformation de lecture) de medoxide-ulf refait avec le profil de bruit en miroir (M1, docs/ULF.md), sur la RTX,
# contre fmi @ 904827d corrigé du miroir (`fmi_miroir.sh`) :
# A. fmi corrigé optimise la déformation sur CUDA, déplacement de lecture recalculé à la rétropropagation
#    (`MEDOXIDE_ULF_FMI_RECALCUL`, sans quoi il ne tient pas dans les 11 Go) ; Rust contre ce cas, seuils fixes ;
# B. cas repris (`REFERENCE=1`) : perte et gradient au départ de fmi corrigé sur CUDA et sur CPU (dispersion), sorties
#    de la PGX d'avant le miroir ; Rust contre ces cas : critères au départ, et l'écart des transformations finales
#    mêle le miroir et le portage (rapporté, sans seuil).
#
#   lance rtx oxide/medoxide -b ulf/g64-miroir --vers garage:dev-fridge-magnet-imaging/calculs --nom g64-miroir -- \
#       'MEDOXIDE_ULF_RECALAGE=<sujet>:<dossier>,… bash scripts/g64_miroir.sh'
#
# MEDOXIDE_ULF_RECALAGE comme `cas_recalage_fin.sh` (sujets sans déformation sautés). G64_GARDE (facultatif) : dossier
# où garder les cas (liens), pour rejouer Rust sans refaire fmi. G64_PARTIES : A, B ou AB (défaut).
set -uo pipefail
: "${SORTIE:?}" "${MEDOXIDE_ULF_RECALAGE:?}"
trap '[ -n "${G64_GARDE:-}" ] && mkdir -p "$G64_GARDE" && cp -l "$SORTIE"/*.h5 "$G64_GARDE"/ 2>/dev/null; rm -f "$SORTIE"/*.h5' EXIT
cargo build -q --release -p medoxide-ulf --features cuda --example cas_recalage_fin
rust() { cargo run -q --release -p medoxide-ulf --features cuda --example cas_recalage_fin -- "$@" --dispositif cuda; }

if [[ ${G64_PARTIES:-AB} == *A* ]]; then
echo "== A. fmi corrigé : déformation optimisée sur CUDA (blocs de ${MEDOXIDE_ULF_BLOC:=4} lignes, déplacement recalculé)"
export MEDOXIDE_ULF_BLOC MEDOXIDE_ULF_FMI_RECALCUL=1 PYTORCH_ALLOC_CONF=expandable_segments:True
FMI_MIROIR=1 ETAGES=deformation DISPOSITIFS=cuda bash scripts/cas_recalage_fin.sh \
  || { echo "ÉCHEC fmi déformation, CUDA"; rm -f "$SORTIE"/*_deformation_cuda.h5; }  # cas incomplet
for f in "$SORTIE"/*_deformation_cuda.h5; do
  [ -e "$f" ] || continue
  echo "== Rust $(basename "$f" .h5) (contre fmi corrigé, CUDA)"
  rust "$f" || echo "ÉCHEC Rust"
done

fi

if [[ ${G64_PARTIES:-AB} == *B* ]]; then
echo "== B. cas repris : départ de fmi corrigé, sorties de la PGX d'avant le miroir"
FMI_MIROIR=1 REFERENCE=1 ETAGES=deformation DISPOSITIFS="cuda cpu" bash scripts/cas_recalage_fin.sh \
  || echo "ÉCHEC fmi déformation repris"
for f in "$SORTIE"/*_deformation_ref_cpu.h5; do
  [ -e "$f" ] || continue
  c="${f%_cpu.h5}_cuda.h5"
  echo "== Rust $(basename "$f" _ref_cpu.h5) (départ : fmi corrigé ; fin : PGX d'avant le miroir)"
  if [ -e "$c" ]; then rust "$c" --dispersion "$f"; else rust "$f"; fi || echo "ÉCHEC Rust"
done
fi
