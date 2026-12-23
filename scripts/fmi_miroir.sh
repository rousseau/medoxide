#!/usr/bin/env bash
# Applique à un fmi @ 904827d extrait (`git archive … notebooks src`) le correctif du profil de bruit en miroir pour inv
# (M1, docs/ULF.md) : les parties de fmi `ae6d2e7` qui touchent la chaîne (`utils_denoise.py`, `mo_sr1mm.py`), chemins
# `jungle/francois` ramenés à `notebooks/francois` (dossier de 904827d). S'applique sans conflit (vérifié).
#
#   bash scripts/fmi_miroir.sh <dossier fmi extrait> <clone de fmi>
set -euo pipefail
W=$1
C=$2
MIROIR=ae6d2e7308174cda1fc00bf23e877c09034efb38
git -C "$C" fetch -q origin "$MIROIR" 2>/dev/null || git -C "$C" fetch -q origin fix/noise-profile-mirror
git -C "$C" show "$MIROIR" -- jungle/francois/utils_denoise.py jungle/francois/super_resolution/mo_sr1mm.py \
  | sed 's#jungle/francois#notebooks/francois#g' | patch -s -p1 -d "$W"
# `patch` et non `git apply`, qui, lancé dans un dépôt Git (dossier scratch/ d'un clone), applique les chemins
# depuis la racine de ce dépôt et ignore le correctif sans erreur
grep -q "def mirror_profile" "$W/notebooks/francois/utils_denoise.py"
echo "fmi : correctif du miroir de inv appliqué (ae6d2e7)"
