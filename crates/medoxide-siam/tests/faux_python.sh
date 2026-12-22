#!/bin/sh
# Tient lieu du Python de l'environnement de SIAM dans les tests : ni Python, ni réseau.
# - `-c <script> <machine>` : le choix de la machine, comme sur une machine sans GPU ;
# - `siam-pred <options>` : recopie chaque image comme si c'était sa segmentation, avec les noms de SIAM v0.4.
if [ "$1" = "-c" ]; then
  case "$3" in
    auto | cpu) echo cpu ;;
    *) echo indisponible ;;
  esac
  exit 0
fi
shift
proba=non
while [ $# -gt 0 ]; do
  case "$1" in
    -i) entrees=$2; shift ;;
    -o) sorties=$2; shift ;;
    -r) regions=$2; shift ;;
    --save_proba) proba=oui ;;
  esac
  shift
done
[ "$regions" = ECHEC ] && exit 3
for f in "$entrees"/*; do
  nom=$(basename "$f")
  cp "$f" "$sorties/siamV04$nom"
  [ $proba = oui ] && cp "$f" "$sorties/proba_siamV04$nom"
  if [ "$regions" != none ]; then
    mkdir -p "$sorties/reg_GM_Allen"
    cp "$f" "$sorties/reg_GM_Allen/siamV04$nom"
    echo '{"labels": {}}' > "$sorties/reg_GM_Allen/dataset.json"
  fi
done
exit 0
