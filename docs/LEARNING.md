# Journal d'apprentissage

Une entrée par concept Rust/Burn nouveau, au moment où il entre dans le
code. Objectif : pouvoir relire ce fichier dans six mois (ou le faire lire
à quelqu'un qui rejoint le projet) et comprendre le raisonnement, pas
seulement le résultat.

Format suggéré par entrée : **quoi** (le concept) · **pourquoi ici**
(le besoin concret qui l'a motivé) · **où** (fichier/fonction concernés).

---

## 2026-10-01 — Démarrage du workspace

- **Quoi** : un *workspace* Cargo regroupe plusieurs crates (ici
  `medoxide-fetalbet` et `medx`) qui partagent un seul `Cargo.lock`, donc des
  versions de dépendances cohérentes entre eux.
- **Pourquoi ici** : on anticipe que chaque module (masquage, recalage,
  reconstruction...) sera un crate séparé, pour pouvoir les faire évoluer
  et les tester indépendamment, tout en gardant une seule commande `medx`
  en façade.
- **Où** : `Cargo.toml` (racine).

- **Quoi** : séparer une *bibliothèque* (`medoxide-fetalbet`, qui contient la
  logique) d'un *binaire* (`medx`, qui ne fait que l'interface en ligne
  de commande et appelle la bibliothèque).
- **Pourquoi ici** : la logique de segmentation doit pouvoir être testée
  et réutilisée (par d'autres sous-commandes, ou plus tard par un
  éventuel binding) sans dépendre du CLI.
- **Où** : `crates/medoxide-fetalbet/src/lib.rs` vs `crates/medx/src/main.rs`.

---

## 2026-10-03 — Lire l'en-tête d'un NIfTI (étape 3a)

- **Quoi** : une *crate* externe (`nifti`) ajoutée comme dépendance. On la
  déclare une fois dans `[workspace.dependencies]` (racine), et chaque crate
  membre l'hérite avec `nifti = { workspace = true }`.
- **Pourquoi ici** : lire du NIfTI (y compris `.nii.gz`) est un problème déjà
  résolu ; le réécrire n'apporterait rien au projet.
- **Où** : `Cargo.toml` (racine), `crates/medoxide-fetalbet/Cargo.toml`.

- **Quoi** : `Result<T, E>` et l'opérateur `?`. `?` après un appel falsifiable
  veut dire « si erreur, quitte la fonction en la renvoyant ; sinon, donne-moi
  la valeur ». Il appelle au passage `From` pour convertir l'erreur dans le
  type d'erreur de *notre* fonction.
- **Pourquoi ici** : ouvrir un fichier peut échouer (absent, invalide) ; on ne
  veut pas de `panic!` mais une erreur que l'appelant peut traiter.
- **Où** : `volume_info` dans `crates/medoxide-fetalbet/src/lib.rs`.

- **Quoi** : une variante d'enum qui *contient* une valeur
  (`MaskError::Nifti(nifti::NiftiError)`) et `impl From<NiftiError> for
  MaskError`, qui dit à Rust comment passer d'un type d'erreur à l'autre.
- **Pourquoi ici** : pour que `?` fonctionne directement sur les appels de la
  crate `nifti` tout en gardant un seul type d'erreur public.
- **Où** : `MaskError` dans `crates/medoxide-fetalbet/src/lib.rs`.

**Critère 3a atteint** : dimensions et espacement identiques à nibabel sur les
8 volumes (test `volume_info_matches_nibabel`).
## 2026-10-03 — L'affine et `Option` (étape 3b)

- **Quoi** : l'*affine* d'un volume NIfTI, matrice 4×4 qui convertit un indice
  de voxel `(i, j, k)` en coordonnées en mm dans l'espace du patient
  (diagonale = espacement, hors-diagonale = rotation, dernière colonne =
  origine). On la lit dans le `sform` de l'en-tête, comme nibabel.
- **Pourquoi ici** : les volumes de test sont *obliques* (coupes non alignées
  sur les axes du scanner, orientations LPS, LIP, PIR...). Le prétraitement
  et le ré-échantillonnage inverse (étapes 5 à 7) en dépendront.
- **Où** : champ `affine` de `VolumeInfo`, `volume_info` dans
  `crates/medoxide-fetalbet/src/lib.rs`.

- **Quoi** : `Option<T>`, soit `Some(valeur)`, soit `None`. Rust n'a pas de
  `null` : une valeur possiblement absente est typée comme telle et le
  compilateur impose de traiter les deux cas.
- **Pourquoi ici** : si `sform_code == 0`, il n'y a pas de `sform` à lire ;
  `affine` vaut alors `None`. Le `qform` n'est pas géré (il demanderait la
  dépendance `nalgebra`) : on l'ajoutera si un volume l'exige.
- **Où** : `VolumeInfo::affine`.

**Critère 3b atteint** : affine identique à nibabel (tolérance 1e-3) sur 3
volumes d'orientations différentes ; les 8 volumes ont un `sform`.

## 2026-10-04 — Importer le modèle dans Burn (étape 4a)

- **Quoi** : `burn-onnx` (outil `onnx2burn`) convertit un fichier ONNX en code
  Rust (`attunet.rs`, une struct `Model` avec une méthode `forward`) et en
  poids au format `burnpack` (`.bpk`). `burn-import` est l'ancien nom, marqué
  « legacy ».
- **Pourquoi ici** : on récupère les poids existants de Fetal-BET sans réécrire
  l'architecture. On lance l'outil à la main et on commite le code généré
  (20 Ko, lisible) ; ce n'est pas une dépendance du projet. Les poids (121 Mo)
  restent hors de Git.
- **Où** : `crates/medoxide-fetalbet/src/model.rs`.

- **Quoi** : un *tenseur* Burn (`Tensor<4>` : le `4` est le rang, c'est-à-dire
  le nombre d'axes : lot, canaux, hauteur, largeur) et un *`Device`* (la
  machine qui exécute les calculs). Dans Burn 0.22, le backend se choisit par
  une *feature* de Cargo (`wgpu` ici, qui utilise Metal sur Mac), pas par un
  paramètre de type.
- **Pourquoi ici** : le backend wgpu est le choix du projet ; `Device::default()`
  désigne le périphérique par défaut du backend activé.
- **Où** : `burn = { features = ["std", "wgpu"], default-features = false }`
  dans `Cargo.toml` (racine) ; `Model::forward(&self, Tensor<4>) -> Tensor<4>`.

Burn n'a pas de version stable (`0.22.0-pre.4`) : on l'épingle exactement.

## 2026-10-04 — Première inférence en Rust (étape 4b)

- **Quoi** : lire des octets bruts en nombres. `std::fs::read` donne un
  `Vec<u8>` ; `chunks_exact(4)` le découpe par paquets de 4 octets ;
  `f32::from_le_bytes` convertit chaque paquet (little-endian) en `f32`.
- **Pourquoi ici** : les références Python (entrée et logits d'une tuile) sont
  des `f32` bruts : pas besoin d'une crate pour lire du `.npy`.
- **Où** : `lire_f32` dans les tests de `crates/medoxide-fetalbet/src/lib.rs`.

- **Quoi** : fabriquer un `Tensor` depuis un `Vec<f32>` :
  `TensorData::new(vec, [1, 1, 256, 256])` joint les valeurs à une forme, puis
  `Tensor::from_data(data, &device)` les copie sur le périphérique (GPU). À la
  sortie, `into_data().try_to_vec::<f32>()` les ramène vers le CPU.
- **Pourquoi ici** : pour passer une tuile réelle à `Model::forward` et
  comparer les logits à ceux d'onnxruntime.
- **Où** : test `inference_matches_onnxruntime`.

**Critère 4 atteint** sur la tuile de `fetus_03` (coupe 24, 4 821 voxels de
masque) : écart relatif des logits 2,3e-6 (seuil 1e-4), argmax identique sur
les 65 536 voxels, backend wgpu.

**Leçon sur le prétraitement officiel** : la normalisation de Fetal-BET divise
par l'écart-type des voxels > 0 *sans soustraire la moyenne* (ce n'est pas un
z-score), et le rééchantillonnage à 1 mm est indispensable : sur une coupe à
1,17 mm non rééchantillonnée, le modèle ne détecte aucun voxel de masque.

## 2026-10-04 — Lire les voxels d'un NIfTI (étape 5a)

- **Quoi** : `Array3<f32>` (crate `ndarray`), tableau à 3 axes dont le nombre
  d'axes est vérifié à la compilation. Indexation `a[[x, y, z]]`, `a.dim()`
  pour les dimensions, `a.iter()` pour parcourir toutes les valeurs dans
  l'ordre logique `[x, y, z]`. La crate `nifti` renvoie un tableau à nombre
  d'axes *dynamique* ; `into_dimensionality::<Ix3>()` le convertit, et peut
  échouer (d'où `MaskError::NotVolume3D`, via `map_err` qui transforme une
  erreur en une autre).
- **Pourquoi ici** : les étapes suivantes (normalisation, rééchantillonnage,
  tuiles) travaillent sur le volume en mémoire.
- **Où** : `read_volume` dans `crates/medoxide-fetalbet/src/lib.rs` ; dépendance
  `ndarray = "0.17"` (même version que `nifti`, un seul `ndarray` compilé).

- **Quoi** : l'*ordre mémoire* d'un tableau. NIfTI stocke colonne par colonne
  (Fortran), le C ligne par ligne. L'indexation et `iter()` donnent le même
  résultat logique dans les deux cas ; seule la performance change.
- **Pourquoi ici** : pour savoir pourquoi la comparaison au fichier de
  référence (écrit en ordre C par numpy) n'a pas besoin de réordonner.

**Critère 5a atteint** : voxels identiques bit à bit à `nibabel.get_fdata()` sur
les 8 volumes (données `uint16`, facteur d'échelle `NaN` = pas de mise à
l'échelle, géré correctement par `nifti`).

## 2026-10-04 — Normalisation par coupe (étape 5b)

- **Quoi** : `&mut`, l'emprunt mutable. `normalize_slices(volume: &mut
  Array3<f32>)` ne prend pas possession du volume : elle le modifie en place
  le temps de l'appel, puis l'appelant le retrouve modifié. Pas de copie de
  13 Mo, et le compilateur interdit toute autre lecture ou écriture simultanée.
- **Pourquoi ici** : le prétraitement enchaîne plusieurs étapes sur un gros
  tableau ; on évite de le recopier à chaque étape.
- **Où** : `normalize_slices` dans `crates/medoxide-fetalbet/src/lib.rs`.

- **Quoi** : parcourir des coupes avec `axis_iter_mut(Axis(2))` (une vue 2D
  mutable par coupe, sans copie), calculer avec des itérateurs (`filter`,
  `map`, `sum`) et modifier avec `mapv_inplace` et une *fermeture*
  (`|v| ...`, une fonction anonyme).
- **Pourquoi ici** : la normalisation s'applique séparément à chaque coupe `z`.
- **Où** : même fonction.

Détail de numérique : l'écart-type de la référence est celui de `torch.std`
(`n - 1`), pas celui de `numpy.std` (`n`, par défaut). La différence est de
8e-6 en relatif. On somme en `f64` puis on divise en `f32`.

**Critère 5b atteint** : écart relatif 0 (identique bit à bit) à la référence
MONAI sur les 8 volumes, sans rééchantillonnage (seuil visé : 1e-4).

## 2026-10-04 — Rééchantillonnage à 1 mm (étape 5c)

- **Quoi** : interpolation linéaire séparable. Le voxel de sortie `j` lit
  l'entrée à la position `j / zoom` ; avec `i0 = floor(p)` et `w = p - i0`, la
  valeur est `(1 - w) × a[i0] + w × a[i0 + 1]`, un voisin hors du volume
  comptant pour 0. En 2D on l'applique axe par axe (x puis y).
- **Pourquoi ici** : le modèle est très sensible à la résolution (sur une coupe
  à 1,17 mm non rééchantillonnée, il ne détecte rien). Fetal-BET rééchantillonne
  à 1 mm dans le plan avant l'inférence.
- **Où** : `resample_axis`, `resample_in_plane` dans
  `crates/medoxide-fetalbet/src/lib.rs`.

- **Quoi** : `index_axis(Axis(k), i)` (la tranche `i` selon l'axe `k`, vue sans
  copie), `scaled_add(alpha, &autre)` (`self += alpha × autre` sur toute une
  tranche) et les conversions explicites `as` (Rust ne convertit jamais
  `usize`, `f64`, `f32` implicitement).
- **Pourquoi ici** : une tranche de sortie se construit avec deux
  `scaled_add`, sans boucle sur les voxels.
- **Où** : `resample_axis`.

Règle de taille de MONAI : `round((N - 1) × zoom + 1)`, depuis l'étendue entre
les centres du premier et du dernier voxel (et non `N × zoom`).

**Critère 5c, en deux temps** :
1. Rééchantillonnage seul : écart relatif à MONAI ≤ 8e-6 sur les 8 volumes
   (seuil 1e-4) : atteint.
2. Prétraité (rééchantillonné puis normalisé) : écart relatif 0,9e-3 à 3,8e-3
   (seuil initial 1e-4 non atteint, seuil provisoire 5e-3). Cause : MONAI
   interpole en 3D et laisse des valeurs ~1e-15 là où le résultat exact est 0 ;
   le masque `> 0` de la normalisation les compte, ce qui baisse l'écart-type
   de chaque coupe d'environ 0,2 %. Ma normalisation appliquée à la sortie
   MONAI du rééchantillonnage reproduit son prétraitement à 1e-7. Effet sur le
   modèle (fetus_03) : 22 voxels d'argmax différents sur 2,9 millions, Dice
   moyen par coupe 0,9997. Le juge final est le Dice des étapes 6 et 7.

## 2026-10-04 — Plan de fenêtres glissantes (étape 6a)

- **Quoi** : l'arithmétique sur `usize` (entier non signé) : `a - b` provoque
  une *panique* si `b > a`. `saturating_sub` s'arrête à 0 à la place, ce qui
  reproduit le `max(..., 0)` de MONAI. On rencontre aussi `div_ceil` (division
  arrondie au supérieur), `find` (premier élément d'un itérateur qui satisfait
  une condition) et `map_or` (valeur par défaut si rien n'est trouvé).
- **Pourquoi ici** : le découpage d'un axe en fenêtres de 256 avec 50 % de
  recouvrement est un calcul d'indices ; une soustraction négative ne doit
  jamais passer inaperçue.
- **Où** : `window_plan` et `AxisWindows` dans `crates/medoxide-fetalbet/src/lib.rs`.

**Critère 6a atteint** : positions de départ, complétion et longueur complétée
identiques à `dense_patch_slices` de MONAI pour 9 tailles (100, 200, 240, 256,
257, 260, 300, 400, 513), dont les cas limites.

## 2026-10-04 — Inférence par tuiles (étape 6b)

- **Quoi** : les sous-fenêtres de `ndarray`. `a.slice(s![sx..sx + 256, sy..sy + 256, z])`
  est une *vue* (sans copie) sur une fenêtre ; `slice_mut` en donne une
  modifiable, et `cible += &tuile` additionne terme à terme dans la sortie.
  `a.zip_mut_with(&b, |x, &y| ...)` applique une fermeture sur les couples
  d'éléments (ici : diviser par le nombre de fenêtres de chaque voxel) ;
  `Zip::from(&a).and(&b).map_collect(...)` fait de même en produisant un
  nouveau tableau (argmax).
- **Pourquoi ici** : SliceInferer additionne les logits de chaque tuile à la
  bonne place d'un tableau de sortie, puis moyenne, puis rogne la complétion.
- **Où** : `infer_logits`, `argmax_mask` dans `crates/medoxide-fetalbet/src/lib.rs`.

- **Quoi** : `#[ignore]`, qui exclut un test de `cargo test` sauf avec
  `-- --ignored`. On sépare un test rapide (fetus_06) d'un test complet.
- **Pourquoi ici** : le test complet dure 27 min (176 passages par volume).
- **Où** : `tiled_inference_matches_monai_fast` / `_all`.

**Critère 6b atteint** : entrée MONAI : Dice 1,00000 sur les 8 volumes, écart
relatif des logits de fetus_03 : 3,0e-6 (seuil 1e-4). Entrée prétraitée en
Rust : Dice entre 0,99988 et 1,00000 contre le masque MONAI à 1 mm (seuil
0,99). Mesure de durée : 0,57 s par tuile (GPU, build debug), soit ~100 s par
volume de 260 ou 300 ; à reprendre à l'étape 8.

## 2026-10-04 — Retour à la grille d'origine et écriture (étape 7)

- **Quoi** : une *fermeture* qui capture son environnement. Dans
  `logits_to_mask`, `let canal = |c: usize| { ... logits ... spacing ... }` est
  une fonction anonyme qui utilise les variables définies autour d'elle, sans
  qu'on les lui passe ; on s'en sert pour traiter les deux canaux de logits
  avec le même code.
- **Pourquoi ici** : le rééchantillonnage inverse s'applique à chaque canal.
- **Où** : `logits_to_mask` dans `crates/medoxide-fetalbet/src/lib.rs`.

- **Quoi** : généraliser une fonction existante. `resample_axis` prend
  maintenant la longueur de sortie et le pas en paramètres : le rééchantillonnage
  à 1 mm (pas `1 / zoom`) et son inverse (pas `zoom`) partagent le même code.
- **Où** : `resample_axis`.

- **Quoi** : écrire un NIfTI avec un en-tête de référence
  (`WriterOptions::new(chemin).reference_file(&entrée).write_nifti(&tableau)`).
  L'affine, l'espacement et l'orientation sont copiés de l'entrée ; seuls les
  dimensions, le type (`uint8`) et le facteur d'échelle changent. `.nii.gz`
  active la compression.
- **Où** : `write_mask`.

Règle d'inversion de MONAI (`Invertd`) : on rééchantillonne les **logits** (pas
le masque) vers la grille d'origine, l'entrée `i` lisant la position
`i × zoom`, puis on prend l'argmax. Interpoler le masque puis seuiller à 0,5 donne
un résultat différent (Dice 0,991 sur fetus_03).

**Critère 7 atteint** :
- 7a : 0 voxel de différence avec les masques officiels sur les 8 volumes.
- 7b : dimensions, espacement et affine identiques à l'entrée, masque relu à
  l'identique ; fichier relu aussi par nibabel (uint8, affine égale, `sform_code`
  conservé, voxels identiques aux masques officiels).

## 2026-10-04 — Brancher `segment` et la commande `medx mask` (étape 8)

- **Quoi** : un code de sortie propre. `main` renvoie un `ExitCode` (0 si tout
  va bien, 1 sinon) au lieu d'afficher l'erreur et de sortir avec 0.
- **Pourquoi ici** : un outil en ligne de commande est utilisé dans des
  scripts ; une erreur qui sort avec le code 0 passe inaperçue.
- **Où** : `main` dans `crates/medx/src/main.rs`.

- **Quoi** : une option `clap` avec variable d'environnement et valeur par
  défaut : `#[arg(long, env = "MEDOXIDE_MODEL", default_value = "models/attunet.bpk")]`.
  Priorité : ligne de commande, puis variable, puis défaut. La fonctionnalité
  `env` de `clap` doit être activée dans `Cargo.toml`.
- **Pourquoi ici** : les poids (121 Mo) ne sont pas dans Git et peuvent
  se trouver n'importe où.
- **Où** : `Command::Mask::model`.

- **Quoi** : un test de bout en bout qui chaîne tout (`.nii.gz` vers `.nii.gz`)
  contre les masques officiels, et un compilé en `--release` pour mesurer le
  temps.
- **Où** : `segment_end_to_end_fast` (fetus_06) et `segment_end_to_end_all`
  (`#[ignore]`) dans `crates/medoxide-fetalbet/src/lib.rs`.

**Critère 8 atteint** : `medx mask` (build release) produit les 8 masques, code
de sortie 0. Contre les masques de Fetal-BET : Dice entre 0,999899 et 1,000000
(0 à 14 voxels différents sur 2,6 à 3,3 millions), affine identique, `uint8`.
Temps par volume (release, GPU Apple) : 25 s pour fetus_06 (une fenêtre par
coupe), 90 à 112 s pour les autres (176 passages de 256×256 pour les tailles 260
et 300). Pas d'optimisation faite (décision : mesurer seulement) : le passage en
release ne change presque rien par rapport au debug (~100 s), ce qui suggère
que le temps est dominé par le GPU ou la lecture synchrone des résultats.

## 2026-10-05 — Nommer un crate d'après la méthode, et citer ses sources

- **Quoi** : `medoxide-mask` est renommé `medoxide-fetalbet` (dossier, nom du
  paquet, dépendance de `medx`, appels `medoxide_fetalbet::`) et la sous-commande
  `medx mask` devient `medx fetalbet`. On nomme le crate et la commande d'après
  l'*algorithme* utilisé et son domaine (Fetal-BET, IRM fœtale) plutôt que d'après
  la fonction générique (« mask ») : l'utilisateur sait précisément ce qui
  s'exécute, et une autre méthode de masque aurait sa propre sous-commande.
  `git mv` conserve l'historique du dossier. (Les entrées de l'étape 8 ci-dessus
  parlent de `medx mask` : c'était le nom à ce moment-là.)
- **Quoi** : l'attribution d'un travail dérivé. Fetal-BET est sous CC BY 4.0 :
  il faut citer les auteurs, donner la licence, **indiquer les modifications**
  (conversion PyTorch vers ONNX vers Burn) et ne pas laisser croire à leur
  approbation. Fait dans l'en-tête de `model.rs` et dans le `README.md`.
- **Où** : `crates/medoxide-fetalbet/src/model.rs`, `README.md`.

## 2026-10-06 — Télécharger les poids automatiquement

- **Quoi** : lire un flux réseau par blocs. La réponse HTTP (crate `ureq`) se lit
  avec le trait `Read` : `lecteur.read(&mut tampon)` remplit un tampon de 64 Ko et
  renvoie le nombre d'octets lus (0 = fin). À chaque bloc, on l'écrit dans un
  fichier (`write_all`, trait `Write`) et on alimente un hachage SHA-256
  (`Sha256::update`). Jamais plus de 64 Ko en mémoire pour 121 Mo de poids.
- **Pourquoi ici** : vérifier l'intégrité sans relire le fichier, et ne pas
  dépendre de la mémoire disponible.
- **Où** : `download_verified` dans `crates/medoxide-fetalbet/src/lib.rs`.

- **Quoi** : écrire un fichier de façon atomique. On écrit dans `attunet.part`, on
  vérifie le SHA-256, puis `std::fs::rename` le renomme en `attunet.bpk`. Si
  quoi que ce soit échoue, on supprime le `.part` : on n'obtient jamais un faux
  fichier de poids.
- **Quoi** : une fermeture appelée immédiatement, `let resultat = (|| { ... })();`,
  qui regroupe plusieurs `?` : quel que soit l'endroit de l'échec, on passe
  ensuite au nettoyage, puis on renvoie l'erreur d'origine.

- **Quoi** : `?` sur un `Option` (comme sur un `Result`) : `home.filter(..)?` fait
  sortir de la fonction avec `None` si la valeur est absente. Et
  `Option<&Path>` : `model.as_deref()` convertit un `Option<PathBuf>` en
  `Option<&Path>` sans consommer l'original.
- **Quoi** : passer l'environnement en paramètres (`cache_dir_from(xdg, home)`)
  plutôt que lire `std::env` dans la fonction : on peut la tester sans modifier
  les variables d'environnement du processus.
- **Pourquoi ici** : `segment` accepte maintenant `Option<&Path>` pour les poids ;
  `None` déclenche le téléchargement **après** avoir validé l'entrée et le dossier
  de sortie, pour qu'une faute de frappe ne coûte pas 121 Mo.

Choix de conception : l'URL est épinglée sur une révision précise du dépôt
Hugging Face, et le SHA-256 est vérifié ; un fichier déjà en cache n'est pas
revérifié (il l'a été au téléchargement, et écrit atomiquement).

**Vérifié** : faute de frappe ou `--model` inexistant : aucun téléchargement ;
réseau en panne (proxy invalide) : message clair, aucun fichier laissé ; premier
lancement : téléchargement, SHA-256 correct, masque identique (Dice 0,999987 sur
fetus_06) ; second lancement : sans réseau. Test réseau `#[ignore]` : une
empreinte fausse est refusée et ne laisse aucun fichier.

## 2026-10-06 — Extraire un crate commun : `medoxide-core`

- **Quoi** : un crate de plus dans le workspace, et le **sens des dépendances**.
  `medoxide-fetalbet` dépend de `medoxide-core` (`medoxide-core = { path =
  "../medoxide-core" }`) ; le core ne dépend d'aucun module. Un futur module (SVR)
  pourra lire des NIfTI sans tirer Burn, le modèle ni le téléchargement des poids.
- **Pourquoi ici** : c'est le premier besoin réel d'un second module (lire des NIfTI
  avec leur affine), le déclencheur prévu pour créer ce crate, pas avant.
- **Où** : `crates/medoxide-core/src/lib.rs` (`volume_info`, `read_volume`,
  `VolumeInfo`, `CoreError`) ; `Cargo.toml` racine (membres du workspace).

- **Quoi** : déplacer du code sans changer l'interface visible. `medx` n'appelle que
  `segment` et `default_model_path`, restés dans `medoxide-fetalbet` : ses utilisateurs
  ne voient rien. Les quatre tests de lecture NIfTI ont migré avec leur code (mêmes noms,
  mêmes données) ; la suite complète donne les mêmes 18 tests (15 réussis, 3 ignorés).
- **Quoi** : envelopper l'erreur d'un autre crate. `MaskError::Core(CoreError)` +
  `impl From<CoreError> for MaskError` : `?` convertit seule. Le message est repris tel
  quel (`write!(f, "{e}")`), donc les textes documentés dans le livre n'ont pas changé.
  L'écriture (`write_mask`) passe par `.map_err(CoreError::from)?` : une erreur de `nifti`
  devient d'abord une `CoreError`, puis une `MaskError`. Un seul chemin d'erreur NIfTI.

**Vérifié** : mêmes noms et statuts de tests avant et après ; messages d'erreur de
`medx fetalbet` inchangés (entrée absente, 4D, fichier invalide, dossier de sortie
absent) ; masque de fetus_06 inchangé (Dice 0,999987, 3 voxels de différence).
`write_mask` reste dans `medoxide-fetalbet` (le SVR n'en a pas encore besoin).

## 2026-10-06 — Un stack et sa géométrie (étape 1a du SVR)

- **Quoi** : `nalgebra`, des matrices de **taille fixe** (`Matrix4<f64>`, `Matrix3<f64>`).
  Les dimensions sont connues à la compilation : pas d'allocation, et le compilateur refuse
  de multiplier des matrices incompatibles. `Matrix4::from_fn(|r, c| ...)` construit une matrice
  case par case ; `affine.fixed_view::<3, 3>(0, 0)` en donne un bloc 3×3 sans copie ;
  `colonne.norm()` et `a.dot(&b)` donnent norme et produit scalaire.
- **Pourquoi ici** : l'affine voxel → monde est une matrice 4×4, et toutes les transformations
  rigides du SVR (rotation + translation par coupe) seront des produits de telles matrices.
- **Où** : `crates/medoxide-svr/src/lib.rs` ; dépendance `nalgebra = "0.35"` (`Cargo.toml`).

- **Quoi** : les **coordonnées homogènes**. On écrit un point `(i, j, k, 1)` : une seule
  multiplication par la matrice 4×4 applique rotation, mise à l'échelle **et** translation.
  Les 3 premières colonnes de la partie 3×3 sont les déplacements monde (mm) d'un pas d'indice
  sur chaque axe ; leurs normes sont les espacements.
- **Quoi** : `f64::from(x)` convertit un `f32` **sans perte**, contrairement à `as` qui peut
  tronquer ; l'en-tête NIfTI stocke l'affine en `f32`, on calcule ensuite en `f64`.

- **Quoi** : des **champs privés** pour garantir des **invariants**. `Stack` ne se construit
  que par `Stack::read`, qui vérifie la géométrie ; tout `Stack` existant est donc valide, et les
  étapes suivantes n'ont pas à la revérifier. Les accesseurs (`affine()`, `data()`, ...) rendent
  des références en lecture seule.
- **Quoi** : `!(n > 0.0)` détecte aussi `NaN` (toute comparaison avec `NaN` est fausse), ce que
  `n <= 0.0` ne ferait pas.

**Décisions de conception** (étude 01 des dépôts) : monde RAS+ du `sform`, centres de voxel aux
indices entiers, coupe `k` = plan du 3ᵉ axe. **Un déterminant négatif est accepté** (repère
d'indices « main gauche ») : les 96 stacks du jeu de développement le sont tous, l'image n'est
jamais retournée. Refusés : `sform` absent, cisaillement (cosinus entre colonnes > 1e-3), colonne
nulle ou non finie, `pixdim` incohérent avec les normes de l'affine (> 1e-3 mm). L'espacement
est la norme des colonnes de l'affine, c'est-à-dire la géométrie réelle.

**Vérifié** : 9 tests. Cas valides et d'erreur sur fichiers synthétiques (sform absent,
cisaillement, `pixdim` incohérent, affine dégénérée, 4D, fichier absent, affine à déterminant
négatif acceptée) ; affines lues pour 3 volumes de Fetal-BET égales à celles de nibabel (arrondies
à 4 décimales) ; **les 96 stacks du jeu de développement se chargent, tous à déterminant négatif**.

## 2026-10-06 — Le repère de chaque coupe et la première durée de vie (étape 1b du SVR)

- **Quoi** : une **durée de vie** (*lifetime*), notée `'a`. `Slice<'a>` ne possède pas ses données : elle
  **emprunte** un `Stack` (`stack: &'a Stack`) et le compilateur garantit qu'une coupe ne survit jamais
  à son stack (sinon elle pointerait vers de la mémoire libérée). La coupe ne contient qu'une référence et
  un indice : elle est `Copy` (`#[derive(Clone, Copy)]`).
- **Pourquoi ici** : une coupe n'est qu'un indice `k` sur le stack ; la copier avec ses voxels n'aurait
  aucun sens et coûterait cher.
- **Où** : `Slice<'a>`, `Stack::slice`, `Stack::slices` dans `crates/medoxide-svr/src/lib.rs`.

- **Quoi** : `'_`, la durée de vie *anonyme*. `fn slice(&self, k: usize) -> Option<Slice<'_>>` veut dire
  « la coupe rendue emprunte `self` » : le compilateur déduit le lien, on ne le nomme pas.
- **Quoi** : une méthode qui rend une vue de durée de vie **`'a`** (celle du stack) et non celle de `&self` :
  `fn data(&self) -> ArrayView2<'a, f32>`. On peut ainsi garder la vue après la disparition de l'objet
  `Slice` (une simple référence), tant que le stack existe.
- **Quoi** : `impl Iterator<Item = Slice<'_>>` comme type de retour : `slices()` rend un itérateur sans
  nommer son type ; `.map(move |k| ...)` capture `self` par la fermeture (`move`).
- **Quoi** : `bool::then_some(valeur)` : `(k < n).then_some(x)` donne `Some(x)` ou `None`.

**Géométrie de la coupe `k`** : `A · T(0,0,k)`, c'est-à-dire la même partie linéaire que `A` et l'origine
décalée de `k` fois la 3ᵉ colonne ; elle envoie `(i, j, 0, 1)` sur la position monde. **Normale = 3ᵉ colonne
normalisée** (pas le produit vectoriel des axes du plan, qui pointe à l'envers pour une affine à
déterminant négatif : un test synthétique le montre). Épaisseur = espacement entre coupes. Centre
géométrique = point `((nx−1)/2, (ny−1)/2)`.

**Vérifié** (13 tests) :
- critère 1 : coordonnées monde de 5 points par coupe (coins et centre) et de 2000 points aléatoires par
  stack, sur les 8 volumes de Fetal-BET et les 96 stacks du jeu de développement : écart maximal à
  nibabel **1,1e-13 mm** (seuil 1e-6) ;
- critère 2 : écart maximal à SimpleITK (converti LPS → RAS) **2,6e-4 mm**. Seuil révisé de 1e-4 à 1e-3 mm
  après diagnostic : ITK construit sa géométrie avec `pixdim` (f32) et une direction orthonormalisée
  (en recalculant ainsi l'affine de nibabel, l'écart tombe à 5,5e-5 mm), soit un trois-millième de voxel,
  alors que l'affine stockée (celle de nibabel et de `Stack`) reste la référence stricte ;
- critère 3 : invariants sur 3413 coupes de 104 stacks (normale unitaire, colinéaire à la 3ᵉ colonne et
  orthogonale au plan, pas dans le plan et entre coupes égaux à `pixdim` à 1e-4 mm) ;
- trois **mutations volontaires** du code (mauvaise colonne dans l'affine de coupe, normale par produit
  vectoriel, centre en `nx/2`) sont chacune détectée par au moins un test. Le centre géométrique n'est
  contrôlé que par un stack synthétique, pas par les références Python.

## 2026-10-06 — Lire un ensemble de stacks et les décrire (étape 1c du SVR)

- **Quoi** : **collecter des `Result`**. `chemins.iter().map(|c| Stack::read(c)).collect()` avec un type de
  retour `Result<Vec<Stack>, SvrError>` rassemble tous les succès en un `Vec`, ou s'arrête à la première erreur
  et la renvoie. Le type de retour de la fonction suffit à dire à `collect` quoi construire.
- **Pourquoi ici** : lire les 6 à 9 stacks d'un sujet d'un coup, en s'arrêtant proprement au premier fichier
  fautif.
- **Où** : `read_stacks` dans `crates/medoxide-svr/src/lib.rs`.

- **Quoi** : le **contexte d'erreur**. `SvrError::Core(...)` devient `SvrError::Read { path, source }` : sur un
  ensemble, le message doit nommer le fichier fautif. `map_err` avec une fermeture
  (`|source| SvrError::Read { path: ..., source }`) rattache le chemin à l'erreur du core. Les variantes
  d'`SvrError` connaissent donc toutes leur fichier.
- **Quoi** : une **boîte englobante** alignée sur les axes du monde (`BoundingBox`). Elle se calcule en prenant,
  pour les 8 coins du stack, le minimum et le maximum composante par composante (`Vector3::inf` / `sup`). La
  boucle `for i in [0, nx - 1]` parcourt directement un tableau de deux éléments. `union` combine deux boîtes.
- **Quoi** : une **sous-commande imbriquée** avec `clap` : `medx svr info --input a b c` (`#[command(subcommand)]`
  dans `Svr`, puis un `enum SvrAction`) et `#[arg(long, num_args = 1.., required = true)]` pour accepter
  plusieurs valeurs d'une option.

**Rappel important (étude 02)** : une boîte englobante est un indicateur **faible** de cohérence entre stacks :
deux têtes à 154 mm l'une de l'autre s'y recouvrent encore. La vraie détection viendra des barycentres de masque
(étape 1e). Ici, la boîte décrit la géométrie, elle ne décide de rien.

**Vérifié** (17 tests) : boîtes de stacks synthétiques, y compris à axe x inversé ; ordre conservé et fichier
fautif nommé par `read_stacks` ; **boîtes des 104 stacks identiques à celles que donnent les coins calculés par
nibabel** (écart 0 mm) ; lecture en un seul appel des 15 sujets du jeu de développement, la boîte de l'ensemble
contenant celle de chaque stack. Deux mutations volontaires du code (coins en `nx` au lieu de `nx − 1`, `union`
avec minimum et maximum échangés) sont chacune détectées. **`medx svr info`** : sortie identique, normales et
boîtes comprises, à un recalcul indépendant avec nibabel sur trois stacks d'un même sujet ; erreurs avec le nom
du fichier ; code de sortie 1 en cas d'échec, 2 pour des arguments invalides.

## 2026-10-06 — Le pivot de chaque coupe : masque nettoyé et barycentre (étape 1d du SVR)

- **Quoi** : les **composantes connexes** par **parcours en largeur** (*breadth-first search*). À partir d'un
  voxel du masque, on visite tous ses voisins, puis les voisins de ceux-ci, jusqu'à épuisement : c'est une
  composante. On recommence à partir d'un voxel pas encore vu, et on garde la plus grande. Le voisinage est de
  **26** voxels (faces, arêtes et coins), comme `scipy.ndimage.label` avec `np.ones((3,3,3))`.
- **Quoi** : une **file** faite d'un `Vec` et d'un indice de lecture : on ajoute à la fin les voxels à visiter,
  l'indice `lu` avance dans ce qui reste. Pas de structure spéciale. `masque.indexed_iter()` donne les
  indices avec les valeurs.
- **Quoi** : des **entiers signés pour les voisins**. `a - 1` avec `a = 0` n'existe pas en `usize` (panique) ; on
  passe par `isize`, on teste les bornes, puis on revient en `usize` pour indexer.
- **Pourquoi ici** : de petits îlots parasites (jusqu'à plusieurs % des voxels) déplacent les boîtes
  englobantes ; le barycentre y est peu sensible, mais on le calcule sur le masque propre.
- **Où** : `largest_component`, `BrainMask`, `Stack::set_brain_mask`, `Slice::brain_pivot` dans
  `crates/medoxide-svr/src/lib.rs`.

- **Quoi** : `&mut self` pour **attacher** un masque à un stack existant : `set_brain_mask(&mut self, chemin)`.
  En cas d'échec, le stack reste intact (une méthode qui consommerait `self` le perdrait). Le champ
  `mask: Option<BrainMask>` est `None` tant qu'aucun masque n'est attaché.
- **Quoi** : `Option` comme **réponse honnête**. `Slice::brain_pivot()` rend `None` sans masque : le repli éventuel
  sur le centre géométrique est une décision de l'appelant, jamais silencieuse (un pivot qui changerait de nature
  sans prévenir fausserait les paramètres de translation).
- **Quoi** : `Option::as_ref()` pour lire dans un `Option<BrainMask>` sans le déplacer, et `?` appliqué à un
  `Option` (`self.stack.mask.as_ref()?`) qui fait rendre `None` à la fonction.

**Le pivot P3** (étude 02) : le barycentre 3D du masque nettoyé, pris dans le plan de la coupe `k` (les `(i, j)` du
barycentre, `k` pour la 3ᵉ coordonnée), converti en monde. Garde-fous : le masque doit avoir la **même grille** que
le stack (dimensions, et affine à 1e-3 près, `sform` obligatoire) et ne pas être vide.

**Vérifié** (21 tests, 22 avec le test long) :
- jeu synthétique avec résultat calculé à la main : bloc de 8 voxels, un voxel qui ne le touche que par un
  **coin** (conservé : 26 voisins), un îlot (écarté), barycentre exact à 1e-12 ;
- masque vide, mauvaise affine, mauvaises dimensions, `sform` absent, fichier absent : erreurs claires, stack
  inchangé ;
- **les 96 stacks et leurs masques `medx fetalbet`** : même nombre de voxels conservés que `scipy.ndimage.label`
  (202 276 voxels écartés en tout), barycentre identique (écart 0), **3033 pivots de coupe égaux à numpy à
  2,8e-14 mm** ; le test complet est `#[ignore]` (130 s en debug), une version à un stack sur 8 tourne dans la suite ;
- trois mutations volontaires (voisinage à 6, pivot sans décalage par coupe, plus petite composante) sont
  détectées. La première ne l'est que par les tests synthétiques : sur la version rapide, les masques réels
  ne distinguent pas 6 et 26 voisins (non mesuré sur les 96).

## 2026-10-06 — Repérer les stacks qui ne partagent pas un repère (étape 1e du SVR)

- **Quoi** : les **composantes connexes d'un graphe**, par le même parcours en largeur qu'en 1d. Ici les
  « nœuds » sont les stacks et il y a un lien entre deux stacks si l'écart de leurs barycentres de masque est
  ≤ `d`. On suit les liens de proche en proche : c'est le **chaînage** (A proche de B et B proche de C mettent
  A, B et C ensemble, même si A et C sont plus éloignés).
- **Pourquoi ici** : le repère monde ne reste cohérent qu'au sein d'une série de stacks consécutifs (étude 02 :
  deux sujets sur 15 ont des groupes décalés de 24 et 154 mm). Le **groupe dominant** servira à construire le
  volume initial, sans recalage stack-à-stack au départ (principe validé).
- **Où** : `group_stacks`, `StackGroups`, `DEFAULT_GROUP_GAP_MM`, `Stack::brain_barycenter_world` dans
  `crates/medoxide-svr/src/lib.rs` ; `medx svr info --input ... --mask ...`.

- **Quoi** : **aucune information du JSON** n'intervient : géométrie et masques seulement. Le seuil
  (18 mm) est **provisoire** : plus grand écart au sein d'un groupe 13 mm, plus petit entre groupes 23 mm, soit
  10 mm de marge seulement ; fixé après avoir vu les données.
- **Quoi** : `Fn` contre `FnMut` (le compilateur l'a expliqué) : une fermeture qui **modifie** une variable de son
  environnement (un compteur) doit être `FnMut` ; `Fn` ne fait que lire. `impl FnMut(...) -> bool` en paramètre.
- **Quoi** : `sort_by_key(|g| (std::cmp::Reverse(g.len()), g[0]))` trie par taille décroissante puis plus petit
  indice ; `Vector3::push(1.0)` ajoute la coordonnée homogène (rend un `Vector4`) ; `values_mut()` donne un accès
  modifiable aux valeurs d'une table de hachage ordonnée (`BTreeMap`).
- **Quoi** : un stack sans masque donne `SvrError::NoMask`, jamais un repli silencieux.

**Vérifié** (24 tests réussis dans `medoxide-svr`, plus 2 tests longs `#[ignore]`) :
- jeu synthétique : chaînage (0–10, 10–20 liés alors que 0 et 20 sont à 20 mm pour un seuil de 15), seuil inclusif
  (à exactement 10 mm avec un seuil de 10 : liés ; avec 9,9 : séparés), ordre (plus grand groupe d'abord, puis plus
  petit indice), liste vide, symétrie de la matrice de distances ;
- **15 sujets** : groupes identiques à ceux de la référence Python (13 sujets à un seul groupe, deux sujets à deux
  groupes de tailles 4+2 et 5+4) et distances identiques à 4,4e-14 mm ;
- `medx svr info --mask` : sortie identique à la référence Python sur trois sujets ;
- trois mutations volontaires (pas de chaînage, seuil strict, plus petit groupe d'abord) sont détectées. Les deux
  premières ne le sont que par les tests synthétiques : sur les données réelles, chaînage et comparaison au point
  de départ donnent les mêmes groupes.

**Erreur de ma part, corrigée** : mon premier test comparait mal les groupes parce que le fichier de référence
liste les stacks groupe par groupe et non par indice ; je l'ai pris pour un défaut du code Rust avant de lire le test.

## 2026-10-07 — Lire un volume en un point du monde (étape 2a du SVR)

- **Quoi** : l'**interpolation trilinéaire**. La valeur en un point est la moyenne pondérée des **8 voxels voisins**,
  les poids étant les fractions de distance sur chaque axe (`1 - t` d'un côté, `t` de l'autre, sur x puis y puis z).
  Elle est **exacte pour une fonction linéaire** des indices, ce qui donne un test sans référence externe.
- **Pourquoi ici** : une coupe simulée a besoin de la valeur de la reconstruction `V` à des positions arbitraires,
  qui ne tombent presque jamais sur un centre de voxel. Choix de l'étude 04 : trilinéaire plutôt que voxel le plus
  proche (pas d'erreur d'arrondi de position, fonction continue de la pose, utile au recalage par gradient).
- **Où** : `Volume`, `Volume::sample` dans `crates/medoxide-svr/src/lib.rs`.

- **Quoi** : la **matrice inverse**. Pour passer d'un point du monde à des indices de voxel continus, on applique
  l'inverse de l'affine ; `Matrix4::try_inverse()` rend un `Option` (`None` si la matrice est singulière), que
  `Volume::new` transforme en erreur (`SingularVolumeAffine`). On vérifie aussi que tout est fini.
- **Quoi** : « dehors » est une **réponse, pas une valeur**. `sample` rend `None` hors de la zone entre les centres du
  premier et du dernier voxel de chaque axe (un des 8 voisins manquerait) : on ne fabrique pas de zéro. La
  comparaison `!(v >= a && v <= b)` est vraie aussi pour `NaN`, qui échoue à toute comparaison.
- **Quoi** : `[0, 1, 2].map(|a| ...)` construit un tableau de 3 éléments en appliquant une fermeture à chaque
  élément ; `clamp(min, max)` borne une valeur ; `Vector3::from_fn`.

**Défaut trouvé par les tests et corrigé** : un point situé exactement sur le dernier centre de voxel sortait de la
grille, car l'aller-retour monde → indices par une affine avec rotation donne `3,0000000000000004` au lieu de `3`.
`sample` accepte désormais 1e-9 voxel de tolérance au bord (`GRID_BOUNDARY_TOLERANCE`), sans sens physique, puis ramène
la coordonnée sur le bord.

**Critère 1 de l'étude 04, scindé avant la mesure** : contre `scipy.ndimage.map_coordinates` (même correspondance
monde → indices, interpolation indépendante) : écart relatif au contraste < 1e-5 ; contre SimpleITK
(`EvaluateAtPhysicalPoint`, qui valide aussi l'orientation) : < 1e-3, seuil moins strict parce qu'ITK construit sa
géométrie avec `pixdim` (écart de 2,6e-4 mm mesuré à l'étape 1b).

**Vérifié** (5 nouveaux tests) : sur 4 paires de stacks réels (volume = stack axial, points = pixels de coupes du stack
coronal du même sujet, affines obliques à déterminant négatif), **97 340 points comparés** : écart relatif au contraste
de **0** avec scipy et de **2,1e-5** avec SimpleITK, et le domaine « dans la grille » de Rust est identique à celui de la
référence, point par point (0 incohérence). Fonction linéaire exacte à 1e-5 avec une affine tournée, mise à l'échelle et
à déterminant négatif ; dehors (y compris `NaN`, 1e12, un demi-voxel avant le premier centre) donne `None` ; affine
singulière refusée ; axe d'un seul voxel. Trois mutations volontaires (poids échangés, voisin le plus proche, affine
directe à la place de l'inverse) sont détectées.

---

## 2026-10-07 — La réponse impulsionnelle d'une coupe (étape 2b du SVR)

- **Quoi** : la **PSF** (réponse impulsionnelle). Un pixel de coupe n'est pas la valeur du volume en un point : c'est une
  moyenne pondérée du volume autour du centre du pixel. On prend une **gaussienne** `σ = FWHM / 2,3548`, de FWHM
  `1,2 ×` la taille du pixel dans le plan et égale à l'épaisseur hors plan. Sur le jeu de développement : σ de 0,32 à
  0,43 mm dans le plan, 1,27 à 1,49 mm hors plan, une PSF très allongée selon la normale.
- **Quoi** : une **covariance tournée**. La gaussienne est diagonale dans le repère de la coupe (u, v, normale) ; dans
  le monde, `Σ = L · diag(σ²) · Lᵀ`, `L` ayant pour colonnes les axes de la coupe. Une erreur d'orientation ne fait pas
  planter : elle donne des coupes fausses, d'où une référence analytique indépendante du code.
- **Quoi** : une gaussienne **discrète**, c'est-à-dire des échantillons (décalage, poids) sur une grille régulière du repère
  de la coupe, tronquée par une boule, poids normalisés à une somme de 1. `Vec<PsfSample>` construit par trois boucles
  imbriquées ; `Psf::new` rend un `Result` (σ non fini ou ≤ 0 refusé, `!(s > 0.0)` attrape aussi `NaN`).
- **Où** : `Psf`, `PsfSample`, `Slice::psf` dans `crates/medoxide-svr/src/lib.rs`.

**Défaut trouvé par la mesure, avant tout réglage « à l'œil »** : mes réglages a priori (pas 1 σ, coupure 3 σ, comme
NiftyMIC) donnaient **1,5 % d'erreur** sur l'analytique (critère : 1 %), et la covariance des échantillons ne valait que
**0,93** de la continue. Deux causes distinctes, mesurées sur une grille de réglages et des volumes gaussiens de largeur
0,6 à 2,5 mm : (1) la boule 3D coupée à 3 σ emporte 7 % de la variance ; (2) un pas de 1 σ est trop grossier hors plan
(σ ≈ 1,5 mm est plus grand qu'un voxel). Réglage retenu, **choisi après avoir vu ces mesures** : pas **0,75 σ**, coupure
**4 σ**, soit 619 échantillons par pixel et une covariance à 0,9935 de la continue. Limite connue : pour des structures
plus étroites qu'un voxel (0,4 mm), l'erreur reste de 4e-2. Le coût (619 échantillons par pixel) sera à réexaminer à
l'étape 2c.

**Critère 4 de l'étude 04** : pour un volume gaussien (covariance `Σ_b` anisotrope et tournée), la convolution par la
PSF vaut exactement `√(|Σ_b| / |Σ_b+Σ_psf|) · exp(−½ (p−c)ᵀ (Σ_b+Σ_psf)⁻¹ (p−c))`. Erreur maximale rapportée au maximum :
**1,0e-3** pour les coupes axiale, coronale, sagittale, oblique et oblique à déterminant négatif (critère 1e-2). La
covariance attendue est reconstruite **dans le test** à partir de l'affine qu'il fabrique, donc une erreur d'axe dans
`Slice::psf` ne passe pas inaperçue.

**Vérifié** (7 nouveaux tests) : sur les 96 stacks réels (affines obliques, déterminant négatif), la variance de la PSF
le long de la normale et des axes du plan égale σ² à 1e-5 près ; somme des poids 1, moyenne nulle. Quatre mutations
volontaires (normale remplacée par un axe du plan, σ permutés, mauvais σ dans les échantillons, facteur 1,0 au lieu de 1,2)
sont détectées, et un test vérifie qu'une covariance fausse (axes permutés) est rejetée (écart > 5e-2).

---

## 2026-10-07 — Simuler une coupe et son adjoint (étape 2c du SVR)

- **Quoi** : un **opérateur linéaire jamais construit**. Simuler une coupe, c'est `y = A · x` (`x` : le volume ; `y` : les
  pixels). Pour un pixel, chacun des 619 échantillons de PSF tombe en un point du monde ; le trilinéaire le répartit sur 8
  voxels ; on obtient des couples (voxel, coefficient), les lignes de la matrice creuse `C`. Normalisation `A = D⁻¹ C` :
  on divise chaque ligne par sa somme `W`, ce qui donne la **partition de l'unité** (volume constant → coupe constante, y
  compris aux bords) et une **couverture** (part de la PSF qui tombe dans le volume) rendue avec la coupe.
- **Quoi** : l'**adjoint est la transposée**. `Aᵀ y` (pour la reconstruction) répartit `y_p / W_p` sur les voxels avec les
  **mêmes coefficients**. Pour que ce soit exact par construction, une seule fonction (`for_each_pixel`) génère les
  coefficients, et l'avant et l'arrière ne font que les consommer ; `Volume::sample` s'appuie lui aussi sur le même
  générateur trilinéaire (`trilinear`).
- **Quoi** : une fermeture passée en argument, `impl FnMut(usize, usize, &[([usize; 3], f64)], f64)`, appelée pour chaque
  pixel ; `FnMut` parce qu'elle modifie ce qu'elle capture (le tableau de sortie). Un `Vec` réutilisé d'un pixel à l'autre
  (`clear()` garde la capacité) évite des milliers d'allocations.
- **Où** : `Volume::simulate_slice`, `Volume::back_project`, `SimulatedSlice` dans `crates/medoxide-svr/src/lib.rs`.

**Critères** (fixés avant le code) et résultats :
- **Test de l'adjoint** `⟨Ax, y⟩ = ⟨x, Aᵀy⟩`, `x` et `y` aléatoires, 3 coupes obliques d'un stack à déterminant négatif,
  avec pixels de couverture nulle, partielle et complète : écart relatif **≤ 3,2e-7** (critère 1e-5).
- **Partition de l'unité** : volume constant 7,5 → coupe égale à 7,5 sur tous les pixels couverts (écart 0), `0` ailleurs.
- **Fonction linéaire du monde** : traverse l'opérateur au centre des pixels pleinement couverts avec un écart de **3,2e-7**
  (critère 1e-4) ; valide position, orientation et géométrie de bout en bout.
- **Gaussienne sur une vraie grille** (voxels de 0,5 mm, covariance tournée, coupe oblique) : **8,7e-3** du maximum
  (critère 2e-2, fixé pour inclure l'interpolation de la grille).
- Coupe hors du volume : couverture et valeurs nulles, l'adjoint ne projette rien.

**Vérifié par mutation** : 4 mutations sur 5 sont détectées (adjoint sans division par `W` ; avant sans normalisation ;
décalages de PSF non convertis en indices de voxel ; coefficients sans le poids de l'échantillon). La 5ᵉ (signe des
décalages inversé) n'est pas détectable : la PSF est symétrique, l'opérateur est identique (mutant équivalent).

**Coût mesuré** (release, un cœur, stack réel, coupe de 384×384) : **0,88 s** à l'aller, **0,85 s** au retour, 619
échantillons par pixel. À cette vitesse, une itération sur ~150 coupes coûterait plus de 2 min par sens : parallélisation
(`rayon`) et/ou réduction de l'échantillonnage à envisager avant l'étape 4, pas ajoutés maintenant.

---

## 2026-10-07 — Comparer notre opérateur à celui de NeSVoR (étape 2d du SVR)

- **Quoi** : valider contre une **implémentation externe exécutée, pas copiée**. `scripts/make_reference_acquisition.py`
  charge `slice_acquisition_torch` depuis un clone local de NeSVoR (MIT) et lui fait simuler des coupes réelles ; un test
  Rust (ignoré, à lancer en `--release`) compare nos coupes aux siennes. Aucune ligne de NeSVoR n'est dans le dépôt.
- **Quoi** : le vrai travail est la **traduction de conventions**, établie par lecture de son code : volume `(D, H, W)` =
  `(z, y, x)` isotrope et centré en unités de voxel ; position d'un pixel = `R · (local + t)` (la translation est appliquée
  *avant* la rotation) ; PSF sur une grille entière de voxels, orientée par `R` ; positions arrondies au voxel le plus proche ;
  normalisation par la somme des poids (seuil 1e-2). Notre repère monde RAS+ devient son repère centré en choisissant
  un volume aligné sur les axes du monde ; `t` se déduit de l'affine de la coupe en résolvant `R t = pos0 + R c_s`
  (pas par transposition, car les colonnes d'une affine réelle ne sont orthogonales qu'à 1e-3 près : 0,1 mm d'erreur).
- **Où** : `scripts/make_reference_acquisition.py`, test `simulated_slices_match_nesvor_acquisition_operator`.

**Critère 5 de l'étude 04** : corrélation des coupes simulées ≥ 0,99 (à rapporter, pas à forcer). Mesuré sur **4 sujets réels,
23 coupes, 588 800 pixels pleinement couverts des deux côtés** (volume isotrope de 0,8 mm tiré du stack axial, coupes du
stack coronal, affines obliques à déterminant négatif) :

| PSF de notre opérateur | corrélation min / médiane | écart quadratique relatif médian / max |
|---|---|---|
| σ identiques à NeSVoR (1,2067 × pixel dans le plan) | 0,9990 / 0,9997 | 1,5 % / 2,3 % |
| notre réglage (1,2 × pixel) | 0,9990 / 0,9997 | 1,5 % / 2,2 % |
| *témoin* : σ hors plan appliqué le long de u (mal orienté) | 0,9874 / 0,9946 | 6,3 % / 10,5 % |
| *témoin* : sans PSF (échantillonnage ponctuel) | 0,9799 / 0,9936 | 6,8 % / 11,5 % |

**Lecture honnête** : le critère de 0,99 est atteint, mais il est **peu discriminant** : un opérateur mal orienté ou sans PSF
passe presque le même seuil (min 0,987 et 0,980). Le discriminant utile est l'**écart quadratique relatif** : 1,5 % pour une
PSF correcte contre 6 à 7 % pour les témoins. Les 1,5 % résiduels sont compatibles avec l'arrondi au voxel le plus proche de
NeSVoR (jusqu'à 0,4 mm, de l'ordre de σ dans le plan) et sa PSF tronquée à 9 × 3 × 3 voxels ; je n'ai **pas** isolé cette cause
par une expérience. Les deux réglages de σ dans le plan (1,2 et 1,2067) sont indiscernables.

**Coût comparé** : NeSVoR sur CPU (torch, plusieurs fils) : 0,1 s pour un bloc de 160 × 160 pixels, soit ≈ 4 µs par pixel ;
notre opérateur sur un cœur : ≈ 6 µs par pixel. Le coût mesuré en 2c est donc du même ordre que celui de NeSVoR sur CPU ;
NeSVoR gagne surtout par le GPU (noyau CUDA) et le parallélisme.

---

## 2026-10-07 — Le trilinéaire en tenseurs Burn (étape 3a, sous-étape 1 du SVR)

- **Quoi** : un **tenseur Burn**. Dans la version utilisée (0.22 pré-version), `Tensor<D>` est un tableau de **rang `D`**
  fixé à la compilation, de type flottant par défaut (`Tensor<D, Int>` pour des entiers). Il n'a plus de paramètre de backend :
  c'est un objet **`Device`** qui choisit où le calcul se fait, à l'exécution (`Device::flex()` : CPU en Rust pur, utilisé par
  les tests ; `wgpu` : GPU). Tous les tenseurs d'un calcul vivent sur le même `Device`. (`Device::ndarray()` et `to_vec` sont
  dépréciés dans cette version : `flex` et `try_to_vec`.)
- **Quoi** : écrire un calcul **pour qu'on puisse le dériver**. L'interpolation trilinéaire de la sous-étape 2a est refaite en
  opérations de tenseurs : `floor` donne l'indice du voxel (non différentiable, ce sont des entiers) ; la fraction
  `t = c − floor(c)` (différentiable) porte le gradient par rapport à la **position**, comme dans `grid_sample` de PyTorch ;
  `select(0, indices)` lit les voxels et transmet le gradient aux **valeurs** du volume. Les 8 coins se traitent par une boucle
  sur les bits de `0..8`.
- **Quoi** : un tenseur ne répond pas `None`. La fonction rend **deux tenseurs** : les valeurs et un masque 0/1 `inside` ;
  les points dehors sont ramenés au bord (`clamp`) pour que la lecture reste valide et leur valeur est ignorée par le masque.
- **Où** : `crates/medoxide-svr/src/diff.rs` (`trilinear_sample`, `TrilinearSample`) ; première dépendance `burn` de
  `medoxide-svr` (backend `flex` en dev-dépendance, pas d'autodiff avant la sous-étape où on dérive).

**Critère** (fixé avant le code) : mêmes valeurs que `Volume::sample` à 1e-5 et même « dans la grille », sur des points tirés
au hasard dedans et dehors. **Mesuré** : écart max **9,8e-7** (grille 22×20×18, 310 points dedans), 3,4e-7 (axe d'un seul voxel),
1,2e-7 (2×3×2). Fonction linéaire exacte à 1e-4 ; centres du premier et du dernier voxel dedans, valeur exacte. Écart attendu :
`Volume` est en `f64`, Burn en `f32`.

**Défaut de mon premier test, corrigé avant de conclure** : sur les grilles à un axe d'un seul voxel et les très petites grilles,
**aucun point** tiré au hasard n'était dedans (0 sur 400), donc le test ne vérifiait pas le cas qu'il prétendait vérifier. Les
points sont maintenant tirés pour moitié dans la grille (200 dedans sur 400).

**Vérifié par mutation** (4 sur 4 détectées) : poids `t` et `1−t` échangés ; pas d'indice aplati échangés ; voisin non borné (axe
d'un seul voxel) ; masque sans borne supérieure.

---

## 2026-10-07 — La pose d'une coupe et le premier gradient automatique (étape 3a, sous-étape 2 du SVR)

- **Quoi** : un **vecteur de rotation** `ω` (axe = direction, angle `θ = ‖ω‖`) et sa matrice par la **formule de Rodrigues** :
  `R = I + (sin θ / θ) K + ((1 − cos θ) / θ²) K²`, `K` étant la matrice antisymétrique de `ω` (construite comme `Σ ωᵢ Eᵢ`
  avec trois générateurs constants). Pas d'angles d'Euler : pas d'ordre d'axes à choisir, pas de blocage de cardan.
- **Quoi** : un **piège de l'autodiff**. En `ω = 0`, point de départ de tout recalage (delta nul), les deux fractions valent `0/0`.
  Avec `mask_where` (le `if` des tenseurs), la branche non retenue est quand même dérivée : un `NaN` y contamine le gradient. Deux
  parades : la **série de Taylor** pour `θ² < 1e-2` (en `f32`, `1 − cos θ` perd presque toute sa précision aux petits angles),
  et un **argument « sûr »** (1) pour la branche exacte là où la série est retenue. **Prouvé** : sans l'argument sûr, les trois
  gradients de rotation valent `NaN` en pose nulle, et les trois de translation restent corrects.
- **Quoi** : la **pose en delta** `x' = c + R(ω)(x − c) + t` autour du pivot `c`. Paramètres `(φ, t)` : `ω = φ / s`. **Échelle
  `s = √(2/3) · r_rms`** (et non `r_rms` comme je l'avais écrit à l'étude 05) : pour un axe unité `e`, un point à `d` du pivot se
  déplace de `‖e × d‖`, de carré moyen `(2/3)‖d‖²` sur les trois axes ; une unité de `φ` déplace donc les points de 1 mm en moyenne
  quadratique, comme une unité de `t`.
- **Quoi** : l'**autodiff de Burn**, première utilisation : `Device::flex().autodiff()`, `require_grad()` sur le vecteur des 6
  paramètres, `backward()` sur la perte, `grad(&gradients)` pour lire. Le `Tensor<D>` sans paramètre de backend de cette version.
- **Où** : `rotation_matrix`, `apply_pose`, `rotation_scale_mm` dans `crates/medoxide-svr/src/diff.rs`.

**Critères** (fixés avant le code) et résultats :
- **Rodrigues contre `Rotation3::from_scaled_axis` de nalgebra** (f64), 300 vecteurs dont 0, 1e-9, de part et d'autre du seuil de la
  série (0,0999 et 0,1001 rad) et presque π : écart max **2,6e-7** ; orthonormalité et déterminant +1 à **5,7e-7** (critère 1e-5).
- **Pivot** invariant sans translation (écart < 1e-4 mm), déplacé de `t` sinon.
- **Équivalence mm** sur un nuage isotrope de 4 000 points : translation exactement 1,0000 mm par unité ; rotation **0,9999 mm** en
  moyenne sur les trois axes (0,9944 / 1,0061 / 0,9992 axe par axe, fluctuation d'échantillonnage), critère 2 %.
- **Gradient automatique contre différences finies centrées** (f64), en `p = 0`, en un point quelconque et pour une grande
  rotation : écart relatif **1,3e-7, 2,4e-7 et 1,8e-7** (critère 1e-3) ; fini en `p = 0`.

**Vérifié par mutation** (5 sur 5 détectées) : branche exacte sans argument sûr (`NaN`) ; rotation inverse (`R` au lieu de `Rᵀ`) ;
échelle inversée ; échelle `r_rms` au lieu de `√(2/3) r_rms` ; translation oubliée.

---

## 2026-10-07 — La corrélation normalisée par coupe (étape 3a, sous-étape 3 du SVR)

- **Quoi** : la **NCC** (corrélation de Pearson) entre les intensités d'une coupe et celles du volume échantillonné aux mêmes
  pixels : `Σ w (a − ā)(b − b̄) / √(Σ w (a − ā)² · Σ w (b − b̄)²)`, moyennes pondérées. Elle vaut 1 pour `b = α a + β` avec `α > 0`
  et −1 si `α < 0` : **invariante à l'échelle et au décalage d'intensité de chaque image**, ce qui compte tant que le facteur
  d'intensité propre de chaque coupe est inconnu (étape 4c). La perte sera `−NCC`.
- **Quoi** : un **poids par pixel** (masque cérébral × `inside` de la sous-étape 1) : un poids nul retire le pixel (son gradient est nul), un
  poids 2 équivaut à un pixel dupliqué.
- **Quoi** : la **dimension de lot**. Les tenseurs ont la forme `[S, P]` (S coupes, P pixels) et les sommes portent sur les pixels
  (`sum_dim(1)`) : chaque coupe a sa NCC et son gradient indépendants, ce qui permet de recaler toutes les coupes en même temps
  sans `rayon`.
- **Quoi** : un second **piège de l'autodiff**, celui du `0/0` : une coupe constante ou un masque vide a une variance nulle. Une constante
  `1e-8` sous la racine donne alors une NCC de 0 et un gradient fini ; sans elle, `NaN`.
- **Choix à rouvrir** : NeSVoR utilise la NCC **au carré** (vérifié dans son code), insensible au signe ; je garde la NCC signée pour
  qu'un contraste inversé ne passe pas pour un bon alignement. À comparer à l'étape 3c, non tranché par une mesure.
- **Où** : `ncc` dans `crates/medoxide-svr/src/diff.rs`.

**Critères** (fixés avant le code) et résultats :
- **Valeur contre numpy** (`np.cov(a, b, aweights=w)`, 8 points) : 0,95670027 contre 0,95670034 (écart 7e-8, `f32`) ; cas calculable
  à la main (1,2,3,4 contre 1,3,2,4) : 0,8.
- **Propriétés** : ±1 pour une relation affine croissante ou décroissante ; invariance à `α a + β` sur l'une ou l'autre image
  (1e-5) ; un pixel de poids nul sans effet ; poids 2 = pixel dupliqué.
- **Lot** : chaque ligne égale la même coupe calculée seule.
- **Dégénéré** : coupe constante et masque vide donnent NCC = 0, valeur et gradient finis.
- **Gradient automatique contre différences finies** (f64), par rapport à `b` : écart relatif **5,2e-7** (critère 1e-3).

**Vérifié par mutation** (5 sur 5 détectées) : moyenne non pondérée ; covariance non pondérée ; sans constante de stabilité ; NCC au
carré ; variance de `b` non pondérée.

---

## 2026-10-07 — Le coût complet d'une coupe (étape 3a, sous-étape 4 du SVR)

- **Quoi** : la **chaîne complète** : centres des pixels dans le monde → pose (sous-étape 2) → indices de voxel par l'inverse de
  l'affine du volume (`x.matmul(Mᵀ) + b` pour des lignes de points) → trilinéaire (sous-étape 1) → NCC pondérée (sous-étape 3). Le
  gradient par rapport aux 6 paramètres traverse toute la chaîne : l'autodiff l'enchaîne sans une ligne de plus. `VolumeTensors`
  convertit un `Volume` en tenseurs ; `slice_ncc` rend la NCC d'une coupe pour une pose.
- **Quoi** : une dérivée **presque partout**. Le trilinéaire est continu mais **affine par morceaux** : sa dérivée saute quand un point
  franchit un plan de voxels. Conséquence pratique, mesurée : l'écart entre le gradient automatique et les différences finies
  **décroît comme le pas** (1,4e-2 à `h = 1e-2`, 1,4e-3 à `1e-4`, 2e-6 à `1e-6`) jusqu'à la limite de l'autodiff en `f32`. Les
  différences finies à pas moyen ne sont donc pas un oracle de précision ici.
- **Quoi** : l'arrondi **cache** une erreur. `Volume::sample` rend un `f32` : avec lui comme référence, l'écart remontait à petit pas
  (3,6e-3 à `h = 1e-5`), ce qui ressemblait à un défaut du gradient. La référence est maintenant en **`f64` exact**
  (`Volume::trilinear` sans l'arrondi final) et le gradient converge, ce qui a prouvé que l'autodiff était juste. Le test fixe `h = 1e-6`.
  Le critère (1e-3) n'a pas été relâché : le premier échec venait du pas et de la référence, pas du critère.
- **Défaut de mon test trouvé par mutation** : l'affine de l'atlas est **diagonale** (−0,8, −0,8, 0,8), donc l'oubli de la transposition
  de l'inverse n'avait **aucun effet** et la mutation a survécu. L'atlas est maintenant tourné par une rotation arbitraire dans le
  monde (mêmes voxels, affine oblique) : la même mutation donne alors une NCC de 0,04 au lieu de 1,0.
- **Où** : `VolumeTensors`, `slice_ncc` dans `crates/medoxide-svr/src/diff.rs` ; données de test : atlas fœtal de Gholipour (CRL,
  Boston Children's Hospital, STA21, 0,8 mm isotrope), copie **locale** dans `data/atlas/gholipour/` (hors de Git ; usage autorisé).

**Critères** (fixés avant le code) et résultats, sur une coupe oblique de 56 × 56 pixels (2 379 dans le masque) de l'atlas tourné :
- **Valeur contre une référence `f64` indépendante** (nalgebra, coefficients trilinéaires validés, NCC en `f64`), 5 poses dont une
  qui envoie la moitié de la coupe hors du volume : écart < 1e-4 (NCC 0,269124 contre 0,269125 en pose nulle).
- **Gradient automatique contre différences finies `f64`**, 3 poses : **1,5e-6, 1,9e-6, 2,1e-6** (critère 1e-3).
- **Bout en bout** : NCC **1,000000** à la pose vraie (4 mm de rotation équivalente, 2 mm de translation), gradient **4,2e-7** contre
  **0,106** à la pose nulle ; le coût baisse dans les 6 directions de 0 à ±5.

**Vérifié par mutation** (5 sur 5 détectées, après correction du test) : inverse non transposé ; décalage de l'inverse oublié ; masque
sans l'indicateur « dans le volume » ; pose opposée ; pivot ignoré.

---

## 2026-10-07 — Recaler une coupe avec Adam de Burn (étape 3a, sous-étape 5 du SVR)

- **Quoi** : la **boucle d'optimisation**. À chaque itération : NCC à la pose courante, perte = −NCC, `backward()`, mise à jour par
  **Adam** (moyenne glissante du gradient et de son carré : chaque paramètre avance d'un pas voisin de `lr`, quelle que soit l'échelle
  de son gradient ; adapté parce que les 6 paramètres ont désormais la même unité, le mm).
- **Quoi** : les types de Burn qui portent l'optimisation. Un **`Module`** (`#[derive(Module)]`) contient des **`Param`**, tenseurs
  qui portent un identifiant et auxquels `backward` associe un gradient ; `GradientsParams::from_grads(grads, &module)` extrait les
  gradients de ce module ; `optimiseur.step(lr, module, grads)` rend le module mis à jour. Choisis plutôt qu'une boucle manuelle parce que
  l'INR de l'étape 4b en aura besoin avec un vrai réseau (ajout de la fonction `optim` de Burn, qui active déjà l'autodiff).
- **Quoi** (ownership) : `step` **consomme** le module, alors que `from_grads` l'emprunte : écrire les deux dans le même appel est
  refusé par le compilateur (« borrow of moved value »). Deux instructions, dans cet ordre, puis on réaffecte `module = …`.
- **Où** : `PoseModule` (privé), `RegistrationConfig`, `RegistrationResult`, `register_slice` dans `crates/medoxide-svr/src/diff.rs`.

**Protocole, moins circulaire que les sous-étapes précédentes** : la coupe « acquise » est simulée par l'**opérateur complet de l'étape 2**
(PSF orientée selon la normale **vraie** de la coupe déplacée) à partir de l'atlas de Gholipour (tourné, copie locale), puis le recalage
**échantillonne le volume ponctuellement** (sans PSF), comme 4 des 6 dépôts. Le mouvement vrai est tiré comme dans pyrecon (angles et
translations uniformes dans ±amplitude, autour du centre de la coupe) ; TRE = erreur quadratique moyenne sur les pixels du masque entre la
pose estimée et le mouvement vrai. **Limite assumée** : le volume est le même des deux côtés (aucun bruit de reconstruction).

**Critère** (fixé avant le code) : sur 20 poses jamais vues pendant le réglage, ±3° par axe et ±3 mm (plage de pyrecon), TRE finale ≤ 0,5 mm
pour au moins 95 % des poses. **Résultat : 20 sur 20**, TRE moyenne **2,83 mm avant**, **médiane 0,14 mm et pire 0,29 mm après**, en 0,1 s par
coupe en release (123 s en debug : le test complet est `#[ignore]`, un test de fumée à 2 poses reste dans la suite par défaut).

**Réglage** : sur une série de 6 poses distincte (graine différente), cinq combinaisons de pas (0,1 à 1) et d'itérations (150 à 300), avec ou
sans décroissance, donnent des TRE **identiques à 0,01 mm près** : l'optimiseur atteint le même minimum, et les 0,13 à 0,28 mm restants sont un
**biais du modèle** (coupe lissée par la PSF contre échantillonnage ponctuel), pas un défaut d'optimisation. Retenu : pas 0,3, 150 itérations,
pas constant.

**Capture, exploration non forcée** (30 poses par amplitude, graine différente, volume sans bruit) : succès **97 % à ±3°/mm**, **67 % à ±6**,
**23 % à ±10**, **10 % à ±15**, **0 % à ±20** ; au-delà de ±6, le recalage échoue souvent **en s'éloignant** (TRE médiane après supérieure à celle
d'avant : minimum local). Avec un bruit gaussien de 10 % de l'intensité du tissu et une échelle d'intensité modifiée (`0,5 v + 100`) : mêmes taux
(97, 67, 23, 7, 4 %) : la NCC est bien insensible à l'échelle et robuste à ce bruit. À ±20, 4 coupes sur 30 sortent du tissu (masque vide) : le
pipeline devra les écarter et les signaler. **Un seul niveau de résolution ne suffit donc qu'à de petits mouvements** : la pyramide (flou +
sous-échantillonnage, comme NeSVoR) est maintenant motivée par une mesure.

**Erreurs de mon propre test, corrigées** : (1) mon test de fumée exigeait une NCC finale > 0,99, seuil posé sans mesure ; la NCC finale vaut
≈ 0,978 (la PSF rend la coupe différente d'un échantillonnage ponctuel), le seuil est retiré et la NCC seulement rapportée ; (2) mes premières
mutations ne valaient rien, car le test de base échouait déjà ; refaites après correction ; (3) `unwrap` sur un masque vide dans l'exploration à ±20.

**Vérifié par mutation** (3 sur 3 détectées, test de base vert) : perte `+NCC` (la TRE passe de 3,5 à 5,8 mm) ; pas d'apprentissage nul ; mise à
jour des paramètres supprimée.

---

## 2026-10-07 — Premier essai de recalage sur de vrais stacks (étape 3d, version courte)

- **Quoi** : appliquer `register_slice` à de vraies coupes. Les coupes du stack coronal de 9 sujets sont recalées (pivot P3, pixels du masque
  Fetal-BET, un niveau de résolution) contre le stack axial, puis contre le stack sagittal, chacun pris comme « volume ». Ce n'est pas un test de
  justesse (aucune vérité terrain) mais une première mesure de comportement.
- **Quoi** : un **critère faux, détecté en le mesurant**. J'avais prévu de juger les estimations par leur accord entre les deux références
  (RMS de l'écart ≤ 0,5 × RMS du mouvement relatif entre coupes). Mesuré : **1,22**. Mais les stacks de référence ont eux-mêmes du mouvement entre
  leurs coupes, donc deux références produisent deux estimations différentes même si le recalage est parfait : l'accord entre références n'est un
  test de justesse que sur des références **corrigées du mouvement**. C'est la raison d'être de l'alternance recalage / reconstruction dans les six
  dépôts. Le critère est consigné comme **non atteint et non diagnostique**, sans être relâché.
- **Où** : `registration_on_real_stacks_with_two_independent_references` dans `crates/medoxide-svr/src/diff.rs` (ignoré ; `--release --ignored
  --nocapture`) ; protocole et lecture complète dans `docs/svr/etude-05-estimation-mouvement.md` §9 (local).

**Résultats** (208 coupes par référence) : NCC en hausse pour 100 % des coupes (médianes par sujet 0,34-0,80 → 0,52-0,86) ; correction estimée
(RMS sur le masque) de médiane 3,1 mm, p90 7,3 mm, max 20 mm, **22 % au-delà de 6 mm** ; mouvement relatif entre coupes de 0,5 mm (sujets calmes) à 7 mm
(sujets agités) ; accord entre références 1,22 (critère 0,5, indépendance parfaite ≈ 1,41). Les grandes corrections sont tantôt du mouvement réel,
tantôt la distorsion des références : l'essai ne les distingue pas.

**Décision** : la pyramide n'est pas ajoutée. Prochaines mesures proposées : départs multiples (part de coupes bloquées dans un minimum local), puis une
première reconstruction pour boucler recalage et reconstruction.

---

## 2026-10-07 — Diagnostic des minima locaux sur de vrais stacks (étape 3d, diagnostic A)

- **Quoi** : mesurer, sans vérité terrain, si le recalage à un niveau parti de la pose d'en-tête est **bloqué dans un minimum local**. Chaque coupe réelle
  est recalée depuis la pose nulle et depuis 6 poses tirées dans ±5 mm ; on compare la NCC finale du départ nul au meilleur départ. Un meilleur minimum du
  coût existe-t-il ailleurs ? (Pas : est-il plus vrai ?)
- **Quoi** : `RegistrationConfig` reçoit un champ `initial` (pose de départ). Ownership/Rust : la syntaxe `RegistrationConfig { initial: *depart, ..CONFIG_RECALAGE }`
  (« struct update ») recopie les autres champs d'une constante.
- **Où** : `multi_start_diagnostic_on_real_stacks`, `recaler_multi_departs` dans `crates/medoxide-svr/src/diff.rs` ; protocole et lecture dans la fiche locale
  `docs/svr/etude-05-estimation-mouvement.md` §9 bis.

**Résultats** (416 recalages, 9 sujets, 2 références) : meilleur départ meilleur de plus de 0,02 de NCC pour **14,2 %** des coupes (19,0 % à 0,005, 9,6 % à 0,05) ;
4,6 % des coupes à correction ≤ 3 mm, 13,3 % de 3 à 6 mm, **36,3 % au-delà de 6 mm** ; presque tout vient de 4 sujets agités (S02, S03, S10, S14), les cinq autres
sont à 0-1 coupe sur 25. Le meilleur minimum est à **9,2 mm** en médiane de celui du départ nul, et un départ sur 7 seulement l'atteint : bassin étroit.

**Règle fixée avant le calcul** : > 20 % → pyramide ou départs multiples ; < 5 % → inutile. **14,2 % tombe entre les deux** : pas de décision automatique,
présenté à l'utilisateur. Le diagnostic ne dit pas si une pyramide trouverait ces minima.

---

## 2026-10-07 — Repérer les coupes bloquées par un critère simple (étape 3d, voie 2)

- **Quoi** : avant d'écrire une stratégie de départs multiples, vérifier qu'un indicateur **disponible sans les départs multiples** repère les coupes bloquées. Quatre candidats sont
  comparés par leur rappel pour une part donnée de coupes marquées ; le seuil est choisi **en laissant un sujet de côté** (choisi sur 8 sujets, évalué sur le 9ᵉ) pour ne pas
  l'ajuster sur les coupes qu'il doit juger.
- **Résultat** : la **NCC finale absolue** du recalage depuis la pose d'en-tête est de loin le meilleur indicateur (rappel 84,7 % en marquant 20 % des coupes, 98,3 % pour 35 %), loin devant
  la NCC relative à la médiane du stack (57,6 / 66,1 %) et l'amplitude de la correction (52,5 / 74,6 %). Médiane de la NCC finale : **0,53 pour les coupes bloquées, 0,81 pour les autres**.
- **Règle « NCC finale < τ »** avec τ ≈ 0,64 (stable de 0,633 à 0,640 d'un pli à l'autre) : **17,3 %** des coupes marquées, **47 bloquées sur 59 retrouvées (79,7 %)** : le critère
  fixé avant (≥ 80 %) est **manqué de 0,3 point**, c'est-à-dire d'une coupe ; je ne l'arrondis pas. Coût moyen ≈ 2,1 recalages par coupe (au lieu de 7 pour tout recaler depuis 7 départs).
- **Limites** : le seuil dépend de ce montage (stack pris comme volume) et sera à recalibrer avec une référence reconstruite ; quatre sujets portent presque toutes les coupes bloquées
  (4 plis informatifs) ; « bloquée » est définie avec seulement 6 départs aléatoires ; une meilleure NCC n'est pas une preuve de pose plus vraie (à vérifier sur mouvement synthétique).
- **Où** : le test `multi_start_diagnostic_on_real_stacks` écrit maintenant une ligne `SLICE` par coupe pour l'analyse ; analyse faite en Python (non versionnée), détail dans la fiche locale §9 ter.

---

## 2026-10-07 — Recalage robuste : départs multiples sur les coupes suspectes (étape 3a, voie 2)

- **Quoi** : `register_slice_robust`. Un premier recalage depuis la pose d'en-tête ; si sa NCC finale est **inférieure à τ**, on relance depuis `extra_starts` autres poses (tirage uniforme
  dans ±5 mm, générateur xorshift **déterministe** de graine fixée) et on garde la pose de **NCC finale la plus haute**. Par construction, la NCC rendue n'est jamais inférieure à celle d'un
  recalage simple. Les départs sont reproductibles : un test vérifie qu'ils redonnent exactement ceux du diagnostic précédent (graine 8675309).
- **Où** : `RobustConfig`, `RobustResult`, `register_slice_robust`, `departs_deterministes` dans `crates/medoxide-svr/src/diff.rs`.
- **Le seuil dépend du montage** : τ = 0,64 pour un stack réel pris comme volume (mesuré), mais **0,9** pour le montage synthétique, où un bon recalage donne une NCC d'environ 0,98 (la
  PSF rend la coupe différente d'un échantillonnage ponctuel) ; il a été fixé **avant** l'évaluation, sur une graine de réglage distincte (succès de NCC finale ≥ 0,969, échecs ≤ 0,78).

**Validité : la meilleure NCC mène-t-elle à la bonne pose ?** (vérité connue, 30 poses par amplitude, graine 1618) : taux de succès (TRE ≤ 0,5 mm) simple → robuste τ = 0,9 : ±3° /mm
**97 → 100 %** ; ±6 **67 → 97 %** ; ±10 **23 → 63 %** ; ±15 **10 → 20 %**. Le robuste avec τ = 0,9 donne exactement les mêmes taux que le robuste forcé sur toutes les coupes : la détection n'a
rien perdu. Coût moyen : 1,2 / 3,0 / 5,6 / 6,4 recalages par coupe (les coupes qui échouent sont nombreuses aux grandes amplitudes). Critères (fixés avant) : taux jamais plus bas ✔ ; plus haut à ±10 ✔.
Limite : au-delà de ±10, les départs de ±5 mm ne suffisent plus (63 % à ±10, 20 % à ±15) ; une pyramide ou une plage de départs plus large restent à étudier.

**Vraies données** (mêmes 416 recalages que le diagnostic, τ = 0,64, 6 départs) : **74 coupes relancées (17,8 %)**, coût moyen **2,07 recalages** ; **49 coupes bloquées sur 59 récupérées
(83,1 %)** à 0,005 de NCC de leur meilleur départ (critère ≥ 75 % ✔) ; **90,5 %** du gain de NCC total récupéré ; **0** coupe dont la NCC baisse. **Limites** : τ a été choisi sur ces mêmes données
(la procédure « un sujet de côté » donnait 0,633 à 0,640, très stable, mais l'évaluation n'est pas indépendante) ; « bloquée » est définie par les 7 départs du diagnostic (une meilleure NCC
n'est pas une preuve de pose plus vraie sur de vrais stacks : la validité est établie sur le synthétique, pas ici).

**Vérifié par mutation** (3 sur 3 détectées) : seuil inversé ; NCC la plus basse gardée ; départs supplémentaires sans leur pose de départ. Cette dernière n'est attrapée que par un test de
sauvetage (graine 1618, ±6°, 3ᵉ pose : TRE 10,3 mm en simple, 0,18 mm en robuste), ajouté après avoir constaté que le test rapide initial la laissait passer.

---

## 2026-10-07 — La grille de reconstruction et l'adjoint normalisé (étape 4a, sous-étape 1)

- **Quoi** : la **grille** du volume à estimer. Isotrope, **alignée sur les axes du monde** (elle ne dépend d'aucun stack), de coin minimal = boîte englobante des positions monde de tous les
  voxels de masque (nettoyés) de tous les stacks, moins une marge ; `n = ⌈(haut − bas) / résolution⌉ + 1` par axe. La résolution est un paramètre (0,8 mm par défaut, jusqu'à 0,5 mm : 2,6 M voxels pour
  un vrai sujet à 0,8 mm, 10,5 M à 0,5 mm).
- **Quoi** : l'**adjoint normalisé** `x₀ = Σ Aₖᵀ (mₖ ⊙ yₖ) / Σ Aₖᵀ mₖ`. Rétroprojeter les pixels donne une somme qui dépend du nombre de coupes touchant le voxel ; la diviser par la rétroprojection d'un masque de 1 en
  fait une **moyenne pondérée des pixels qui le touchent**. Le dénominateur (le **support**) indique aussi où les données couvrent la grille (seuil 1e-3, sinon 0). Notre `back_project` étant la transposée
  exacte de l'opérateur (étape 2c), la normalisation est cohérente, ce qui n'est pas le cas de NeSVoR ni de SVRTK.
- **Où** : `GridSpec`, `reconstruction_grid`, `NormalizedAdjoint`, `normalized_adjoint` dans `crates/medoxide-svr/src/recon.rs` ; deux nouvelles erreurs `NoStacks` et `InvalidGrid` ; référence
  indépendante `scripts/make_reference_grid.py` (nibabel et scipy).

**Critères** (fixés avant le code) et résultats :
- **Grille** identique à la référence Python sur les trois stacks TRUFI de 3 sujets réels, pour 3 couples résolution / marge (9 grilles : dimensions exactes, coin à 1e-6 mm).
- **Constante** : des coupes d'un volume constant (masque partiel, 60 % des pixels) donnent exactement la constante (écart 0) partout où le support dépasse 1e-3 (13 172 voxels sur 39 200 couverts).
- **Qualité sur l'atlas** (descriptif ; trois stacks axial, coronal, sagittal simulés depuis l'atlas de Gholipour, pixels 0,8 mm, épaisseur 3,5 mm, 186 023 voxels de comparaison) : adjoint normalisé
  **NCC 0,883, PSNR 20,0 dB** ; stacks seuls en trilinéaire : axial 0,853 / 19,8 dB, **coronal 0,900 / 21,2 dB**, sagittal 0,827 / 19,3 dB.

**Lecture honnête** : l'initialisation est meilleure que deux des trois stacks seuls mais **moins bonne que le meilleur** (le coronal). C'est attendu : `Aᵀy` applique la PSF une seconde fois, donc floute encore ; la
reconstruction demande de la déconvolution, c'est ce que le solveur doit apporter. Repère pour le critère d'ensemble (fixé à l'étude 06) : battre le meilleur stack seul (≥ 0,900 et ≥ 21,2 dB), viser NCC ≥ 0,95 et
≥ 22 dB (+2 dB sur l'initialisation). Coût : 20 s pour l'adjoint normalisé de 120 coupes de 188² pixels en release (deux rétroprojections par coupe, numérateur et dénominateur : à fusionner en une seule passe).

**Vérifié par mutation** (5 sur 5 détectées) : marge non ajoutée ; `n` au plancher au lieu du plafond (attrapée seulement par la référence réelle : mon cas calculé à la main tombait sur un entier exact, où les deux
coïncident) ; numérateur sans masque ; coin minimal pris sur le maximum ; dénominateur calculé avec les pixels au lieu du masque.

---

## 2026-10-07 — L'objectif de reconstruction : valeur et gradient (étape 4a, sous-étape 2)

- **Quoi** : l'objectif `f(x) = ½ Σₖ ‖mₖ ⊙ (Aₖ x − yₖ)‖² + (α/2) ‖G x‖²` : attache aux données restreinte aux pixels du masque cérébral, plus Tikhonov du gradient (TK1) ; `G` est le gradient
  discret (différences avant divisées par le pas `h` de la grille). `α` n'est **pas** normalisé par un nombre de pixels ou de voxels : les optimiseurs se comparent ainsi sur un objectif sans mise à
  l'échelle cachée (`α` en intensité²).
- **Quoi** : le **gradient analytique** `Σₖ Aₖᵀ mₖ (Aₖ x − yₖ) + α GᵀG x`. Le premier terme réutilise l'adjoint exact de l'étape 2c ; le second est un Laplacien discret : pour chaque paire de voisins,
  `α (xⱼ − xᵢ)/h²` est ajouté à un voxel et retiré à l'autre.
- **Quoi** : le **domaine**. Les inconnues sont les voxels dont le support de l'adjoint normalisé atteint 1e-3 ; les autres sont fixés à 0, leur gradient est nul, et la régularisation ne lie que des
  paires de voisins tous deux dans le domaine (comme SVRTK et NeSVoR, où le lissage n'agit que là où il y a des données).
- **Où** : `ReconstructionProblem` (`new`, `domain`, `initial_guess`, `evaluate`), `Evaluation` (`data`, `regularization`, `gradient`, `value`) dans `crates/medoxide-svr/src/recon.rs` ; nouvelle erreur `InvalidRegularization`.

**Critères** (fixés avant le code) et résultats :
- **Équivalence avec l'algèbre dense** : la matrice `A` est construite en appliquant l'opérateur à chaque voxel unité du domaine ; `½‖M(Ax − y)‖² + (α/2)‖Gx‖²` et son gradient sont calculés en
  matrices denses (nalgebra). Sur un problème de 202 voxels dans le domaine (1 000 voxels de grille, deux stacks obliques, masques à 70 %) : attache 468,663605 contre 468,663602, régularisation identique, gradient à
  **6,4e-8** relatif (critère 1e-5). Éprouve aussi, au niveau du problème, que l'adjoint est la transposée exacte.
- **Rampe linéaire** : valeur `½α(c/h)² × nombre de paires`, gradient `±αc/h²` aux bords et 0 à l'intérieur ; paires dont un voxel est hors domaine écartées.
- **Hors domaine ignoré** : changer `x` hors du domaine (7,0 puis −123) ne change ni la valeur ni le gradient, exactement.

**Deux erreurs de mon test, corrigées après constat** : (1) l'attente de la rampe oubliait le `1/h²` (le code rendait 2,7, l'attente 10,8, soit un facteur `h² = 4`) : `G` divise par `h`, donc une rampe de
`c` par voxel a une pente `c/h` par mm ; (2) **deux mutations survivaient** (x hors domaine non ignoré, gradient non annulé hors domaine) parce que mon petit problème avait un domaine égal à la grille entière
(125 voxels sur 125) : les vérifications « hors du domaine » étaient vides. Marge portée à 12 mm : 202 voxels dans le domaine, 798 hors du domaine, vérifiés par une assertion. Test de 30 s en debug.

**Vérifié par mutation** (7 sur 7 détectées après correction) : résidu non masqué ; signe du gradient de régularisation inversé ; x hors domaine non ignoré ; pas de division par `h²` ; paire comptée si un seul
voxel est dans le domaine ; gradient non annulé hors du domaine ; régularisation sur la grille entière.

---

## 2026-10-07 — Le gradient conjugué sur les équations normales (étape 4a, sous-étape 3)

- **Quoi** : `f` est quadratique, donc son minimum annule le gradient : `H x = b`, avec `H = Σ AₖᵀMₖAₖ + α GᵀG` (symétrique, définie positive) et `b = Σ AₖᵀMₖyₖ`. Le gradient conjugué résout ce système **sans former
  `H`** : il lui suffit du produit `H p`, qui est le gradient de l'objectif privé de ses données (`y = 0`) évalué en `p` ; et `b = −∇f(0)`. Aucun nouvel opérateur : `evaluate` a une variante sans données.
- **Quoi** : l'algorithme. Résidu `r = b − H x`, direction `p` conjuguée aux précédentes, pas `r·r / p·Hp`, mise à jour de `x` et de `r`. En arithmétique exacte, au plus `n` itérations.
- **Quoi** : **suivre l'objectif sans le recalculer**. Le long d'une itération, `f` diminue exactement de `½ · pas · ‖r‖²` : l'objectif est suivi sans passe supplémentaire, puis vérifié contre `evaluate`.
- **Où** : `ReconstructionProblem::{normal_operator, right_hand_side, conjugate_gradient}`, `CgResult` dans `crates/medoxide-svr/src/recon.rs` ; refactorisation du test dense (helper `systeme_dense`).

**Critères** (fixés avant le code) et résultats, sur le problème dense de 202 voxels de domaine :
- **Solution égale à la solution directe** (LU dense de `AᵀMA + αGᵀG`) : écart **2,7e-8** relatif (critère 1e-4), en **62 itérations** depuis l'adjoint normalisé (tolérance 1e-9 sur le résidu).
- **Objectif décroissant** à chaque itération ; objectif suivi égal à l'objectif recalculé (393,6804 → 347,7245 ; recalculé 347,7245, écart < 1e-6) ; suivi vérifié aussi aux itérations 0 à 4 par des évaluations indépendantes.
- **Résidu** réel `‖∇f‖/‖b‖` = **1,0e-8** (critère 1e-3), recalculé par `evaluate` et non estimé par la récurrence.
- **`H` symétrique** : `qᵀHp = pᵀHq = 0,126863` (à 1e-6) ; `H p` égal au produit dense à 1,8e-8 ; second membre égal au dense.
- **Zéro itération** : le départ restreint au domaine, historique d'une valeur.

**Vérifié par mutation** (6 sur 7 détectées) : récurrence de l'objectif de signe inversé ; coefficient `β` inversé ; résidu mis à jour avec le mauvais signe ; départ non restreint au domaine ; `H p` calculé avec les données ;
second membre de signe inversé. La septième (pas calculé avec `r` au lieu de `p`) **survit parce qu'elle est équivalente** : `p_{k-1}` est conjuguée à `p_k`, donc `r_k·Hp_k = p_k·Hp_k` exactement, à l'arrondi près.

**Coût** : chaque itération = une simulation et une rétroprojection de toutes les coupes. Sur l'atlas (120 coupes de 188² pixels) cela ferait ≈ 48 s par itération sur un cœur : l'évaluation sur l'atlas attend la sous-étape de performance
(pixels limités au masque, `rayon`, fusion des deux rétroprojections).

---

## 2026-10-07 — Performance de l'opérateur : masque, passe fusionnée, `rayon` (étape 4a, sous-étape 4)

- **Quoi** : trois changements, mesurés **séparément** sur l'atlas (3 stacks, 120 coupes de 188² pixels, grille de 98 × 111 × 96) en release : (1) l'opérateur ne parcourt que les **pixels du masque** (140 393 sur
  4 241 280, soit 3,3 %) ; (2) une **passe fusionnée** : le résidu `A x − y` et sa rétroprojection se calculent pendant que les coefficients du pixel sont en mémoire, au lieu de les générer deux fois (aller et retour), et
  l'adjoint normalisé fait numérateur et dénominateur en une passe ; (3) **`rayon`** répartit les coupes sur les 12 cœurs.
- **Quoi** : **`rayon`** et la sûreté de Rust. `par_iter()` remplace `iter()` et répartit les éléments sur un pool de fils avec « vol de travail ». Toutes les coupes écrivent dans le même volume, et Rust interdit ces
  écritures concurrentes sans protection (course aux données, refusée à la compilation). Schéma `fold` puis `reduce_with` : chaque tâche accumule dans **son propre volume**, puis on additionne les volumes (comme les
  accumulateurs par tâche de SVRTK).
- **Où** : `Volume::{simulate_slice_masked, back_project_masked, normal_pass_masked, back_project_with_weight}` dans `lib.rs` ; `coupes_avec_masque`, parallélisation de `normalized_adjoint` et de `evaluate_with` dans `recon.rs` ;
  dépendance `rayon` (workspace et crate `medoxide-svr`).

**Mesures** (release, atlas) :

| | départ | masque + passe fusionnée | + `rayon` | gain total |
|---|---|---|---|---|
| adjoint normalisé | 19,05 s | 1,76 s | **0,26 s** | 73× |
| `evaluate` | 19,43 s | 3,26 s | **0,26 s** | 75× |
| `H p` | 19,29 s | 3,24 s | **0,29 s** | 66× |

Le critère fixé avant (une application de `H p` en moins de 5 s) est dépassé d'un facteur 17 ; 60 itérations de gradient conjugué coûteraient ≈ 18 s. **Mon estimation a priori était fausse** : j'attendais 30× du masque (96,7 % de pixels en
moins) et j'ai mesuré 6× ; le coût par pixel est dominé par la génération de ses ≈ 5 000 coefficients, faite deux fois, et la fusion plus `rayon` rattrapent le reste. Les pixels hors du masque étaient bon marché (beaucoup tombaient hors de la
grille, sans coefficient).

**Non-régression** (critère 1, fixé avant) : l'objectif et le gradient optimisés égalent une **référence séquentielle non optimisée** (tous les pixels, deux passes, sans `rayon`) à **2,2e-15** relatif (objectif complet) et
**5,1e-15** (`H p`, sans données) ; l'adjoint normalisé égale la version à deux passes à 5,6e-8 (arrondi `f32` de l'image). Sur l'atlas, l'adjoint normalisé rend toujours **NCC 0,8832 et 20,00 dB**, valeurs d'avant
l'optimisation. Les tests d'avant (algèbre dense à 6e-8, gradient conjugué) passent tous.

**Vérifié par mutation** (6 sur 6 détectées) : réduction de `evaluate` sans le gradient de la deuxième tâche (rayon divise bien le travail même sur un petit problème) ; résidu de la passe fusionnée de signe inversé ; masque inversé dans le
parcours des pixels ; réduction de l'adjoint normalisé sans le dénominateur ; `H p` calculé avec les données ; passe fusionnée sans masque.

**Reste à faire sur le coût** : à 0,5 mm la grille compte ≈ 4,1 fois plus de voxels (accumulateurs de 84 Mo par tâche pour un vrai sujet) ; la régularisation (boucles sur la grille entière) est encore séquentielle.

---

## 2026-10-07 — Évaluation de la reconstruction sur l'atlas (étape 4a, sous-étape 5)

- **Quoi** : la qualité de la reconstruction par gradient conjugué (TK1, `α` fixé) mesurée contre l'atlas de Gholipour. Trois stacks (axial, coronal, sagittal ; pixels 0,8 mm, épaisseur 3,5 mm, obliques) sont simulés par l'opérateur
  de l'étape 2, avec **5 % de bruit gaussien** (écart type = 5 % de l'intensité moyenne du masque, graine fixe, cache dans `data/atlas/sim/`). Mesures : NCC, PSNR et **netteté** (gradient moyen de l'image / gradient moyen de l'atlas)
  sur les voxels de tissu bien couverts.
- **Protocole** (fixé avant) : α **réglé sur STA21** (le plus petit cerveau) par la règle « PSNR maximal, pas au bord de la grille » ; **évalué sur STA31**, jamais vu pendant le réglage. Critères de l'étude 06 : NCC ≥ 0,95 ; ≥ +2 dB sur
  l'initialisation ; meilleur que le meilleur stack seul ; résolution en moins de 5 minutes.
- **Où** : tests ignorés `tune_alpha_on_sta21`, `evaluate_reconstruction_on_sta31`, `reconstruction_sensitivity_on_sta31` dans `crates/medoxide-svr/src/recon.rs` (aucun code de production nouveau).

**Un défaut de protocole, détecté et corrigé avant d'avoir vu STA31.** Mon premier réglage utilisait des données **sans bruit** (j'avais oublié le bruit de 5 % prévu à l'étude 06). Le PSNR croissait à mesure que α diminuait : à α = 0,01, NCC 0,9936 et 33,5 dB ;
la règle retenait le plus petit α de la grille, **optimum au bord, non encadré**. Sans bruit la régularisation ne peut qu'abîmer le résultat : régler α là-dessus n'aurait pas de sens pour des données réelles. Protocole corrigé : bruit de 5 % et grille étendue
vers le bas (0,0003 à 3). Avec le bruit, l'optimum est encadré : PSNR 24,98 dB (α = 0,003), **28,93 dB (α = 0,01)**, 28,76 dB (α = 0,03), 24,40 dB (α = 0,1) ; un α trop petit amplifie le bruit (netteté 2,0 à α = 0,0003). **α = 0,01 retenu.**

**Évaluation sur STA31** (634 816 voxels de comparaison) :

| | NCC | PSNR | netteté |
|---|---|---|---|
| adjoint normalisé (initialisation) | 0,880 | 20,88 dB | 0,54 |
| meilleur stack seul (coronal) | 0,887 | 21,76 dB | |
| **gradient conjugué, α = 0,01** (38 itérations, 39 s) | **0,974** | **28,31 dB** | 1,16 |

Les quatre critères sont atteints : NCC ≥ 0,95, **+7,43 dB** sur l'initialisation (critère 2 dB), meilleur stack battu en NCC et en PSNR de 6,5 dB, 39 s (critère 300 s). Sensibilité à α sur STA31 (descriptive) : meilleur PSNR à α = 0,03 (28,81 dB, +0,5 dB sur la valeur retenue) :
le réglage se transfère, avec un optimum légèrement décalé pour un cerveau plus grand.

**Sensibilité** (STA31, α = 0,01, descriptive) :
- **Résolution** de la grille : 1,0 mm NCC 0,9615 / 26,17 dB (46 it., 45 s) ; 0,8 mm 0,9737 / 28,31 dB ; **0,5 mm** 0,9724 / 27,57 dB, netteté 0,918 (54 it., 82 s, 11,5 M voxels). **Limites** : α n'est pas ré-ajusté (la régularisation dépend de `h`) ; surtout, **l'atlas est lui-même à
  0,8 mm** : à 0,5 mm la « vérité » n'est qu'une interpolation, ce test ne peut pas montrer un gain de résolution.
- **Poses perturbées** (reconstruction avec la géométrie fausse, qualité mesurée sur l'atlas ; la rotation est autour du centre du cerveau : 1° déplace la périphérie de ≈ 0,7 mm) : aucune 28,31 dB (NCC 0,974) ; **coronal seul 1°/1 mm 23,12 dB (0,912)** ; coronal seul 3°/3 mm 18,72 dB
  (0,748) ; **tous 1°/1 mm 19,94 dB (0,812), pire que le meilleur stack seul (21,76 dB)** ; tous 3°/3 mm 12,86 dB (NCC 0,105), reconstruction effondrée. **Une erreur de pose d'environ 1 mm suffit à perdre 8 dB** : cohérent avec le critère de TRE ≤ 0,5 mm de l'étude 05.

**Deuxième défaut de test, corrigé** : à 0,5 mm, le jeu de comparaison était vide (`index out of bounds`), car le seuil de support (0,5) est en unités absolues alors que le support d'un voxel est la masse de pixels qu'il reçoit et varie comme son **volume** : à 0,5 mm il reçoit
≈ (0,5/0,8)³ ≈ 0,24 fois moins. Seuil mis à l'échelle du volume du voxel (inchangé à 0,8 mm).

**À améliorer** : une itération coûte ≈ 1 s sur la grille de STA31 (2,8 M voxels) contre 0,29 s sur celle de STA21 ; la régularisation (boucles sur la grille entière) et les allocations de tableaux sont séquentielles ; α doit être ré-ajusté à chaque résolution ; l'atlas à 0,8 mm ne permet pas de juger 0,5 mm.

---

## 2026-10-07 — Comparaison d'optimiseurs sur l'objectif de reconstruction (étape 4a, sous-étape 6)

- **Quoi** : six optimiseurs sur le **même objectif** (valeur et gradient analytique), depuis le même point (l'adjoint normalisé), comparés à budget égal de **passes** (une simulation et une rétroprojection de toutes les coupes, qui domine
  le coût) : gradient conjugué ; plus forte pente à pas exact (`g·g / g·Hg`, une passe par itération grâce à la récurrence `g ← g − αHg`) ; Barzilai-Borwein (`s·s / s·y`) ; Jacobi préconditionné (`x ← x − ωD∘g`, `D = 1/(support + 6α/h²)`, dans l'esprit
  de SVRTK et NeSVoR) ; **Adam** et **L-BFGS de Burn** (`burn-optim`), qui reçoivent mon gradient analytique.
- **Quoi** : **donner un gradient extérieur à Burn**. L'optimiseur travaille sur un `Module` contenant l'inconnue dans un `Param<Tensor<3>>` ; `GradientsParams::register(param.id, tenseur)` y place un gradient calculé ailleurs ; pour L-BFGS, la fermeture
  `FnMut(M) -> (f64, GradientsParams)` rend la valeur et le gradient. **Les optimiseurs de Burn exigent un périphérique avec autodiff activé** (`Device::….autodiff()`), même quand le gradient vient de l'extérieur, et travaillent en `f32`.
- **Où** : `crates/medoxide-svr/src/optimizers.rs` (`Trace`, `conjugate_gradient`, `steepest_descent`, `barzilai_borwein`, `jacobi`, `adam`, `lbfgs`) ; `ReconstructionProblem::{support, alpha, resolution_mm, conjugate_gradient_observed}` ; tests de comparaison ignorés.

**Protocole** (fixé avant) : STA21 avec 5 % de bruit, α = 0,01, minimum `f*` = gradient conjugué à 200 itérations (`f₀ = 4,811e9`, `f* = 9,746e8`, NCC 0,9814, PSNR 28,93 dB) ; sous-optimalité relative `(f − f*)/(f₀ − f*)` et PSNR à 10 / 25 / 50 / 100 passes ; les optimiseurs à paramètre sont balayés
sur ce même problème. **Hypothèse notée avant de mesurer** : CG gagne en passes, L-BFGS est proche, Adam est le plus lent. **Confirmée.**

| optimiseur | sous-optimalité à 10 / 25 / 50 / 100 passes | PSNR (dB) à 10 / 25 / 50 / 100 | durée |
|---|---|---|---|
| gradient conjugué | 1,1e-2 / 4,3e-4 / **1,6e-6** / **5,2e-11** | 28,84 / 28,92 / 28,93 / 28,93 | 33 s |
| L-BFGS de Burn (pas fixe, `lr` = 1) | 1,4e-2 / 9,0e-4 / 5,6e-6 / 2,1e-10 | 28,75 / 28,96 / 28,93 / 28,93 | 43 s |
| Barzilai-Borwein | 1,1e-1 / 3,0e-3 / 1,2e-5 / 6,8e-8 | 27,49 / 29,03 / 28,93 / 28,93 | 37 s |
| Jacobi ω = 1 | 1,5e-2 / 2,3e-3 / 4,5e-4 / 3,0e-5 | 28,95 / 29,04 / 28,96 / 28,94 | 38 s |
| plus forte pente (pas exact) | 2,1e-2 / 9,0e-3 / 4,3e-3 / 1,5e-3 | 29,03 / 29,09 / 29,05 / 29,00 | 38 s |
| Adam, `lr` = 100 (meilleur, plateau 50 à 200) | 1,0e-1 / 2,4e-2 / 1,9e-3 / 1,1e-5 | 24,76 / 27,19 / 28,78 / 28,93 | 39 s |
| Jacobi ω = 1,5 | **diverge** (4e31) | | |

Autres valeurs essayées : Jacobi ω = 0,5 (6,3e-2 / 9,0e-3 / 2,3e-3 / 4,4e-4) ; Adam `lr` = 2 (4,3e-1 à 100 passes), 10 (1,5e-2), 50 (1,4e-5), 200 (1,2e-5), 400 (1,8e-5).

**Lectures.**
1. **En précision de l'objectif** : CG > L-BFGS > Barzilai-Borwein > Jacobi ≈ plus forte pente > Adam, comme prévu. **En qualité d'image** (bruit présent), la différence s'efface : le PSNR est à 0,1 dB du minimum (28,93 dB) dès **10 passes** pour CG, la plus forte pente et Jacobi, dès **25** pour
   Barzilai-Borwein et L-BFGS, vers **100** pour Adam. Une précision de l'objectif meilleure que 1e-2 n'améliore pas l'image.
2. **Arrêt précoce = régularisation implicite** : plusieurs méthodes à 10 ou 25 passes dépassent le PSNR du minimum exact (29,03 à 29,10 contre 28,93 dB) : α = 0,01 est peut-être un peu petit pour ce niveau de bruit (l'optimum de α sur STA21 était plat entre 0,01 et 0,03).
3. **Jacobi n'est stable que pour ω < 2/λmax(D·H)** : ω = 1,5 diverge, ω = 1 (la valeur de SVRTK et de NeSVoR) est sûr et lent.
4. **Coût par passe** : 0,33 à 0,43 s ; les conversions `f64 ↔ f32` à chaque passe pour les optimiseurs de Burn ajoutent de 15 à 30 % (CG 33 s, L-BFGS 43 s).

**Fragilités de Burn, avec ce qui est vérifié et ce qui ne l'est pas.**
- **Adam** : le `lr` demande un balayage (4,3e-1 de sous-optimalité à `lr` = 2, 1,1e-5 à 100) ; **ma première grille (2, 10, 50) avait son optimum au bord** : étendue à 400, optimum encadré. Même erreur de protocole que pour α.
- **L-BFGS** : l'itération de départ vaut `min(1/‖g‖₁, 1) · lr`, et l'historique n'est mis à jour que si `ys > 1e-10` (seuils lus dans `lbfgs.rs`). Avec `lr` = 1 le premier pas vaut 6e-8 et fonctionne ; **mettre l'objectif à l'échelle (÷ f₀) le bloque entièrement** (sous-optimalité 1,0 partout, `x` ne change pas) ; la recherche de Wolfe
  avec `lr` = 1 est bloquée aussi (101 passes sans progrès) ; avec un premier pas de 1 (`lr` = ‖g₀‖₁ = 1,7e7) elle **fonctionne** (1,0e-6 à 100 passes, 28,93 dB) ; sans Wolfe un premier pas de 0,1 **diverge** (NaN). **Explication probable, partiellement confirmée par ces sondes** : en `f32`, un premier pas trop petit ne modifie pas `x`, donc aucune
  information de courbure ne s'accumule. La trace d'un L-BFGS à Wolfe contient les **points d'essai** de la recherche linéaire (PSNR erratiques, jusqu'à −78 dB à certains budgets) : seul l'itéré final accepté a un sens.
- **Limites de la comparaison** : un seul problème (STA21, une réalisation de bruit, α = 0,01) ; budgets en passes (pas en temps) ; les paramètres de chaque optimiseur sont réglés sur ce même problème ; le « Jacobi » mesuré n'est pas exactement celui de SVRTK et de NeSVoR (pas de poids EM, régularisation dans le gradient plutôt qu'en pas séparé).

**Vérifié par mutation** (5 sur 5 détectées, la 3ᵉ après correction d'une mutation d'abord mal formée) : récurrence de `f` de signe inversé (plus forte pente) ; mise à jour de Jacobi de signe inversé ; conversion tenseur → tableau en ordre colonne ; instantané du gradient conjugué au mauvais budget ; Adam avec un gradient nul.

**Pas encore fait** : le gradient par **autodiff de Burn** sur un modèle direct en tenseurs (vérification contre l'adjoint, mémoire à mesurer) ; des régularisations **non quadratiques** (TV, Huber), où le gradient conjugué sur les équations normales ne s'applique plus et où L-BFGS et Adam deviennent les concurrents naturels ; le GPU.

---

## 2026-10-07 — Un mouvement propre à chaque coupe (boucle recalage / reconstruction, sous-étape 1)

- **Quoi** : jusqu'ici toutes les coupes d'un stack partageaient l'affine du stack. Une `Slice` porte maintenant un **mouvement rigide** `M` (matrice 4 × 4, repère monde), l'identité par défaut, composé **après** l'affine d'en-tête : sa géométrie est `M · A · T(0, 0, k)`.
  `Slice::with_motion(M)` rend la même coupe avec ce mouvement (**absolu**, il remplace l'ancien) ; `Slice::motion()` le lit. Le pas des pixels et l'épaisseur ne changent pas ; les positions des pixels, les axes du plan, la normale, le centre, le pivot P3 et la
  **PSF** (covariance `R Σ Rᵀ`) suivent le mouvement. Aucun code d'appel existant n'est modifié : `Stack::slice` et `Stack::slices` rendent des coupes à mouvement identité.
- **Où** : `Slice` dans `crates/medoxide-svr/src/lib.rs` (champ `motion`, `with_motion`, `motion`, `colonne_mobile` privée).
- **Pourquoi la composition à gauche** : le recalage d'une coupe estime un delta `D` appliqué dans le repère monde à la position **courante** de la coupe ; la nouvelle pose est `D · M`. C'est la convention de la pose de la sous-étape 3a (`apply_pose`), de pyrecon (`M_k = T(c) · M(θ, t) · T(−c) · A`) et de nos simulations de mouvement synthétique.

**Critère** (fixé avant) : une coupe avec mouvement est **strictement équivalente** à un stack d'une seule coupe dont l'affine vaut `M · A · T(0, 0, k)`. **Résultat** : positions des pixels à moins de 1e-4 mm, axes et normale à 1e-6, covariance de PSF à 1e-5, et valeurs simulées d'un volume à
**1,8e-7** (déterminant positif) et **3,0e-8** (déterminant négatif) près, soit l'arrondi `f32` de l'affine écrite dans le fichier. Une translation décale les pixels sans toucher les axes ni la PSF ; une rotation tourne les axes, la normale et la covariance, et conserve les angles.

**Vérifié par mutation** (3 sur 3 détectées) : produit dans le mauvais ordre (`A · M` au lieu de `M · A`) ; axes calculés sans le mouvement ; `with_motion` composé avec l'ancien mouvement au lieu de le remplacer.

**Suite** : reconstruire avec des poses (opérateur, adjoint normalisé, problème), recaler toutes les coupes contre le volume reconstruit, puis la boucle et son évaluation sur l'atlas avec un mouvement synthétique par coupe.

---

## 2026-10-07 — Reconstruire avec des poses par coupe (boucle recalage / reconstruction, sous-étape 2)

- **Quoi** : un **jeu de poses** `SlicePoses` : un mouvement rigide 4 × 4 par coupe de chaque stack (identité au départ), que le recalage fera évoluer. Les constructeurs `ReconstructionProblem::with_poses` et `normalized_adjoint_with_poses` le prennent ; `ReconstructionProblem::new` et
  `normalized_adjoint` gardent leur signature et appellent la nouvelle version avec des poses identité : **tout le code et tous les tests d'avant restent valables sans modification**. Les poses entrent partout où l'on parcourt les coupes : adjoint normalisé, gradient, produit `H p`. Nouvelle erreur
  `PoseMismatch` (forme du jeu de poses différente de celle des stacks).
- **Limite** : la grille reste celle des poses d'en-tête (boîte des masques + marge de 10 mm) ; un mouvement plus grand que la marge ferait sortir des voxels de masque de la grille.
- **Où** : `SlicePoses`, `coupes_avec_masque(stacks, poses)`, `normalized_adjoint_with_poses`, `ReconstructionProblem::with_poses` dans `crates/medoxide-svr/src/recon.rs`.

**Critères** (fixés avant) et résultats :
1. **Poses identité** : mêmes résultats qu'avant (algèbre dense à **6,4e-8**, tous les tests d'avant passent).
2. **Algèbre dense avec des poses non triviales** (rotations jusqu'à ±3°, translations jusqu'à ±2 mm, différentes pour chaque coupe) : valeur et gradient à **4,1e-8** de l'algèbre dense.
3. **Équivalence avec un stack déplacé** : si toutes les coupes d'un stack ont le même mouvement `M`, le problème égale celui d'un stack d'affine `M · A` (mêmes données et masque, même grille) : valeur à 7e-9 et gradient à **1,8e-7** ; et sans les poses le problème est bien différent (le test le vérifie, pour qu'il ne soit pas trivial).

**Vérifié par mutation** (4 sur 4 détectées) : `coupes_avec_masque` qui ignore les poses ; mauvais indice de coupe dans les poses (toujours la coupe 0 : attrapé par le test dense avec poses, pas par le test de stack entier où toutes les coupes partagent le même mouvement) ; adjoint normalisé qui ignore les poses ;
problème qui garde des poses identité (attrapé par le test de stack déplacé, pas par le test dense dont l'aide lit les poses du problème : les deux tests se complètent). Ma première version de la 3ᵉ mutation ne compilait pas (valeur temporaire empruntée) et n'avait rien prouvé ; refaite.

**Bornes de l'évaluation de la boucle** (critère 1 de l'étude 06 §15), mesurées ici car elles ne dépendent pas du recalage : STA31, 5 % de bruit, α = 0,01, mouvement propre à chaque coupe tiré dans ± l'amplitude autour du centre de la coupe (stacks simulés **à la position réelle** des coupes, PSF orientée avec elles) :

| mouvement | erreur de départ (déplacement RMS sur le masque) | vraies poses (borne haute) | sans correction (borne basse) |
|---|---|---|---|
| ±2°/±2 mm | 2,09 mm | **27,99 dB**, NCC 0,971 (44 itérations) | 15,87 dB, NCC 0,526 |
| ±4°/±4 mm | 4,13 mm | **27,82 dB**, NCC 0,970 (47) | 13,33 dB, NCC 0,186 |
| ±6°/±6 mm | 6,68 mm | **27,66 dB**, NCC 0,968 (50) | 12,67 dB, NCC 0,097 |

Avec les vraies poses la qualité reste à 0,3 à 0,65 dB de celle sans mouvement (28,31 dB, mesurée à l'étape précédente) : des coupes déplacées sortent un peu de la zone couverte. Sans correction, la reconstruction s'effondre. L'écart de **12 à 15 dB** est ce que la boucle doit récupérer. À ±2°/±2 mm, les critères
de l'évaluation finale deviennent : PSNR ≥ 26,5 dB (borne haute − 1,5 dB) et ≥ 20,9 dB (borne basse + 5 dB).

**Suite** : sous-étape 3 : recaler toutes les coupes contre un volume et composer les deltas aux poses ; sous-étape 4 : la boucle et son évaluation.

---

## 2026-10-07 — Recaler toutes les coupes contre un volume (boucle recalage / reconstruction, sous-étape 3)

- **Quoi** : `register_slices` recale **chaque coupe de chaque stack** contre un volume de référence (`VolumeTensors`) avec le recalage robuste déjà validé, et renvoie un nouveau jeu de poses plus un rapport par coupe (`SliceReport` : NCC avant/après, nombre de départs essayés, correction en mm, coupe recalée ou non).
- **Composer des deltas** : le recalage d'une coupe donne une correction `D` *relative* à la pose courante `M`. La nouvelle pose absolue est `D · M` (la correction s'applique **après** la pose courante, à gauche). Le calcul se fait donc sur la coupe **déjà déplacée** : ses pixels de masque, son pivot (barycentre 3D du masque, lui aussi déplacé) et son échelle de rotation sont ceux de la coupe posée. Avec la composition dans le mauvais ordre (`M · D`), l'erreur reste faible tant que `M` est petite, car les deux ordres diffèrent par un commutateur de l'ordre de `θ·t` ; il faut une grande pose courante pour que la différence soit visible.
- **Coupes ignorées** : sous `MIN_MASK_PIXELS = 500` pixels de masque, le recalage n'est pas fiable ; la coupe garde sa pose et le rapport la signale (`registered = false`) au lieu de la recaler à l'aveugle. Ce sont surtout des coupes sans cerveau aux extrémités du volume.
- **Plancher du modèle** : même avec le vrai volume comme référence, l'erreur ne tombe pas à zéro (≈ 0,3 mm) : le modèle de simulation et celui du recalage diffèrent un peu et le bruit s'ajoute. Un test d'idempotence doit donc affirmer « un second passage corrige peu », pas « corrige à zéro ».
- **Où** : `align.rs` (`register_slices`, `SliceReport`, `AlignmentReport`) ; `pose_to_matrix` dans `diff.rs` (convertit les 6 paramètres en matrice 4 × 4, égale à `apply_pose` à 7e-6 mm et composable).

**Critères** (fixés avant) et résultats :
1. **Volume analytique connu** : erreurs de pose ramenées de 1,5–2,6 mm à **0,26–0,58 mm** ; un second passage corrige ≤ 0,002 mm.
2. **Coupes ignorées** : un masque minuscule laisse la pose inchangée et est signalé ; formes de poses incohérentes ou masques manquants refusés par une erreur.
3. **Composition à gauche** : avec une pose courante de ±20° / 3 mm et un delta de ±3° / 5 mm, erreurs de 0,23 à 1,10 mm (seuil 1,2 mm) ; l'ordre inversé donne jusqu'à 2,14 mm.
4. **Atlas STA31, mouvement par coupe, 5 % de bruit** (coupes recalées) : à ±2°/±2 mm, médiane **0,33 mm** et **96 %** des coupes à ≤ 1 mm (critères : ≤ 0,5 mm et ≥ 90 %) ; à ±4°/±4 mm, 0,32 mm et 96 % ; à ±6°/±6 mm, 0,33 mm et 90 %, avec des échecs isolés jusqu'à ~22 mm (minima locaux) et un second passage qui corrige encore 0,58 mm en moyenne : l'idempotence n'est **pas** atteinte à cette amplitude. 7 à 16 s par passage pour 120 coupes.

**Vérifié par mutation** : 5 mutants ; 4 détectés (dont l'ordre de composition, détecté seulement après l'ajout du test à grande pose courante), 1 quasi-équivalent (pivot non transporté avec la coupe : erreurs 0,23–0,96 mm contre 0,23–1,10 mm, différence sous le plancher du modèle).

**Limites** : référence idéale (l'atlas) ; seuil de relance τ = 0,9 réglé dans un autre montage, à recalibrer quand la référence sera une reconstruction.

**Suite** : sous-étape 4 : la boucle complète (reconstruire, recaler, composer, répéter) et son évaluation sur l'atlas.

---

## 2026-10-08 — La boucle recalage / reconstruction et son évaluation (sous-étape 4)

- **Quoi** : `reconstruct_with_motion_correction` enchaîne « reconstruire, recaler toutes les coupes contre le volume courant, composer les deltas, recommencer ». Chaque reconstruction repart à chaud de la précédente. Un **observateur** (`impl FnMut(cycle, volume, poses)`, une *fermeture* passée en paramètre) est appelé après chaque reconstruction : la boucle ne connaît pas la vérité, c'est l'appelant qui mesure la qualité à chaque cycle.
- **Rust** : `impl FnMut` comme paramètre (une fermeture qui peut modifier ce qu'elle capture, ici des vecteurs de résultats) ; `#[derive(Clone)]` sur `Stack` et `BrainMask` pour fabriquer « les autres stacks » ; `SlicePoses::select` pour extraire les poses d'un sous-ensemble de stacks.
- **Auto-biais de la référence** : recaler une coupe contre un volume qu'elle a contribué à construire donne un recalage presque nul (la coupe a déjà imprimé sa propre erreur dans la référence) et une NCC élevée **trompeuse**. D'où l'option `leave_one_stack_out_cycles` : chaque stack est recalé contre la reconstruction faite avec les **autres**. Mesuré : sans elle, 17,1 dB après 3 cycles ; avec, 23,6 dB. Repasser à la référence complète après coup dégrade (23,6 → 22,4 dB) alors que la NCC monte (0,93 → 0,965).
- **Repère de sortie** : une reconstruction n'est définie qu'à un mouvement rigide global près ; son repère est ancré par les données, pas par la vérité. Comparer à l'atlas **sans** caler fausse les mesures, surtout avec un mouvement lisse (SVRTK à ±2° lisse : 20,2 dB brut, 27,7 dB après calage ; un diagnostic de « la boucle échoue à ±4° » était faux pour cette raison). Les mesures retenues : calage rigide sur l'atlas avant de comparer, et erreur de pose après retrait du meilleur mouvement rigide commun (**Kabsch**, via une décomposition en valeurs singulières).
- **Benchmark externe** : SVRTK (Docker, `mirtk reconstruct`, paramètres par défaut) sur des données simulées par le simulateur de pyrecon, dont la géométrie a été vérifiée sur des images analytiques (rampe linéaire : 4e-16) ; protocole recoupé avec Rust (mêmes NCC et PSNR à 4 chiffres sur le même ensemble de voxels). Deux erreurs de mon propre contrôle, trouvées en route : un critère d'autocorrélation comparait un estimateur biaisé (séries courtes) à la valeur théorique ; une recherche de convention d'Euler ignorait le signe des angles.
- **Où** : `align.rs` (`reconstruct_with_motion_correction`, `LoopConfig`, `LoopResult`, recalage sans le stack), `recon.rs` (tests : bornes, boucle, diagnostics), `scripts/make_pyrecon_benchmark.py`, `scripts/compare_reconstructions.py`, `scripts/check_pyrecon_simulator.py`.

**Résultats** (STA31, données simulées par pyrecon, PSNR après calage rigide, tout le tissu ; entre parenthèses l'intérieur à ≥ 5 mm du bord) : mouvement indépendant par coupe ±2° : 24,8 dB (29,7) pour la boucle contre 17,4 (28,1) pour SVRTK, 26,2 (31,6) avec les vraies poses ; ±4° : 23,8 (28,9) contre 13,3 (20,2) ; ±6° : les deux échouent (15,3 et 11,7 dB). Mouvement lisse avec sauts (paramètres choisis a priori) : ±6° : 20,6 (25,5) contre 12,9 (18,1). SVRTK sans mouvement : 22,6 (30,9) contre 26,9 (32,2) pour nous. Notre boucle est nettement plus lente (14 à 25 min contre 52 s).
**Critères du plan** : à ±2° indépendant, les critères fixés sur la TRE brute échouent (médiane 0,60 mm) ; relus **après coup** sans repère ils sont atteints (médiane 0,39 mm, PSNR à 1,4 dB de la borne haute) ; sur nos propres données simulées ils ne le sont pas (0,65 mm). Réserves : un seul atlas et une graine par amplitude, SVRTK non réglé (décision), mouvement lisse arbitraire, NeSVoR non évalué.

**Suite** : coarse-to-fine pour les coupes dont le départ est hors du bassin d'attraction (à ±6°), après diagnostic (étude 06 §23).

---

## 2026-10-08 — Recalage du gros vers le fin (coarse-to-fine)

- **Quoi** : une référence **floutée** a une NCC qui varie plus doucement avec la pose, donc un bassin d'attraction plus large : une coupe très mal placée y descend vers le bon optimum, qu'une seconde passe sur la référence nette affine. `Volume::blurred(σ)` est un flou gaussien **séparable** (trois convolutions 1D, une par axe, noyau normalisé de rayon ⌈3σ⌉, bords prolongés par le voxel le plus proche) ; `register_slices_coarse_to_fine` enchaîne la passe floue puis la passe nette depuis ses poses ; `LoopConfig::coarse_sigma_voxels` l'active dans la boucle (0 : désactivé).
- **Rust** : `ndarray::lanes_mut` pour parcourir toutes les lignes d'un axe ; une méthode qui rend `Result` avec une nouvelle variante d'erreur (`InvalidBlur`) ; un test de câblage qui compare une fonction composée à la **suite manuelle** de ses appels (égalité à 1e-12) — il attrape une seconde passe qui repartirait de l'identité ou prendrait la mauvaise référence.
- **Validation du flou** : impulsion = produit des trois noyaux 1D (1e-7), égal à une convolution 3D **directe** écrite autrement (1e-4), volume constant inchangé ; cinq mutants (noyau non normalisé, un axe oublié, rayon trop court, bords à zéro, largeur fausse) tous détectés.
- **Résultats** : sur une référence **parfaite** (reconstruction aux vraies poses), σ = 2 voxels corrige les échecs de recalage à ±6° (7 % → 1 %) sans rien dégrader, σ = 4 les corrige aussi mais crée des échecs rares sur le contrôle lisse. Intégré dans la **boucle** (référence reconstruite), σ = 2 gagne à ±6° indépendant (15,3 → 18,9 dB) mais **dégrade ±4° lisse** (23,8 → 17,1 dB, stacks cohérents mais décalés les uns des autres) et double la durée : les critères fixés avant ne sont pas atteints. Une expérience sur référence parfaite ne prédit donc pas le comportement dans la boucle. Le coarse-to-fine reste une option, pas le comportement par défaut.

**Suite** : pistes non essayées (recalage de stack entier au départ, flou seulement aux premiers cycles, σ adaptatif).

---

## 2026-10-09 — Recalage de stacks entiers

- **Quoi** : un **seul** mouvement rigide partagé par toutes les coupes d'un stack (6 paramètres au lieu de 6 par coupe), pour retirer la partie *cohérente* du mouvement (le décalage entre stacks) avant le recalage par coupe. `register_stacks` : le stack 0 est l'ancre (il définit le repère) ; chaque autre stack est recalé, sur ses pixels de masque (≤ 100 000, pivot = barycentre), contre l'adjoint normalisé des autres stacks ; une passe d'ancrage, puis des balayages où chaque stack est recalé contre **tous** les autres ; la correction est composée à gauche, la même pour toutes les coupes.
- **Rust** : `Vec::step_by` et `unzip` pour sous-échantillonner des pixels et leurs intensités ensemble ; `div_ceil` pour le pas ; une fonction qui modifie des poses par référence mutable (`&mut SlicePoses`) et rend un `Option` de rapport.
- **Outils de mesure** : l'ajustement de **Kabsch** (meilleur mouvement rigide entre deux nuages de points, par décomposition en valeurs singulières) sert à deux mesures : l'erreur de pose sans mouvement commun, et le **désalignement entre stacks** (écart du meilleur mouvement rigide propre à chaque stack à l'ajustement commun). Sorti en fonctions réutilisables lors d'un remaniement de mes tests (un remplacement trop large y avait supprimé 327 lignes de tests : détecté en comptant les tests, restauré depuis le dernier commit).
- **Résultats** : sur des stacks de blobs avec un mouvement rigide propre à chaque stack (±4°), l'erreur tombe de 2,9–4,3 mm à 0,27–0,70 mm (seuil révisé à 1 mm après coup, voir l'étude 06 §26). **Sur l'atlas le décalage entre stacks n'est pas résolu** : avec un mouvement indépendant par coupe, le désalignement entre stacks est déjà petit au départ (0,6 à 1,6 mm) et le recalage de stacks l'aggrave (1,4 à 2,9 mm) ; avec un mouvement lisse il le réduit en partie sans passer sous 1 mm. Les NCC de stack sont de 0,13 à 0,34 (0,99 sur les blobs) : un stack dont chaque coupe bouge de 4 à 7 mm n'est pas un objet rigide. La boucle partant des stacks alignés n'atteint pas ses critères (±6° indépendant : 17,5 dB pour une cible de 22,2 ; ±4° lisse : −0,70 dB).
- **Mutants** : 3 sur 6 détectés ; les trois autres survivent parce que leur effet n'est pas systématique sur ces blobs (balayages) ou parce qu'ils ne changent que le conditionnement (pivot).

**Suite** : pistes non essayées (pondération robuste des coupes, reconstruction grossière aux premiers cycles).

---

## 2026-10-09 — Premier essai sur des données réelles, comparé à SVRTK

- **Quoi** : l'algorithme en place (boucle de 6 cycles, référence sans le stack recalé) sur deux sujets réels (3 stacks TRUFI chacun), comparé à SVRTK avec ses réglages par défaut. **Sans vérité terrain**, le juge est une **prédiction hors échantillon** : pour chaque stack mis de côté, on reconstruit avec les deux autres, puis on recale les coupes du stack mis de côté contre ce volume (même machinerie pour toutes les méthodes) ; une NCC plus haute signifie un meilleur volume. Différences **appariées** par coupe, intervalle de confiance par bootstrap.
- **Rust** : lecture d'un jeu de données par **variables d'environnement** (`std::env::var`) plutôt que dans le code, pour qu'aucun identifiant de sujet n'apparaisse dans le dépôt ; `Stack` rendu `Clone` pour fabriquer des sous-ensembles de stacks.
- **Résultats** : sur le sujet **calme**, notre boucle est un peu meilleure que « sans correction » (+0,004 de NCC, significatif) et comparable à SVRTK (+0,010, non significatif). Sur le sujet **agité**, elle bat SVRTK et « sans correction » sur deux repliements sur trois (stack coronal : 0,741 contre 0,715 et 0,615) mais **diverge** sur le troisième : avec seulement deux stacks, la référence « sans le stack recalé » se réduit à un seul stack et les corrections augmentent à chaque cycle (8,8 → 14,6 mm). Avec trois stacks la même boucle converge (5,6 → 1,1 mm). SVRTK prédit **moins bien** que « sans correction » sur ce sujet (−0,061, significatif), à ses réglages par défaut et avec notre juge.
- **Défauts visibles** (figures locales) : texture quadrillée de nos reconstructions réelles (pas d'appariement d'intensité entre stacks, étape non faite) ; bandes parasites hors de la tête, dues à des coupes de bord mal recalées.
- **Limites** : deux sujets, un jeu, juge qui est notre propre recalage, reconstruction à deux stacks (pas le cas d'usage réel), 21 à 29 coupes par repliement.

**Suite** : référence adaptée quand il n'y a que deux stacks, appariement d'intensité entre stacks, rejet des coupes de bord mal recalées (pondération robuste, plus tard).

---

## 2026-10-11 — Référence sans la coupe elle-même (leave-one-slice-out)

- **Quoi** : recaler chaque coupe contre une référence qui **ne la contient pas**, sans la contrepartie de la référence « sans le stack » (trop pauvre à deux stacks). L'adjoint normalisé est une fraction `x₀ = N / D` de deux sommes sur les coupes ; la contribution `(nₖ, dₖ)` d'une coupe se **retire exactement** : référence `(N − nₖ) / (D − dₖ)`. On obtient, pour un coût faible, toutes les autres coupes comme référence.
- **Rust** : `pub(crate)` pour partager des fonctions entre modules du même crate sans les exposer ; refactor d'une longue fonction en trois (`verifier_entrees`, `preparer_coupe`, `recaler_preparee`) avec les tests existants comme filet (95 réussis avant et après) ; `Option::then_some` ; une option de la boucle ajoutée en dernier champ de `LoopConfig`, désactivée par défaut.
- **Tests** : l'exactitude est vérifiée contre une **somme directe** sur toutes les autres coupes (écart sous l'arrondi `f32`), et l'aveuglement par une expérience : modifier les pixels d'une coupe ne change pas sa propre référence, mais change celle de sa voisine. Mutants : numérateur ou dénominateur non corrigé détectés ; « pose courante ignorée dans la boucle » **non détecté** (le test appelle la contribution directement). Un test de recalage sur blobs échoue (médiane 2,93 mm pour un départ de 2,20) et est laissé ignoré, raison à l'appui.
- **Résultats** : sur les données **réelles** (2 sujets, 6 repliements hors échantillon, NCC moyenne) la méthode est meilleure que « sans correction » sur les 6, que l'ancienne boucle sur les 6 et que SVRTK sur 5 ; sujet agité : 0,8025 contre 0,7296 (sans correction), 0,6685 (SVRTK) ; sujet calme : 0,8561 contre 0,8193 et 0,8132. Elle supprime la divergence à deux stacks. **Mais** sur les données **synthétiques** elle échoue : à deux stacks et surtout avec un mouvement lisse (15,6 dB contre 23,8). Les critères fixés avant ne sont donc pas tous atteints : l'option reste désactivée par défaut. **Hypothèse non testée** : avec un mouvement lisse, les coupes voisines d'un même stack partagent leur erreur et tirent la coupe vers leur position fausse.

**Suite** : exclure de la référence les voisines immédiates de la coupe dans son stack, pour tester cette hypothèse.

---

## 2026-10-11 — Fenêtre glissante de voisines, et validation d'un juge

- **Quoi** : généralisation de la référence sans la coupe : exclure aussi ses voisines du même stack dans une fenêtre de `±w` coupes. La somme de la fenêtre se met à jour par **glissement** : à chaque coupe, une contribution entre dans la fenêtre et une sort (une rétroprojection chacune), au lieu de recalculer toute la somme.
- **Rust** : un paramètre `&dyn Fn(usize) -> bool` (une fermeture passée par référence, utilisée comme prédicat) et un paramètre `impl FnMut(usize, Option<Array3<f32>>)` (une fermeture qui consomme chaque référence, ce qui évite de garder en mémoire une référence par coupe) ; `bool::then(|| …)` pour ne calculer une valeur que si une condition est vraie ; `usize::abs_diff`.
- **Tests** : exactitude contre une somme directe qui exclut exactement la fenêtre (bords, milieu, fenêtre couvrant tout le stack) ; aveuglement testé **des deux côtés** (une coupe dans la fenêtre ne change pas la référence, une coupe juste hors fenêtre la change) ; quatre mutants d'indices (entrée, sortie, initialisation, condition de sortie) tous détectés.
- **Résultats** : exclure les voisines ne rétablit pas le jeu de mouvement lisse (16,7 dB contre 23,8 pour l'ancienne boucle) : l'hypothèse « les voisines tirent la coupe » est rejetée. **Validation du juge** : sur des données synthétiques, son classement des volumes (NCC hors échantillon) coïncide avec le classement par PSNR contre la vérité (Spearman 1,00 aux deux amplitudes, 5 volumes) ; la contradiction entre données réelles et synthétiques n'est donc pas un défaut de la mesure : le comportement des méthodes diffère réellement.

**Suite** : calibrer un jeu synthétique sur le mouvement estimé des données réelles.

---

## 2026-10-12 — Comparer des estimations de mouvement sans reconstruction : concordance aux intersections

- **Quoi** : mesurer la qualité d'un jeu de poses par coupe **sans volume**. Deux plans non parallèles se croisent le long d'une droite ; si les poses de deux coupes de stacks différents sont justes, leurs intensités le long de cette droite concordent. Pour chaque paire : droite d'intersection des deux plans (direction `n₁ × n₂`, point `((h₁ n₂ − h₂ n₁) × d) / |d|²`), échantillonnage tous les 0,5 mm dans chaque coupe, corrélation des deux profils. C'est le critère de pyrecon, ici utilisé comme **mesure neutre** entre méthodes (elle n'utilise ni le volume de l'une ni l'information mutuelle de l'autre).
- **Validation** : dose-réponse sur des poses vraies connues (0,93 → 0,89 → 0,78 → 0,53 → 0,23 → 0,07 pour des perturbations de 0, 0,5, 1, 2, 4 et 8 mm).
- **Lire les poses d'une autre méthode** : le format de SVRTK (`.dof`) se lit par son propre outil dans Docker ; **la convention (sens de la transformation) se détermine par une mesure**, pas par la lecture du code : la bonne est celle qui maximise la corrélation entre les pixels de la coupe et le volume échantillonné aux positions transformées (0,83 contre 0,63 pour l'identité et 0,43 pour l'inverse) ; l'identification coupe ↔ indice se fait par l'origine du pixel (0,0), qui doit tomber sur des indices **entiers** d'un seul stack. Piège rencontré : SVRTK écrit ses fichiers de debug dans le répertoire **courant**.
- **Résultats** : sur deux sujets réels, la boucle actuelle est au niveau de SVRTK (calme : 0,853 contre 0,830) ou au-dessus (agité : 0,760 contre 0,678), l'identité étant à 0,59 et 0,44. Limite : une cohérence entre coupes n'est pas la vérité.

**Suite** : analyse du calcul sur six sujets ; coupes sombres (HASTE) ; mise à l'échelle par coupe.

---

## 2026-10-12 — Estimation coupe-coupe (s2s), briques 1 à 3 : un coût différentiable à travers la géométrie

- **Quoi** : recaler une coupe sans reconstruire de volume. Le coût d'une coupe mobile est la concordance moyenne (NCC) de ses profils d'intensité le long des droites où elle croise les coupes des autres stacks. Quand on corrige la pose de la coupe mobile (6 paramètres), **la droite d'intersection bouge** : le coût est donc dérivable *à travers la géométrie* (plan déplacé → droite → points → coordonnées de pixel → échantillonnage bilinéaire → NCC).
- **Burn** : échantillonnage bilinéaire 2D écrit en tenseurs (quatre `select` pondérés ; les indices sont des entiers, le gradient passe par les poids) ; produit vectoriel par `narrow` et `cat` ; `matmul` par lot sur un tenseur à 3 dimensions (une matrice 3×3 par partenaire) ; masques et validités obtenus par `greater_elem(..).float()` : ils servent de **poids** et ne portent pas de gradient. **Rust** : `let … else { continue }` pour sauter une coupe sans partenaire.
- **Choix de conception** : l'ensemble des partenaires est **gelé** à la pose de départ (le coût n'a pas de saut quand un partenaire apparaît ou disparaît pendant l'optimisation). Conséquence pour les tests : à pose corrigée, une référence qui recalcule ses partenaires trouve parfois d'autres paires (19 contre 17) et son gradient diffère de 20 % ; le **critère de gradient n'a pas été relâché** (norme < 5e-2, cosinus > 0,99) : c'est la référence qui a été restreinte aux mêmes partenaires.
- **Tests** : référence indépendante en `f64` (écart 1e-7), dose-réponse (0,999 → 0,70 de 0 à 4 mm), gradient automatique contre différences finies (cosinus 1,0000 sur 4 coupes), et **recoupement avec la mesure Python** sur un jeu simulé : 2898 paires (2 × 1449, chaque paire vue des deux côtés) et concordance moyenne 0,9315, identiques.
- **Mutants** : 21 mutations du coût (transposée de la rotation, signes, décalages de pixel, masques, validité des paires, normalisation de la droite…). Au premier jeu de test, **8 survivaient** : les trois stacks étaient orthogonaux (|d| = 1, donc la normalisation n'était jamais sollicitée) et les masques n'excluaient que du fond. Un second jeu (stack oblique à 34°, masques réduits à une moitié de coupe) paraissait tout détecter, **mais c'était une erreur de mon script de mutation** (il cherchait « 1 passed » alors qu'il y avait maintenant deux tests) : corrigé, **3 survivaient encore**. Cause : à la vraie pose les profils concordent partout, donc écarter des points ou changer leur espacement change à peine la NCC, et la tolérance (5e-3) était 4 ordres de grandeur au-dessus de l'écart réel (1e-7). Corrections : bruit de pleine amplitude hors masque, tolérance 1e-4, et la référence adopte la règle de masque du coût (masque interpolé > 0,5 au lieu du plus proche voisin : la différence valait 3e-3). Alors 21/21. Leçons : un mutant qui survit désigne un jeu de test trop facile ; et **vérifier le script de mutation lui-même** (un mutant doit pouvoir être classé « survit »).

**Suite** : brique 4, le recalage d'une coupe avec ce coût (Adam, plusieurs départs), puis la boucle sur toutes les coupes.

---

## 2026-10-12 — Estimation coupe-coupe sur toutes les coupes : balayages, repère libre, critère révisé

- **Quoi** : recaler toutes les coupes l'une après l'autre avec le coût d'intersection (Adam par coupe), en **balayages** : ordre aléatoire à graine fixe (Fisher–Yates avec un générateur xorshift), pose mise à jour tout de suite pour que les coupes suivantes voient la correction (Gauss–Seidel), et mise à jour acceptée seulement si la concordance ne baisse pas.
- **Repère libre** : sans volume de référence, rien ne fixe le repère ; toutes les poses peuvent dériver ensemble sans changer la qualité. L'erreur se mesure donc **après retrait du mouvement rigide commun** (Kabsch : décomposition en valeurs singulières `h.svd(true, true)` de nalgebra, correction du signe du déterminant pour rester une rotation). Test : un mouvement commun ajouté aux vraies poses donne une erreur nulle (1e-6 mm).
- **Critère révisé, dit comme tel** : le critère « ≥ 90 % des coupes à ≤ 2 mm » portait sur toutes les coupes, y compris celles que la fonction ne traite jamais (bords, trop peu de masque) : 83 % seulement, donc non atteint tel que fixé. J'ai ensuite restreint le critère aux coupes recalées (97 %), en comptant les autres à part. Cette révision est écrite après coup, dans le code et dans les notes : un critère révisé n'est pas un critère atteint.
- **Résultats** : jeux simulés à mouvement lisse ou indépendant ±2 : 93 % et 96 % des coupes recalées à ≤ 1,5 mm de la vérité ; ±4 : 79–81 % ; ±6 : échec (pas de capture). 80 s pour 108 coupes.

**Suite** : évaluation sur données réelles avec le juge.

---

## 2026-10-12 — Une commande complète : `ValueEnum`, `?` dans une fermeture, et le choix du backend de Burn

- **Quoi (Rust)** : (1) `#[derive(ValueEnum)]` de clap transforme une énumération en argument de ligne de commande : `--motion s2s` devient `MotionArg::S2s`, et toute autre valeur est refusée avec la liste des valeurs possibles. L'énumération est définie dans `medx`, pas dans la bibliothèque (qui ne dépend pas de clap), et une implémentation de `From` la convertit vers le type de la bibliothèque. (2) L'opérateur `?` ne s'utilise que dans une fonction qui renvoie un `Result` ; `svr_recon` renvoie un `ExitCode`. On enveloppe donc la suite d'opérations dans une **fermeture** typée appelée aussitôt, `(|| -> Result<(), SvrError> { … })()`, dont on examine ensuite le résultat avec un `match` : un seul endroit pour afficher l'erreur. (3) `Option::map_or_else(défaut, conversion)` : valeur par défaut calculée seulement si l'option est vide (ici le device par défaut de l'algorithme). (4) Un `match` **exhaustif** sur `Motion` dans `default_device_kind` : ajouter un algorithme ne compile plus tant qu'on n'a pas décidé de son device.
- **Quoi (Burn)** : un `Device` se construit explicitement, `Device::flex()` (CPU, Rust pur) ou `Device::wgpu(DeviceKind::DefaultDevice)` (GPU), puis `.autodiff()` active la différentiation automatique. `Device::default()` dépend des fonctionnalités compilées : on préfère le constructeur explicite. **Mesure** : sur ce projet, le GPU est *plus lent* que le CPU (118 s contre 18 s sur des stacks simulés, 556 s contre 150 s sur un sujet réel) parce que le recalage lance des centaines de milliers de petits calculs ; les poses sont de même qualité mais pas identiques (f32 sur GPU, minimum local parfois différent). Le CPU est déterministe, le GPU non reproductible au bit près.
- **Pourquoi ici** : rendre le SVR utilisable sans lire les tests (jalon 1 : `medx svr recon`) ; le défaut de calcul dépend de l'algorithme, décidé sur mesures et non par principe.
- **Où** : `crates/medx/src/main.rs` (`MotionArg`, `DeviceArg`, `svr_recon`), `crates/medoxide-svr/src/pipeline.rs` (`Motion`, `DeviceKind`, `autodiff_device`, `default_device_kind`, `reconstruct`, `write_volume`, `write_poses`), documentation publique dans `book/src/svr.md`.
- **Test de régression sur données réelles** : la commande, sur CPU, redonne exactement les poses obtenues avant son écriture (identiques au bit près) ; le volume diffère de 7e-7 en relatif (sommes parallélisées dans un ordre non fixé).

---

## 2026-10-13 — Paralléliser le recalage des coupes : `Send` / `Sync`, et pourquoi le gain reste petit

- **Quoi (Rust)** : `rayon` (`par_iter().map(…).collect()`) lance une tâche par coupe ; le compilateur n'accepte que si les données partagées sont `Sync` (lisibles depuis plusieurs threads) et les résultats `Send` (transmissibles entre threads). Ici le `Device` de Burn avec différentiation automatique et les tenseurs passent ce contrôle : on peut construire des graphes de calcul distincts depuis plusieurs threads. `collect` rend les résultats **dans l'ordre des tâches** : le résultat ne dépend donc pas du nombre de threads (poses identiques au bit près à la version en série, vérifié par test).
- **Quoi (méthode)** : une **comparaison contrôlée** (ancien et nouveau code alternés, mêmes conditions) a montré un gain de **×1,21** (109 → 90 s, 133 → 110 s par cycle), alors que deux mesures prises à des moments différents suggéraient ×2 : la charge de la machine fait varier les durées de 40 % d'une passe à l'autre. Règle retenue : ne comparer que des passes alternées dans le même créneau.
- **Pourquoi le gain est petit** : l'échantillonnage de la pile d'appels (`sample`) montre ~36 % du temps actif passé dans `swtch_pri` (des threads qui cèdent la main en boucle) et dans un verrou `parking_lot` : le **serveur de différentiation automatique de Burn est partagé** et les threads s'y disputent l'accès ; le taux d'occupation reste à ~4 cœurs sur 12 et la durée d'un cycle ne dépend presque pas du nombre de threads (85 à 110 s de 4 à 12 threads). Le coût dominant du recalage est le **grand nombre de petites opérations** (une coupe = des centaines d'opérations sur de petits tenseurs, répétées 120 fois), pas le calcul. La piste suivante est de **regrouper les coupes dans un seul calcul par lots** (tenseurs `[coupes, pixels, …]`), ce qui amortit ce coût fixe et convient aussi au GPU.
- **Où** : `crates/medoxide-svr/src/align.rs` (`register_slices_leave_window_out` parallèle ; l'ancienne version en série sert d'oracle de test), test `the_parallel_leave_window_out_registration_equals_the_serial_one` (écart 0 avec la version en série, 8 mutants sur 8 détectés).

---

## 2026-10-13 — Le recalage par lots : une lecture trilinéaire pour `S` coupes à la fois, et une hypothèse à moitié fausse

- **Quoi (Burn)** : `trilinear_sample_batch` lit `S` volumes (un par coupe, mis bout à bout dans un seul tenseur de forme `[S·nx·ny·nz]`) en `P` points chacun, avec des tenseurs `[S, P, …]` : un décalage d'indice par coupe (`Tensor::arange`, `mul_scalar`, `reshape` puis `expand` pour le diffuser sur les points) et une lecture par indices aplatis (`select`), au lieu de `S` graphes de calcul séparés. La NCC (`ncc`) était déjà écrite par lots (`[S, P]`).
- **Pourquoi ici** : le recalage coupe par coupe est le goulot de l'algorithme coupe-volume (environ la moitié de chaque cycle sont des relances). Hypothèse : le coût vient d'un coût **fixe** par opération (lancement, graphe), que le regroupement amortit.
- **Mesure (sonde, 36 coupes × 15 000 pixels, volumes de la taille d'une vraie grille)** : sur **CPU** l'hypothèse est **fausse** (séquence 66 ms, lot 81 ms : une coupe ne coûte que ~2 ms, c'est du vrai calcul) ; sur **GPU** elle est **vraie** (séquence 188 ms, lot 14 ms : ×13, soit 4,7 fois plus vite que le CPU). Valeurs identiques, gradients identiques (cosinus 1,000000). Leçon : le même code se comporte de façon opposée selon le backend ; on mesure sur chaque cible avant de décider, et un résultat négatif (« le GPU est plus lent ») ne vaut que pour la formulation mesurée.
- **Où** : `crates/medoxide-svr/src/diff.rs` (`trilinear_sample_batch`, test ignoré `probe_batched_trilinear_sampling_speed`).

---

## 2026-10-13 — Mesurer avant d'optimiser : le calcul dont personne ne lit le résultat

- **Quoi (méthode)** : après avoir parallélisé le recalage (×1,2) puis écrit un recalage par lots (utile seulement sur GPU, et encore plus lent que le CPU sur la chaîne complète), j'ai **chronométré chaque phase** de la boucle coupe-volume : le gradient conjugué prenait ~44 s par cycle (près de 300 s sur ~450), le recalage seulement 20 à 28 s. Un essai « moins d'itérations aux cycles intermédiaires » a donné des poses **identiques** à la pleine précision : preuve que ces reconstructions intermédiaires **ne sont jamais lues** (la référence de chaque coupe vient de l'adjoint normalisé des autres coupes, pas du volume reconstruit). Les sauter (`skip_unused_reconstructions`) a divisé la durée par 2,5 (374-403 s → 151 s) avec des poses identiques au bit près sur un sujet réel. Leçon : avant de rendre un calcul plus rapide, vérifier que son résultat sert ; un test « poses identiques » est ce qui prouve qu'un calcul est mort.
- **Quoi (Rust)** : une `Option` rend explicite l'absence de résultat (`let resultat = if inutile { None } else { Some(…) }`), et `if let Some(r) = resultat` ne met à jour l'état que si le calcul a eu lieu ; le compilateur force à traiter le cas `None` partout où on lit le volume (`expect` avec un message, seulement dans la branche où il existe forcément).
- **Résultats négatifs gardés** : le sous-échantillonnage des pixels (un sur deux dans chaque direction) n'a réduit la durée que de 13 % pour une concordance un peu plus basse : retiré (pas d'option inutile). Le recalage par lots sur GPU (349 s) reste plus lent que le CPU (151 s) : le calcul est plus efficace sur CPU pour des coupes de ~15 000 pixels, et la chaîne GPU est dominée par le coût des opérations de pose et de gradient plutôt que par l'échantillonnage que la sonde avait mesuré (sonde : 14 ms pour 36 coupes ; chaîne complète : ~60 ms par itération et par lot de 22 coupes).
- **Où** : `crates/medoxide-svr/src/align.rs` (`reconstruct_with_motion_correction`, `register_leave_window_out_by_batches`), `crates/medoxide-svr/src/diff.rs` (`register_slices_robust_batch`, `apply_pose_batch`), tests `skipping_the_unused_reconstructions_keeps_the_poses` et `the_batched_registration_equals_the_per_slice_one`.

---

## 2026-10-13 — Régler un hyperparamètre sans se tromper : séparer réglage et évaluation, et contrôler le biais du juge

- **Quoi (méthode)** : le quadrillage de nos volumes, « inexpliqué » depuis des jours, venait du poids de régularisation `α` (0,01, réglé sur du bruit **simulé**) : trop faible pour des données réelles. Régler `α` sur le juge hors échantillon (NCC de coupes jamais vues) a demandé trois précautions : (1) **séparer les sujets de réglage (2) et d'évaluation (4)** et fixer les critères avant (gain moyen ≥ 0,01, ≥ 3 sujets sur 4, aucun sujet à plus de −0,005) → atteints (+0,036, 4/4) ; (2) **l'unité statistique est le sujet** (moyenne des 3 repliements) ; (3) **contrôler le biais du juge** : un volume plus lisse prédit mieux des coupes bruitées sans être meilleur ; un flou de 1 voxel ajoute +0,04 aux volumes de SVRTK. L'avantage de notre méthode sur SVRTK passe donc de +0,07 (brut) à +0,02 / +0,06 (face à un SVRTK lissé de façon optimale).
- **Leçon** : un changement de réglage (ici α de 0,01 à 0,1) invalide les comparaisons faites avant ; la comparaison à SVRTK et NeSVoR a été **refaite en entier** avec le nouveau réglage, et la conclusion a changé (la correction du mouvement apporte moins qu'on ne le croyait quand tout le monde est bien régularisé : `s2s` +0,011 en moyenne sur « sans correction », `s2v` +0,002).
- **Où** : `crates/medoxide-svr/src/pipeline.rs` (`alpha` par défaut), `book/src/validation.md` (« Choix de la régularisation α » et évaluation sur données réelles), variable `MEDOXIDE_ALPHA` du test d'évaluation réel.

---

## 2026-10-13 — Une méthode qui gagne en simulation et pas sur le réel : poids par arête, IRLS, et une frontière à deux axes

- **Quoi (Rust)** : `Option<EdgeWeights>` : `None` garde le chemin existant **identique au bit près** ; les poids sont lus arête par arête dans la même boucle que la pénalité quadratique, donc la valeur reste quadratique en `x` pour des poids fixés et le gradient conjugué s'applique. Un test compare `Some(poids à 1)` à `None` par `assert_eq!` sur des `f64` (égalité exacte, pas de tolérance).
- **Quoi (méthode)** : (1) **moindres carrés repondérés itérés** (IRLS) pour Huber : résoudre un problème quadratique, recalculer les poids `δ/|d|` des arêtes où la différence `d` dépasse `δ = κ × médiane`, recommencer ; (2) un indicateur de netteté doit être **validé par dose-réponse** avant usage : le premier (gradient au 95ᵉ centile normalisé par le 99,5ᵉ centile) a échoué (non monotone sous flou) ; le second (gradient moyen du volume légèrement lissé, normalisé par la médiane) passe ; (3) comparer deux méthodes par **frontière** (juge, netteté) et non par un seul score : en baissant simplement α, Tikhonov gagne aussi en netteté ; Huber n'est utile que s'il est au-dessus de cette frontière. Il ne l'est pas sur nos données réelles, alors qu'il gagne +2,1 dB sur l'atlas simulé.
- **Leçon** : un résultat de simulation (même avec vérité connue) ne dispense pas du test sur le réel ; et un test de mutation a révélé deux défauts de test que la couverture de lignes ne montre pas (le test de différences finies vérifiait la cohérence interne, pas **quel** poids est lu ; un paramètre `h` redondant car les poids sont invariants d'échelle).
- **Où** : `crates/medoxide-svr/src/recon.rs` (`EdgeWeights`, `regularization`, `conjugate_gradient_edge_preserving`), `crates/medoxide-svr/src/pipeline.rs` (`edge_kappa`, `edge_outer`), option `--edge-kappa` de `medx svr recon`.

---

## 2026-10-14 — Comprendre un échec : mesurer l'accord, simuler avec vérité connue, reproduire le réel en simulation

- **Quoi (méthode)** : pour comprendre pourquoi aucune méthode ne corrige certains sujets, quatre étapes, chacune bon marché et chacune décisive : (1) **l'accord des poses entre méthodes** (alignement rigide global puis écart par coupe) : trois régimes (0,5-1 mm, 1-2 mm, 6-13 mm) montrent que le problème est mal posé ou hors de portée, sans besoin de vérité terrain ; (2) **une simulation avec vérité connue** donne la portée de capture (±4 mm) à comparer à l'amplitude estimée des sujets ; (3) une brique candidate (gros vers fin) qui gagne en simulation propre mais **perd sur le réel** désigne ce que le simulateur omet ; (4) on **ajoute cette omission au simulateur** (champ de biais fixe dans le repère du scanner) : si le simulateur reproduit alors l'échec réel (la passe grossière s'effondre de 92 % à 4 %), l'explication est crédible, et on peut chercher une brique qui y répond (passe-haut des profils : 3 % → 59 %) en **vérifiant sur le réel** (juge à 4 stacks, +0,015).
- **Quoi (Rust/Burn)** : une convolution normalisée dans un masque (`blur_slice_in_mask` : `flou(image · masque) / flou(masque)`) évite que le fond entre dans les pixels voisins ; le passe-haut des profils est une soustraction `p − (p ⊙ w) K / (w K)` avec une matrice de lissage `K` de forme `[T, T]` appliquée par `matmul` à un lot de profils `[J, T]`, entièrement différentiable ; un mutant « noyau non normalisé » a survécu parce que la normalisation s'annule dans le rapport signal / masque : le code a été simplifié.
- **Leçon** : « ce qui marche en simulation ne se transfère pas au réel » (deuxième occurrence : α, puis gros vers fin) n'est pas une fatalité ; chaque occurrence désigne une propriété du réel absente du simulateur, à ajouter au simulateur puis à tester.
- **Où** : `crates/medoxide-svr/src/s2s.rs` (`blur_slice_in_mask`, `sweep_schedule`, `gaussian_smoothing_matrix`, `highpass_profiles`), `scripts/evaluate_simulated_motion.py`, `scripts/make_pyrecon_benchmark.py` (`--biais-pct`), `scripts/benchmark_4stacks.py`.

---

## 2026-10-14 — Partager des paramètres par bloc, chercher avant de descendre, et ne pas se laisser tromper par une AUC regroupée

- **Quoi (méthode)** : (1) **un bloc de coupes = un seul jeu de 6 paramètres** : on divise le nombre d'inconnues par la taille du bloc, ce qui rend le problème bien posé pour un décalage de stack entier (le recalage par coupe, local, n'y arrive pas au-delà de ~4 mm) ; la **hiérarchie** (stack, puis 2, 4… blocs) va du gros vers le fin ; (2) une **recherche exhaustive sur une grille avant la descente de gradient** : Adam ne trouve qu'un minimum local, la grille choisit le bassin (d'abord les translations à rotation nulle, puis les rotations autour de la meilleure translation, pour éviter une grille à 6 dimensions) ; (3) **comparer à un outil externe commence par valider sa convention de transformation par mesure** (corrélation coupe/volume avec la transformation lue, son inverse et l'identité : 0,92-0,94 contre 0,38-0,65 et 0,44) ; (4) l'**AUC** (probabilité qu'une coupe mal recalée ait un moins bon indicateur qu'une bonne) et le piège de l'**AUC regroupée** : mélanger des jeux dont la part de mauvaises coupes varie de 7 à 100 % fait confondre « différence entre jeux » et « pouvoir de classer les coupes d'un jeu » (0,94 regroupée, 0,50 à 0,93 dans un jeu) ; la validation « un jeu laissé de côté » l'a montré.
- **Quoi (Rust)** : `pub(crate) fn grille_1d` (grille symétrique contenant 0, testée par valeurs exactes) ; `block_partition` (`(b * n / blocs)..((b + 1) * n / blocs)` : partition en blocs de tailles différant d'au plus 1, sans trou ni chevauchement) ; une transformation commune composée à la pose de chaque coupe du bloc seulement si la concordance du bloc ne baisse pas.
- **Leçon** : un résultat « indécidable » est un résultat : sur le sujet le plus agité, deux familles de solutions (décalages de stack de 4-5 mm ou de 18-22 mm) coexistent entre cinq méthodes, et nos mesures ne permettent pas d'arbitrer ; ne pas conclure à partir de ce qu'on optimise soi-même (notre concordance préfère notre solution, ce qui ne prouve rien).
- **Où** : `crates/medoxide-svr/src/s2s.rs` (`register_block_s2s`, `block_partition`, `align_blocks`, `grille_1d`), `scripts/read_niftymic_poses.py`, `scripts/analyse_accord_poses.py`, `scripts/analyse_qualite_coupes.py`.

---

## 2026-10-14 — Estimer un champ multiplicatif par moindres carrés dans le log, et fixer la jauge

- **Quoi (méthode)** : un biais **multiplicatif** devient **additif** dans le log (`log y = log tissu + log b`), donc estimable par un système **linéaire** : chaque paire de coupes qui se croisent donne, en un point de leur droite (même tissu), `log y1 − log y2 = φ(x1)·c_s1 − φ(x2)·c_s2`, avec `φ` une base de polynômes de degré 3 et `c_s` les coefficients du stack `s`. Deux idées à retenir : (1) le champ du scanner dépend de la position **nominale** (en-tête) du pixel, pas de l'anatomie qui a bougé : `x1` et `x2` sont donc deux positions différentes pour le même point de tissu, ce qui rend le problème identifiable ; (2) **fixer la jauge** : seul un gain commun est invisible (multiplier tous les champs par une même constante ne change aucune différence), on fixe donc le terme constant d'un stack à 0 et on n'estime que des rapports de gain ; une petite régularisation (sans toucher aux constantes) stabilise le système.
- **Mesure (simulateur, champ vrai connu)** : corrélation de 0,96 à 0,997 avec le vrai champ, rapports de gain à 0,003 près ; avec des poses d'en-tête fausses de 4 à 6 mm, 0,93-0,94 pour deux stacks et 0,73 pour le troisième (champ de plus faible amplitude), gains toujours justes : un champ de basse fréquence se dégrade doucement quand les poses sont fausses. Sans biais, l'écart type du log estimé est de 0,023 à 0,028 (plancher du bruit d'anatomie entre coupes de stacks différents).
- **Découverte au port en Rust (indétermination)** : le champ n'est identifiable qu'**à un champ commun près attaché à l'anatomie** : ajouter à TOUS les stacks un même champ lisse de la position vraie ne change aucun rapport d'intensité entre coupes qui se croisent, et un polynôme reste un polynôme après un mouvement rigide : l'indétermination est de dimension 20 (tous les coefficients), pas seulement le gain. Mon premier critère (corrélation avec le vrai champ) portait sur une quantité non identifiable ; mesure : erreur absolue du champ 0,09-0,10, erreur du champ relatif entre stacks 0,04. La bonne mesure est l'**incohérence d'intensité aux intersections** (`intensity_inconsistency`), qui ne voit que ce qui est identifiable : sur l'atlas avec biais de 30 %, 0,358 → 0,088 avec les poses vraies, soit exactement le plancher sans biais (0,090). Leçon : avant de fixer un critère sur un paramètre estimé, se demander s'il est identifiable ; un test de mutation a aussi montré qu'avec un mouvement par stack, utiliser les positions corrigées au lieu des nominales ne change rien (même raison), et qu'il faut un mouvement par coupe pour que le test discrimine.
- **Où** : `scripts/prototype_champ_biais.py` (référence Python), `crates/medoxide-svr/src/bias.rs` (`estimate_bias_fields`, `intensity_inconsistency`, `BiasFields`), tests `the_bias_estimation_*`, `compare_the_bias_estimation_with_the_python_reference` (ignoré : données locales).

---

## 2026-10-14 — Une mesure doit être invariante à ce qu'on corrige, et une correction doit savoir s'abstenir

- **Quoi (méthode)** : (1) un **juge qui compare à des données brutes pénalise mécaniquement** une correction appliquée aux données d'apprentissage : le juge hors échantillon compare les coupes du stack de test, avec leur propre biais, à un volume reconstruit à partir de stacks corrigés ; le NCC chute (0,61 contre 0,85) sans que la méthode soit en cause. Avant d'utiliser une mesure, se demander si elle est invariante à ce qu'on change ; ici on a pris des mesures qui ne dépendent que des poses (concordance aux intersections sur images brutes, accord avec d'autres méthodes). (2) une **garde « ne pas nuire »** : un estimateur appliqué sans preuve s'ajuste au bruit (ici, à la structure d'anatomie entre coupes mal alignées) ; on n'applique la correction que si elle réduit d'au moins 10 % l'incohérence qu'elle prétend corriger (0,4 % sans biais, 35,7 % avec) ; sans garde 83 → 55 %, avec garde 83 → 83 %. (3) **deux briques qui s'influencent** : l'alignement par stack, activé par défaut après des mesures sans biais, régressait en présence d'un biais (59 → 3 %) ; seule la mesure croisée (blocs × biais) l'a montré, et la correction de biais l'a réparé (65 %). Leçon : tester chaque brique dans les conditions où une autre brique est censée échouer.
- **Quoi (Rust)** : `Stack::divided_by_log_field` (copie dont chaque voxel est divisé par `exp(f(position nominale))`, masque conservé) ; `correct_stacks` (garde sur la réduction d'incohérence) ; alternance estimer–corriger–recaler dans `reconstruct`, dont le câblage est testé par égalité exacte avec la séquence directe (poses, rapports par coupe, volume) et par l'effet du nombre d'alternances.
- **Où** : `crates/medoxide-svr/src/pipeline.rs` (`s2s_bias_rounds`, `s2s_bias_min_reduction`, `correct_stacks`), `crates/medoxide-svr/src/lib.rs` (`divided_by_log_field`), `crates/medoxide-svr/src/bias.rs` (`inconsistency_reduction`), options `--s2s-bias-rounds` et `--s2s-bias-min-reduction` de `medx svr recon`.

---

## 2026-10-15 — Quand le simulateur réussit et pas le réel, pour la troisième fois

- **Quoi (méthode)** : on a refait l'essai le plus propre possible : ajouter au simulateur la propriété réelle qu'on soupçonnait (biais d'intensité), la corriger, et rejouer la méthode qui échouait (gros vers fin). Simulation : 0 → 65 % et 16 → 68 % à ±6 mm ; réel : concordance en baisse sur 6 sujets sur 6 (−0,05 en moyenne, −0,096 au pire). Le biais n'explique donc pas à lui seul l'échec ; il en reste au moins une autre, absente du simulateur. Sont testables une à une : variations d'intensité plus rapides que le champ, variations d'une coupe à l'autre, profil de coupe selon l'orientation, mouvement dans la coupe. Règle conservée : on ne décide qu'avec une mesure sur le réel, et on confirme une baisse de concordance par un second indicateur indépendant (accord avec d'autres méthodes).
- **Quoi (outillage)** : un script qui **réutilise les fichiers existants** peut rendre un ancien résultat sous un nouveau nom (1 % rendu à la place de 0 % pour la même configuration) ; vérifier par une mesure directe quand un résultat est identique au chiffre près à un résultat antérieur ; reconstruire le binaire après un changement de défaut (les tests compilent leur propre version).
- **Quoi (regarder les volumes)** : la figure des reconstructions a montré un défaut que toutes les mesures fondées sur les poses avaient manqué (volumes assombris, vignettage) : un polynôme de degré 3 diverge hors des zones contraintes (jusqu'à exp(10)). Remèdes : régularisation 100 fois plus forte et écrêtage à la plage observée (une fonction qui extrapole doit être bornée). Les mesures de poses ne voient pas les défauts d'intensité du volume.
- **Quoi (la cause, enfin mesurée)** : pour comprendre l'écart simulation/réel, on a construit un **banc d'essai réel avec une référence de consensus** : perturber par un mouvement connu les poses d'un sujet bien recalé, relancer le recalage, mesurer le retour à la référence. Résultat décisif : la portée de capture réelle est d'environ ±2 mm (±4 mm en simulation) et le flou σ = 6 la réduit au lieu de l'étendre ; un flou de 1 à 1,5 pixel la porte à ±3 mm (68 % contre 11 % à 3 mm). Deux précautions : un **témoin** (mêmes balayages supplémentaires sans flou : 20 %) isole l'effet du flou de celui du nombre de balayages ; et une mesure **non circulaire** (référence de consensus) est préférable à l'objectif que la méthode optimise (la concordance). Le simulateur d'atlas est trop lisse : on règle sur le réel, on garde le simulateur pour les régressions.
- **Quoi (rigueur du banc d'essai)** : une mesure sur une seule perturbation aléatoire peut varier de 24 à 63 % pour la même méthode : comparer des variantes exige **plusieurs graines** ; une référence qui est la sortie de la méthode testée est **circulaire** (changer le fichier de référence a fait passer 37 % à 49 %) : figer une référence **indépendante**. Refaire la vérification a ramené l'effet du flou de « 72 contre 11 % » à « 66 contre 29 % » (moyenne de trois graines, référence SVRTK), tout en confirmant l'ordre des méthodes : un résultat robuste est plus modeste qu'un tirage chanceux. Et une piste séduisante (pondérer les partenaires par leur concordance) peut échouer pour une raison de fond : la concordance est une propriété de la paire, elle n'identifie pas les partenaires fiables quand la majorité est fausse.
- **Où** : `book/src/validation.md` (« Retour au gros-vers-fin après la correction de biais », « Un flou adapté aux données réelles », « Correction du champ de biais par stack »), `crates/medoxide-svr/src/recon.rs` (`diagnose_the_capture_range_on_real_data`), `crates/medoxide-svr/src/bias.rs` (`log_field` écrêté, `log_field_range`).

---

## 2026-10-16 — Vérifier les réglages d'un outil de comparaison avant de conclure qu'il est mauvais

- **Quoi (méthode)** : les volumes NiftyMIC de la figure semblaient mauvais (bandes brillantes, doublons) et j'avais conclu à des « zones non recalées ». La cause était un réglage par défaut : `use-masks-srr = 0` (les masques ne servent qu'au recalage, la reconstruction finale utilise les images entières). Lire le fichier de configuration que l'outil écrit lui-même a suffi à le voir. Règle : quand un outil externe est mauvais, lire sa configuration complète et vérifier que la même entrée (ici les mêmes masques fetalBET) est réellement utilisée à toutes les étapes, avant d'en tirer une conclusion sur sa qualité.
- **Quoi (outillage)** : plusieurs conteneurs émulés en parallèle sont tués faute de mémoire sans message d'erreur (le journal s'arrête au milieu d'une étape) : les lancer l'un après l'autre.
- **Où** : `scripts/figure_reconstructions_tous.py` (masque commun, recalage avec métrique masquée), `book/src/validation.md` (« Comparaison avec NiftyMIC »).

## 2026-10-17 — Un a priori de régularité vaut mieux qu'un meilleur départ, et son poids se choisit par des critères écrits d'avance

- **Quoi (concept)** : une pénalité quadratique sur l'écart entre le mouvement d'une coupe et celui de ses voisines (a priori de régularité temporelle) fait passer la part de coupes bien recalées de 23 à 85 % (mouvement lisse), là où trois variantes de multi-départ n'avaient rien donné : le goulot n'était pas l'optimisation mais l'information locale (une coupe seule est ambiguë, ses voisines lèvent l'ambiguïté).
- **Quoi (méthode)** : la concordance ne peut pas servir à juger un a priori de régularité (c'est ce que le recalage maximise) : il faut une référence indépendante (SVRTK), plusieurs graines (variance ±15 points) et, sur données réelles, l'accord des poses. Le poids λ a été choisi parmi trois valeurs par cinq critères écrits avant la mesure ; le plus petit qui les satisfait est retenu.
- **Où** : `crates/medoxide-svr/src/s2s.rs` (`IntersectionProblem::with_temporal_prior`), `book/src/validation.md` (« Régularisation temporelle »).

## 2026-10-17 — Une pénalité robuste résout un cas et en perd un autre ; le banc le plus réaliste tranche

- **Quoi (concept)** : une pénalité de Geman-McClure `d²/(1 + d²/c²)` (quadratique pour `d ≪ c`, bornée au-delà) rend l'a priori temporel tolérant aux écarts entre voisines ; avec une échelle `c` décroissante (non-convexité graduée), le même réglage tient les mouvements indépendants, lisses et à sauts sur un banc semi-synthétique. Mais sur le banc de portée réel (grand décalage lisse), un `c` petit en fin de balayage ne tire plus les coupes éloignées et le gain disparaît.
- **Quoi (méthode)** : (1) un banc à vérité exacte et contenu réel (E2) est utile mais un banc plus proche de la réalité du mouvement (poses de consensus réelles perturbées) peut rejeter ce qu'il approuve : les critères écrits d'avance doivent donc couvrir les deux avant de changer un défaut ; (2) Adam normalise les gradients : une pénalité « saturée » de gradient minuscule mais non nul déplace une coupe sans information de concordance, donc un test ne peut pas exiger « presque pas d'effet » ; il compare des variantes entre elles ; (3) le test de mutation a révélé que le test de câblage ne distinguait pas un indice de balayage local d'un indice global : il a fallu un banc à deux balayages sans échelle intermédiaire pour que la différence devienne exacte ; (4) les bancs de comparaison excluaient l'alignement par stack de production : vérifier que le banc contient ce que le défaut contient.
- **Où** : `crates/medoxide-svr/src/s2s.rs` (`with_temporal_robustness`, `robust_scale`, `temporal_prior_inputs`), `book/src/validation.md` (« Régularisation temporelle »), `docs/RECHERCHE_MULTISTART.md` (§ 12 à 15).

## 2026-10-18 — Le chaînage de deux estimateurs gagne sur le banc exact et perd sur le réel ; vérifier ce que mesure le seuil

- **Quoi (concept)** : enchaîner un estimateur robuste sans volume (coupe-coupe) et un estimateur volumique plus fin (coupe-volume) est la structure classique des pipelines ; sur un banc à vérité exacte il gagne beaucoup (jusqu'à +48 points), sur six sujets réels il dégrade légèrement l'accord avec les méthodes volumiques indépendantes. Raison probable : le banc simule les coupes avec le même modèle direct que l'estimateur volumique, ce qui le favorise.
- **Quoi (méthode)** : (1) un indicateur à seuil (part ≤ 1,5 mm) peut masquer un plancher de précision : regarder aussi médiane et 90ᵉ centile ; (2) mon étiquetage des sujets dans un tableau a été faux parce que j'ai supposé l'ordre des sujets au lieu de le relire : toujours recopier l'ordre depuis la commande ; (3) un test qui compare deux appels de la même fonction ne détecte pas une erreur dans cette fonction : le test de câblage doit comparer à un calcul indépendant, ou vérifier que chaque entrée change le résultat ; (4) des mutants « équivalents » existent (zéro cycle = identité) : les reconnaître plutôt que d'allonger les tests.
- **Où** : `crates/medoxide-svr/src/pipeline.rs` (`refine_with_slice_to_volume`), `book/src/validation.md`, `docs/RECHERCHE_MULTISTART.md` (§ 18).

## 2026-10-18 — Une bonne prédiction d'échec ne suffit pas à justifier une exclusion ; vérifier la fin d'un calcul avant de tabuler

- **Quoi (concept)** : la concordance finale de chaque coupe prédit son échec de pose (AUC 0,72 à 0,86), mais écarter les moins bien recalées dégrade la netteté : retirer des données coûte plus (bruit, flou) que les erreurs de pose évitées. Un prédicteur modéré justifie au mieux une pondération douce, pas une exclusion.
- **Quoi (méthode)** : (1) j'ai tabulé un résultat avant la fin d'un des calculs (le quatrième repli d'un sujet) sans vérifier le fichier marqueur de fin : le tableau commité avait des chiffres faux pour ce sujet, corrigé dans un erratum le jour même ; règle : tabuler seulement quand le marqueur de fin existe et que le nombre de lignes est celui attendu ; (2) pour juger une option de reconstruction, réutiliser les volumes de la base (mêmes poses) fait gagner la moitié du calcul ; (3) un mutant d'indexation (`<` remplacé par `<=`) n'est détecté que si le test essaie exactement la valeur limite.
- **Où** : `crates/medoxide-svr/src/pipeline.rs` (`slices_to_exclude`, `without_excluded_slices`), `crates/medoxide-svr/src/lib.rs` (`without_slices`), `docs/RECHERCHE_MULTISTART.md` (§ 22).

## 2026-10-19 — Convertir un réseau PyTorch en Rust par ONNX, et vérifier avec un critère relatif

- **Quoi (concept)** : ONNX décrit un réseau comme un graphe d'opérateurs standard avec ses poids, indépendamment de PyTorch ; `onnx2burn` le lit et génère le code Rust des couches Burn (`Conv3d`, `ConvTranspose3d`, `InstanceNorm`, `PRelu`…) et un fichier de poids `burnpack`. On ne réentraîne rien : le modèle est celui des auteurs. Le code généré est indépendant de la taille spatiale, donc un export à 64³ sert aussi à 256³.
- **Quoi (méthode)** : (1) un critère de fidélité sur des logits se pose en écart **relatif** (max |Δ| / max |logit|), pas absolu : deux réseaux au même bruit d'arrondi donnent des écarts absolus proportionnels à l'amplitude de leurs logits ; j'avais écrit le critère en absolu, il a échoué pour un réseau aux logits plus grands, et je l'ai amendé en le signalant ; (2) avec 20 classes, quelques voxels aux logits quasi égaux peuvent changer d'étiquette sans erreur : l'accord se mesure à 99,9 %, pas à 100 % ; (3) un test qui lit des fichiers locaux (poids GPL hors dépôt) est marqué `#[ignore]` et s'exécute explicitement ; (4) le chargement strict des poids (`strict=True`) détecte une clé manquante, que le script officiel (`strict=False`) aurait laissée passer.
- **Où** : `crates/medoxide-bounti/` (modèle généré et test), `scripts/export_bounti_onnx.py`, `scripts/make_bounti_reference.py`, `docs/BOUNTI.md`.

## 2026-10-19 — Une réduction sur tout un volume perd sa précision avec la taille ; borner la mémoire avant un calcul en double précision

- **Quoi (concept)** : la moyenne et la variance d'une normalisation d'instance somment tous les voxels d'un canal. En f32, une réduction en un seul passage sur 16,7 millions de termes accumule l'erreur d'arrondi : mesurée contre f64, l'erreur de la sortie normalisée passe de 3e-5 à 64³ à 1e-2 à 256³ (GPU) et à 1,6e-1 (CPU). Sommer une dimension après l'autre (trois réductions de 256 termes) ramène l'erreur à 2e-6 à toutes les tailles. Une convolution, qui somme toujours le même nombre de termes, n'a pas ce défaut.
- **Quoi (méthode)** : (1) un test numérique à une seule petite taille (64³, bruit uniforme) ne voit pas un défaut qui dépend de la taille : mesurer à plusieurs tailles et sur une entrée réaliste ; (2) pour localiser une erreur, la tester **isolément** (une couche contre un calcul en f64) plutôt que le réseau entier ; (3) comparer à PyTorch f32 mélange l'erreur de PyTorch et celle de Burn : une référence en f64 sépare les deux ; (4) **borner la mémoire avant de lancer un calcul en double précision à grande taille** : celui de la référence f64 à 256³ a fait planter la machine (la version f32 utilisait déjà 6,6 à 13 Go sur 24).
- **Quoi (suite, deuxième cause)** : après la cascade, un écart de 7 fois celui de PyTorch subsistait contre la référence f64, identique sur GPU et sur CPU : deux noyaux de calcul différents ne donnent pas la même erreur par hasard, donc la cause était dans le code commun. C'était la dépendance au **rapport moyenne / écart type** : sommer des valeurs proches de la moyenne perd de la précision relative à l'écart type (2,4e-4 à un rapport de 1000). La moyenne corrigée en deux passes (recentrer sur une première estimation, puis moyenne résiduelle) la supprime. Enseignement : **une même erreur sur deux backends désigne le code partagé** ; mon test de précision initial n'avait qu'un rapport de 3 et ne pouvait pas le voir.
- **Où** : `crates/medoxide-bounti/src/norme.rs` et ses tests, `scripts/analyse_precision_bounti.py`, `scripts/garde_memoire.py`, `docs/BOUNTI.md` (étape 3).

## 2026-10-19 — Augmentation à l'inférence par retournement, et tester une fusion avec des réseaux factices non symétriques

- **Quoi (concept)** : segmenter l'image et son image miroir, retourner la sortie obtenue sur le miroir, **échanger les étiquettes gauche et droite** (une structure gauche devient droite dans le miroir), puis moyenner les logits des quatre sorties (deux réseaux, normale et miroir) avant l'argmax. Le retournement et l'échange des canaux commutent ; l'ordre des deux n'a donc pas d'importance.
- **Quoi (méthode)** : (1) pour tester une fusion sans poids, on la compare à une formule écrite à la main avec des réseaux factices **non symétriques** (un terme dépendant de la position sur l'axe retourné) : un réseau symétrique ne verrait ni le sens du retournement ni l'ordre ; (2) le test à la main distingue un diviseur faux, une image non retournée ou une absence d'échange ; (3) avant de coder, vérifier sur quel axe l'outil de référence retourne (ici le premier axe spatial, vérifié sur un petit tenseur) ; (4) un mutant « équivalent » (ordre de deux opérations qui commutent) se reconnaît à l'argument mathématique, pas en durcissant le test ; (5) ne pas lancer une référence de 9 Go quand le swap est presque plein : différer et le dire.
- **Où** : `crates/medoxide-bounti/src/fusion.rs`, `scripts/make_bounti_fusion_reference.py`, `docs/BOUNTI.md` (étape 4).

## 2026-10-19 — Reproduire un outil de référence étape par étape, et lire l'affine d'un NIfTI

- **Quoi (concept)** : un volume NIfTI porte sa géométrie dans deux champs, `sform` (matrice) et `qform` (quaternion, tailles de voxel, sens `qfac`) ; la règle de nibabel est `sform` sinon `qform` sinon diagonale des `pixdim`. Un outil qui lit seulement le `qform` place mal un fichier dont le `qform` n'a pas d'origine. Le domaine d'une image s'étend d'un demi-voxel au-delà des centres de ses voxels extrêmes : une position dans cette marge prend la valeur du voxel de bord.
- **Quoi (méthode)** : pour reproduire un outil (MIRTK) il vaut mieux **rejouer ses commandes une à une en gardant chaque étape**, prototyper en Python, comparer chaque étape (dimensions, affine, valeurs) et n'écrire le Rust qu'une fois les règles établies. Cela a trouvé : la règle du recadrage (début = ⌈borne⌉, fin = ⌊borne⌋ sur les bords de voxels), la marge d'un demi-voxel (203 voxels différents sur 33 millions sans elle), et réfuté une hypothèse plausible (exclure les zéros de l'interpolation faisait 760 fois plus d'erreurs). Un test avec des volumes tous isotropes ne distingue pas le plus petit du plus grand voxel : un mutant a survécu jusqu'à l'ajout d'un cas anisotrope.
- **Où** : `crates/medoxide-bounti/src/geometrie.rs`, `crates/medoxide-core/src/lib.rs` (`affine_nifti`), `scripts/bounti_references_mirtk.py`, `docs/BOUNTI.md` (sous-étape 5a).

## 2026-10-19 — L'outil de référence peut lui-même perdre en précision à grande taille

- **Quoi (méthode)** : le contrôle de fidélité de l'export ONNX contre `onnxruntime` a échoué à 128³ (1,2e-4) et réussi à 64³ (4,7e-6) pour le même réseau : la normalisation d'instance d'`onnxruntime` somme elle aussi tout le volume en f32 et perd en précision, comme celle de Burn. Quand un contrôle échoue à une taille et pas à une autre, se demander si c'est la **référence** qui se dégrade avant d'accuser le code ; la vérité à grande taille se mesure contre PyTorch (ou une référence en double précision), pas contre n'importe quel second outil.
- **Où** : `scripts/export_bounti_onnx.py`, `crates/medoxide-bounti/src/bet.rs`, `docs/BOUNTI.md` (sous-étape 5b).

## 2026-10-19 — Chercher la règle d'un outil par localisation de l'écart, et tester chaque étape depuis l'entrée de la référence

- **Quoi (concept)** : dilatation et érosion morphologiques d'un masque binaire (maximum ou minimum sur un voisinage, répétés) ; le voisinage de 26 voxels est un cube 3 × 3 × 3, et n itérations donnent un cube de côté 2n + 1 (la dilatation de 4 puis l'érosion de 2 ramènent un voxel isolé à un cube de 5). Le maximum sur un cube se calcule axe par axe, en trois passes de trois voxels. MIRTK laisse la **couche extérieure de voxels inchangée** à chaque itération.
- **Quoi (méthode)** : quand un résultat diffère d'un outil de référence, **localiser les voxels en écart avant de formuler des hypothèses** : les 11 473 voxels de trop de ma dilatation étaient tous sur une face de l'image et à une distance de 1 du masque, ce qui excluait d'emblée les hypothèses de forme du voisinage (6, 18, 26, alternances, boule euclidienne), toutes essayées pour rien ; la règle était dans la gestion du bord. Pour juger une chaîne d'étapes, **faire partir chaque étape de l'entrée de la référence**, sinon une différence d'un voxel (ici un seuil à 4e-6 près, bruit de précision simple de l'outil) s'élargit à la dilatation et masque l'exactitude des autres étapes. Un mutant peut être équivalent par un argument de lecture du code (une valeur qui ne sert qu'à des voxels ensuite remplacés) : le dire plutôt que durcir le test.
- **Où** : `crates/medoxide-bounti/src/masque.rs`, `scripts/bounti_mirtk_masque.sh`, `docs/BOUNTI.md` (sous-étape 5c).

## 2026-10-19 — Une règle d'interpolation d'étiquettes : vérifier l'hypothèse sur les cas qui divergent

- **Quoi (concept)** : une image d'étiquettes ne s'interpole pas comme une image d'intensités (la moyenne des étiquettes 3 et 7 n'est pas une étiquette). La règle de MIRTK (`-labels`), trouvée par comparaison : chaque étiquette est rééchantillonnée comme une carte binaire (interpolation linéaire) ; un voxel prend l'étiquette dont la valeur dépasse 0,5, et, si aucune ne la dépasse (jonction de plusieurs étiquettes), l'étiquette du plus proche voisin. L'hypothèse « plus grande valeur » semblait juste (0 voxel différent sur un volume, 102 et 197 sur 2,5 millions sur les autres) mais ces écarts n'étaient pas du bruit.
- **Quoi (méthode)** : un écart faible n'est pas une confirmation. Quand l'hypothèse laisse des désaccords, **afficher les valeurs de toutes les candidates sur quelques voxels en désaccord** : les valeurs interpolées différaient de 0,02 à 0,27 (pas des ex æquo) et MIRTK avait retenu le plus proche voisin à chaque fois ; une règle plus simple à deux branches l'a ramené à 0, 0 et 4 voxels. Un test unitaire n'est utile que s'il sépare les règles concurrentes : sur une cellule de 2 × 2 × 2 voxels, l'étiquette de plus grande valeur et le plus proche voisin coïncident presque toujours ; il faut construire une jonction (trois étiquettes de poids 0,343 / 0,294 / 0,363) où elles diffèrent, et la placer autour de chacun des huit coins pour contrôler l'arrondi sur chaque axe. Les mutants ont montré (huit survivants à la première série) que les tests ne faisaient varier ni l'axe, ni le côté du milieu, ni la valeur proche du seuil.
- **Où** : `crates/medoxide-bounti/src/etiquettes.rs`, `docs/BOUNTI.md` (sous-étape 5d-1).

## 2026-10-19 — Les ex æquo exacts rendent un résultat sensible au bruit d'arrondi ; isoler une cause en la perturbant à volonté

- **Quoi (concept)** : quand une grille est passée dans une autre dont le pas est dans un rapport simple (0,6 mm vers 0,8 mm : 4/3), beaucoup de voxels d'arrivée tombent à une position source exactement au milieu de deux voxels (`.5`). Si le résultat doit trancher une égalité (la valeur interpolée d'une étiquette vaut exactement 0,5), le choix dépend du dernier chiffre de l'affine : l'affine d'un outil qui écrit ses fichiers en simple précision n'est pas celle, exacte, de l'autre. Un écart de 1e-5 mm sur l'origine suffit à changer des centaines de voxels. Autre fait trouvé : une même interpolation n'étend pas pareil le bord pour des intensités (un demi-voxel) et pour des étiquettes (un voxel entier) chez MIRTK.
- **Quoi (méthode)** : pour savoir si un écart résiduel est du bruit ou une règle manquante, **le provoquer** : décaler l'entrée de 1e-7 puis de 1e-5 et regarder si l'écart suit (218 puis 1736 voxels) ; il suit, donc c'est du bruit d'arrondi sur des ex æquo, et la règle n'est pas à chercher. À l'inverse, un écart qui ne bouge pas (les 73 voxels hors de la grille) est une règle : mesurer alors l'événement en fonction de la distance (excès de 0,75 à 1,0 : oui ; 1,0 à 1,25 : non) donne sa limite. Un test sur l'étape suivante peut aussi cacher un défaut de l'étape testée (le test d'étiquettes de 5d-1 avait des bords toujours à zéro) : le chaîner à la vraie sortie révèle ce que les cas simples ne montrent pas. Enfin, une référence qui ne peut pas tourner telle quelle (mémoire de la machine virtuelle) se reconstitue par morceaux officiels, à condition de le dire.
- **Où** : `crates/medoxide-bounti/src/geometrie.rs` (`reechantillonner_avec_marge`), `crates/medoxide-bounti/src/etiquettes.rs`, `docs/BOUNTI.md` (sous-étape 5d-2).

## 2026-10-19 — Une erreur qui explique quoi faire ; des arguments de ligne de commande qu'on teste ; un script portable

- **Quoi (concept)** : (1) une énumération d'erreurs avec `impl Display` (`ErreurPoids`, `ErreurSortie`) qui porte les données utiles (la liste exacte des fichiers manquants) et dont le message dit quoi faire (quelle commande lance la procédure, quelle licence s'applique), au lieu d'un `panic!` du chargeur ; (2) les contraintes entre arguments de `clap` (`conflicts_with`, `required_unless_present`, `requires`), vérifiables par `Cli::try_parse_from`, qui est une méthode du trait `Parser` (il faut l'importer pour l'appeler) ; (3) une fonction pure dont l'environnement est passé en paramètres (`choisir_dossier(option, variable, xdg, home)`), pour la tester sans modifier l'environnement du processus (qui est partagé entre tests parallèles).
- **Quoi (méthode)** : tester les arguments par une table de cas acceptés et refusés a montré que `requires` entre deux arguments qui s'exigent mutuellement n'est pas appliqué dans un sens (`--participant` seul passait) et, plus généralement, que `requires` ne se comportait pas comme documenté ici : le test, pas la lecture de la documentation, a tranché, et on a remplacé la dépendance par des exclusions (`conflicts_with = "output"`) plus simples. Un script d'installation doit vérifier ses propres hypothèses : celui qui produit les poids contrôle que le code Rust généré est celui qui est compilé (les poids ne vont qu'avec leur modèle), et il évite `declare -A` (le bash de macOS est en version 3.2). La première vérification a échoué à tort (le chemin du fichier de poids écrit dans le code généré) : une vérification trop stricte est signalée, pas supprimée, et on a trouvé exactement ce qui différait.
- **Où** : `crates/medoxide-bounti/src/poids.rs`, `sortie.rs`, `crates/medx/src/main.rs` (commande `bounti` et son test), `scripts/bounti_poids.sh`.

## 2026-10-19 — Une énumération qui porte ses données : rendre l'état invalide impossible

- **Quoi (concept)** : une `enum` de Rust peut porter des données différentes dans chaque variante (`Extraction::Bounti(bet::Model)` porte le réseau chargé, `Extraction::Fetalbet(PathBuf)` le chemin des poids de Fetal-BET). Un `match` sur l'énumération donne alors à chaque branche exactement ce dont elle a besoin. Avant, la structure des réseaux avait un champ `Option` pour le réseau d'extraction, avec un `expect` possible dans l'autre mode : un état invalide représentable. Maintenant le mode `fetalbet` ne charge ni n'exige jamais les poids du réseau 3D d'extraction, et le compilateur interdit de l'appeler sans ses données. `let ... else { unreachable!() }` sert, dans un test, à extraire la donnée d'une variante qu'on vient de construire.
- **Quoi (méthode)** : un critère fixé avant la mesure peut échouer, et c'est un résultat. Ici il a échoué largement (Dice moyen de 0,01 à 0,56 pour un seuil de 0,95) ; on l'a localisé avant de conclure (la commande existante sans mon code donne le même masque, donc pas d'erreur d'intégration ; changer d'axe de coupe fait varier le Dice de 0,63 à 0,87 ; le masque est précis à 98 % mais trop étroit : deux définitions différentes du « masque du cerveau »), consigné tel quel, et l'option marquée expérimentale, sans toucher au seuil ni arranger les chiffres. Les corrections possibles sont des choix de conception à valider sur des volumes qui n'ont pas servi à les régler.
- **Où** : `Extraction` dans `crates/medoxide-bounti/src/segmentation.rs` au commit 068e72a (**code retiré ensuite**, à la demande de l'utilisateur : le mode `fetalbet` n'avait pas de raison d'être, Fetal-BET servant à la reconstruction) ; la leçon reste valable. `docs/BOUNTI.md` (sous-étape 5d-4).

## 2026-10-21 — Lire un format binaire, composer une transformation affine, reconnaître un mutant équivalent

- **Quoi (concept)** : (1) un fichier `.dof` de MIRTK est une suite d'entiers et de réels de 64 bits en **gros-boutiste** : `u32::from_be_bytes(octets.get(i..i + 4)?.try_into().ok()?)` lit un entier sans `unsafe` ni dépendance, et `get` rend `None` si le fichier est trop court (d'où `ErreurDof::Invalide` plutôt qu'une panique). (2) Une transformation affine en 3D est une matrice 4 × 4 produit de quatre matrices simples, `A = T·R·K·S` (translation, rotation, cisaillement, échelle) ; l'ordre du produit compte, et on l'a vérifié en comparant `A` à celle qu'affiche MIRTK (écart ≤ 5e-7). (3) Un **mutant équivalent** est une modification du code qui ne change aucun résultat : `< 5` au lieu de `< 4` dans la garde d'`amincir_le_cortex` survit, parce que la boucle `2..n - 2` est déjà vide jusqu'à n = 4. Un mutant qui survit n'est donc pas toujours un test manquant : on le prouve équivalent (ou on écrit le test), puis on le documente.
- **Quoi (méthode)** : écrire d'abord le test qui distingue les cas (ici une marge de 2 voxels sur CHACUN des trois axes, avec le voisin et l'autre voxel placés sur un axe perpendiculaire, à l'intérieur de l'image) : les trois premiers survivants sont morts parce que le test d'origine ne regardait qu'un axe.
- **Où** : `crates/medoxide-bounti/src/affine.rs`, `cortex.rs`, `docs/MULTIBOUNTI.md` (section 7).

## 2026-10-21 — Mesurer le bruit de l'outil de référence avant de fixer un critère

- **Quoi (méthode)** : le recalage de MIRTK dépend de son point de départ. Avant de demander au nôtre de « coller » à une sortie officielle, on a relancé MIRTK huit fois depuis des départs perturbés : écart moyen entre deux résultats de 2,7 à 4,7 mm (médiane). Un critère plus serré que ce bruit n'aurait pas de sens (il mesurerait la chance), et un critère fixé avant d'avoir mesuré aurait été arbitraire : c'est pourquoi la ligne M4 du tableau disait « à fixer après avoir mesuré ». On mesure aussi la **sensibilité de la sortie finale** à ce bruit (mêmes réseaux, recalages différents), qui donne le plancher réaliste du Dice.
- **Où** : `scripts/multibounti_repetabilite.py`, `scripts/multibounti_repetabilite_mesure.py`, `docs/MULTIBOUNTI.md` (section 8).

## 2026-10-22 — Un module commun aux trois commandes, un JSON écrit à la main, un script de compilation

- **Quoi (concept)** : (1) **factoriser vers le bas** : ce que `bounti`, `fetalbet` et le SVR doivent faire pareil (chemins BIDS, racine de l'étude, `dataset_description.json`) vit dans `medoxide-core::bids`, que les trois crates dépendent déjà d'utiliser ; chaque crate garde son type d'erreur et le convertit par `impl From<ErreurBids>`, ce qui laisse `?` faire la conversion. (2) Une `enum` **récursive** (`Json` : une liste ou un objet contient des `Json`) n'a pas besoin de `Box` quand le contenant est un `Vec`, qui range ses éléments sur le tas ; deux dizaines de lignes remplacent `serde_json` pour des fichiers petits dont on écrit la forme. (3) Un **script de compilation** (`build.rs`) s'exécute avant la crate : celui de `medx` demande à `git` le commit courant et le passe au compilateur par `cargo:rustc-env=MEDX_COMMIT=…` ; la crate le lit par `option_env!` (qui vaut `None` sans git, au lieu d'échouer comme `env!`).
- **Quoi (méthode)** : la règle « les dérivées vont à côté de `sourcedata/` » était fausse dans `bounti` (elles allaient dedans). Plutôt que de corriger l'appelant, la règle est une fonction pure (`racine_etude`) testée seule, et `fichiers_bids` la reçoit en paramètre : un seul endroit à tester, et les deux autres commandes ne peuvent pas diverger.
- **Où** : `crates/medoxide-core/src/bids.rs`, `json.rs`, `crates/medx/build.rs`, `crates/medoxide-bounti/src/sortie.rs`.

## 2026-10-22 — Une commande, deux façons de la lancer : `enum` de destination, `unzip`, un test qui compte les champs

- **Quoi (concept)** : (1) quand une commande a deux modes qui ne partagent pas leurs options (chemins libres ou arborescence BIDS), on le dit dans le type : `enum DestinationSvr { Libre { … }, Bids(Fichiers) }`, et `svr_recon` fait un `match` dessus au lieu de tester des `Option` en désordre (même idée que `Extraction` plus haut). (2) `Iterator::unzip` sépare un itérateur de paires en deux `Vec` (`piles`, `masques`) en un passage. (3) Un `match` sur un **tuple** (`match (&bids, output)`) traite ensemble les combinaisons d'options ; la branche impossible (clap l'interdit) est quand même écrite, avec un message, plutôt qu'un `unwrap`.
- **Quoi (méthode)** : les réglages de la reconstruction sont écrits dans le `.json` à la main, champ par champ ; un champ ajouté plus tard serait oublié sans bruit. Le test lit donc la sortie `{:#?}` (le `Debug` dérivé) de la configuration, en extrait les noms des champs, et vérifie que chacun est dans le JSON : l'oubli fait échouer le test. Les piles et masques d'une session sont désignés par les mêmes règles de nommage dans `fetalbet` (qui écrit) et le SVR (qui lit), toutes deux dans `medoxide-core::bids` : un seul endroit où elles peuvent diverger.
- **Où** : `crates/medoxide-svr/src/sortie.rs`, `crates/medoxide-fetalbet/src/lib.rs` (`taches_bids`), `crates/medx/src/main.rs` (`DestinationSvr`, `fetalbet_bids`).

## 2026-10-22 — Un format de fichier est un contrat : en-tête, noms, et le sens d'une matrice écrit à côté

- **Quoi (méthode)** : un fichier de sortie lu par un autre programme se documente par lui-même : en-tête de colonnes (`stack slice m00 m10 …`, ordre colonne), pile désignée par son **nom** et non par sa position dans une liste d'arguments (qui n'existe plus pour le lecteur), et le sens de la matrice (`M` absolu, composé après l'affine d'en-tête : coupe → monde = `M · A · T(0, 0, k)`) écrit dans le `.json` voisin. Le sens a été relu dans `Slice::with_motion` et `Slice::affine` avant d'être écrit, pas recopié de l'issue. Changer un format casse ses lecteurs : les scripts Python de `scripts/` qui lisaient l'ancien fichier (indice, sans en-tête) lisent maintenant les deux formes, et un test compare à un fichier relu EXACTEMENT, avec une pose non symétrique pour qu'un ordre ligne/colonne inversé soit vu.
- **Quoi (concept)** : `pub(crate)` rend une fonction visible dans la crate seulement (`stack_names`), utile quand un test de la crate la vérifie sans l'ajouter à l'API publique.
- **Où** : `crates/medoxide-svr/src/pipeline.rs` (`write_poses`, `stack_names`), `sortie.rs` (`convention_du_mouvement`), `book/src/svr.md`.

## 2026-10-22 — Dire pourquoi une coupe est écartée : un champ de plus dans le résultat, une valeur absente écrite `n/a`

- **Quoi (concept)** : la liste des coupes écartées par `s2s_exclude_fraction` n'était calculée que pour vider le masque, puis perdue. Pour l'écrire dans le fichier de qualité, `ReconstructionOutput` la garde (`excluded: Vec<(usize, usize)>`, triée, donc cherchée par `binary_search`) : on **conserve** un résultat intermédiaire au lieu de le recalculer à l'écriture. Le motif `hors_masque` se déduit autrement : des masques des stacks (aucun pixel dans la coupe : elle ne contribue pas à la reconstruction). `Option::is_none_or` (« absent, ou la condition tient ») exprime la vérification de forme sans `match`.
- **Quoi (méthode)** : « absent » n'est pas « zéro » : une coupe non recalée avait des scores écrits `0`, indiscernables d'une vraie concordance nulle ; elle porte maintenant `n/a`, la convention BIDS. Le test relit chaque ligne et recalcule le motif attendu à partir des masques, indépendamment du code testé (2 coupes sur 36 sont réellement hors masque dans le jeu de test, donc le cas est exercé).
- **Où** : `crates/medoxide-svr/src/pipeline.rs` (`write_quality`, `excluded`), `book/src/svr.md`.

## 2026-10-22 — Une seule règle d'affine pour tous les lecteurs, et un test contre la référence

- **Quoi (méthode)** : l'issue demandait de remplacer `volume_info` (qui ne lit que le `sform`) par `affine_nifti` dans le SVR et dans fetalbet. En relisant le code, fetalbet n'utilise que les pas de voxel (`pixdim`) et recopie l'en-tête de la pile dans le masque : il n'avait rien à changer, seulement un test qui le prouve (une pile à `qform` seul donne un masque de même affine). Le SVR, lui, refusait ces piles (`NoSform`) ; la variante d'erreur, devenue inatteignable, est supprimée plutôt que laissée comme une promesse fausse. L'affine du masque suit la même règle que celle de la pile : sans cela, un masque à `qform` seul aurait été refusé pour « grille différente ».
- **Quoi (méthode, test)** : la valeur attendue vient de nibabel (`img.affine` d'un `qform` seul, avec ses champs `quatern_b/c/d` recopiés dans l'en-tête de test), pas d'un calcul refait en Rust avec le même code : un test qui recalcule avec le code testé ne prouve rien. Les écarts de l'ordre de 1e-6 viennent du stockage du quaternion en `f32`.
- **Où** : `crates/medoxide-svr/src/lib.rs` (`Stack::read`, `BrainMask::read`), `crates/medoxide-fetalbet/src/lib.rs` (test).

## 2026-10-22 — Des lecteurs pour un autre programme : une API sans Burn, des erreurs qui nomment la ligne

- **Quoi (concept)** : `medoxide-core::sorties` lit ce que `medx` écrit (qualité et mouvement par coupe, table des étiquettes) pour que guioxide n'ait pas à le deviner. Trois choix : (1) les colonnes sont repérées **par leur nom**, pas par leur position (l'écrivain peut ajouter une colonne sans casser le lecteur) ; (2) une valeur `n/a` ou vide est `None` (`Option`), pas zéro ; (3) une erreur porte le fichier et le numéro de ligne (`ErreurTableau::Format`). Une `struct Tableau<'a>` qui emprunte le chemin (`&'a Path`) montre un paramètre de **durée de vie** dans une structure : le tableau ne peut pas survivre au chemin qu'il cite.
- **Quoi (méthode)** : le calcul du mouvement par coupe (`‖M·c − c‖`, angle de rotation) est placé du côté de medoxide, qui sait ce que veut dire `M`. Les tests le fixent par des cas qu'on calcule à la main (translation (3, 4, 0) donne 5 mm ; rotation de 90° autour de z donne √202 mm pour le centre (10, 1, k) ; une rotation autour du centre même donne 0 mm et 90°), et par un aller-retour avec les écrivains (`write_poses` puis `lire_mouvement`, valeur par valeur ; `dseg_tsv()` puis `lire_dseg_tsv`).
- **Où** : `crates/medoxide-core/src/sorties.rs`.

## 2026-10-22 — Séquentiel par construction : Gauss–Seidel contre Jacobi, et mesurer avant de croire

- **Quoi (concept)** : deux façons de mettre à jour des inconnues qui dépendent les unes des autres. **Gauss–Seidel** utilise tout de suite la valeur mise à jour (chaque coupe voit les poses déjà corrigées des précédentes) : converge vite, mais l'ordre compte et rien ne se parallélise. **Jacobi** fige l'état au début du balayage : chaque coupe se calcule seule (`par_iter` de rayon, puis `collect` qui garde l'ordre), donc le résultat ne dépend pas du nombre de threads, au prix d'une convergence plus lente. En Rust : un `enum S2sUpdate`, le corps du calcul d'une coupe sorti dans une fonction pure (`recaler_coupe`, qui lit un état et rend une `MiseAJour`) et un petit `struct Etat` qui applique les résultats ; le refactor a gardé Gauss–Seidel identique au bit près (comparaison de fichiers de poses).
- **Quoi (méthode)** : trois hypothèses fausses écartées par la mesure : (1) « 1ff2672 a fait perdre du parallélisme » (la phase lente, s2s, n'a jamais utilisé rayon : poses et temps identiques à 5138f80) ; (2) « la réduction par blocs coûte 40 % de mémoire » (le même binaire donne de 3,1 à 4,9 Go d'un lancement à l'autre sur un calcul identique ; une seule mesure par version ne prouve rien) ; (3) « Jacobi est meilleur parce qu'il est plus rapide » (même qualité en mouvement modéré, moins bon à 8 mm). Un critère de convergence écrit avant de regarder les chiffres s'est révélé trop bruité (il se déclenche sur un palier) : on le dit et on montre les courbes.
- **Où** : `crates/medoxide-svr/src/s2s.rs` (`recaler_coupe`, `Etat`, `register_slices_s2s_traced`), `scripts/analyse_jacobi.py`, `book/src/svr.md`.

## 2026-10-23 — Un résultat négatif se consigne : Jacobi par blocs

- **Quoi (méthode)** : après le gain de Jacobi sur les coupes, la même idée a été essayée sur les blocs, sur une branche, avec le même protocole (quatre jeux, vérité connue, concordance mesurée de la même façon pour toutes les variantes) et des critères de lecture écrits avant : gain de temps borné par le nombre de blocs indépendants (deux au niveau 0 avec trois stacks : on le savait avant de mesurer), qualité à ne pas dégrader. Mesuré : 10 % de temps en moins pour une qualité plus basse sur les cas faciles (concordance 0,878 contre 0,914). La branche est gardée, rien n'est fusionné, et le résultat est écrit dans le livre : un essai qui échoue est une information, à ne pas refaire. Cause plausible : deux stacks mobiles qui se recalent l'un contre l'autre avec des poses périmées se dépassent mutuellement.
- **Quoi (concept)** : `par_iter().map().collect()` rend les résultats dans l'ordre des entrées ; appliquer ensuite les corrections dans cet ordre donne un résultat qui ne dépend pas du nombre de threads (test avec 1, 3 et 8 threads), mais qui reste un autre algorithme que Gauss–Seidel.
- **Où** : branche `s2s-jacobi-blocs` (`crates/medoxide-svr/src/s2s.rs`, `recaler_bloc`, `CorrectionBloc`), `scripts/analyse_jacobi_blocs.py`, `book/src/svr.md`.

## 2026-10-23 — Paralléliser un gradient : une perte de substitution, et ce que « identique » veut dire

- **Quoi (concept)** : l'autodiff de Burn construit un graphe pour tout le calcul avant le `backward`. Pour le paralléliser coupe par coupe, chaque coupe a son graphe (feuille `require_grad`, `cost`, `backward`, `grad`), libéré aussitôt ; les gradients se somment dans l'ordre des coupes, puis on les redonne à l'optimiseur par une **perte de substitution** `params · G` (G constant) dont le gradient est exactement G. L'Adam de Burn reste inchangé.
- **Quoi (méthode)** : on espérait des poses identiques au bit près ; ce n'est pas le cas, parce que l'ordre des additions flottantes n'est plus celui du graphe unique (le test mesure 1,5e-6 d'écart sur un cas convergé). Un calcul peut être **déterministe** (indépendant du nombre de threads : testé) sans être **identique** à l'ancien. Ce bruit d'arrondi suffit à faire passer un jeu non convexe de 9,1 à 15,0 mm d'erreur : sur les cas où le recalage est hors de sa portée, une différence de résultat ne prouve ni un bug ni un progrès. Donc : option désactivée par défaut, le défaut reste identique au bit près, et le tableau est écrit tel quel.
- **Où** : `crates/medoxide-svr/src/s2s.rs` (`block_gradient`, `register_block_s2s`), `scripts/analyse_adam_blocs.py`, `book/src/svr.md`.

## 2026-10-23 — Un contrôle qualité dont on a écrit les critères avant, et la règle qu'on a dû changer

- **Quoi (méthode)** : quatre critères chiffrés écrits avant le premier code (accord avec le SVR, rappel sur défauts injectés, faux positifs, AUC du score d'en-tête). Le premier test a échoué sur l'un d'eux : la règle « signal inférieur à 0,6 fois la médiane des coupes à ±2 » signalait 7 coupes sur 36 sans défaut, parce que le signal baisse naturellement vers les bords du cerveau. La règle a été changée (un **creux** par rapport aux deux coupes adjacentes), la révision est écrite avec sa raison, et les critères eux-mêmes n'ont pas bougé. À l'arrivée trois critères sont atteints et le quatrième (AUC ≥ 0,8) ne l'est pas : 0,78, et sur deux jeux sur cinq la mesure n'a pas de sens (toutes les coupes sont mauvaises). On l'écrit tel quel au lieu de choisir un seuil ou des jeux qui l'atteignent.
- **Quoi (concept)** : le contrôle réutilise `IntersectionProblem::build` et son `cost` (le coût du SVR) aux poses d'en-tête, en lecture seule, évalués en parallèle par `par_iter` : même code, aucun nouveau modèle. La validation « le contrôle prédit ce que le SVR fera » (champ `registered`) est possible parce que les deux partagent exactement cette construction.
- **Où** : `crates/medoxide-svr/src/qc.rs`, `crates/medx/src/main.rs` (`svr_qc`), `scripts/valider_qc_acquisition.py`, `book/src/svr.md`.

## 2026-10-30 — Trier des flottants, et un test qui doit tuer ses mutants

- **Quoi (concept)** : `f64` n'implémente pas `Ord` (NaN n'est comparable à rien), donc `sort()` ne compile pas sur des flottants. `sort_by(|a, b| x[*a].total_cmp(&x[*b]))` donne un ordre total (NaN compris) ; ici les valeurs sont vérifiées finies avant. Une tranche optionnelle `Option<&[f64]>` dit « un tableau emprunté, ou rien » sans le copier, et `Option::filter` l'écarte quand une condition échoue (longueur, valeur non finie) : on retombe sur le comportement historique par un seul chemin (`let ... else`).
- **Quoi (méthode)** : la fonction pure `temporal_neighbours` (voisines d'une coupe dans le TEMPS, d'après `SliceTiming`) est écrite et testée avant d'être branchée : sur un stack séquentiel elle rend exactement `k − 1` et `k + 1`, donc brancher plus tard ne peut rien changer aux sujets séquentiels. Une mutation (retirer la détection des instants égaux) a d'abord SURVÉCU : le test ne contenait que des cas où l'ordre stable des instants égaux coïncidait par hasard avec l'ordre des indices ; un cas où il ne coïncide pas l'a tuée. Un test qui passe ne prouve rien tant qu'on n'a pas vu une mutation le faire échouer.
- **Où** : `crates/medoxide-svr/src/align.rs` (`temporal_neighbours`), `crates/medoxide-svr/src/recon.rs` (`the_temporal_neighbours_follow_the_acquisition_order`).

## 2026-10-30 — Lire un champ JSON avec `?` sur des `Option`

- **Quoi (concept)** : `serde_json::Value` représente un JSON quelconque ; `json.get("clé")` rend un `Option<&Value>`, `.as_array()` un `Option<&Vec<Value>>`, `.as_f64()` un `Option<f64>`. Dans une fonction qui rend un `Option`, l'opérateur `?` sur chaque maillon abandonne avec `None` au premier maillon absent : une chaîne `get(..)?.as_array()?.iter()...` remplace cinq `match` imbriqués. `collect()` sait rassembler des `Option<f64>` en un `Option<Vec<f64>>` (tout ou rien : un seul élément non numérique donne `None`), comme il rassemble des `Result` (voir `read_stacks`) ; avec `filter_map` à la place, le compilateur refuse, parce que le type du résultat ne correspond plus : la règle « tout ou rien » est imposée par le type.
- **Quoi (méthode)** : l'absence de `SliceTiming` n'est pas une erreur (15 stacks TRUFI sur 41 n'en ont pas) : `None`, et l'appelant retombe sur l'indice.
- **Où** : `crates/medoxide-svr/src/lib.rs` (`read_slice_timing`, `Stack::set_slice_times`), `crates/medoxide-svr/Cargo.toml` (`serde_json`, déjà dans le graphe).

## 2026-11-01 — Normalisation locale : un plancher relatif ne protège pas d'une image constante

- **Quoi (méthode)** : la normalisation locale `(I − m) / √(v + ε)` (moyenne et variance locales par flou gaussien) rend une image insensible à un gain ou un décalage d'intensité. Le plancher `ε` est un pourcentage de la variance GLOBALE (`ε = (0,1·σ_global)²`) pour ne pas amplifier le bruit là où l'image est presque uniforme ; mais sur une image constante la variance globale est nulle, donc `ε = 0`, et la division compare deux erreurs d'arrondi : le test « constante → 0 » l'a trouvé (valeurs de l'ordre de 1 au lieu de 0). Une garde explicite (variance globale ≤ 1e-10·moyenne²) règle le cas. Moralité : un plancher défini par une grandeur mesurée disparaît avec elle.
- **Quoi (méthode, tests)** : deux préconditions de mes propres tests étaient fausses (une rampe de contraste ×8 ne donne qu'un rapport ≈ 2,7 entre les bandes mesurées ; une transformation `3v + 40` qui laisse les zéros à zéro n'est pas affine). Écrire dans le test la précondition (`assert!(avant > 3.0)`) a révélé la première tout de suite. Les mutants (variance non lissée, moyenne sans masque) sont tués ; le premier a demandé d'ajouter un critère (l'écart type de `|valeur|`).
- **Où** : `crates/medoxide-svr/src/s2s.rs` (`normalisation_locale_coupe`), `crates/medoxide-svr/src/lib.rs` (`Volume::locally_normalised`, `Stack::locally_normalised`), `crates/medoxide-svr/src/recon.rs` (`the_local_normalisation_removes_gain_and_offset_and_respects_the_mask`).

## 2026-11-07 — Remonter du code de test vers un module de production : `pub(crate)` et `cfg_attr`

- **Quoi (concept)** : un élément Rust est privé par défaut ; `pub(crate)` le rend visible dans toute la crate mais pas pour les autres crates (ici, `medx` ne le voit pas), ce qui évite d'élargir l'API publique. Un module `#[cfg(test)]` n'existe que pour `cargo test` : ce qui s'y trouve est invisible du code de production. Pour réutiliser un helper de test dans un programme, on le déplace dans un module ordinaire, et les tests l'importent par `use crate::module::{…}`. Tant qu'aucun code de production ne l'appelle, le compilateur signale du code mort ; `#[cfg_attr(not(test), allow(dead_code))]` n'applique `allow(dead_code)` que hors tests, et se retire dès que le simulateur utilise le module.
- **Quoi (méthode)** : avant de déplacer les générateurs de mouvement vrai d'E2, un test d'empreinte (repliement XOR des bits de toutes les poses de quatre modèles, graine fixée) est écrit sur l'ancien code, ses valeurs sont figées, puis il est relancé après le déplacement : le texte des fonctions est extrait par script, pas retapé, et l'identité est vérifiée bit à bit.
- **Où** : `crates/medoxide-svr/src/mouvement.rs`, `crates/medoxide-svr/src/lib.rs` (déclaration du module), `crates/medoxide-svr/src/recon.rs` (`the_true_motion_models_keep_their_recorded_fingerprints`).

## 2026-11-07 — Simulateur indépendant : B-spline cubique, sinc fenêtré, bruit de Rice, et une fenêtre qui ne s'annule pas

- **Quoi (concept)** : une B-spline cubique interpole une image par des polynômes de degré 3 par morceaux. Pour qu'elle passe exactement par les échantillons, on calcule d'abord des coefficients par un préfiltre récursif de pôle `z = √3 − 2` (un passage causal, un anticausal), puis on combine 4 coefficients par axe avec les poids `(1−t)³/6, (3t³−6t²+4)/6, …` ; ces poids sont positifs et de somme 1. Un noyau « sinc fenêtré » est un sinc (passe-bas idéal) multiplié par une fenêtre pour borner son support ; le bruit de Rice est le module d'un signal complexe à bruit gaussien : `√((s + σn₁)² + (σn₂)²)`, avec `E[R²] = s² + 2σ²`.
- **Quoi (méthode)** : chaque brique est testée contre une référence écrite à part (nœuds exacts, polynôme cubique, réponse en fréquence par une DFT directe, moments de Rice calculés à la main) puis soumise à des mutations (poids, pôle, gain, forme du profil, partie imaginaire, normalisation) qui doivent faire échouer au moins un test. Premier essai : une fenêtre de Hamming ne retombe qu'à 0,08 au bord du support, la coupure brutale rendait la variance du profil discret très sensible au pas (écart de 79 % à T/4) ; avec la fenêtre de Hann, qui s'annule, l'écart est de 0,3 %.
- **Où** : `crates/medoxide-svr/src/simulation.rs` (`BSpline3`, `profil_de_coupe`, `noyau_dans_le_plan`, `bruit_de_rice`).

## 2026-11-07 — Aléa reproductible en parallèle : une graine par (pile, coupe), jamais un générateur partagé

- **Quoi (concept)** : avec `rayon`, l'ordre dans lequel les fils traitent les coupes change d'une exécution à l'autre ; un générateur aléatoire unique, consommé au fil de l'eau, donnerait un bruit différent à chaque fois. On donne donc à chaque coupe son propre générateur, initialisé par une graine dérivée de (graine du banc, étiquette, pile, coupe) par un mélange de bits (SplitMix64) : le bruit d'une coupe ne dépend plus de ce que font les autres.
- **Quoi (méthode)** : un oracle linéaire valide l'assemblage entier : une source en rampe doit donner, à chaque pixel simulé, la rampe au centre du pixel (la B-spline reproduit les fonctions linéaires, les noyaux symétriques de somme 1 les laissent inchangées) ; avec un mouvement par coupe, le modèle direct de la reconstruction doit donner la même valeur, ce qui contrôle que les deux modèles partagent la convention de pose. Quatre mutations (mouvement ignoré, décimation décalée d'un sous-pixel, bruit doublé, échelles non appliquées) font échouer au moins un test chacune.
- **Où** : `crates/medoxide-svr/src/simulation.rs` (`simuler_pile`, `ChampDeBiais`, `echelles_par_coupe`, `graine_de`, `ecrire_pile`).

## 2026-11-07 — Flou gaussien dans le plan : convoluer deux noyaux ajoute leurs variances

- **Quoi (concept)** : convoluer deux noyaux revient à enchaîner leurs deux flous, et les **variances s'additionnent** (σ² total = σ₁² + σ₂²), pas les écarts types. Un noyau de résolution (sinc fenêtré) convolué par une gaussienne d'écart type σ donne donc un noyau de variance « celle du sinc + σ² ». Pour la largeur de bord 10–90 % d'une marche, la gaussienne seule donne 2,563 σ ; avec un autre flou de largeur `l₀` on obtient `√(l₀² + (2,563 σ)²)` (somme en quadrature).
- **Quoi (méthode)** : le noyau s'allonge avec σ (± 3σ en plus), donc la grille fine intermédiaire de `coupe_propre` ne peut plus avoir une marge fixe de 3 pixels : sa marge se déduit de la longueur du noyau. Deux oracles analytiques (variance du noyau, largeur de bord d'une marche) et une mutation sur chaque maillon de la chaîne (noyau, transmission du réglage, option de la CLI) font échouer au moins un test.
- **Où** : `crates/medoxide-svr/src/simulation.rs` (`noyau_dans_le_plan`, `coupe_propre`) ; option `--inplane-blur-mm` de `medx svr simulate` (`crates/medx/src/main.rs`).

## 2026-11-19 — Médiane sur les rotations, et des fils qui empruntent sans copier

- **Quoi (concept, géométrie)** : une moyenne arithmétique de matrices de rotation n'est pas une rotation, et une moyenne suit un lancement aberrant. La **médiane de Fréchet** minimise la somme des distances géodésiques (l'angle de la rotation relative). On la calcule par **Weiszfeld dans l'espace tangent** : depuis l'estimation `M`, chaque rotation devient un vecteur « axe × angle », `log(Mᵀ R_j)` (`Rotation3::scaled_axis`) ; on fait le pas de la médiane géométrique (moyenne pondérée par 1/distance) et on revient sur SO(3) par l'exponentielle (`Rotation3::from_scaled_axis`). Quand l'estimation tombe sur une donnée (distance nulle, poids infini), la **correction de Vardi et Zhang** décide : si la résultante des directions vers les autres données est de norme ≤ la multiplicité de ce point, c'est la médiane. D'où le comportement voulu : à K = 3, deux lancements d'accord donnent exactement leur pose, quelle que soit la troisième. La translation se médianise par la **position monde du centre de la coupe** (médiane géométrique de R³), jamais coordonnée par coordonnée (le résultat dépendrait des axes).
- **Quoi (concept, Rust)** : `std::thread::scope` lance des fils qui peuvent **emprunter** des données de la fonction appelante (`&[Stack]`, `&Device`) sans `Arc` ni copie : le compilateur sait que tous les fils sont joints à la sortie du bloc. Chaque fil exécute son lancement dans son propre pool rayon (`ThreadPoolBuilder::num_threads(N / K)`, `pool.install`), pour que K lancements ne se disputent pas le pool global. Une panique d'un fil est relancée telle quelle (`resume_unwind`). Le résultat ne dépend ni de l'ordonnancement ni de la taille des pools, parce que les boucles parallèles du coupe-coupe rendent leurs résultats dans l'ordre (`par_iter().collect()`) : testé en comparant au bit près le consensus à trois lancements faits chacun sur un seul fil.
- **Quoi (méthode)** : le test « défaut identique au bit près » (empreinte SHA-256 des poses et du volume) est écrit et commité **avant** le code, sur `main` ; la factorisation du coupe-coupe en `s2s_chain` doit le laisser passer tel quel. Limite écrite : la pose consensus est exactement équivariante à un mouvement rigide du lancement de référence, mais changer de lancement de référence ne la laisse pas exactement identique (deux ajustements de Kabsch par moindres carrés ne se composent pas exactement) ; cet écart n'est pas mesuré.
- **Où** : `crates/medoxide-svr/src/consensus.rs`, `crates/medoxide-svr/src/pipeline.rs` (`s2s_chain`, `s2s_motion`, `check_consensus`), `crates/medoxide-svr/src/recon.rs` (`the_default_slice_to_slice_output_is_bit_identical`, `the_seed_consensus_is_exact_aligned_and_equivariant`, `the_pipeline_runs_and_fuses_the_seed_consensus`).

## 2026-11-20 — Lire du HDF5 et du XML : types composés par nom, arbre emprunté, égalité au bit près

- **Quoi (concept)** : `roxmltree::Document<'a>` est un arbre XML **emprunté** au texte : ses nœuds pointent dans la
  chaîne d'origine au lieu de la copier, et la durée de vie `'a` garantit que le texte vit plus longtemps que l'arbre.
  `Entete::depuis_xml` en tire des valeurs possédées (`String`, nombres) avant de rendre la main : la structure rendue ne
  dépend plus du texte. La fermeture appelée sur place `(|| Some([...?, ...?]))()` permet d'utiliser `?` sur des `Option`
  au milieu d'une fonction qui rend un `Result`.
- **Quoi (concept)** : un type composé HDF5 (l'équivalent d'une `struct` C) se lit dans une `struct` Rust annotée
  `#[derive(H5Type)]` et `#[repr(C)]` (disposition mémoire de C, sinon Rust réordonne les champs). HDF5 convertit
  **par nom de champ** : on ne déclare que les champs utiles (`flags`, `idx.kspace_encode_step_1`…) de l'en-tête
  ISMRMRD qui en compte une trentaine, structure imbriquée comprise. `VarLenArray<f32>` lit un tableau de longueur
  variable (les échantillons d'une lecture). La feature `static` de `hdf5-metno` compile la bibliothèque C HDF5 depuis
  ses sources dans un script de construction (`build.rs`, via cmake) : rien à installer sur la machine, sauf cmake.
- **Quoi (méthode)** : le lecteur est comparé au code Python de référence par l'**empreinte SHA-256** des octets du
  k-space (complex64, ordre C, comme `ndarray.tobytes()`) : égalité au bit près sur 17 fichiers réels (11 de fmi, 6 de
  Spinloop), sans copier de données dans le dépôt public. Pour Spinloop, l'égalité au bit près tient parce que la
  moyenne des lignes répétées est faite comme en Python : somme en `f64` dans l'ordre du fichier, division, puis
  conversion en `f32`. Deux mutations (train d'équilibre non ignoré, somme au lieu de la moyenne) font échouer le test
  synthétique.
- **Où** : `crates/medoxide-ismrmrd/src/{lib.rs,entete.rs}`, `crates/medoxide-ismrmrd/tests/`,
  `scripts/ecrire_fixtures_ismrmrd.py`, `scripts/empreintes_ismrmrd.py`, `docs/ULF.md`.

## 2026-11-20 — Un code générique en précision, et un test qui ne voit pas tout

- **Quoi (concept)** : `ModeleCpr<T: Reel>` est écrit une fois pour `f32` et `f64`. `Reel` est un trait qui ne fait que
  regrouper ce dont le code a besoin (`FftNum` de rustfft ; `Float` et `FloatConst` de `num_traits`, pour `sqrt`,
  `sin_cos`, `TAU`), avec une implémentation pour tout type qui les a déjà (`impl<T: ...> Reel for T {}`). Le
  compilateur produit une version par type utilisé (monomorphisation) : aucun coût à l'exécution. Le `f64` sert à la
  parité avec la référence, le `f32` est la précision des GPU (wgpu, Metal).
- **Quoi (méthode)** : la FFT 3D se factorise (lecture × phases) ; comme on ne garde qu'une ligne de la FFT de lecture,
  une seule ligne de sa matrice sert, et le modèle coûte une FFT 2D par échantillon de lecture au lieu d'une FFT 3D.
  Les sommes sont faites dans un ordre fixe (parallélisme sur des sorties indépendantes) : le résultat ne dépend pas du
  nombre de fils.
- **Quoi (méthode, tests)** : un test du produit scalaire vérifie que deux opérateurs sont adjoints l'un de l'autre, pas
  qu'ils sont les bons. Changer le signe de la ligne de la FFT de lecture donne une autre paire d'opérateurs, adjoints
  et unitaires : ces tests passent, seule la parité avec fmi échoue. Il faut les deux.
- **Où** : `crates/medoxide-ulf/src/cpr.rs`, `crates/medoxide-ulf/tests/parite.rs`, `scripts/cas_cpr.py`, `docs/ULF.md`.

## 2026-11-22 — Reproduire PyTorch au bit près, et les sommes en `f32`

- **Quoi (concept)** : une grille de hachage multi-résolution (Instant-NGP) range des vecteurs de caractéristiques aux
  sommets de grilles de plus en plus fines ; un point lit les 8 sommets de sa cellule à chaque niveau, interpolés en
  trilinéaire, puis un petit MLP les combine. Quand la grille fine a trop de sommets, l'indice du sommet est haché
  (produits par des nombres premiers, XOR, modulo la taille de la table). Ici les points sont toujours les mêmes (les
  voxels) : indices et poids se calculent une fois, sur CPU, en entiers 64 bits et en `f64`.
- **Quoi (méthode)** : pour retrouver les mêmes indices que PyTorch, il faut les mêmes coordonnées au bit près ; or
  `torch.linspace` calcule chaque valeur en une multiplication-addition fusionnée (`f64::mul_add` en Rust), sur CPU
  comme sur CUDA. Pour trouver la formule, on a comparé plusieurs candidates à PyTorch sur 298 tailles.
- **Quoi (méthode, précision)** : en `f32`, une somme séquentielle de n termes accumule une erreur en n · ε. Au retour
  d'une diffusion (un scalaire ajouté à 595 125 voxels), Burn somme le gradient ainsi, sur CPU comme sur GPU ; une
  diffusion en deux étapes (1 → blocs → points) le ramène à deux sommes courtes. Le seuil d'un test `f32` doit tenir
  compte du conditionnement κ = Σ|termes| / |somme| : on mesure ce que fait PyTorch `f32` sur le même cas, et l'on se
  compare à lui.
- **Quoi (outil)** : en Burn 0.22, le type flottant se donne à la création de chaque tenseur
  (`Tensor::from_data(données, (&device, DType::F64))`) ; sans lui, les données sont converties dans le type par défaut
  du device (`f32`). Au retour, `burn-autodiff` 0.22.1 calcule l'inverse d'un diviseur scalaire en `f32` : multiplier
  par l'inverse plutôt que diviser.
- **Où** : `crates/medoxide-ulf/src/inr.rs`, `crates/medoxide-ulf/tests/inr.rs`, `scripts/cas_inr.py`, `docs/ULF.md`.

---

*(à compléter à la prochaine étape)*

## 2026-11-30 — `scatter` pour l'adjoint d'une interpolation, et une référence moins reproductible que son seuil

- **Quoi.** L'adjoint d'une interpolation trilinéaire (`reechantillonnage.rs`) : le direct lit huit voisins par `gather`
  et les pondère ; l'adjoint redistribue chaque valeur sur les mêmes huit voisins par `scatter(0, indices, valeurs,
  IndexingUpdateOp::Add)`. Plusieurs points natifs tombent sur le même voisin : les additions se font dans un ordre
  quelconque sur GPU (résultat non déterministe au dernier bit, comme l'adjoint de `grid_sample` dans PyTorch).
- **Mesurer une durée sur GPU.** Burn évalue paresseusement : lire un seul élément de la sortie peut ne pas forcer tout
  le calcul. Dans `tests/sr_cas.rs`, on lit la somme de la sortie.
- **Un seuil plus fin que la référence.** R_p s'écartait de fmi de 2e-5 pour un seuil de 1e-5. Avant de toucher au code,
  refaire le calcul de fmi autrement (PyTorch sur CPU, coordonnées en `f32` puis en `f64`) a montré que la référence
  elle-même ne se reproduit pas à mieux que 1,7e-5 entre CPU et CUDA sur un vecteur de bruit blanc, et que Rust est
  exactement le calcul de fmi en coordonnées `f64`. Le seuil se règle sur la dispersion de la référence, pas l'inverse.

## 2026-11-30 — Une opération séparable comme produit matriciel le long d'un axe

- **Quoi.** `separable::le_long` applique une matrice (L, N) à l'axe a d'un volume : `swap_dims(a, 2)` amène l'axe en
  dernier, `reshape` aplatit les deux autres, `matmul` par la transposée, puis on remet l'axe en place. Le flou gaussien
  à bords nuls (matrice de Toeplitz tronquée), l'interpolation linéaire (deux coefficients par ligne), la TF centrée
  (DFT centrée) et le zéro-remplissage (DFT restreinte transposée conjuguée) sont tous des matrices de ce genre.
- **Pourquoi.** Pas de convolution 3D ni de FFT à écrire : trois produits matriciels par volume, sur n'importe quel
  dispositif, et un test facile contre une boucle naïve.
- **Où.** `separable.rs`, `poids.rs`, `initialisation.rs`, `sensibilites.rs`.

## 2026-11-30 — Un réseau écrit à la main en Burn et des poids PyTorch renommés

- **Quoi.** Le DRUNet (`drunet.rs`) est écrit à la main, sans générateur : chaque brique est une structure
  `#[derive(Module)]` (`BlocResiduel`, `Descente`, `Montee`, `Drunet`) dont les champs sont des couches de `burn::nn`
  (`Conv2d`, `ConvTranspose2d`) ou des `Vec` de briques. Le dérivé `Module` donne à chaque tenseur de poids un chemin
  fait des noms de champs et des indices des `Vec` (`bas1.blocs.2.conv1.weight`).
- **Charger des poids de PyTorch.** `burn-store` lit un `state_dict` (fichier PyTorch ou safetensors) et range chaque
  tenseur à son chemin ; `with_key_remapping(regex, remplacement)` traduit les noms de deepinv (`m_down1.2.res.0.weight`)
  en chemins du module. Une expression rationnelle ne fait pas d'arithmétique : les blocs montants, aux indices 1 à 4
  dans PyTorch et 0 à 3 dans le `Vec`, ont une règle par indice. Le résultat du chargement (`ApplyResult`) liste les
  tenseurs manquants et inutilisés : on exige les deux listes vides. Convolutions : même disposition des poids que
  PyTorch, aucune transposition.
- **Piège.** Le lecteur PyTorch de `burn-store` 0.22 (crate `zip` 9) refuse les archives écrites par un PyTorch
  récent ; un script (`scripts/drunet_poids.py`) convertit une fois en safetensors, de façon déterministe (même
  empreinte à chaque conversion), et c'est l'empreinte du fichier converti que le code vérifie.
- **Où.** `crates/medoxide-ulf/src/drunet.rs`, `tests/drunet.rs`, `tests/sr_cas.rs` (`g4_drunet_comme_deepinv`).

## 2026-12-03 — Une dépendance optionnelle derrière une feature activée par défaut

- **Quoi.** Dans `crates/medx/Cargo.toml`, `medoxide-ulf = { …, optional = true }` et `[features] default = ["ulf"]`,
  `ulf = ["dep:medoxide-ulf"]`. Une dépendance optionnelle n'est compilée que si une feature la demande ; la syntaxe
  `dep:` dit que la feature active la dépendance sans créer de feature implicite du même nom. `"medoxide-ulf?/cuda"`
  (avec `?`) active `cuda` de la dépendance seulement si elle est déjà présente.
- **Pourquoi.** `medoxide-ulf` apporte HDF5 compilé en statique, qui demande `cmake`. Activée par défaut, la feature
  donne le `medx` complet ; `cargo build --no-default-features` donne le `medx` d'avant là où `cmake` manque.
- **Côté code.** `#[cfg(feature = "ulf")]` sur la variante `Ulf` de l'énumération clap, sur la fonction `ulf` et sur le
  bras du `match` : sans la feature, la sous-commande n'existe pas du tout (pas d'aide, pas d'erreur à l'exécution).
  `cfg!(feature = "ulf")` (une expression booléenne, pas un attribut) sert là où le code doit compiler dans les deux cas
  (`describe.rs`, qui saute la commande absente).

## 2026-12-03 — Lire un format binaire : `from_be_bytes` et `TryInto` d'une tranche vers un tableau

- **Quoi.** Un `.dof` de MIRTK est une suite d'octets gros-boutistes (octet de poids fort d'abord) : trois `u32`, puis six
  `f64`. `f64::from_be_bytes` et `u32::from_be_bytes` prennent un **tableau de taille fixe** (`[u8; 8]`, `[u8; 4]`), pas une
  tranche : `octets.get(a..b)` rend une `Option<&[u8]>` (pas de panique si le fichier est trop court), puis `.try_into()`
  convertit `&[u8]` en `[u8; 8]` et échoue si la longueur n'est pas la bonne. Les deux échecs deviennent un message d'erreur
  avec `ok_or_else`.
- **Pourquoi.** Lire les poses de SVRTK sans MIRTK ni Docker (le lecteur Python passait par `mirtk convert-dof` dans un
  conteneur) ; l'écrivain inverse utilise `to_be_bytes` et `extend_from_slice`.
- **Kabsch avec nalgebra.** `Matrix3::svd(true, true)` rend `U` et `Vᵀ` dans des `Option` (on peut ne pas les demander) ; la
  rotation optimale est `V · diag(1, 1, d) · Uᵀ` avec `d` le signe de `det(V Uᵀ)`, qui écarte une réflexion (elle superpose
  aussi bien des points coplanaires, cas réel d'une seule coupe présente).
- **Où.** `crates/medoxide-svr/src/poses_externes.rs` (`decode_dof`, `encode_dof`, `PosesExternes::calage_sur_en_tete`).

## 2026-12-04 — Un polynôme évalué par récurrence plutôt que par ses angles

- **Quoi.** `gnl::harmoniques_solides` calcule les harmoniques solides S_lm sans θ ni φ : (x + iy)^m par
  multiplications complexes successives, et la partie en z par la récurrence à trois termes des fonctions de Legendre
  associées, écrite pour des polynômes homogènes (`Π_l^m(z, s²)`).
- **Pourquoi.** Pas de division par |r| ni d'`atan2` : la valeur est exacte à l'origine et lisse partout, ce qu'une
  formule en angles n'offre pas (θ indéfini en r = 0). Le résultat rejoint scipy à 7e-16.
- **Où.** `crates/medoxide-ulf/src/gnl.rs`, test `tests/gnl.rs`.

## 2026-12-22 — Piloter un programme externe : `Command`, `Drop`, verrou de fichier

- **`std::process::Command`.** `medx siam` lance Python au lieu de porter le réseau en Burn. Un `Command` est un
  constructeur : arguments, variables d'environnement (`env`, `env_remove`), dossier de travail, puis `status()` (attend
  la fin, rend le code de sortie) ou `output()` (capture aussi la sortie). Chaque argument est passé tel quel, sans shell :
  un chemin avec des espaces ou des `;` ne pose pas de problème. `stdout(std::io::stderr())` envoie les messages du
  programme sur notre sortie d'erreur ; la sortie standard de `medx` reste lisible par un autre outil.
- **`Drop` pour nettoyer.** `DossierTemporaire(PathBuf)` supprime son dossier dans `drop`, appelé quand la valeur sort de
  portée, y compris quand `?` quitte la fonction sur une erreur. C'est l'équivalent d'un `with` de Python, sans bloc.
- **`File::lock`.** Verrou du système sur un fichier : un second `medx siam` lancé pendant l'installation attend, puis
  relit la marque d'installation. Le verrou tombe quand le `File` est détruit, même si le programme est tué.
- **Figer les versions d'un environnement Python.** Fixer le commit de SIAM ne suffit pas : ses dépendances sont libres. Une
  installation du 22 décembre 2026 a pris PyTorch 2.16, sorti cinq jours plus tôt, qui a retiré `torch.jit.script` ; `timm`,
  dont nnU-Net impose une ancienne version, ne s'importait plus. `contraintes.txt` joue le rôle de `Cargo.lock`.
- **Tester sans le programme.** `tests/faux_python.sh` tient lieu de Python : les tests vérifient les arguments, les
  fichiers écrits et les erreurs, sans réseau ni GPU.
- **Où.** `crates/medoxide-siam/src/moteur.rs`.

## 2026-12-31 — Autodiff de Burn : une constante n'est pas gratuite

- **Constat.** Créé sur `device.autodiff()`, un tenseur sans `require_grad` passe quand même par le moteur d'autodiff : chaque
  opération inscrit une étape « non suivie » dans un graphe commun, protégé par un verrou. Quand rayon évalue des centaines de
  coûts sans gradient en parallèle, les threads attendent ce verrou, et les étapes restent en mémoire : 32 Go pour trois piles
  de cent coupes, vus au profileur (`gdb`, `GraphMutexClient::register`).
- **Remède.** `Tensor::inner()` (ou `Device::inner()`) sort du décorateur d'autodiff. Un tenseur `inner` combiné à un tenseur
  suivi compte comme une constante : seuls les six paramètres de pose restent sur l'appareil avec autodiff, et le gradient est inchangé.
- **Pourquoi c'est sûr.** Le calcul direct est le même code du backend `flex` : le coût est identique au bit, ce que vérifie
  `intersection_constants_carry_no_autodiff_and_the_cost_is_bit_identical`.
- **Où.** `crates/medoxide-svr/src/s2s.rs` (`IntersectionProblem::build`, `register_block_s2s`).
