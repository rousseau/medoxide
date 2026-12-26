# Reconstruction IRM ultra-bas champ (48 mT) : portage en Rust

Objectif : porter dans medoxide la reconstruction des acquisitions TSE 3D de l'IRM tête ultra-bas champ (aimant
permanent, environ 48 mT), aujourd'hui en Python dans le dépôt de l'équipe `fridge-magnet-imaging` (fmi). Deux étapes :
(1) par paire d'acquisitions à lectures opposées (reg / inv), estimation du champ B0 et de l'image ; (2)
super-résolution à partir de trois plans. Plan d'ensemble, décisions et références Python : dépôt privé `oxide`,
`claude/pipeline-ulf.md`. Comme pour les autres modules, chaque étape se valide contre la référence Python par un
critère chiffré **écrit avant le code**.

## État des références (2026-11-20)

- Référence Python : fmi `feat/seg-sr` @ `cb7174b` ; sorties de l'étape 1 (méthode jointe B0 + image, réglage
  finest32, fantôme sub000 et subB) sur Garage (`spinloop/references/`), dont des opérateurs de test en
  complex128.
- Sujets : `sub000` (fantôme) et `subB` sont des libellés de ce document ; les identifiants des données
  restent hors dépôt. Les scripts de comparaison les lisent dans `MEDOXIDE_ULF_SUJETS` (séparés par des virgules,
  `scripts/plans_ulf.py`), ou prennent `--plans`.
- Précision mesurée : en complex64, le modèle direct et son adjoint s'écartent de 2,3–2,8e-7 du complex128 ; l'étape 1
  peut tourner en `f32` (wgpu, Metal).
- Essais hors medoxide (`oxide/bench/ulf-essais.md`) : FFT 3D de toute taille sur GPU par Bluestein au-dessus de
  `burn-signal` (~6e-7 en f32) ; lecture ISMRMRD par `hdf5-metno` en statique, identique à h5py.

## P3 : lecture des acquisitions (`medoxide-ismrmrd`)

### Ce qu'il faut lire

Deux formats, tous deux avec un en-tête XML ISMRMRD :

| | Spinloop (`spinloop_recon.mrd.write`) | fmi (`fmi.io.writers.write_hdf5_file`) |
|---|---|---|
| fichier | ISMRMRD 1.x : `dataset/xml` (chaîne), `dataset/data` (tableau composé : `head`, `traj`, `data`) | `xml_header` (chaîne), `kspace` (tableau dense complex64) |
| échantillons | une acquisition par écho ; `idx.kspace_encode_step_1/2` décalés du centre ; lignes répétées numérotées par `idx.average` ; trains d'équilibre marqués `ACQ_IS_DUMMYSCAN_DATA` | `[lecture, phase 1, phase 2]` ; lignes non acquises (Fourier partiel) à zéro |
| polarité de lecture | paramètre `read_sign` (±1) ; échantillons tels qu'acquis | paramètre `invert_ro_polarity` ; **le k-space est retourné le long de la lecture à l'écriture** quand il vaut `True` |
| axes de la machine | paramètre `axes` (ex. `yzx` : lecture, phase 1, phase 2) | paramètre `plane` (ex. `yz`), convention de fmi |
| temps d'échantillonnage | paramètre `dwell_us` (µs) | paramètre `dwellTime` (ms) |
| porteuse | `H1resonanceFrequency_Hz` (porteuse jouée) | `H1resonanceFrequency_Hz` |

### Sortie commune

Un k-space 3D `[lecture, phase 1, phase 2]` en `Complex<f32>` (même ordre que fmi) ; le nombre de lectures par ligne
`[phase 1, phase 2]` (0 = non acquise ; Spinloop : lignes répétées **moyennées**, trains d'équilibre ignorés, comme
`spinloop_recon.cartesian.grid`) ; matrice, champ de vue (mm), centre du k-space, temps d'échantillonnage (µs),
porteuse (Hz), polarité de lecture, et tous les paramètres utilisateur (chaînes) avec l'en-tête XML brut pour la
provenance. Les axes (`axes`, `plane`) sont rendus tels quels : la convention commune des repères n'est pas encore fixée
(ADR 0029 de Spinloop, proposée) et ce lecteur ne l'invente pas.

### Critères (écrits avant le code)

1. **Spinloop** : le k-space lu est égal à celui de `spinloop_recon.cartesian.grid` (même transposition) à 1e-6
   relatif près (moyennes en `f32` contre `f64`), et le nombre de lectures par ligne est identique ; matrice, champ de
   vue, centre, `dwell_us`, porteuse, `read_sign` et `axes` égaux à ceux lus par `spinloop_recon.mrd.read`.
2. **fmi** : le k-space est égal **au bit près** à `h5py` (`f["kspace"][()]`) ; une ligne est acquise si l'un de ses
   échantillons est non nul (l'écrivain met à zéro les lignes non acquises ; le compte doit valoir celui de
   `np.any(k != 0, axis=0)`) ; `plane`, `invert_ro_polarity`, `echoShift` et TR égaux à ceux de
   `mo_data.header_params`.
3. **Tests sans données réelles** (dépôt public) : de petits fichiers synthétiques écrits par les deux écrivains Python,
   versionnés avec les valeurs attendues ; un test sur données réelles activé par `MEDOXIDE_ULF_DONNEES` (dossier de
   fichiers et empreintes calculées en Python), sur le modèle de `MEDOXIDE_EXIGER_DONNEES`.
4. **Plateformes** : compilation et tests sur macOS arm64, Linux aarch64 (PGX) et Linux x86_64 (RTX).

### Dépendances nouvelles (décision structurante, validée le 2026-11-20 avec le lancement de P3)

- `hdf5-metno` 0.15, features `static` (HDF5 compilé depuis les sources par cmake : aucune bibliothèque système, mais
  `cmake` requis à la compilation) et `complex` (lecture directe des complexes de h5py en `num_complex::Complex32`).
- `roxmltree` : lecture de l'en-tête XML (petit, sans dépendance). Rien dans le graphe actuel ne lit du XML (`xml-rs`
  n'y apparaît que pour la compilation sous Windows).

### Résultat (2026-11-20)

- Critères 1 et 2 : tenus sur les fichiers synthétiques (`tests/fixtures.rs`) ; deux mutations (train d'équilibre non
  ignoré, somme au lieu de la moyenne) font échouer le test Spinloop.
- Critère 3 : sur 17 fichiers réels (11 de fmi, dont 5 à lecture inversée ; 6 de Spinloop, dont 4 TSE 3D avec trains
  d'équilibre et lignes répétées), le k-space est **identique au bit près** au code Python (empreinte SHA-256), comme le
  compte des lignes, le temps d'échantillonnage, la porteuse, les axes ou le plan, la polarité et le TR. Aucun fichier Spinloop réel à lecture inversée (`read_sign` = -1) n'existe encore : ce cas n'est vérifié que sur le fichier synthétique. Le critère 1
  demandait 1e-6 : l'égalité exacte tient parce que la moyenne est faite comme en Python (somme en `f64`, division,
  conversion en `f32`).

### Correction après relecture (2026-11-24)

L'écrivain de fmi (`write_hdf5_file`) lit deux paramètres, chacun faux s'il est absent : `invert_ro_polarity` (retourne
la lecture) et `invert_ph_polarity` (retourne les deux axes de phase, `np.flip(axis=(1, 2))`). Le lecteur refusait un
fichier sans `invert_ro_polarity` et ignorait `invert_ph_polarity`. Désormais, un paramètre absent vaut faux, une valeur
autre que `True` / `False` est refusée, et `Acquisition::phases_retournees_a_l_ecriture` signale le retournement des
phases ; les entrées de l'étape 1 (P6) refusent une paire où un seul des deux fichiers l'a subi. Aucun des fichiers réels
de P1 ne porte `invert_ph_polarity`. Tests : `tests/fixtures.rs` (paramètres absents, phases retournées, valeur
inconnue) et `paire_incoherente_refusee` de medoxide-ulf, qui vérifie aussi le motif du refus ; trois mutations
(absent refusé, phases ignorées, contrôle de paire retiré) les font échouer.

## P4 : étape 1, modèle direct et adjoint (`medoxide-ulf`)

### Ce qu'on porte

`fmi.reconstruction.operators.cpr` (référence `cb7174b`), lecture le long de l'axe 0, `t_shift` = 0 (seuls cas utilisés
par la méthode jointe) :
- **modèle direct** `A(b0)` (image → k-space ; `utils_cpr.predict_kspace`, `time_segmented_cpr_adjoint` dans fmi) : pour
  chaque échantillon de lecture i, `k[i, :, :] = F(u · exp(−2iπ b0 tᵢ))[i, :, :]` ;
- **adjoint** `Aᴴ(b0)` (k-space → image, la CPR ; `utils_cpr.correct_image`, `time_segmented_cpr`) :
  `u = Σᵢ F⁻¹(Mᵢ k) · exp(+2iπ b0 tᵢ)`, Mᵢ ne gardant que la ligne i ;

où F est la FFT 3D **centrée** (`ifftshift`, `fftn`, `fftshift`) et **normalisée** (÷ √N ; F⁻¹ : × √N après `ifftn`),
et tᵢ le temps de l'échantillon i (constant le long des axes de phase). Inversion de nom à retenir : la fonction que fmi
appelle « adjoint » est le modèle direct de la méthode jointe.

### Critères (écrits avant le code)

1. **Test du produit scalaire** `⟨A x, y⟩ = ⟨x, Aᴴ y⟩` sur des volumes aléatoires : écart relatif ≤ 1e-12 en `f64`,
   ≤ 1e-5 en `f32`.
2. **Parité sur un petit cas synthétique versionné** (9 × 6 × 5, écrit par le code Python de fmi en complex128) :
   écart relatif L2 de `A x` et de `Aᴴ k` ≤ 1e-12 en `f64`, ≤ 1e-5 en `f32`.
3. **Parité sur les six plans de P1** (fixtures complex128 de `garage:spinloop/references/…`, test activé
   par `MEDOXIDE_ULF_P1`, données hors dépôt) : `y = A x` et `z = Aᴴ k_reg` à
   ≤ 1e-10 en `f64` (la référence a tourné sur GPU avec cuFFT) et ≤ 1e-5 en `f32` (P1 mesure 2,3–2,8e-7 entre
   complex64 et complex128 en PyTorch).
4. Durée d'une application sur 115 × 115 × 45 rapportée, sans critère (la référence Python tourne sur GPU).

### Résultat (2026-11-20)

- Critère 1 : produit scalaire exact à 1e-12 (`f64`) et 1e-5 (`f32`) sur des grilles paire et impaire ; sans champ, le
  modèle est la FFT unitaire (‖A x‖ = ‖x‖, Aᴴ A x = x à 1e-12).
- Critère 2 (cas synthétique 9 × 6 × 5 écrit par fmi) : tenu en `f64` et en `f32`.
- Critère 3 (six plans de P1, 115 × 115 × 45) : `A x` à 7,4–7,7e-16 et `Aᴴ k` à 6,1–6,3e-16 en `f64` (précision de la
  machine) ; 3,3–3,6e-7 et 2,9–3,0e-7 en `f32`.
- Durée d'une application sur le CPU du Mac (12 fils) : 0,05 s en `f64`, 0,03–0,04 s en `f32`, grâce à la
  factorisation (une FFT 2D par échantillon de lecture au lieu d'une FFT 3D).
- Trois mutations (signe de la ligne de FFT le long de la lecture, sens du décalage centré, signe de la phase du champ)
  font échouer les tests. La première passe le produit scalaire et l'unitarité : seule la parité avec fmi la voit.

### Suite (P4, estimation)

L'étape suivante est l'estimation jointe (B0 et image). Avant de la porter, le plan demande de comparer une base lisse
du champ (B-splines ou harmoniques sphériques) à l'INR de la référence, côté Python : c'est un choix de méthode, à
décider avant d'écrire le code.

### Choix de la représentation de B0 et de la précision (2026-11-21 / 22)

Étude Python (fmi, branche `p4/b0-base-lisse`, script `b0_bases_lisses.py` : critères et règle écrits avant les calculs,
amendements déclarés), sur les six plans de P1, RTX 2080 Ti :

- **Base lisse ou INR : l'INR reste.** Harmoniques sphériques (degré 4, 8) : très en dessous (LNCC 0,66 contre 0,80
  sur le premier plan), abandonnées. B-splines cubiques (nœuds tous les 40, 20, 10 mm) :
  - accord des champs entre plans **meilleur** que l'INR (corrélation +0,008, RMS −12 Hz ; dix fois le bruit des
    graines) ;
  - écart aux données de l'étape 1 **plus grand** de 7 à 33 % (au-delà du bruit, et à 400 itérations aussi : c'est la
    représentation, pas la convergence) ;
  - super-résolution du fantôme contre l'IRM 1,5 T : égale (erreur 10,46 % pour l'INR, 10,51 % pour B-splines 20 mm) ;
  - prédiction d'un plan laissé hors de la super-résolution : un peu moins bonne sur le fantôme (+0,4 à +1,6 %),
    nettement sur subB (+2 à +7 %, 10 mm à peine mieux que 20 mm) : le champ y varie vite près des bords.
  La règle et la prédiction du plan laissé dehors désignent l'INR (finest32, grille de hachage).
- **Précision : l'étape 1 peut tourner en `f32`.** La méthode jointe entière en float32 / complex64 donne un B0 à
  0,2–3,0 Hz du float64 (RMS dans l'objet), toujours sous l'écart entre deux graines (2,4–7,4 Hz), et une LNCC dans
  l'intervalle des graines ; l'écart aux données y est aussi, sauf sub000 xy (1,289 contre 1,287 au plus : 0,15 %).
  2,6 fois plus rapide (208 s contre 544 s par plan).
- **Graines** : `INRField` et `INRImage` remettent la graine à 0 dans leur constructeur ; l'étude passe la graine
  explicitement. Bruit des graines : LNCC ± 0,001, écart aux données ≤ 3 %, B0 2–9 Hz RMS.

Conséquence pour le portage : l'estimation jointe se porte avec une INR à grille de hachage, en `f32`, sur GPU.
Critère de parité de l'estimation (à écrire avant le code) : B0 et image finaux dans le bruit des graines.

## P4 bis : estimation jointe B0 + image, conception (2026-11-22)

### Ce qu'on porte

`compare_methods.estimate_joint` (référence `cb7174b`) dans le réglage de P1 (`finest32`, surcharges de
`b0_sensitivity.overrides`), précision `f32` :

- **B0** : `INRField`. Grille de hachage de 8 niveaux, 2 caractéristiques par niveau, table de 2¹⁹, résolution 2 → 32
  (facteur (32/2)^(1/7)), puis un MLP de 64 neurones × 2 couches cachées (ReLU), et une sortie. Ensuite
  `forme = tanh(net)`, centrée et ramenée à une moyenne quadratique de 1 (dénominateur détaché du gradient),
  et `B0 = offset + amplitude · forme`, avec :
  - `amplitude = b0_min · (b0_max/b0_min)^sigmoid(s)` ;
  - `offset = b0_max · tanh(o)`.

  Les bornes viennent de `b0_bounds_hz` :
  - `b0_min` = 1/(2π T_lecture) ;
  - `b0_max` = 1/(2·dwell).
- **Image** : `INRImage`. Grille de 16 niveaux, résolution de base 16, facteur 2, table de 2¹⁹, MLP 64 × 2, deux
  sorties (parties réelle et imaginaire). Les données sont divisées par `data_scale`, le maximum des |F⁻¹ k| de reg
  et inv ; l'image est remultipliée par ce facteur à la fin.
- **Coordonnées** : `linspace(0, 1, n)` par axe (indexation `ij`).
- **Pertes** (`joint_losses`, mode `magnitude`, terme image `lncc`, `image_term_updates_b0 = False`, terme B0 `lncc`).
  La perte totale vaut :
  - 1 · fidélité, avec fidélité = ‖|F⁻¹k_reg| − |F⁻¹A(+b0)u|‖² + même terme pour inv avec −b0, en moyennes ;
  - \+ 1e-2 · image, avec image = −[LNCC(|u|, |Aᴴ(+b0)k_reg|) + LNCC(|u|, |Aᴴ(−b0)k_inv|)], les images corrigées
    étant détachées ;
  - \+ 1e-2 · b0, avec b0 = −LNCC(|Aᴴ(+b0)k_reg|, |Aᴴ(−b0)k_inv|) ;
  - \+ 1e-4 · lissage, avec lissage = Σ_axes moyenne((∂²B0 / h²)²) (`bending_penalty`, différences finies) ;
  - \+ 1 · support, avec support = moyenne(|u|²) hors du masque `object_support_mask` ;
  - \+ 1e-5 · (s² + o²).

  La LNCC utilise une fenêtre gaussienne de 4 mm (σ en voxels par axe). Le flou est séparable et à bords nuls.
  Le plancher vaut `eps · sqrt(var(a) · var(b))`, avec eps = 1e-6 et une variance **non biaisée** (défaut de
  `torch.var`) ; le gradient passe aussi par ce plancher.
- **Démarrage à chaud** (`prefit`) : 300 itérations d'Adam (lr 1e-2, constant), en moindres carrés relatifs :
  - le champ sur `b0_init` ;
  - l'image sur la moyenne des magnitudes corrigées (`averaged_corrected`, phase nulle).
- **Optimisation** : 200 itérations d'Adam (β = 0,9 / 0,999, **ε = 1e-8**, pas de décroissance des poids) :
  - lr 1e-3 pour les deux réseaux (tables et MLP) ;
  - lr 1e-2 pour s et o ;
  - décroissance cosinus `lr · (r + (1 − r) · ½ (1 + cos(π it / 200)))`, avec r = 1e-2.

Entrées : `k_reg`, `k_inv` (fenêtrées, sens de lecture rétabli), `t`, l'espacement, les bornes et `b0_init`.
`b0_init` est le champ de la méthode INR seule (« méthode B » : même champ, perte `lncc` seule, 400 itérations).
Pour la parité, ces entrées sont lues dans les `inputs.npz` de P1. La chaîne qui va du fichier ISMRMRD (P3) à ces
entrées (fenêtre de Tukey autour de l'écho, normalisation) et la méthode B viennent après ; elles réutilisent les
mêmes briques.

### Conception (validée le 2026-11-22 : opérateur sur CPU à gradient écrit ; `b0_init` lu dans P1, méthode B ensuite)

Crate `medoxide-ulf`, tenseurs de Burn 0.22 (type de device choisi à l'exécution, type flottant donné à chaque
création de tenseur). Les tests tournent sur le backend CPU `flex`, en `f64`
et en `f32` ; les calculs tournent sur wgpu (Metal) ou CUDA, en `f32`. Quatre modules :

1. **`inr`** : grille de hachage + MLP.
   - Les points de la grille sont fixes (les voxels). Les indices de table et les poids trilinéaires de chaque
     niveau se calculent donc **une fois, sur CPU, en `f64` et en entiers 64 bits**, avec la même arithmétique
     que `inr._fast_hash` :
     - produits masqués sur 32 bits, puis XOR, puis modulo la taille de table ;
     - niveaux denses indexés par pas ;
     - même modulo au bord.
   - L'encodage devient un `select` sur la table, pondéré, que l'autodiff de Burn sait dériver (accumulation
     dans la table).
   - Mémoire sur 115 × 115 × 45 : environ 0,6 Go pour l'image (16 niveaux × 8 coins × un indice et un poids) et
     0,3 Go pour le champ.
   - Calculer les coordonnées en `f64` évite la perte de précision du `f32` aux niveaux fins : l'échelle du
     niveau 15 de l'image vaut 524 287, et un pas de voxel en `f32` y perd environ 3 % de la fraction.
   - Initialisation propre à Burn :
     - tables uniformes ± 1e-4 ;
     - couches linéaires à ± 1/√fan_in, comme `nn.Linear` (à vérifier dans Burn).
   - L'écart à PyTorch est alors du bruit de graine, déjà mesuré.
2. **`cpr_diff`** : le modèle validé en P4 (CPU, `rustfft`) devient une opération à gradient propre (trait
   `Backward` de `burn-autodiff`).
   - Les complexes sont des paires réelles côté Burn : aucune convention de gradient complexe à reproduire.
   - Les dérivées par rapport au champ n'ont besoin que d'un opérateur de plus, l'adjoint pondéré par le temps
     `Aₜᴴ k = Σᵢ tᵢ F⁻¹(Mᵢ k) exp(+2iπ b0 tᵢ)`, calculé dans la même passe que `Aᴴ` :
     - pour y = A(b0) u et un gradient g sur y :
       - ∂/∂u = Aᴴ g ;
       - ∂/∂b0 = Re(−2iπ · u · conj(Aₜᴴ g)) ;
     - pour z = Aᴴ(b0) k et un gradient g sur z :
       - ∂/∂b0 = Re(conj(g) · 2iπ · Aₜᴴ k) ;
       - ∂/∂k = A g (non utilisé : les données sont fixes).
   - Rien n'est gardé par segment de temps : la mémoire ne dépend pas du nombre d'échantillons de lecture. C'est
     l'équivalent du `checkpoint` qu'il a fallu ajouter en Python pour tenir sur la RTX.
   - Coût par itération : environ 6 passes (2 `A`, 2 `Aᴴ` + `Aₜᴴ`, 2 passes au retour), soit 0,2 à 0,3 s sur CPU
     au rythme mesuré en P4 (0,03–0,05 s par passe), contre environ 1 s par itération pour la référence Python `f32` sur
     GPU (208 s par plan, démarrage à chaud compris). Les transferts CPU ↔ GPU portent sur 5 Mo par volume.
3. **`pertes`** :
   - LNCC avec flou séparable écrit comme un produit par une matrice de Toeplitz le long de chaque axe (bords nuls
     exacts, dérivable sans noyau dédié) ;
   - fidélité, lissage, support, pénalité des scalaires ;
   - masque du support (flou, seuil, dilatation par `max_pool3d`) et `data_scale`, calculés une fois, hors gradient.
4. **`jointe`** :
   - le démarrage à chaud puis la boucle ;
   - deux optimiseurs Adam de Burn (réseaux ; scalaires), puisqu'il y a un lr par groupe ; Adam étant par
     paramètre, c'est équivalent à un seul Adam à deux groupes ;
   - ε fixé à 1e-8 (Burn a 1e-5 par défaut, ce qui écraserait les gradients des tables, initialisées à 1e-4) ;
   - la décroissance cosinus est appliquée à la main.

Autre voie envisagée, non retenue pour la première version : tout sur GPU, opérateur compris (FFT de Bluestein
au-dessus de `burn-signal`, 0,2–0,6 s par FFT 3D en 230³ d'après les essais), gradient par l'autodiff de Burn. Elle
garderait en mémoire les intermédiaires de chaque segment (c'est ce qui dépassait les 11 Go en Python) et serait
plus lente que `rustfft` sur CPU aux tailles utiles. On y reviendra si le profil de la première version le
justifie.

### Critères (écrits avant le code)

Les cas de test sont écrits par un script Python (`scripts/cas_jointe.py`, fmi `cb7174b`) :
- un petit cas synthétique versionné (grille 9 × 6 × 5, champ et image INR initialisés avec la graine 0 ; aucune
  donnée de sujet) ;
- les six plans de P1 (activés par `MEDOXIDE_ULF_P1`, hors dépôt).

1. **INR** (mêmes poids, chargés depuis le script) :
   - indices de table identiques à ceux de PyTorch, entier pour entier ;
   - sorties du champ et de l'image à ≤ 1e-12 en `f64` et ≤ 1e-6 en `f32` (écart relatif L2) ;
   - gradient d'une fonctionnelle linéaire aléatoire par rapport à tous les paramètres à ≤ 1e-10 / 1e-5.
2. **Opération dérivable** :
   - gradients par rapport à u et b0 contre des différences finies (`f64`, ≤ 1e-6) et contre l'autograd de PyTorch,
     sur le cas synthétique (≤ 1e-10 en `f64`, ≤ 1e-5 en `f32`) et sur les plans de P1 (≤ 1e-8 / 1e-4) ;
   - une mutation (signe du facteur 2iπ dans le gradient en b0) doit faire échouer ce test.
3. **Pertes** : chaque terme et son gradient par rapport à (u, b0), évalués sur les sorties de P1 :
   - valeurs à ≤ 1e-10 (`f64`) et 1e-5 (`f32`) ;
   - gradients à ≤ 1e-8 / 1e-4 ;
   - même masque de support, voxel pour voxel.
4. **Un pas d'optimisation** : partant des poids exportés de PyTorch, les paramètres après un pas de démarrage à
   chaud et après un pas de la boucle jointe sont à ≤ 1e-10 (`f64`) des valeurs de PyTorch. Au-delà, l'écart grandit
   sans signification (optimisation non convexe) ; c'est le critère 5 qui juge.
5. **Bout en bout, `f32` sur GPU, initialisation de Burn**, sur les six plans de P1 :
   - B0 à moins du plus grand écart entre graines de ce plan (RMS dans l'objet, de 2,4 à 7,4 Hz selon le plan) de la
     référence `f64` ;
   - LNCC et écart aux données dans l'enveloppe des graines 0, 1, 2 en `f64` et du calcul `f32` de PyTorch
     (l'enveloppe inclut ce dernier, puisqu'il sortait de 0,15 % de l'intervalle des graines sur sub000 xy).
6. Durée rapportée, sans critère, sur le Mac (Metal), la RTX (CUDA) et le CPU seul ; référence : 208 s par plan pour
   PyTorch `f32` sur la RTX.

Ordre : 1 → 2 → 3 → 4 → 5. Chaque critère est tenu avant de passer au suivant ; les mutations qui le font échouer
sont notées.

### Résultat du critère 1 (2026-11-22) : INR à grille de hachage

Module `inr` (`ConfigGrille`, `Encodage`, `InrHachage`, `ChampB0`, `ImageInr`). Cas de test écrits par
`scripts/cas_inr.py` (fmi `p4/b0-base-lisse`, `inr.py` et `utils_cpr.py` identiques à `cb7174b`) :
- cas synthétique 9 × 6 × 5, versionné, à petites tables, avec des niveaux denses et des niveaux hachés ;
- cas aux réglages de P1 sur 115 × 115 × 45 (1,4 Go, hors dépôt, sans donnée de sujet ; `MEDOXIDE_ULF_INR`).

Les tables sont tirées dans [−1, 1] pour que la sortie varie vraiment.

- **Indices de table** : identiques à ceux de PyTorch, entier pour entier, sur tous les niveaux des deux cas.
- **Coordonnées** : identiques bit pour bit. `torch.linspace` calcule chaque valeur en une multiplication-addition
  fusionnée (FMA, un seul arrondi), sur CPU arm64, CPU x86_64 et CUDA (vérifié pour n = 2 à 299). Sans FMA, 3 valeurs
  sur 45 diffèrent d'un ulp, et le test des coordonnées échoue sur le cas P1.
- **`f64` (CPU)** :
  - sorties à 3,6e-15 (synthétique) et 1,1e-15 (P1) ;
  - gradients à 3,3e-14 et 4,6e-12.
- **`f32`** :
  - synthétique : sorties à 8,1e-7 et gradients à 4,0e-6 sur CPU, sous les seuils initiaux (wgpu : 2,1e-6 et 4,4e-6) ;
  - P1, CPU / wgpu (Metal) :
    - B0 à 6,1e-7 / 9,9e-7 (PyTorch `f32` : 1,4e-6) ;
    - image à 5,5e-8 (PyTorch `f32` : 1,6e-3, ses coordonnées `f32` perdant la fraction aux niveaux fins) ;
    - gradients à 9,9e-3 / 1,0e-2 au plus, au niveau de PyTorch `f32` ou en dessous pour chaque paramètre.
- **Amendement du critère `f32`** (2026-11-22, déclaré après le premier dépassement, avant les corrections) : en `f32`,
  chaque sortie et chaque gradient doit être sous le seuil initial **ou** sous deux fois l'écart de PyTorch `f32` au
  float64 sur le même cas (mesuré par le script), le plus grand des deux. Les seuils initiaux (1e-6, 1e-5) sont
  intenables aux réglages de P1 pour deux raisons :
  - le gradient du biais final du champ est une compensation presque complète, parce que le centrage rend B0 presque
    insensible à un décalage uniforme : κ = Σ|termes| / |somme| = 9,5e5, soit κ · u ≈ 6e-2 en `f32` ;
  - PyTorch `f32` lui-même s'écarte de 1,1e-2 sur ce biais, et jusqu'à 11 % sur les gradients de l'image.
- **Trois corrections numériques en route**, chacune mesurée :
  - (a) **sommes à deux niveaux** : moyennes du champ (B0 en `f32` : 8,8e-5 → 6,1e-7) et diffusion des scalaires en deux
    étapes (gradient de l'offset : 1,0e-5 → 2,5e-7). Au retour d'une diffusion, Burn somme le gradient en une seule
    boucle par valeur diffusée, sur CPU comme sur GPU ;
  - (b) **MLP par blocs de 1 024 points** (produit matriciel par lots, points complétés par des points fictifs de poids
    nul) : les gradients des poids et des biais se somment aussi à deux niveaux (gradient des poids de la dernière
    couche du champ : 4,0e-5 → 1,6e-5, PyTorch 1,9e-5) ;
  - (c) **contournement d'un défaut de `burn-autodiff` 0.22.1** : au retour, `float_div_scalar` calcule l'inverse du
    diviseur en `f32`, même pour un tenseur `f64` (gradient limité à environ 1e-8 relatif). On multiplie donc par
    l'inverse.
- **Mutations** :
  - font échouer le test : permutation des nombres premiers du hachage, pas dense transposé, décalage + 0,5 retiré,
    ordre des coins inversé, dénominateur du champ non détaché, `linspace` sans FMA (cas P1) ;
  - équivalente : le masque 32 bits du hachage, puisqu'une table hachée a toujours une taille en puissance de 2 et
    que le modulo ne garde que les bits bas.
- **Mémoire** (cas P1) : l'encodage précalculé de l'image tient environ 0,6 Go en `f32` (indices et poids), comme
  prévu.
- **Plateformes** (cas synthétique, Linux x86_64, RTX) :
  - `f64` sur CPU : 4,6e-15 et 3,6e-14 ;
  - `f32` sur CPU : tenu ;
  - `f32` sur wgpu (Vulkan) et sur CUDA : **un échec strict**, le gradient du biais final du champ, à 1,40e-5 pour une
    limite de 1,20e-5 (2 × PyTorch `f32`, 6,0e-6). Sur ce même cas, le CPU de la RTX est à 1,19e-5 et celui du Mac à
    1,75e-6 : sur cette quantité mal conditionnée (κ ≈ 100 sur 270 points), l'écart `f32` est de l'arrondi qui varie
    d'un matériel à l'autre d'un facteur 8. Noté comme échec, sans second amendement.
- **Décision (2026-11-22)** : l'échec strict est accepté ; on passe au critère 2.

### Changement de conception (2026-11-22) : gradient de l'opérateur par coupure du graphe

La conception prévoyait une opération Burn à retour propre (trait `Backward` de `burn-autodiff`). En Burn 0.22, une
telle opération passe par une extension de backend générée par macro (`backend_extension`), à implémenter pour
chaque backend (`Flex`, `Cube`) et à nouveau pour l'autodiff. On fait plus simple, sans dépendre du backend : on
**coupe le graphe à la sortie des réseaux**.

1. Les sorties des réseaux (u, b0) sont recopiées en feuilles détachées. Les pertes partent de ces feuilles, et les
   sorties de l'opérateur, calculées sur CPU, sont elles aussi des feuilles.
2. Un premier `backward` donne les gradients des pertes par rapport à ces feuilles.
3. Les gradients écrits à la main (ci-dessous) ramènent les gradients des sorties de l'opérateur sur u et b0, et
   s'ajoutent aux gradients directs.
4. Un second `backward`, sur Σ (u, b0) · gradient détaché, les propage dans les réseaux.

C'est le même calcul que l'opération à retour propre. Seule la mise en œuvre change : deux `backward` par itération.
Elle sera validée au critère 3, avec les pertes.

### Résultat du critère 2 (2026-11-22) : gradients de l'opérateur

`ModeleCpr::adjoint_et_pondere` calcule `Aᴴ k` et `Aₜᴴ k` dans la même passe, et `adjoint` reste inchangé (parité
de P4 conservée). Deux fonctions donnent les gradients :
- `gradient_direct` : pour y = A(b0) u, ∂L/∂u = Aᴴ g et ∂L/∂b0 = 2π Im(u · conj(Aₜᴴ g)) ;
- `gradient_adjoint_b0` : pour z = Aᴴ(b0) k, ∂L/∂b0 = −2π Im(conj(g) · Aₜᴴ k).

On y note g = ∂L/∂Re + i ∂L/∂Im (la convention de PyTorch). Références écrites par `scripts/cas_cpr.py gradients`,
avec l'autograd de PyTorch sur les fonctions de fmi : pertes L_y = Σ Re(conj(w_y) · A(b0) x) et
L_z = Σ Re(conj(w_z) · Aᴴ(b0) k), à poids aléatoires.

| Cas | `f64` contre PyTorch | `f32` contre PyTorch | Différences finies (`f64`) |
|---|---|---|---|
| Synthétique 9 × 6 × 5 (versionné) | 8,3e-16 – 9,4e-16 | 4,8e-7 – 6,0e-7 | ≤ 8,4e-9 |
| Six plans de P1 (`MEDOXIDE_ULF_P1_GRAD`) | 7,3e-16 – 8,7e-16 | 3,0e-7 – 4,2e-7 | ≤ 1,7e-8 |

Tous les seuils sont tenus : 1e-10 / 1e-5 sur le synthétique, 1e-8 / 1e-4 sur P1, 1e-6 pour les différences finies.
Quatre mutations font échouer les tests du cas synthétique, PyTorch comme différences finies :
- signe du facteur 2iπ dans chacun des deux gradients ;
- pondération par le temps oubliée ;
- conjugué déplacé.

### Résultat du critère 3 (2026-11-22) : pertes et coupure du graphe

Module `pertes` :
- `Donnees` prépare une fois, par paire reg / inv, le facteur `echelle`, les k-space normalisés, les magnitudes
  observées |F⁻¹k|, le masque de support (calculé en `f64`) et les matrices du flou de la LNCC ;
- `evaluer` donne les cinq termes non pondérés et la coupure ;
- `Coupure::gradients` ramène sur u et b0 les gradients des feuilles placées à la sortie du modèle.

La LNCC passe par un flou séparable écrit en produits matriciels (bords nuls exacts), une variance non biaisée et les
sommes à deux niveaux du critère 1. F⁻¹ et F sont le modèle sans champ (`Aᴴ(0)`, `A(0)`). Références :
`scripts/cas_pertes.py`, avec l'autograd de PyTorch en float64 sur `joint_losses` réglé comme `estimate_joint`, plus
`bending_penalty` et la pénalité hors support :
- cas synthétique 32 × 24 × 16, versionné (objet simulé par le modèle direct, avec bruit) ;
- sorties de l'étape 1 de P1 sur les six plans (`MEDOXIDE_ULF_P1_PERTES`, hors dépôt).

- **Masque de support** : identique voxel pour voxel. **Facteur d'échelle** : à 1e-12.
- **`f64`** :
  - valeurs à 6,5e-15 au plus ;
  - gradients à 5,8e-13 au plus, à travers la coupure.
- **`f32`** :
  - valeurs à 1,1e-6 au plus, gradients de la fidélité, du terme B0, du lissage et du support sous 1e-4 ;
  - le gradient du terme image par rapport à u est à 8,1e-5 – 3,4e-4. PyTorch `f32` fait 9,5e-5 – 2,6e-4 sur le même
    calcul : il dépasse lui aussi le seuil de 1e-4 sur cinq plans sur six, et Rust reste à 1,4 fois PyTorch au plus.
    C'est le conditionnement de la LNCC : la variance locale y est calculée comme E[a²] − E[a]², sujette aux pertes de
    chiffres en `f32`, et la formule est celle de la référence.
- **Amendement du critère `f32`** (2026-11-22, déclaré après le premier dépassement, avant la mesure des autres plans) :
  même règle qu'au critère 1. En `f32`, chaque valeur et chaque gradient doit être sous le seuil initial ou sous deux
  fois l'écart de PyTorch `f32` au float64 sur le même cas (mesuré par le script). Tenu sur les six plans et sur le cas
  synthétique.
- **Mutations** :
  - font échouer le test : images corrigées non détachées dans le terme image, signe de la contribution de inv au
    gradient de b0, F⁻¹ au lieu de F au retour de la fidélité, dilatation du masque permutée, lissage sans division
    par h² ;
  - survit : variance biaisée dans le plancher de la LNCC. Le plancher (1e-12 · var · var) n'agit que si la variance
    locale tombe à ce niveau, et n − 1 au lieu de n le change de 1e-4 en relatif : la mutation est presque
    équivalente sur ces données.
- Le second `backward` de la coupure (propagation dans les réseaux) sera exercé au critère 4.

### Changement de conception : Adam écrit dans le module (2026-11-22)

L'Adam de Burn 0.22.1 garde β₁, β₂ et ε en `f32`, corrections de biais comprises : 1 − 0,9f32 diffère de 0,1 de
2,4e-7 en relatif, et le paramètre après un pas s'écarte d'autant de PyTorch, même en `f64`. Le module `jointe` reprend
donc `torch.optim.Adam` (`_single_tensor_adam` : `lerp` du premier moment, `addcmul` du second, ε ajouté à
√v / √(1 − β₂ᵗ)) avec des scalaires `f64`. Le lr est donné à chaque pas, ce qui couvre les groupes (réseaux à 1e-3,
scalaires du champ à 1e-2) et la décroissance cosinus, sans deux optimiseurs.

### Résultat du critère 4 (2026-11-22) : pas d'optimisation

Module `jointe` : `Adam`, `pas_prefit_champ`, `pas_prefit_image`, `pas_joint` (les deux `backward` de la coupure),
`estimer` (méthode complète, pas encore exercée de bout en bout). Références : `scripts/cas_jointe.py`, qui reprend
`estimate_joint` en float64 sur CPU avec les poids initiaux de fmi (graine 0) :
- 2 pas de démarrage à chaud pour le champ (cible b0_init), puis 2 pour l'image (cible `averaged_corrected`) ;
- depuis les mêmes poids initiaux, le démarrage complet (300 pas par réseau), puis 2 pas joints ;
- deux pas plutôt qu'un, pour exercer les corrections de biais d'Adam et la décroissance cosinus au-delà du premier.

Cas : synthétique 32 × 24 × 16, versionné (réseaux à petites tables, comme au critère 1) ; six plans de P1 aux
réglages de P1 (`MEDOXIDE_ULF_P1_JOINTE`, 600 Mo par plan, hors dépôt puisqu'ils contiennent les k-space des
sujets).

**Point de départ des pas joints.** Ils partaient d'abord de l'état après 2 pas de démarrage. Le test a échoué sur le
cas synthétique : terme image à 8,9e-9 de PyTorch avant tout pas, image à 5,3e-9 après le premier pas. Cause : à cet
état, |u| vaut 0,202 à 1,5e-5 près (écart-type relatif). La variance locale de la LNCC, E[a²] − E[a]², y perd une
dizaine de chiffres ; PyTorch lui-même bouge de 3 à 5e-10 quand |u| est recalculé par √(re² + im²) au lieu de `abs`.
Cet état n'arrive jamais dans la méthode, où la boucle jointe part toujours du démarrage complet. Les pas joints partent
donc des poids exportés par PyTorch après le démarrage complet, ce que permet la lettre du critère (« partant des
poids exportés de PyTorch ») ; le seuil est inchangé.

**Démarrage du champ, amendement du 2026-11-22** (déclaré après l'échec de `sub000_yz`, avant la mesure des trois
plans de subB). À l'initialisation de fmi, la sortie du réseau du champ est presque constante (−0,029 à 2,7e-6 près
sur `sub000_yz`) ; la forme du champ est cette sortie centrée puis ramenée à une moyenne quadratique de 1, et le
centrage perd des chiffres. PyTorch ne se reproduit pas lui-même à 1e-10 : entre ses calculs à un thread et à huit
threads (seul l'ordre des sommes change), les paramètres du champ après les deux pas diffèrent jusqu'à 6,1e-10 sur ce
plan. Ce point de départ est celui de la méthode et ne peut pas être déplacé. Règle, la même qu'aux critères 1 et 3 :
sur les deux démarrages, un paramètre passe s'il est sous 1e-10 ou sous deux fois cet écart de PyTorch à lui-même,
mesuré paramètre par paramètre par le script (`cas_jointe.py plancher`). Les pas joints gardent le seuil de 1e-10.

- **Cas synthétique** :
  - démarrage : champ à 8,2e-13, image à 1,3e-16 ; cible de l'image à 6,0e-16 ;
  - pas joints : termes de la perte à 1,6e-15 au plus, paramètres du champ et de l'image à 2,0e-15 au plus (5,3e-14
    rapporté au déplacement du pas).
- **Six plans de P1** :
  - cible du démarrage de l'image à 6,2e-16 au plus, image après son démarrage à 1,2e-14 au plus ;
  - pas joints : termes de la perte sous 1e-10 partout (de 1e-16 à 1,4e-12), paramètres à 2,1e-11 au plus (champ) et
    1,0e-13 au plus (image) ;
  - champ après son démarrage : 2,4e-11, 2,6e-11, 7,0e-11 et 3,2e-11 sur quatre plans, sous 1e-10 ; 3,4e-10 sur
    `subB_xy`, sous sa limite amendée (plancher de PyTorch 2,3e-10) ;
  - **manqué sur `sub000_yz`** : le champ est à 7,5e-10 (PyTorch contre lui-même : 6,1e-10 au plus), mais deux
    paramètres dépassent leur limite amendée, les biais des couches 0 et 1 du réseau du champ : 2,2e-10 et 2,1e-10,
    pour des planchers de 7,3e-11 et 3,3e-11 (limites 1,5e-10 et 1,0e-10). Le plancher est mesuré sur une seule
    perturbation (un thread contre huit) et sous-estime donc la dispersion paramètre par paramètre ; Rust somme dans
    un autre ordre encore (sommes à deux niveaux). Écart accepté par François le 2026-11-22 ; le test le tolère pour ces
    deux paramètres seulement, plafonné à 3e-10.
- **Mutations**, toutes détectées sur le cas synthétique :
  - ε = 1e-5 (défaut de Burn), β₁ et β₂ en `f32` (2,6e-8), sans correction de biais du premier moment ;
  - lr des scalaires égal à celui des réseaux, décroissance cosinus décalée d'un pas ;
  - pénalité des scalaires absente du second `backward`, gradient direct de b0 oublié dans la coupure, poids du
    lissage 1e-2 au lieu de 1e-4.
- Durées sur le Mac (CPU, `f64`) : 30 à 60 s par plan pour le test Rust ; 29 min par plan pour le script PyTorch, dont
  l'essentiel est le démarrage complet (600 pas).

### Résultat du critère 5 (2026-11-22) : bout en bout, `f32` sur GPU — non tenu tel qu'écrit, tenu amendé

Exemple `jointe_p1` (méthode complète : démarrage à chaud de 300 pas par réseau, 200 pas joints ; modèle CPR sur CPU en
`f32`, réseaux et pertes sur GPU en `f32`) ; comparaison par `scripts/compare_jointe_p1.py` aux sorties de
`b0_bases_lisses.py` (graines 0, 1, 2 en float64 et calcul float32 de PyTorch, sur la RTX). Les métriques sont recalculées
avec le code de l'étude ; contrôles : la LNCC du calcul float32 de PyTorch est retrouvée à 1e-16, et σ (tiré de ce
calcul) redonne l'écart aux données de la sortie de P1 à 4e-9.

**Correction préalable.** Les premiers essais duraient des heures : au retour, burn-cubecl 0.22.1 somme le gradient de
`select` avec un fil par colonne de la table, qui parcourt les 4,7 millions d'indices du niveau (38 s par passe pour
l'image sur Metal, 12 s par pas du champ sur CUDA). La lecture des tables passe désormais par `gather`, dont le retour
est une addition atomique par valeur : 0,12 s. Écarts des critères 1 et 4 inchangés.

**Critère tel qu'écrit (une exécution, initialisation de Burn, graine 0, CUDA)** : tenu sur deux plans sur six.

| plan | B0 à la graine 0 (seuil) | LNCC (enveloppe) | écart aux données (enveloppe) |
|---|---|---|---|
| sub000 xy | 3,56 Hz (2,71) ✗ | 0,8276 (0,8277–0,8281) ✗ | 1,2905 (1,2832–1,2893) ✗ |
| sub000 yz | 3,47 Hz (2,55) ✗ | 0,7946 (0,7947–0,7948) ✗ | 2,1357 ✓ |
| sub000 zx | 2,77 Hz (3,11) ✓ | 0,8137 ✓ | 1,5765 (1,5810–1,5876) ✗ |
| subB xy | 3,34 Hz (3,10) ✗ | 0,6253 ✓ | 2,6204 (2,6463–2,6604) ✗ |
| subB yz | 3,65 Hz (8,62) ✓ | 0,6498 ✓ | 2,3803 ✓ |
| subB zx | 3,91 Hz (6,08) ✓ | 0,6419 ✓ | 2,4237 ✓ |

Les sorties d'enveloppe vont dans les deux sens (sur sub000 zx et subB xy, Rust colle mieux aux données que les trois
graines). Ce que montrent les contrôles :
- **Mêmes poids initiaux que fmi** (graine 0, option `--poids`), CUDA : B0 à 1,2–3,4 Hz de la graine 0, sous le seuil
  sur les six plans ; LNCC hors enveloppe de 1e-4 au plus sur trois plans, écart aux données de 0,08 % sur un. Le
  portage reproduit la méthode : l'écart du tableau vient de l'initialisation, qui se comporte comme une autre graine.
  (B0 plus loin de la graine 0 que le calcul float32 de PyTorch sur certains plans : 2,07 Hz contre 0,17 sur sub000 zx ;
  800 pas d'Adam amplifient les différences d'arrondi et l'ordre non déterministe des additions atomiques.)
- **Graines de Burn 0, 1, 2** (CUDA, Metal, Metal) : écart de B0 entre deux graines de Rust 1,9–8,9 Hz, contre 1,8–8,6 Hz
  entre graines de PyTorch ; moyenne des trois B0 de Rust à 1,3–2,3 Hz de celle de PyTorch. LNCC moyenne à 1,7 écart-type
  au plus de celle de PyTorch ; écart aux données moyen à moins d'un écart-type, sauf sub000 xy (+0,5 %, +3,2 écarts-types,
  une comparaison sur douze avec trois graines de chaque côté).
- Une quatrième graine sort de l'étendue de trois graines une fois sur deux : le critère, écrit sur une seule exécution
  contre l'enveloppe de trois graines, ne pouvait pas distinguer un portage fidèle du bruit d'initialisation.

**Amendement du critère 5** (décidé par François le 2026-11-22, après la mesure ; motif : le critère d'origine compare
une seule exécution à l'étendue de trois graines et ne distingue pas un portage fidèle du bruit d'initialisation). Le
critère devient :
1. avec les poids initiaux de fmi (graine 0), B0 à moins du plus grand écart entre graines de la référence `f64`, sur les
   six plans (fidélité du portage, à initialisation égale) ;
2. avec l'initialisation de Burn, sur trois graines : écart de B0 entre graines de Rust du même ordre que celui de
   PyTorch, et moyennes (B0, LNCC, écart aux données) compatibles avec celles des graines de PyTorch, compte tenu du
   bruit des graines (absence d'écart systématique).

**Tenu** avec les mesures ci-dessus : (1) B0 à 1,2–3,4 Hz pour des seuils de 2,5–8,6 Hz ; (2) écarts entre graines
1,9–8,9 Hz contre 1,8–8,6 Hz, moyennes de B0 à 1,3–2,3 Hz, LNCC et écart aux données à moins de 2 écarts-types sauf
l'écart aux données de sub000 xy (+0,5 %, 3,2 écarts-types sur trois graines), noté. Les LNCC hors enveloppe de 1e-4 au
plus restent notées.

Recalcul du point 2 : `scripts/compare_jointe_p1.py --dispersion _cuda,_wgpu_g1,_wgpu_g2` (différence des moyennes
rapportée à √(s²_Rust/3 + s²_PyTorch/3), jugée à moins de 2 écarts-types).

### Résultat du critère 6 (2026-11-22) : durées

Plan sub000 xy (subB yz pour la seconde mesure CUDA), méthode complète en `f32` (`jointe_p1`, durées par phase dans
le fichier de sortie), dispositif libre de tout autre calcul. Les mesures du critère 5 sur la RTX ne comptent pas : un
reste d'un calcul arrêté (version à `select`) occupait le GPU pendant ce temps (`suivi --arrete` ferme la session sans
tuer le processus).

| dispositif | total | démarrage champ + image | boucle jointe (200 pas) | dont opérateur CPR* |
|---|---|---|---|---|
| RTX, CUDA | 240 s, 245 s | 16 + 26 s | 193 s, 198 s | 170 s, 175 s |
| Mac, Metal | 283 s | 49 + 70 s | 161 s | 103 s |
| Mac, CPU seul | 1 295 s | 229 + 467 s | 596 s | 70 s |
| RTX, CPU seul | 4 189 s | 871 + 1 539 s | 1 771 s | 182 s |
| référence : PyTorch `f32`, RTX | 208 s | | | |

\* Durée de `evaluer` et `Coupure::gradients` : modèle CPR sur CPU et transferts, mais aussi, sur GPU, l'attente des
calculs du réseau encore en file au moment du premier transfert ; c'est donc une borne haute de la part de l'opérateur
(sur CPU seul, où rien n'est en file : 70 s sur le Mac, 0,35 s par pas ; 182 s sur la RTX, 0,91 s par pas).

Lecture :
- Sur la RTX, Rust est 15 % plus lent que PyTorch ; la boucle jointe y fait 0,97 s par pas, dont 0,85 s comptés dans
  l'opérateur, qui coûte bien cela sur son CPU (0,91 s par pas en CPU seul) : le CPU x86_64 de la RTX fait les FFT
  2,6 fois plus lentement que celui du Mac, et l'estimation de la conception (0,2–0,3 s par pas) valait pour le Mac. Le démarrage à chaud (sans opérateur) est rapide (42 s). Le gain viendra de l'opérateur : FFT sur GPU
  (la voie écartée en conception) ou recouvrement du calcul CPU et GPU.
- Le Mac (Metal) est plus lent que la RTX sur les réseaux (119 s de démarrage contre 42 s), plus rapide sur l'opérateur.
- Sur CPU seul, les réseaux dominent (backend CPU de Burn) : facteur 5 sur le Mac, 17 sur la RTX, où il n'occupe
  qu'environ deux cœurs sur douze.

## P4 ter : opérateur CPR sur le dispositif (2026-11-22)

**Constat** (critère 6) : sur la RTX, le modèle CPR sur CPU fait 0,85–0,91 s des 0,97 s d'un pas joint. Mesure par
passe (`chrono_cpr`, P1, `f32`) : RTX 36–82 ms, Mac 14–41 ms, dix passes par pas. Les `sin_cos` n'en font qu'une petite
part (direct avec champ 49 ms, sans champ 36 ms sur la RTX) : le coût est la somme le long de la lecture, en N₀² · N₁N₂
(68 millions de produits complexes par passe), qu'une optimisation du CPU ne réduirait que d'un facteur 2 ou 3.

**Conception.** Un second opérateur, `OperateurCpr`, fait les mêmes calculs en tenseurs Burn sur le dispositif des
réseaux (complexes en paires réel / imaginaire) :
- somme le long de la lecture : phases exp(∓2iπ b0 tᵢ) et produits par cᵢ(x₀) en tenseurs [échantillons, N₀, N₁N₂],
  par paquets d'échantillons (mémoire bornée), réduits par `sum_dim` ;
- FFT 2D centrée des coupes écrite comme deux produits matriciels par les matrices de la DFT centrée normalisée
  (115 × 115 et 45 × 45 : quelques dizaines de millions d'opérations, négligeable) ;
- passes sans champ (F et F⁻¹ de la fidélité) : F₀ aussi en produit matriciel, sans phases ;
- gradients : les formules écrites du critère 2 (pas d'autodiff à travers l'opérateur, la coupure du graphe reste) ;
- `Donnees`, `evaluer` et `Coupure` passent sur cet opérateur ; u, b0 et les gradients restent sur le dispositif
  (plus de transferts). `ModeleCpr` (CPU) reste la référence validée contre fmi.

**Critères (écrits avant le code)** :
1. `OperateurCpr` contre `ModeleCpr` (direct, adjoint, adjoint pondéré, deux gradients ; avec et sans champ ; grilles
   paires et impaires et taille P1) : ≤ 1e-12 en `f64` (CPU), ≤ 1e-5 en `f32` sur CPU et sur GPU (wgpu ; CUDA sur la
   RTX).
2. Les tests des critères 2, 3 et 4 (`f64`, mêmes seuils, plans de P1 compris) passent avec le nouvel opérateur.
3. Critère 5 amendé refait avec le nouvel opérateur, poids initiaux de fmi : B0 sous le seuil des graines sur les six
   plans.
4. Durées rapportées (RTX CUDA, Mac Metal) ; objectif : opérateur ≤ 0,1 s par pas sur la RTX, plan complet sous les
   208 s de PyTorch `f32`.

### Résultats de P4 ter (2026-11-22)

1. **`OperateurCpr` contre `ModeleCpr`** (`tests/operateur.rs`, neuf quantités, grilles 7 × 6 × 5, 8 × 5 × 4, 16 × 12 × 9
   et 115 × 115 × 45) : ≤ 8,8e-16 en `f64` ; ≤ 4,3e-7 en `f32` sur CPU, Metal et CUDA. Tenu.
2. **Critères 2 à 4** avec le nouvel opérateur : tests passés, plans de P1 compris ; écarts du critère 4 identiques à
   ceux de l'opérateur CPU au chiffre près. Le test des pertes sur P1 demande 6 à 8 Go en `f64` sur CPU : le lancer
   avec `--test-threads 1`. Tenu.
3. **Critère 5 amendé, poids de fmi, CUDA** : B0 à 1,7 / 2,4 / 2,1 / 1,1 / 3,3 / 3,8 Hz de la graine 0, sous les seuils
   des six plans ; LNCC hors enveloppe de 1e-4 au plus sur deux plans et écart aux données dans l'enveloppe partout,
   comme avec l'opérateur CPU. Tenu.
4. **Durées** :
   - RTX, CUDA : **107–108 s par plan** (six plans), contre 240–245 s avec l'opérateur CPU et 208 s pour PyTorch
     `f32` ; démarrage à chaud 42 s, boucle jointe 61 s (0,30 s par pas, contre 0,97 s). Objectif « plan sous 208 s »
     tenu.
   - Part de l'opérateur : 13,6 s sur 200 pas (0,07 s par pas) d'après `jointe_p1`, mais sur GPU les opérations sont
     asynchrones et la mesure ne compte que ce qui s'exécute avant la première lecture ; borne haute tirée du pas
     joint moins un pas de démarrage des deux réseaux : environ 0,16 s par pas. L'objectif ≤ 0,1 s par pas n'est donc
     pas établi.
   - Mac, Metal : pas de mesure valable (Mac chargé par d'autres travaux pendant l'essai : 623 s, démarrage à chaud
     compris, deux fois plus lent qu'à vide). À refaire sur un Mac libre.

## P5 : méthode B, champ INR seul (conception, 2026-11-23)

### Ce qu'on porte

`compare_methods.estimate_inr` (référence `cb7174b`), qui fournit le `b0_init` de l'estimation jointe. Dans P1, il
est appelé par `denoise_joint.run_pipeline` **hors** des surcharges de `b0_sensitivity` : le champ garde donc
`B0_INR_CONFIG` par défaut.

- **Champ** : `INRField` comme en P4 bis, mais avec une résolution de 2 → **16** (facteur (16/2)^(1/7)), et non 32.
  Mêmes bornes `b0_bounds_hz`, même forme (tanh, centrage, RMS 1, `offset + amplitude · forme`).
- **Perte** : −LNCC(|Aᴴ(+b0)k_reg|, |Aᴴ(−b0)k_inv|) (fenêtre de 4 mm, c'est le terme `b0` de P4 bis)
  \+ **1e-2** · lissage + 1e-5 · (s² + o²). Pas d'image, pas de fidélité, pas de démarrage à chaud.
- **Optimisation** : 400 itérations d'Adam (β = 0,9 / 0,999, ε = 1e-8), lr 1e-3 (réseau) et 1e-2 (s, o), décroissance
  cosinus sur 400 itérations jusqu'à 1e-2 · lr.
- **Graine** : `INRField` fait `torch.manual_seed(0)` dans son constructeur ; le `b0_warm_start` de P1 est donc la
  graine 0, à condition que le cache de P1 date bien de `cb7174b` (vérifié par le contrôle du critère 3).

### Conception

Presque tout existe déjà ; il reste :
- `ConfigGrille::champ_b()` (16 au lieu de 32) ;
- dans `pertes`, une évaluation réduite au terme `b0`, au lissage et aux scalaires : deux passes `Aᴴ` (et `Aₜᴴ` pour le
  gradient) par itération, sans `A` ni l'image, sur l'`OperateurCpr` de P4 ter ;
- dans `jointe` (ou un module `methode_b`), la boucle de 400 pas, avec l'Adam et la décroissance cosinus déjà écrits ;
- l'exemple `methode_b_p1` (même interface que `jointe_p1`), et une option de `jointe_p1` qui prend le `b0_init` dans
  une sortie de `methode_b_p1` au lieu de P1 : la chaîne B → jointe tourne alors entièrement en Rust ;
- côté Python, `scripts/cas_jointe.py` gagne un mode `methode_b` (états du réseau du champ avant et après un pas, à
  partir des poids de fmi) et un mode `graines_b` (méthode B de PyTorch, graines 0, 1, 2 en `f64` et graine 0 en
  `f32`, sur les six plans, à lancer sur la RTX ; le `f32` reprend la mise en simple précision de
  `b0_bases_lisses.py --float32`).

### Critères (écrits avant le code)

1. **Grille du champ de la méthode B** (cas synthétique et plans de P1) : indices de table identiques à PyTorch, entier
   pour entier ; sortie du champ à ≤ 1e-12 (`f64`) / 1e-6 (`f32`) ; gradient d'une fonctionnelle linéaire aléatoire à
   ≤ 1e-10 / 1e-5.
2. **Perte et un pas** (plans de P1, `f64`, poids de fmi) :
   - perte de la méthode B à ≤ 1e-10 et son gradient par rapport à b0 à ≤ 1e-8 ;
   - paramètres après un pas d'Adam à ≤ 1e-10 de PyTorch, avec le même plancher par paramètre qu'en P4 bis (écart
     entre deux exécutions de PyTorch à nombres de fils différents) s'il est plus haut.
3. **Bout en bout, `f32` sur GPU, initialisation de Burn, graines 0, 1, 2 de Rust**, sur les six plans :
   - B0 de la graine 0 de Rust à moins du plus grand écart entre les graines 0, 1, 2 de PyTorch (RMS dans l'objet) de
     la graine 0 de PyTorch en `f64` ;
   - LNCC de la paire corrigée (critère d'évaluation de `pair_criteria`) dans l'enveloppe des graines 0, 1, 2 en
     `f64` et du calcul `f32` de PyTorch ;
   - dispersion : écarts entre graines de Rust du même ordre que ceux de PyTorch (au plus le double du plus grand), et
     écart entre les moyennes des graines de Rust et de PyTorch sous le plus grand écart entre deux graines de
     PyTorch (leçon du critère 5 de P4 bis : une seule graine ne distingue pas un biais du bruit) ;
   - contrôle : la graine 0 de PyTorch en `f64` redonne le `b0_warm_start` de P1 à la précision `f32` de son stockage
     (sinon le cache de P1 ne date pas de `cb7174b`, et on le dit).
4. **Chaîne B → jointe en Rust**, `f32` sur la RTX : la jointe partant du B0 de la méthode B de Rust (graine 0) donne
   un B0 sous le seuil des graines de la jointe (critère 5 amendé de P4 bis) et une LNCC et un écart aux données dans
   leur enveloppe. Le seuil est celui de graines à `b0_init` fixé : un dépassement ne serait donc pas forcément un
   défaut, mais il serait rapporté et discuté avant d'aller plus loin.
5. **Durées** rapportées, sans critère : méthode B et chaîne complète par plan sur la RTX, le Mac (Metal, machine
   libre) et le CPU ; référence : la méthode B de PyTorch `f32` sur la RTX, mesurée par `graines_b`.

Ordre : 1 → 2 → 3 → 4 → 5, avec les mutations qui font échouer chaque test notées. La chaîne qui va du fichier
ISMRMRD (P3) aux entrées (fenêtre de Tukey autour de l'écho, normalisation) reste à part et vient après.

### Résultat du critère 1 de P5 (2026-11-23) : grille du champ de la méthode B

`ConfigGrille::champ_b()` (facteur 8^(1/7)), `scripts/cas_inr.py p1_b` (champ seul, 115 × 115 × 45, poids tirés comme
en P4 bis), test `inr_comme_pytorch_methode_b` (`MEDOXIDE_ULF_INR_B`) : configuration du fichier égale à `champ_b()`,
géométrie des niveaux bit pour bit, indices identiques entier pour entier ; sorties ≤ 4,5e-15 et gradients ≤ 6,3e-13 en
`f64` ; en `f32` (CPU et Metal) sorties ≤ 1,4e-6 et gradients ≤ 1,7e-4, sauf le biais de la dernière couche (6,9e-2 :
la forme est centrée, ce gradient est une somme qui s'annule ; PyTorch `f32` s'écarte de 7,1e-2 sur le même cas, il
passe par l'amendement du 2026-11-22). Tenu.

### Résultat du critère 2 de P5 (2026-11-23) : non tenu tel qu'écrit sur deux plans, amendement proposé

`scripts/cas_jointe.py methode_b` (cas synthétique versionné et six plans de P1), test `tests/methode_b.rs`
(`MEDOXIDE_ULF_P1_B`) :
- terme b0 et lissage à l'état initial ≤ 1,1e-14 et 1,0e-13 ; gradient par rapport à b0 ≤ 1,6e-11 ; perte avant
  chaque pas ≤ 9,2e-14 : **tenu** partout ;
- paramètres après un et deux pas : ≤ 5e-11 sur quatre plans et sur le cas synthétique, **hors seuil sur `sub000_yz`**
  (jusqu'à 2,0e-10) **et `subB_yz`** (jusqu'à 4,1e-8 au second pas). Les planchers mesurés entre un et plusieurs
  threads de PyTorch sont ≤ 1e-11 et n'en rendent pas compte.

**Cause.** À l'initialisation de fmi, la sortie du réseau du champ est presque constante (écart-type 2e-6 pour une
moyenne de 0,12 après `tanh`) ; le centrage de `INRField.b0` amplifie environ 1e5 fois l'arrondi de chaque valeur. La
moyenne elle-même est exacte (identique à `math.fsum`) : ce sont les sorties du MLP, qui diffèrent d'un ulp entre Rust
et PyTorch (ordre des produits, `tanh`), qui donnent le b0 initial à 1,5e-11 sur les six plans. Les premiers pas d'Adam
amplifient ensuite les composantes du gradient de l'ordre de ε.

**Mesure** (`cas_jointe.py sensibilite_b`) : PyTorch contre lui-même, la sortie du réseau étant multipliée par
1 + 4 r · 2⁻⁵³ (r = ±1) — b0 initial écarté de 2,7e-11, un peu plus que Rust. Écart des paramètres après les pas :
7,6e-10 sur `sub000_yz`, 9,2e-8 sur `subB_yz`, ≤ 8,8e-11 ailleurs. Les mêmes deux plans sortent, dans le même ordre de
grandeur. Sur `subB_yz`, l'écart de Rust vaut **0,44 fois** cette sensibilité sur chacun des dix paramètres hors seuil
(même direction, amplitude proportionnelle) ; sur `sub000_yz`, 0,26 fois pour la table du niveau 7 et 1,8 fois pour le
biais de la couche 1 (sensibilité d'un seul tirage).

**Amendement proposé** (à décider) : un paramètre passe aussi s'il reste sous deux fois la sensibilité de PyTorch à
4 ulp sur la sortie du réseau (`sensibilite_pytorch/…`), en plus du plancher des threads ; le terme, le gradient et la
perte avant chaque pas gardent leurs seuils. Avec cette règle, les six plans passent (pire rapport : 0,89 du seuil
amendé).

**Décision (2026-11-23, François) : amendement adopté.** `tests/methode_b.rs` prend pour limite de chaque paramètre le
plus grand de 1e-10, deux fois le plancher des threads et deux fois la sensibilité à 4 ulp. Les six plans de P1 et le
cas synthétique passent. Mutation : le signe de la contribution de inv dans `CoupureB0::gradient` (− → +) fait échouer
le cas synthétique (gradient à 1,4, paramètres jusqu'à 3e-4). **Critère 2 tenu, amendé.**

### Résultat du critère 3 de P5 (2026-11-23) : non tenu

Calculs sur la RTX : graines de PyTorch (`scripts/graines_b.py`, `1123-065430-medoxide-graines-b`), méthode B de Rust
`f32` CUDA, graines 0, 1, 2, et chaîne B → jointe (`1123-084228-medoxide-b-rust`) ; comparaison
`scripts/compare_b_p1.py`.

| plan | B0 Rust − PyTorch (seuil) | LNCC Rust [enveloppe PyTorch] | paires Rust / PyTorch (Hz) | moyennes | contrôle P1 |
|---|---|---|---|---|---|
| sub000_xy | 11,1 (12,3) ok | 0,8309 [0,8303 ; 0,8308] hors | 11–16 / 8–12 | 5,1 ok | 2,6 Hz (5e-2) hors |
| sub000_yz | 96,5 (97,0) ok | 0,7797 [0,7784 ; 0,7981] ok | 16–97 / 14–97 | 5,3 ok | 2,6 Hz (6e-2) hors |
| sub000_zx | 16,3 (12,4) hors | 0,8202 [0,8186 ; 0,8196] hors | 11–14 / 9–12 | 6,4 ok | 0,13 Hz (4e-3) hors |
| subB_xy | 8,5 (8,0) hors | 0,6225 [0,6223 ; 0,6226] ok | 4–5 / 6–8 | 4,6 ok | 0,01 Hz (8e-4) hors |
| subB_yz | 38,4 (20,0) hors | 0,6395 [0,6350 ; 0,6360] hors | 19–21 / 9–20 | 27,8 hors | 1,1 Hz (3e-2) hors |
| subB_zx | 9,9 (8,0) hors | 0,6256 [0,6232 ; 0,6248] hors | 9–11 / 7–8 | 6,0 ok | 0,17 Hz (4e-2) hors |

Contrôle P1 : écart relatif maximal de la graine 0 de PyTorch au `b0_warm_start` de P1 (seuil 1e-6).

**Lecture.**
- Le paysage est multimodal : d'une graine à l'autre, PyTorch s'écarte de 7 à 97 Hz (deux bassins sur `sub000_yz`),
  alors que PyTorch `f32` reste à 0,2–3,6 Hz de PyTorch `f64` à la même graine. Trois graines par côté estiment mal
  cette dispersion, et le seuil « plus grand écart entre trois graines » est bruité.
- La LNCC de Rust n'est jamais sous l'enveloppe ; quand elle en sort, c'est vers le haut (jusqu'à +0,0035). Le terme
  b0 final est dans la plage de PyTorch, ou meilleur (`subB_yz` : −0,3416 pour Rust, de −0,3393 à −0,3398 pour PyTorch).
  Ce n'est pas le signe d'un défaut grossier, mais trois graines ne distinguent pas un écart systématique du hasard du
  tirage initial (Rust tire ses poids avec Burn : mêmes lois que fmi, autres nombres).
- Contrôle : la graine 0 de PyTorch sur la RTX ne redonne pas le `b0_warm_start` de P1 à 1e-6. Les écarts (0,01–2,6 Hz
  RMS) sont de l'ordre de PyTorch `f32` contre `f64`, ce qui évoque une autre machine ou un autre ordre des calculs
  plutôt qu'un autre code. Le seuil 1e-6 supposait un calcul reproductible d'une machine à l'autre ; il ne l'est pas.
- Durées sur la RTX : 48 s par plan pour la méthode B de Rust `f32`, contre 77 s pour PyTorch `f32` et 330 s pour
  PyTorch `f64` (avec recalcul au retour).

**Critère 3 non tenu** (B0 sur 4 plans, LNCC sur 4, moyennes sur 1, contrôle sur 6). Suite à décider par François.

**Décision (2026-11-23, François) : critère 3 amendé, « même initialisation + graines ».** Écrit avant les calculs
qui le jugent (seul le contrôle P1 est fixé après avoir vu ses valeurs, ci-dessus) :

- **3a. Même initialisation** (six plans) : `methode_b_p1 --poids <cas>` part des poids de la graine 0 de fmi
  (`etat_0/champ` des fichiers de `cas_jointe.py methode_b`, ramenés en `f32`, comme le fait `graines_b` pour PyTorch
  `f32`) et fait les 400 pas en `f32` sur la RTX. B0 à ≤ 2 × RMS(PyTorch `f32` − PyTorch `f64`, graine 0) de PyTorch
  `f64` graine 0 (RMS dans l'objet). C'est la partie qui juge l'implémentation : à poids initiaux égaux, Rust `f32`
  doit s'écarter de PyTorch `f64` comme PyTorch `f32` le fait.
- **3b. Graines** (six plans, `f32` sur la RTX, initialisation propre à chaque côté) : graines 0 … 9 de Rust (Burn) et
  graines 0 … 9 de PyTorch `f32`. Avec `m` la médiane des 45 RMS entre deux graines de PyTorch :
  - médiane des LNCC de Rust dans [min, max] des LNCC de PyTorch ;
  - médiane des 45 RMS entre deux graines de Rust dans [m / 2, 2 m] ;
  - RMS entre le B0 moyen de Rust et celui de PyTorch ≤ m (pour des tirages de même loi, il vaut environ m / √10).
- **3c. Contrôle P1** : RMS(PyTorch `f64` graine 0 − `b0_warm_start` de P1) ≤ 2 × RMS(PyTorch `f32` − PyTorch `f64`,
  graine 0) : le cache de P1 vient du même code, à l'ordre des calculs près. Seuil fixé après les valeurs ci-dessus
  (rapports 0,06 à 0,88) ; il est donc tenu, et ne sert qu'à le consigner.

### Résultat du critère 3 amendé de P5 (2026-11-23) : 3b et 3c tenus, 3a non tenu

Calcul `1123-092624-medoxide-b-crit3` (RTX) ; `scripts/compare_b3_p1.py`.

| plan | 3a : Rust même init − PyTorch `f64` (seuil) | LNCC 3a / PyTorch `f64` | 3b : médianes des paires Rust / PyTorch | 3b : moyennes (≤ m) | 3c (seuil) |
|---|---|---|---|---|---|
| sub000_xy | 6,09 (5,96) hors | 0,8309 / 0,8308 | 11,7 / 12,8 ok | 4,1 ok | 2,63 (5,96) ok |
| sub000_yz | 7,40 (7,28) hors | 0,7983 / 0,7979 | 93,3 / 95,0 ok | 19,5 ok | 2,56 (7,28) ok |
| sub000_zx | 2,75 (2,99) ok | 0,8186 / 0,8186 | 11,3 / 10,9 ok | 2,9 ok | 0,13 (2,99) ok |
| subB_xy | 4,28 (0,43) hors | 0,6223 / 0,6223 | 6,5 / 7,4 ok | 2,2 ok | 0,01 (0,43) ok |
| subB_yz | 28,4 (3,13) hors | 0,6364 / 0,6359 | 28,1 / 22,8 ok | 12,4 ok | 1,09 (3,13) ok |
| subB_zx | 1,59 (0,68) hors | 0,6236 / 0,6237 | 10,4 / 10,2 ok | 3,7 ok | 0,17 (0,68) ok |

La médiane des LNCC de Rust est dans l'enveloppe de PyTorch sur les six plans (3b). En Hz, RMS dans l'objet.

**Diagnostic de 3a.**
- Rust `f32` s'écarte autant de PyTorch `f32` que de PyTorch `f64` (subB_yz : 29,1 et 28,4 Hz), alors que les deux
  PyTorch sont à 1,6 Hz l'un de l'autre : c'est Rust `f32` qui s'écarte.
- **Rust `f64`** (CPU du Mac, mêmes poids, 400 pas, 1 122 s) sur subB_yz : à **1,02 Hz** de PyTorch `f64` (sous le
  seuil 3a de 3,13 Hz), terme b0 final −0,33948 contre −0,33947. L'implémentation suit PyTorch sur 400 pas.
- Pas 0 en `f32`, subB_yz : le terme b0 (LNCC) de Rust s'écarte de **1,9e-4** de sa valeur `f64` (−0,23002 contre
  −0,229977), celui de PyTorch `f32` de **2,6e-6** ; les lissages s'écartent de 1,5 % (Rust) et 3 % (PyTorch, sortie
  presque constante du réseau). La perte de précision de Rust `f32` est donc dans le chemin du terme b0 (opérateur CPR
  adjoint, module, LNCC), 70 fois plus forte que celle de PyTorch `f32`.

**Critère 3 non tenu (3a)** : défaut de précision `f32` à localiser et corriger, puis 3a à refaire.

### Correctif `f32` de la moyenne et nouvel essai de 3a (2026-11-23)

**Cause trouvée.** Au pas 0 en `f32`, le B0 initial de Rust était à 0,35 Hz de son `f64` (PyTorch `f32` : 0,007 Hz), et
presque tout cet écart est un décalage constant (−0,348 Hz, écart-type 3e-3 Hz) : la moyenne `f32` de la sortie presque
constante du réseau (0,12 ± 2e-6) était fausse de 5e-7, et le centrage de `ChampB0::b0` divise par 2e-6. Le terme b0
lui-même est exact en `f32` (1,9e-7 sur un B0 final). **Correctif** (981a3df) : en `f32`, `moyenne(x) = x₀ +
moyenne(x − x₀)`, x₀ détaché ; B0 initial à 3,4e-3 Hz du `f64` (PyTorch `f32` : 7,3e-3). Le `f64` est inchangé bit pour
bit : avec le décalage aussi en `f64`, le pas joint de P4 bis sur sub000_yz sortait à deux fois son plancher (même
conditionnement). Tous les tests passent, plans de P1 compris.

**3a refait** (`1123-134919-medoxide-b-3a`), B0 de Rust à même initialisation − PyTorch `f64` (seuil), en Hz :

| plan | avant | après | seuil |
|---|---|---|---|
| sub000_xy | 6,09 | 9,84 hors | 5,96 |
| sub000_yz | 7,40 | 7,56 hors | 7,28 |
| sub000_zx | 2,75 | 10,41 hors | 2,99 |
| subB_xy | 4,28 | 0,31 ok | 0,43 |
| subB_yz | 28,43 | 5,59 hors | 3,13 |
| subB_zx | 1,59 | 0,66 ok | 0,68 |

Les plans de subB se rapprochent nettement ; ceux de sub000 bougent dans les deux sens (sub000_zx : 2,75 → 10,41)
pour un changement d'arrondi de quelques ulp. Le seuil repose sur un seul tirage (PyTorch `f32` contre `f64`) d'une
trajectoire que l'arrondi `f32` déplace de plusieurs Hz : il ne mesure pas la dispersion de cette distance. **3a non
tenu** ; suite à décider.

**Décision (2026-11-23, François) : seuil de 3a tiré de la dispersion de PyTorch `f32`.** Écrit avant les calculs :
cinq calculs de PyTorch `f32`, graine 0, dont chaque poids initial du réseau du champ est multiplié par 1 + r · 2⁻²⁴
(r = ±1 tiré par une graine de perturbation k = 1 … 5) avant le passage en `f32` (`graines_b.py --perturbations 5`,
`b_f32_p<k>.npz`). Seuil de 3a = 2 × la plus grande distance (RMS dans l'objet) à PyTorch `f64` graine 0 parmi ces cinq
calculs et le calcul `f32` non perturbé. Le B0 de Rust jugé est celui du calcul `1123-134919-medoxide-b-3a` (après le
correctif). 3b est refait avec le correctif (graines 0 … 9 de Rust, mêmes règles).

**Résultat (2026-11-23) : 3a, 3b et 3c tenus.** Calcul `1123-140416-medoxide-b-3ab` (RTX, d767785) : graines 0 … 9 de
Rust `f32` CUDA après le correctif, et les cinq perturbations d'un ulp de PyTorch `f32` ; jugé par
`scripts/compare_b3_p1.py` (seuil de 3a mis à jour). En Hz, RMS dans l'objet :

| plan | 3a Rust | PyTorch `f32` non perturbé | max perturbés et non perturbé | seuil 3a | 3b LNCC médiane Rust [min, max PyTorch] | 3b paires Rust / PyTorch | 3b moyennes | 3c (seuil) |
|---|---|---|---|---|---|---|---|---|
| sub000_xy | 9,84 ok | 2,98 | 7,22 | 14,44 | 0,8309 [0,8303, 0,8318] ok | 11,71 / 12,80 ok | 3,98 ok | 2,63 (5,96) ok |
| sub000_yz | 7,56 ok | 3,64 | 7,67 | 15,33 | 0,7976 [0,7777, 0,7995] ok | 94,08 / 94,98 ok | 19,41 ok | 2,56 (7,28) ok |
| sub000_zx | 10,41 ok | 1,50 | 12,03 | 24,06 | 0,8203 [0,8187, 0,8212] ok | 11,06 / 10,85 ok | 3,54 ok | 0,13 (2,99) ok |
| subB_xy | 0,31 ok | 0,22 | 3,87 | 7,75 | 0,6229 [0,6223, 0,6241] ok | 6,50 / 7,37 ok | 2,61 ok | 0,01 (0,43) ok |
| subB_yz | 5,59 ok | 1,57 | 28,18 | 56,37 | 0,6375 [0,6348, 0,6391] ok | 23,55 / 22,82 ok | 10,69 ok | 1,09 (3,13) ok |
| subB_zx | 0,66 ok | 0,34 | 9,28 | 18,56 | 0,6252 [0,6226, 0,6269] ok | 10,86 / 10,21 ok | 3,55 ok | 0,17 (0,68) ok |

Une perturbation d'un ulp des poids initiaux éloigne PyTorch `f32` de son `f64` de 3,9 à 28 Hz selon le plan, soit 2 à
18 fois l'écart du calcul non perturbé : le seuil précédent sous-estimait la sensibilité de la trajectoire à l'arrondi.
Rust à même initialisation reste partout sous la plus grande de ces distances, sauf sub000_xy (9,84 contre 7,22, sous
le seuil de 14,44). LNCC à même initialisation à ≤ 8e-4 de PyTorch `f64`. 3b reste tenu avec le correctif sur les trois
règles. **Critère 3 tenu.** Suite : critère 4 (chaîne B → jointe) refait avec le correctif.

### Résultat du critère 4 de P5 (2026-11-23) : chaîne B → jointe, non tenu tel qu'écrit

Calcul `1123-174030-medoxide-medoxide-b-chaine` (RTX, 9d3c1e4) : `jointe_p1 --b0-init` à partir du B0 de la méthode B
de Rust, graine 0, après le correctif (calcul `1123-140416-medoxide-b-3ab`). Jugé par `scripts/compare_jointe_p1.py
--suffixe _chaine_cuda` contre les graines de la jointe de PyTorch (`b0_init` = `b0_warm_start` de P1). Contrôles : LNCC
retrouvée à 1e-16, σ à 4e-9. En Hz, RMS dans l'objet :

| plan | B0 fin − graine 0 (seuil) | LNCC (enveloppe) | écart aux données (enveloppe) | départ B Rust − `b0_warm_start` | graine 0 jointe − `b0_warm_start` |
|---|---|---|---|---|---|
| sub000_xy | 8,34 (2,71) hors | 0,8281 (0,8277–0,8281) ok | 1,2872 (1,2832–1,2893) ok | 11,08 | 41,70 |
| sub000_yz | 16,68 (2,55) hors | 0,7927 (0,7947–0,7948) hors | 2,1570 (2,1344–2,1421) hors | 96,31 | 101,51 |
| sub000_zx | 10,42 (3,11) hors | 0,8146 (0,8135–0,8139) hors | 1,5798 (1,5810–1,5876) hors | 16,23 | 91,60 |
| subB_xy | 7,19 (3,10) hors | 0,6257 (0,6250–0,6254) hors | 2,6358 (2,6463–2,6604) hors | 8,58 | 29,07 |
| subB_yz | 23,82 (8,62) hors | 0,6504 (0,6497–0,6503) hors | 2,3721 (2,3431–2,3896) ok | 35,91 | 108,82 |
| subB_zx | 5,68 (6,08) ok | 0,6417 (0,6419–0,6427) hors | 2,3983 (2,4213–2,4993) hors | 10,79 | 73,39 |

Lecture. La chaîne ne part pas du même B0 que les graines : le départ de Rust est à 8,6–96 Hz du `b0_warm_start`, ce qui
correspond à la dispersion entre graines de la méthode B mesurée en 3b (médiane des paires de 6,5 à 94 Hz), et non à un
défaut. La jointe réduit cet écart (fin à 5,7–24 Hz de la graine 0, partout sous l'écart de départ) sans l'effacer ; le
seuil, fait de graines à `b0_init` fixé, ne contient pas cette variabilité, comme le texte du critère l'annonçait. Les
LNCC et les écarts aux données sortent de l'enveloppe dans les deux sens : meilleur que les trois graines sur sub000_zx,
subB_xy, subB_yz (LNCC) et sub000_zx, subB_xy, subB_zx (écart aux données), moins bon sur sub000_yz. Durée de la
jointe : 108 s par plan sur la RTX. **Critère 4 non tenu tel qu'écrit ; dépassement rapporté, suite à décider.**

**Décision (2026-11-23, François) : critère 4 jugé contre une référence PyTorch chaînée.** Écrit avant les calculs.
Le seuil de graines à `b0_init` fixé ne contient pas la variabilité de la méthode B ; la référence devient la chaîne
complète de PyTorch :
- **PyTorch** : cinq chaînes `f32` sur la RTX ; la chaîne g (g = 0 … 4) part du B0 de la méthode B de PyTorch `f32`
  graine g (`b_f32.npz`, `b_f32_s<g>.npz`, déjà calculés) et fait la jointe de `b0_bases_lisses.py --configs inr32
  --float32 --seed g` (fmi `main`), ce B0 remplaçant le `b0_warm_start` de P1 (`scripts/chaine_b_pytorch.py`) ;
- **Rust** : cinq chaînes `f32` CUDA, la chaîne g part du B0 de la méthode B de Rust graine g (calcul
  `1123-140416-medoxide-b-3ab`) et fait `jointe_p1 --graine g` (la chaîne 0 est celle du calcul
  `1123-174030-medoxide-medoxide-b-chaine`) ;
- avec m = médiane des dix RMS (dans l'objet) entre deux chaînes de PyTorch, sur chacun des six plans :
  - 4a : B0 de la chaîne 0 de Rust à moins du plus grand de ces dix RMS de la chaîne 0 de PyTorch ;
  - 4b : LNCC et écart aux données médians des chaînes de Rust dans [min, max] des chaînes de PyTorch ; médiane des
    RMS entre deux chaînes de Rust dans [m/2, 2m] ; RMS entre les B0 moyens des deux côtés ≤ m.

**Résultat (2026-11-23) : 4b tenu sur la dispersion et les moyennes ; 4a et l'écart aux données médian hors sur trois
plans chacun, de peu.** Calcul `1123-180309-medoxide-b-chaines` (RTX, f86e739 ; fmi bea6efb, dont `notebooks/francois`
est identique au 5697306 des graines de la jointe), jugé par `scripts/compare_b4_p1.py`. En Hz, RMS dans l'objet :

| plan | 4a chaîne 0 Rust − PyTorch (seuil) | 4b LNCC médiane [min, max PyTorch] | 4b écart aux données médian [min, max] | 4b paires Rust / PyTorch (médianes) | 4b moyennes (≤ m) |
|---|---|---|---|---|---|
| sub000_xy | 8,41 (8,63) ok | 0,8281 [0,8277, 0,8283] ok | 1,2910 [1,2813, 1,2867] hors | 7,21 / 6,20 ok | 2,93 ok |
| sub000_yz | 16,48 (22,58) ok | 0,7945 [0,7902, 0,7948] ok | 2,1435 [2,1389, 2,1987] ok | 17,14 / 20,26 ok | 4,71 ok |
| sub000_zx | 10,16 (7,91) hors | 0,8145 [0,8137, 0,8146] ok | 1,5798 [1,5806, 1,5869] hors (meilleur) | 5,64 / 5,06 ok | 3,43 ok |
| subB_xy | 7,29 (7,27) hors | 0,6252 [0,6250, 0,6254] ok | 2,6689 [2,6521, 2,6655] hors | 5,63 / 5,62 ok | 2,36 ok |
| subB_yz | 24,06 (20,90) hors | 0,6502 [0,6498, 0,6505] ok | 2,3745 [2,3589, 2,3958] ok | 12,73 / 17,40 ok | 9,14 ok |
| subB_zx | 6,01 (7,08) ok | 0,6422 [0,6418, 0,6424] ok | 2,4382 [2,3947, 2,4910] ok | 5,67 / 5,63 ok | 2,60 ok |

Lecture (contrôles hors critère) :
- **4a** compare une paire (chaîne 0 contre chaîne 0, initialisations sans lien) au maximum de dix paires de PyTorch.
  Sur les 25 paires croisées Rust × PyTorch, la médiane est celle des paires de PyTorch (5,4–17,7 Hz contre 5,1–20,3) et
  2 à 5 dépassent le maximum de PyTorch : si les chaînes des deux côtés sont interchangeables, on en attend environ
  2/11 (≈ 4,5 sur 25). Sur les trois plans hors seuil, la paire de 4a est la plus éloignée des 25 ou presque.
- **Écart aux données** : la différence des moyennes est de −0,5 % à +0,24 %, à moins d'un écart-type (des moyennes de
  cinq chaînes) sauf sub000_zx, où Rust colle mieux aux données (−0,29 %, −2,6 écarts-types). Avec cinq valeurs de
  chaque côté, l'étendue de PyTorch est étroite (0,4 % sur sub000_xy). La LNCC médiane est dans l'étendue partout, à
  1,2 écart-type au plus.
- La jointe seule prend 108 s par plan en Rust contre environ 208 s pour PyTorch `f32` sur la RTX.

**Critère 4 non tenu tel qu'écrit (4a et écart aux données sur trois plans), sans écart systématique visible ; suite à
décider.**

**Décision (2026-11-23, François) : critère 4 tenu, avec réserves.** L'amendement a été décidé après la mesure. 4a est
jugé sur la médiane des 25 paires croisées Rust × PyTorch, rapportée à la médiane des paires de PyTorch : tenu sur les
six plans (5,4–17,7 Hz contre 5,1–20,3). L'écart aux données est jugé sur la différence des moyennes des chaînes
rapportée à son écart-type : à moins d'un écart-type sur cinq plans. Recalcul : lignes « retenu » de
`scripts/compare_b4_p1.py` (4a : médiane des paires croisées dans [m/2, 2m] ; écart-type √(s²_Rust/5 + s²_PyTorch/5)).

Réserves notées :
- sur sub000_zx, Rust colle mieux aux données que PyTorch (−0,29 %, −2,6 écarts-types) ;
- sur sub000_xy et subB_xy, l'écart aux données de Rust est plus haut de 0,2 %, sous un écart-type. Cela rappelle les
  +0,5 % de sub000_xy au critère 5 de P4 bis ;
- la version de fmi utilisée est bea6efb ; `src/fmi` y diffère de 5697306, et la dépendance de la jointe à `src/fmi`
  n'a pas été vérifiée.

Suite : critère 5 (durées).

### Résultat du critère 5 de P5 (2026-11-24) : durées

Plan sub000_xy, `f32`, méthode B (`methode_b_p1`, 400 pas) puis jointe à partir de ce B0 (`jointe_p1 --b0-init`) ;
RTX : calculs `1123-140416-medoxide-b-3ab` et `1123-180309-medoxide-b-chaines` (GPU seul utilisé) ; Mac : machine
libre (charge 1,1 avant, 1,5 après ; une première mesure CPU, faite pendant d'autres calculs, a été arrêtée et refaite).

| dispositif | méthode B | jointe : total | démarrage champ + image | boucle jointe (200 pas) | dont opérateur CPR | chaîne B → jointe |
|---|---|---|---|---|---|---|
| RTX, CUDA | 48 s | 108 s | 16 + 26 s | 61 s | 15 s | 156 s |
| Mac, Metal | 106,5 s | 259 s | 40 + 61 s | 156 s | 56 s | 366 s |
| Mac, CPU seul | 696 s | 1 756 s | 211 + 396 s | 1 146 s | 644 s | 2 452 s |
| référence : PyTorch `f32`, RTX | 77 s | 208 s | | | | 285 s |

Lecture :
- Sur la RTX, la méthode B de Rust prend 0,62 fois le temps de PyTorch, et la chaîne complète 0,55 fois.
- Sur Metal, la jointe passe de 283 s (P4 bis, opérateur sur CPU) à 259 s.
- Sur CPU seul, la jointe est plus lente qu'en P4 bis (1 756 s contre 1 295 s). La différence vient de l'opérateur :
  644 s contre 70 s. Depuis P4 ter, l'opérateur tourne sur le dispositif, donc ici sur le backend CPU de Burn, au lieu
  de `ModeleCpr` (rustfft). Le démarrage ne change pas (211 + 396 s contre 229 + 467 s). Pour un usage sur CPU seul,
  il faudrait revenir à `ModeleCpr` quand le dispositif est le CPU. Cette piste est notée, pas faite.

**Critère 5 rapporté** (sans seuil). P5 est terminée : critères 1, 2 (amendé), 3 (amendé), 4 (tenu avec réserves) et 5.

## P6 : entrées de l'étape 1 depuis les fichiers ISMRMRD (conception, 2026-11-24)

### Ce qu'on porte

Construction des entrées de la méthode à partir d'une paire de fichiers (référence : fmi `cb7174b`, `mo_joint.context`
→ `utils_io.load_pair` et `denoise_joint.Context`). C'est ce que P1 a écrit dans `inputs.npz` :
- **Lecture** : le k-space brut de reg et de inv (format fmi, inv déjà retourné le long de la lecture à l'écriture),
  avec le lecteur de P3 (`medoxide-ismrmrd`, identique au bit près à h5py), passé en `f64`.
- **Écho** (`echo_position`) : énergie moyenne |k|² par échantillon de lecture (moyenne sur les deux axes de phase),
  maximum de son logarithme, affiné par une parabole sur les trois points autour du maximum (position sous-pixel).
- **Fenêtre de Tukey** (`symmetric_readout_window`, `readout_window`) :
  - demi-largeur commune h = min sur reg et inv de min(e, n − 1 − e), où e est la position de l'écho ;
  - pour chaque acquisition, w(i) = ½ − ½ cos(π · clamp((h − |i − e|) / 6, 0, 1)) ;
  - k fenêtré = k · w le long de la lecture.
- **Temps** (`tse_time_array`, `symmetric_time=True`, `readout_padding` = 500 µs) :
  - pas = dwell + 500e-6 / n ;
  - t_i = i · pas − t_{n/2} ;
  - dwell = `dwellTime` (ms) · 1e-3, lu dans l'en-tête de reg.
- **Bornes de l'amplitude de B0** (`b0_bounds_hz`) : min = 1 / (2π (t_{n−1} − t_0 + dwell)), max = 1 / (2 dwell).
- **Espacement** : 1e3 · FOV / n par axe. FOV = `encodedSpace/fieldOfView_mm` · 1e-3, en **`f32`** comme dans fmi,
  arrondi qu'on reproduit.
- **Masque de l'objet** (évaluation, pas la méthode) : moyenne des magnitudes de Aᴴ(0) k_reg et Aᴴ(0) k_inv,
  seuillée à 0,2 × son maximum. Le masque de support des pertes est déjà porté (`pertes::masque_support`).
- **Champ de départ** : la méthode B de Rust (P5), à la place du `b0_warm_start` de P1.

Le code va dans un module `medoxide-ulf::entrees`, et `medoxide-ulf` dépend désormais de `medoxide-ismrmrd`. Un
exemple `ulf_paire <reg.h5> <inv.h5> <sortie.h5>` enchaîne la lecture, les entrées, la méthode B et la jointe. Il
vérifie que les deux fichiers ont le même plan, la même matrice, le même FOV et le même dwell, et des polarités
opposées ; sinon, il refuse.

Hors de P6 :
- le format Spinloop à lecture inversée (aucun fichier réel ; le retournement serait à faire à la lecture) ;
- le modèle GNL ;
- le modèle de bruit (σ, sert à l'évaluation) ;
- l'orientation entre plans (étape 2).

### Critères (écrits avant le code)

Références :
- les `inputs.npz` de P1 (six plans, sub000 et subB, calculés à `cb7174b` depuis les fichiers du catalogue `mo_data`) ;
- les positions d'écho et la demi-largeur, recalculées par `utils_io` sur ces mêmes fichiers (script
  `scripts/cas_entrees.py`).

1. **Écho et fenêtre** :
   - positions d'écho à ≤ 1e-9 échantillon ;
   - demi-largeur égale à ≤ 1e-9 ;
   - k-space fenêtré à ≤ 1e-12 (écart relatif L2) de `k_reg` et `k_inv` des `inputs.npz`, en `f64`.
2. **Temps, bornes, espacement** : `time_array`, `b0_bounds` et `spacing_mm` à ≤ 1e-12 (relatif) des `inputs.npz`.
3. **Masque de l'objet** : identique voxel pour voxel au `mask` des `inputs.npz`. Un voxel qui diffère n'est toléré
   que si sa valeur est à moins de 1e-9 (relatif) du seuil ; chaque cas toléré est rapporté.
4. **Bout en bout** (`ulf_paire`, `f32`, CUDA sur la RTX, six plans) : les données qui entrent dans `Donnees`
   (k-space en `f32`, temps, espacement, bornes) sont égales à celles qu'on obtient depuis les `inputs.npz`, à
   l'arrondi `f32` près (≤ 1e-6 relatif). Le B0 final de la chaîne doit être dans la dispersion des cinq chaînes de
   Rust du critère 4 de P5 : à moins du plus grand écart entre deux d'entre elles, de leur moyenne. Sa LNCC et son
   écart aux données doivent être dans leur [min, max].
5. **Tests sans données réelles** (dépôt public) : une paire synthétique écrite par l'écrivain de fmi
   (`write_hdf5_file`, un fichier inv retourné), versionnée avec les valeurs attendues de `utils_io`. Les critères 1
   à 3 sur données réelles s'activent avec une variable d'environnement (`MEDOXIDE_ULF_P1_ENTREES` : fichiers et
   `inputs.npz` hors dépôt). Aucun fichier de subB dans le dépôt.
6. **Plateformes** : compilation et tests sur macOS arm64 et Linux x86_64 (RTX).

Mutations à noter : demi-largeur prise sur une seule acquisition ; parabole omise ; padding du temps omis ; FOV en `f64`.

### Résultat de P6 (2026-11-24)

**Critères 1, 2, 3 et 5 : tenus** (`tests/entrees.rs` ; références recalculées par `scripts/cas_entrees.py`, qui
redonne les `inputs.npz` de P1 à 8e-16 près, masques identiques, depuis les fichiers du catalogue rapatriés de la
RTX). Sur les six plans de P1 et le cas synthétique :
- positions d'écho et demi-largeur à 1,4e-14 échantillon au plus ;
- k-space fenêtré à 6e-16 (écart relatif L2) au plus ;
- temps, bornes et espacement égaux au bit près (arrondi `f32` de l'espacement compris) ;
- masques identiques voxel pour voxel, sans voxel toléré au seuil.

Les quatre mutations prévues font échouer le cas synthétique et les plans réels : demi-largeur prise sur reg seul,
parabole omise, remplissage du temps omis, FOV en `f64`. Une paire incohérente (deux reg, reg et inv échangés) est
refusée. Le cas synthétique compte peu de voxels dans l'objet (6 sur 960) : le masque y est faiblement testé ; il
l'est pleinement sur les plans réels (34 000 à 85 000 voxels).

**Critère 4 : tenu sauf la LNCC de sub000_xy, plus haute de 1e-4 que la meilleure des cinq chaînes.** Calcul
`1124-090126-medoxide-p6-paires` (RTX, CUDA, `ulf_paire --ecrire-entrees`, 16686186 ; Garage arrêté, sorties
rapatriées par `scp`), jugé par `scripts/compare_p6_p1.py` :

| plan | entrées (écart `f32`) | B0 − moyenne des 5 chaînes (seuil) | LNCC [min, max des chaînes] | écart aux données [min, max] | durée (B + jointe) |
|---|---|---|---|---|---|
| sub000_xy | 0 | 5,32 Hz (9,42) ok | 0,8284 [0,8275, 0,8283] hors | 1,2814 [1,2762, 1,2930] ok | 47 + 102 s |
| sub000_yz | 0 | 15,63 Hz (32,79) ok | 0,7903 [0,7881, 0,7947] ok | 2,1819 [2,1311, 2,2060] ok | 47 + 102 s |
| sub000_zx | 0 | 4,29 Hz (7,42) ok | 0,8147 [0,8142, 0,8148] ok | 1,5827 [1,5760, 1,5828] ok | 48 + 102 s |
| subB_xy | 0 | 3,06 Hz (6,86) ok | 0,6252 [0,6250, 0,6257] ok | 2,6541 [2,6358, 2,6803] ok | 48 + 102 s |
| subB_yz | 0 | 9,37 Hz (21,24) ok | 0,6502 [0,6496, 0,6505] ok | 2,3775 [2,3609, 2,4039] ok | 47 + 102 s |
| subB_zx | 0 | 4,61 Hz (10,07) ok | 0,6419 [0,6417, 0,6424] ok | 2,4021 [2,3983, 2,4523] ok | 48 + 102 s |

Les entrées de la méthode sont identiques à celles des `inputs.npz` une fois en `f32`, et le masque l'est aussi : la
chaîne depuis les fichiers ne change rien à ce que reçoit la méthode. Le calcul est une sixième chaîne, indépendante des
cinq autres : `ulf_paire` fixe la graine une seule fois, avant la méthode B, si bien que les poids initiaux de la jointe
ne sont pas ceux de la chaîne de graine 0 (où `jointe_p1` refixe la graine) ; l'ordre des additions atomiques sur GPU
diffère en outre d'une exécution à l'autre. Sa LNCC sur sub000_xy dépasse de 1e-4 le
maximum des cinq autres, dans le sens d'une meilleure correction. **Non tenu tel qu'écrit sur ce seul point ; suite à
décider.**

**Critère 6 : tenu.** Tests de `tests/entrees.rs` passés sur macOS arm64 et sur Linux x86_64 (RTX, calcul
`1124-091938-medoxide-p6-tests`, cas synthétique ; les fichiers réels n'y ont servi qu'au critère 4).

**Décision (2026-11-24, François) : critère 4 de P6 tenu, LNCC de sub000_xy notée.** La LNCC de ce plan dépasse de
1e-4 le maximum de cinq chaînes, dans le sens d'une meilleure correction ; une étendue de cinq valeurs est étroite, et
ce calcul en est une sixième. P6 est terminée : critères 1 à 6 tenus.

## Relecture de la pile P3 – P6 (2026-11-24) : points mineurs

Corrections sans effet sur les résultats rapportés plus haut :
- **Module dans les pertes** : |z| = √(re² + im²) avait un gradient NaN en z = 0 (√′(0) · 0). |z|² a désormais un plancher
  au plus petit `f32` normal : gradient nul en z = 0 comme `torch.abs`, valeur changée seulement pour |z| < 1,1e-19 (les
  données sont normalisées à un maximum de 1). Test `module_de_gradient_nul_en_zero` ; sans plancher, il trouve NaN.
  Vérifié de bout en bout (`ulf_paire`, CUDA, six plans) : calcul avec plancher (`1124-145332-medoxide-p6-plancher`)
  et témoin du même commit sans plancher (`1124-151310-medoxide-p6-temoin`), comparés au calcul P6 du matin (sans
  plancher). Deux exécutions sans plancher diffèrent déjà de 0,6 à 4,9 Hz sur le B0 de la méthode B et de 1,2 à 7,0 Hz
  sur le B0 final (RMS dans l'objet, additions atomiques sur GPU) ; le calcul avec plancher s'écarte des deux autres
  de 0,6 à 5,2 Hz et de 1,5 à 10,5 Hz : pas d'effet mesurable au-delà de ce bruit. Au critère 4 de P6, chaque
  exécution sort d'une enveloppe sur 18 valeurs, toujours du côté meilleur : LNCC de sub000_xy (matin), écart aux
  données de sub000_zx (témoin, +0,004 au-dessus du maximum), de subB_zx (plancher, 0,015 sous le minimum).
- **Maximum des écarts dans les tests** : `fold(0.0, f64::max)` rendait 0 pour un écart NaN, qui passait alors le seuil
  (`tests/gradients.rs`, `ecart_rel` de `tests/entrees.rs`). Le maximum propage désormais NaN.
- **Paquets de l'opérateur** : les grilles des tests de P4 ter tenaient en un seul paquet le long de la lecture, si bien
  que le découpage n'était pas testé. `OperateurCpr::avec_paquet` fixe la taille ; `tests/operateur.rs` refait les
  comparaisons en paquets de 3 (dernier paquet incomplet), sous les mêmes seuils. Un décalage d'indice dans `direct` ou
  dans les adjoints n'est détecté qu'ainsi.
- Commentaires : la coupure du graphe et `Bilan::secondes_operateur` décrivaient encore le modèle CPR sur CPU (avant
  P4 ter) ; la phrase sur la graine du critère 4 de P6 est précisée.

## Grille du champ de la jointe dans `ulf_paire` (2026-12-01)

L'expérience 4 de Spinloop (medoxide contre fmi `estimate_b0_pair` sur 19 paires de lecture réelles) trouvait le B0 de
medoxide toujours un peu plus haut que celui de fmi (décalage moyen de +0,01 à +0,09 pixel de lecture, 0,06 à 0,20 pixel
rms), avec des images et des résidus identiques. Cause : `ulf_paire` reprenait pour la jointe la grille du champ du
réglage de recherche `finest32` de P1 (2 → 32, `ConfigGrille::champ_p1`), alors que `estimate_b0_pair` prend
`B0_ENCODING` (2 → 16) aux deux étapes. Tout le reste est identique (temps et remplissage, fenêtre, bornes, champ
offset + amplitude · forme, pertes, poids, lr, itérations). La méthode B, déjà en 2 → 16, s'accordait en moyenne avec
l'étape 1 de fmi (±0,03 pixel).

`ulf_paire` prend désormais `champ_b()` (2 → 16) pour la jointe ; `--champ-joint 32` redonne le réglage de P1 (`jointe_p1`
et les références de P4 bis ne changent pas). Vérifié sur les quatre paires de vérification 2D de Spinloop (Mac, wgpu,
`f32`, graines 0 et 1 contre fmi graines 0 et 1) :

| paire | décalage moyen, 2 → 32 | décalage moyen, 2 → 16 | rms, 2 → 32 | rms, 2 → 16 | 1 − corr. images, 32 → 16 |
|---|---|---|---|---|---|
| b0-chk-y | +0,025 | −0,003 | 0,067 | 0,024 | 8,6e-4 → 6,8e-5 |
| b0-chk-z | +0,025 | −0,011 | 0,064 | 0,058 | 4,9e-5 → 1,2e-5 |
| b4-chk-y | +0,042 | +0,037 | 0,141 | 0,127 | 1,5e-3 → 2,2e-3 |
| b4-chk-z | +0,043 | −0,027 | 0,119 | 0,086 | 2,3e-4 → 6,9e-5 |

(pixels de lecture). En 2 → 32, le Mac (wgpu) redonne le décalage moyen de la RTX (CUDA) à 0,02 pixel près : ni le
dispositif ni le `f32` n'expliquent le décalage. En 2 → 16, il change de signe d'une paire à l'autre et reste dans
l'écart entre deux graines de medoxide (0,03 à 0,11 pixel rms) ; ce qui sépare encore medoxide de fmi est surtout
l'initialisation des réseaux (générateurs de Burn et de PyTorch différents), pas le réglage.

La PGX (GB10, CUDA) donnait le 2026-12-01 des résultats faux sur ces mêmes paires, avec l'une ou l'autre grille : voir
la section suivante (corrigé).

## Produits matriciels TF32 sur la PGX (2026-12-01)

**Constat.** Sur la PGX (NVIDIA GB10, compute capability 12.1, pilote 580, CUDA 13.0), `ulf_paire` ne convergeait pas :
perte de la méthode B qui remonte (−0,40 au pas 0, −0,14 au pas 399 sur b0-chk-y, contre −0,58 sur la RTX et le Mac),
lissage 1 000 fois celui de la RTX dès le pas 0 (3,0 contre 2,6e-3), B0 décalé de 6 à 21 pixels de lecture en moyenne par
rapport au Mac, graines en désaccord de 1 à 27 pixels. 26 s par paire 2D, plus vite que la RTX (40 s).

**Cause.** Le test du critère 1 de P4 bis (`tests/inr.rs`, `MEDOXIDE_ULF_CUDA=1`, feature `cuda`) échoue sur la PGX :
l'encodage (lecture des tables par `gather`) y est exact (6e-8), mais la sortie du MLP s'écarte de 1,1e-4 à 1,2e-3 et
ses gradients de 2,6e-3 (seuils 1e-6 et 1e-5 ; PyTorch `f32` : 4e-8). C'est l'arrondi TF32 (10 bits de mantisse) :
l'autotune du produit matriciel de Burn 0.22.1 (`burn-cubecl`, `kernel/matmul/tune/base.rs`) compte parmi ses candidats
`f32` des noyaux à cœurs tenseurs qui convertissent les entrées en TF32 (`adjust_dtypes`, « f32 to tf32 ») dès que le GPU
le permet (CUDA, Ampere et après) ; ils sont les plus rapides, il les choisit, et aucune option de Burn ne les écarte.
La RTX 2080 Ti (sm_75) et Metal n'ont pas de TF32. Le bruit de 1e-4 d'un voxel à l'autre sur la sortie du réseau du champ
suffit à faire exploser son lissage (dérivées secondes), et la méthode B part dans une autre direction. Le compilateur
(lld, cmake de `~/.local/bin`) n'y est pour rien. Ce n'est pas un défaut de Burn à proprement parler (c'est son choix de
précision, comme l'ancien `allow_tf32` de PyTorch), mais il n'est pas documenté et ne se règle pas.

**Correctif.** `medoxide_ulf::produit::produit` remplace `matmul` pour les trois produits de l'étape 1 (MLP de l'INR,
DFT de l'opérateur CPR, flou de la LNCC) : en `f32` sur un GPU CUDA de compute capability ≥ 8.0 (empreinte `ptx_smNN` de
`Device::identity`), il calcule le produit en `f64` (conversion aller-retour, gradients compris). Ailleurs, rien ne change
(RTX, Mac, CPU : mêmes résultats qu'avant). `MEDOXIDE_ULF_TF32=1` rend le produit natif, pour reproduire le défaut ou
mesurer le temps.

**Vérification** (PGX, commit `8fdbf9a`, mêmes quatre paires 2D, grille 2 → 16 ; Mac wgpu au même commit, graine 0 ;
pixels de lecture, dans le masque) :

| paire | PGX − Mac, avant (moy. / rms) | PGX − Mac, après | graine 0 − 1 sur la PGX, avant | après |
|---|---|---|---|---|
| b0-chk-y | −5,90 / 6,16 | −0,003 / 0,025 | +0,96 / 3,97 | −0,002 / 0,026 |
| b0-chk-z | −0,13 / 8,57 | +0,002 / 0,027 | +26,6 / 28,3 | +0,012 / 0,039 |
| b4-chk-y | −7,53 / 8,19 | −0,002 / 0,058 | −26,1 / 26,5 | −0,021 / 0,110 |
| b4-chk-z | −20,8 / 21,3 | +0,038 / 0,087 | −3,71 / 5,66 | +0,059 / 0,128 |

Le test INR passe sur la PGX (sorties 1,0e-6, gradients 7,2e-6), le test de l'opérateur aussi (2,7e-7) ; avec
`MEDOXIDE_ULF_TF32=1`, le test INR échoue de nouveau comme avant. Pertes finales de la méthode B : −0,581 sur
b0-chk-y (RTX −0,581, Mac −0,581).

**Coût.** Le `f64` est lent sur la GB10 : 87 s par paire 2D (méthode B 26 s, jointe 60 s), contre 26 s en TF32 et 40 s
sur la RTX. Les paires 3D sont à mesurer. Si le temps compte, piste : un produit en trois passes TF32 (découpage
haut/bas des opérandes) avec un retour écrit à la main, ou un noyau `f32` sans cœurs tenseurs si Burn en ouvre l'accès.

**Étape 1 en bibliothèque (2026-12-02).** `etape1::etape1` garde la grille 2 → 32 (`finest32`, celle de la SR de
référence de fmi, utilisée par `ulf_sr`) ; `etape1::etape1_grille` prend la grille en paramètre, et `ulf_paire` lui
passe 2 → 16 par défaut (`--champ-joint 32` pour P1).

## Étape 2 : super-résolution multi-plans, conception (validée le 2026-11-30)

Rien n'est codé. Cette section fixe ce qu'on porte, le découpage, les critères (écrits avant le code) et les décisions
de François (en fin de section). Le découpage reprend les étapes G du plan du 2026-11-25 : G1 (GNL) est
reportée, faute de données postérieures à la calibration du 29/10 ; G2 à G5 ne l'attendent pas, mais R_p garde un point
d'insertion pour elle.

### Ce qu'on porte

La super-résolution de référence de P1 (calcul `1120-231000`, RTX, sorties sur Garage dans `spinloop/references/`) :
`mo_sr1mm.py` lancé par `p1_etape2.py` (fmi @ `904827d`, branche `p4/b0-base-lisse`, qui ne change que des scripts
ajoutés par rapport à `cb7174b`). Options : trois plans (yz, xy, zx), grille étendue à 320 voxels selon x du côté
inférieur, profil du récepteur, poids de zone à plancher 0,1, a priori DRUNet affiné (« hype », SHA-256 `1d8e575a…`),
B0 et image de l'étape 1 de P1 (finest32), 12 itérations HQS et 6 de gradient conjugué. Recalage : `registration_fine`
pour sub000 (rigide et échelle de lecture κ), `registration_warp` pour subB (en plus, déformation polynomiale de degré 3
le long de la lecture). Durée : 924 s par sujet sur la RTX (75 s par itération HQS).

Problème résolu, u réelle sur la grille de référence 230 × 230 × 320 à 1 mm (repère du plan yz) :

    û = argmin_u  Σ_p Σ_a w_p² ‖ K_p^½ ( A_{p,a}( R_p u ) − y_{p,a} ) ‖² / (2σ_ref²)  +  R(u)

- **R_p** (`mo_operators.FoldedResampler`) : u → grille native 1 mm du plan, par x_ref = M x_nat + t (permutation signée,
  rotation, κ), déplacement d(x_nat) le long de la lecture (polynôme de degré 3, sans terme constant ni linéaire en
  s0), interpolation trilinéaire (`grid_sample`, `align_corners=True`, zéros hors du volume), puis repliement périodique
  sur 230 voxels de l'axe natif qui encode x en phase (yz : axe 2, zx : axe 1 ; xy : aucun). Adjoint exact (rétroprojection
  trilinéaire, puis dépliement).
- **A_{p,a}** (`sr1mm_operators.SR1mmOperator`) : u_nat · c_{p,a} (sensibilité complexe lisse), puis pour chaque
  échantillon de lecture i : phase exp(∓2iπ b0 t_i) (b0 de l'étape 1 interpolé à 1 mm), DFT centrée unitaire restreinte
  aux fréquences mesurées (115 ky, 45 kz, puis le seul kx_i), facteur S = √(N_BR/N_HR), masque × fenêtre de lecture.
  Simple précision dans la référence.
- **c_{p,a}** (`sr1mm_methods.update_phases`, puis `mo_sr1mm.update_sensitivities`), ré-estimées au début de chaque
  itération HQS : un pas de gradient (pas 1/S²) sur x_a = u · c_a, phase de G(x_a) (gaussienne de 4 mm), gains reg / inv
  (rapport |G(x_reg u)| / |G(x_inv u)| borné à [1/4, 4]), profil du récepteur le long de la lecture, puis un gain global
  par plan (moindres carrés, moyenne géométrique 1).
- **K_p** (`data_weight`, `zone_weight`, `weight_operator`) : K(k) = F (W² Fᴴ k) sur la grille BR, W = 1 dans la zone
  centrale (x_ref dans [40, 200)), 0,1 ailleurs, rampes de 10 mm (position x_ref de chaque voxel natif par le recalage).
- **w_p = σ_ref / σ_p** ; σ_p et le profil du récepteur viennent du modèle de bruit (`NoiseModel.from_data`), estimé sur
  la paire non fenêtrée.
- **PnP-HQS** (`pnp_multi`) : α_k = λ (σ_y / σ_k)², λ = 0,1, σ_k décroissant géométriquement de 6 σ_hr à 2 σ_hr ;
  étape données par 6 itérations de gradient conjugué (`pnp_joint.conjugate_gradient`, nombre fixe, sans critère
  d'arrêt) sur (mask Aᴴ K A mask + α_k) u = mask Aᴴ K y + α_k z ; étape a priori z = D(max(u, 0), σ_k).
- **D** (`utils_denoise.denoise_volume`, `sr1mm_prior.learned_prior`) : DRUNet 2D de deepinv (4 niveaux, 64 à
  512 canaux, carte de bruit en second canal), appliqué coupe par coupe le long des trois axes et moyenné (2,5D), après
  normalisation par le maximum du volume ; coupes complétées à un multiple de 8 par réflexion.
- **Initialisation** : moyenne sur les plans de R_p⁻¹ (rééchantillonnage inverse, pas l'adjoint) du zéro-remplissage à
  1 mm de |u| de l'étape 1. **Sortie** : u + α (z − u) pour α = 1 et 0,5 ; écart aux données par plan
  (`discrepancy_zones`).

Hors du portage pour l'instant : le calcul du recalage (`mo_register*.py`, recalage fin compris) ; il devient une entrée,
exportée de fmi (matrice M, t, coefficients de déformation). Les options d'étude de `mo_sr1mm` (validation par lignes
retenues, poids estimés, segmentation conjointe, simulation) aussi.

### Conception

- **Où.** Un module `sr` dans `medoxide-ulf`, pas de nouvelle crate : l'étape 2 réutilise les entrées de P6 et la sortie
  de l'étape 1. Dépendance nouvelle pour la crate : `burn-store` (déjà dans le workspace, pour les poids du DRUNet).
- **Précision et dispositif.** Tout en `f32`, en tenseurs Burn sur le dispositif, comme l'opérateur CPR depuis P4 ter. La
  référence est déjà en simple précision ; le `f64` sur CPU (backend `flex`) sert aux tests de l'adjoint.
- **Pas d'autodiff.** L'étape 2 n'apprend rien : opérateurs et adjoints écrits, gradient conjugué écrit, DRUNet en
  inférence. Le backend n'a pas besoin d'`Autodiff`.
- **R_p.** Coordonnées sources précalculées une fois par plan (comme `_grid`, en `f64` puis converties) ; direct par
  `gather` des huit voisins et poids trilinéaires ; adjoint par addition atomique des huit contributions
  (`select_assign` / `scatter`), puis dépliement par `select` des indices repliés. Le point d'insertion de la GNL est le
  calcul des coordonnées sources.
- **A_{p,a}.** DFT restreinte aux fréquences mesurées, en produits matriciels (115 × 230 selon y, 45 × 230 selon z,
  115 × 230 selon x), par paquets d'échantillons de lecture pour borner la mémoire, sans FFT : c'est le choix de P4 ter,
  et la restriction aux fréquences mesurées réduit le calcul (seules 115 × 45 des 230 × 230 fréquences de chaque coupe
  sont gardées). Le coût est d'environ 2 × 10¹¹ produits complexes par application directe ou adjointe : la durée est
  la première chose à mesurer (G2), avant d'écrire la suite ; si elle est hors de portée, la voie de repli est la FFT
  2D par Bluestein en Burn (`bench/ulf-essais.md` du dépôt oxide).
- **c_{p,a}, K_p, initialisation.** Flou gaussien séparable (convolutions 1D, même noyau tronqué à 3σ que
  `gaussian_blur_3d`) ; K_p et le zéro-remplissage sur la grille BR par DFT en produits matriciels (115 × 115 × 45 :
  petit).
- **DRUNet.** Réseau écrit en Burn (blocs résiduels, convolutions à pas 2, convolutions transposées, sans biais), sur le
  modèle des U-Net de `medoxide-bounti` ; poids convertis une fois de PyTorch en Burnpack, comme pour BOUNTI. Les poids
  affinés ne sont **jamais** dans le dépôt ni publiés tant que la licence du jeu d'entraînement n'est pas réglée : chemin
  donné par `MEDOXIDE_ULF_A_PRIORI`, vérifié par SHA-256 avant le chargement ; les tests qui en ont besoin sont ignorés
  sans cette variable. Les tests publics utilisent les poids gris de deepinv ou des poids aléatoires.
- **Entrées.** Pour G2 à G4 : lues dans les cas de test produits par un script Python (`scripts/cas_sr.py`, à écrire,
  sur la RTX, fmi @ `904827d`) : par plan, b0 et u de l'étape 1, k-space, temps, masque × fenêtre, σ et profil du
  récepteur, recalage ; états intermédiaires de la référence (sensibilités, second membre, sortie du gradient conjugué,
  sortie du débruiteur) après la première itération HQS. Pour G5 : depuis les fichiers ISMRMRD (P6) et la sortie de
  l'étape 1 de Rust, avec le modèle de bruit porté (`estimate_noise_profile`, absent de P6).
- **Exemple et sortie.** `ulf_sr` : trois paires de fichiers, le recalage, les poids de l'a priori → NIfTI à 1 mm (α = 1 et
  0,5) et tableau d'écart aux données par plan.

### Découpage et critères (écrits avant le code)

Les seuils en `f32` reprennent la tolérance de P1 (1e-5 relatif par opérateur) sauf mention contraire. « Relatif » :
norme L2 de l'écart sur norme L2 de la référence.

**G2 : R_p et A_{p,a}.**
1. R_p contre `FoldedResampler` (six plans, les deux recalages, grille étendue, vecteur aléatoire et image réelle) :
   direct et adjoint (vjp de PyTorch) ≤ 1e-5 ; test du produit scalaire ≤ 1e-12 en `f64`, ≤ 1e-5 en `f32`.
2. A_{p,a} contre `SR1mmOperator` (six plans, sensibilités de la référence) : direct et adjoint ≤ 1e-5 ; produit
   scalaire comme en 1.
3. Durée d'une application directe et adjointe de A_{p,a} sur la RTX et sur Metal, rapportée **avant** G3 ; si une
   itération HQS estimée à partir de ces durées dépasse 4 fois les 75 s de la référence, on s'arrête pour décider de
   la voie de repli.

**G3 : sensibilités, poids, initialisation.**
0. *(Ajouté le 2026-11-30, avant le code ; le cas de fmi contient déjà ce qu'il faut.)* Sensibilités initiales
   (`phases_1mm` : CPR de l'étape 1 par ±b0, flou de 8 mm, phase, interpolation à 1 mm) et profil de lecture interpolé :
   ≤ 1e-5 relatif.
1. Une mise à jour des sensibilités sur l'état de départ de la référence (phases, gains, profil, gains globaux) :
   c_{p,a} ≤ 1e-5 relatif ; gains globaux à 1e-5 près.
2. K_p (six plans) : W identique à 1e-6 près, K appliqué à un vecteur aléatoire ≤ 1e-5.
3. Initialisation (moyenne des trois plans) ≤ 1e-5.

**G4 : PnP-HQS sans puis avec a priori.**
1. Gradient conjugué, 6 itérations depuis l'état de la première itération HQS de la référence : ≤ 1e-4 relatif (six
   produits par l'opérateur normal accumulent les écarts).
2. DRUNet : sortie d'un lot de coupes contre deepinv, poids affinés et poids gris : ≤ 1e-4 relatif ; débruitage 2,5D du
   volume de la première itération : ≤ 1e-4.
3. Bout en bout sans a priori (`--no-prior`, débruiteur identité), sub000 et subB : volume final à ≤ 1e-3 relatif d'une
   exécution PyTorch sans a priori, ou à ≤ 3 fois l'écart entre deux de ces exécutions s'il est plus grand.
4. Bout en bout avec a priori, les deux sujets : la référence n'est pas déterministe sur GPU (additions atomiques de
   l'adjoint de `grid_sample`). Enveloppe mesurée **avant** le portage : trois ré-exécutions PyTorch de la référence
   sur la RTX. Critère : écart relatif du volume final (α = 0,5) à la référence ≤ 3 fois le plus grand écart entre
   exécutions PyTorch, et écart aux données de chaque plan dans [min, max] des exécutions élargi de 0,5 %.
   Références : sub000 1,4598 / 1,7734 / 1,4991, subB 1,3598 / 1,3998 / 1,5783 (yz / xy / zx, α = 0,5).
5. Durées (RTX, Metal) rapportées, sans seuil ; repère : 924 s pour PyTorch sur la RTX.

**G5 : chaîne `ulf_sr`.**
1. Modèle de bruit porté : profil et σ de chaque plan ≤ 1e-6 relatif de `NoiseModel.from_data`.
2. Chaîne complète depuis les fichiers ISMRMRD, étape 1 en Rust comprise, sur les deux sujets : écart aux données de
   chaque plan dans l'enveloppe du critère G4.4 élargie de l'écart dû à l'étape 1 (mesuré en remplaçant, dans la
   référence, l'étape 1 de P1 par celle de Rust). Règle détaillée à écrire avant G5, une fois G4 tenue.
3. Tests sur macOS arm64 et Linux x86_64.

Hors de ces critères : la validation de la méthode elle-même (géométrie aux patchs du CT du fantôme, répétition du
2/11), qui attend les données post-calibration, et la GNL (G1).

### Décisions (validées toutes les quatre par François le 2026-11-30)

1. **Découpage G2 à G5** ci-dessus, GNL (G1) reportée, et le recalage pris comme entrée (son portage plus tard).
2. **A_{p,a} en produits matriciels** sur le dispositif (choix de P4 ter), sous réserve de la durée mesurée au
   critère G2.3.
3. **DRUNet porté en Burn, poids affinés privés** (variable d'environnement, SHA-256, jamais publiés tant que la licence
   n'est pas réglée) ; `burn-store` ajouté à `medoxide-ulf`.
4. **Enveloppes des critères G4.3 et G4.4** : trois ré-exécutions de la référence et deux sans a priori sur la RTX, soit
   environ 2 h 30 de calcul (deux sujets, 15 min par exécution), lancées par `scripts/cas_sr.py`.

### G5 : règle détaillée (proposée le 2026-11-30 ; **validée par François le 2026-12-01**)

But : `medoxide-ulf` reconstruit à 1 mm depuis les six fichiers ISMRMRD d'un sujet, un fichier de recalage et
(optionnellement) les poids de l'a priori, par une API que spinloop appelle sans passer par les fichiers de test.

**Ce qui reste à porter** (le reste est en place depuis G2 à G4) :
- **Modèle de bruit** (`utils_denoise.estimate_noise_profile`, `NoiseModel.from_data`, `estimate_sigma`) : profil le
  long de la lecture estimé sur la paire **non fenêtrée** (fond = complément du support de l'objet, érodé par un cube
  3 × 3 × 3 ; par coupe de lecture ayant au moins 200 voxels de fond, 1,4826 × MAD des parties réelles et imaginaires
  des deux images ; médiane de `torch.median`, soit la valeur inférieure des deux du milieu pour un nombre pair ;
  coupes manquantes remplies par la plus proche, la plus basse en cas d'égalité ; lissage gaussien σ = 3, rayon 9,
  bords répétés). σ_p : moyenne quadratique, sur le masque de l'objet (0,2 × max de l'image moyenne non corrigée), du
  profil estimé cette fois sur la paire **fenêtrée** (c'est ce que fait `Context.sigma`). Lignes acquises :
  k-space brut non nul pour au moins une position de lecture ; acq = lignes × fenêtre de lecture.
- **Échelles du problème** : σ_ref = σ_yz, w_p = σ_ref / σ_p, σ_y = σ_ref / √moyenne(acq_yz²),
  σ_HR = σ_ref / √2 · ρ / √3. ρ (`sr1mm_sim.sigma_hr_ratio`, rapport des écarts-types du bruit après et avant
  zéro-remplissage à 1 mm, au centre de la lecture) est tiré par fmi de quatre réalisations du bruit ; Rust en calcule
  l'espérance exacte (variance du bruit filtré par le profil, la fenêtre et le zéro-remplissage, séparable entre la
  lecture et les phases) : déterministe, et sans générateur aléatoire à reproduire.
- **Assemblage des plans** depuis `Entrees` (P6) et la sortie de l'étape 1 (b0, u) : b0 à 1 mm (`interpoler`),
  sensibilités initiales (G3.0), profil de lecture, K_p (plancher 0,1), R_p depuis le recalage (grille étendue à 320
  du côté inférieur), initialisation (G3.3), support. `Entrees` garde en plus le k-space non fenêtré et la fenêtre.
- **Fichier de recalage** : HDF5 (dépendance déjà là), un groupe par plan (`yz`, `xy`, `zx`) avec `m` (3 × 3), `t` (3,
  mm) et, s'il y a une déformation de lecture, `deformation` (coefficients dans l'ordre de `exposants_deformation`) ;
  attribut `source_sha256` du fichier de fmi. Écrit une fois par `scripts/recalage_h5.py` depuis le `.pt` de fmi
  (`registration_fine.pt`, `registration_warp.pt`), en attendant le portage du recalage.

**API publique** (module `sr`) :
- `PlanEntree { nom, entrees: Entrees, b0_hz: Array3<f64>, u: Array3<Complex64>, recalage: Recalage }` ;
- `ReglagesSr { hqs: ReglagesHqs, extension: usize (320), plancher_poids: Option<f64> (Some(0,1) ; None depuis G6 : sans K_p), alphas: Vec<f64> ([1, 0,5]) }`,
  `Default` = réglages de P1 ;
- `reconstruire(plans: Vec<PlanEntree>, a_priori: Option<&Drunet>, reglages, device, suivi: FnMut(&Iteration))
  -> Result<ResultatSr, ErreurSr>` ; `ResultatSr { volumes: Vec<(f64, Array3<f32>)>, pas_mm: [1; 3],
  ecarts: Vec<(String, f64)>, gains: Vec<f64>, sigma_hr, sigma_y, durees }` ;
- `lire_recalage(chemin) -> Result<BTreeMap<String, Recalage>, ErreurSr>`.
Aucune lecture de fichier dans `reconstruire` : spinloop lui passe ses propres `Entrees` (depuis ses acquisitions,
`depuis_acquisitions`) et la sortie de l'étape 1 qu'il a calculée.

**Exemple `ulf_sr`** : `<dossier des six fichiers ISMRMRD> <recalage.h5> <sortie>` `[--etape1 <dossier des sorties de
ulf_paire>] [--sans-a-priori] [--dispositif …]` ; sans `--etape1`, l'étape 1 est calculée (méthode B puis jointe).
Sorties : NIfTI à 1 mm pour α = 1 et 0,5, tableau des écarts aux données par plan, gains, σ et durées.

**Critères** (remplacent G5.1 à G5.3 de la conception ; seuils relatifs L2) :
1. **Modèle de bruit**, deux sujets, trois plans, contre fmi (`NoiseModel.from_data`, `Context.sigma`) : profil
   ≤ 1e-6 ; σ_p ≤ 1e-6 ; lignes acquises identiques. ρ : l'espérance de Rust dans ± 3 erreurs-types de la moyenne de
   200 tirages de l'estimateur de fmi (et l'écart-type de l'estimateur à quatre tirages rapporté, puisque la référence
   en a utilisé un). σ_y et w_p ≤ 1e-6.
2. **Assemblage seul** : depuis les fichiers ISMRMRD, l'étape 1 de P1 et le fichier de recalage, les états de départ des
   cas de G4 (init, sensibilités initiales, profil, K_p, w_p, σ_HR, σ_y) aux seuils de G3 (1e-5 ; σ_HR selon 1). Isole
   la lecture et l'assemblage de l'étape 1 et du HQS.
3. **Chaîne complète** : l'étape 1 de Rust (`ulf_paire`, graine fixée) est calculée une fois par plan ; la même sortie
   alimente fmi (`p1_etape2.py --p1 <sorties de Rust>`, une exécution par sujet sur la RTX, environ 1 h) et `ulf_sr`.
   Critère : celui de G4.4 amendé (tenu), avec fmi nourri par l'étape 1 de Rust pour référence. Ceci
   remplace « l'enveloppe de G4.4 élargie de l'écart dû à l'étape 1 » : la comparaison directe isole le portage de
   l'étape 2, et l'écart dû à l'étape 1 est rapporté à part (écarts aux données des deux références), sans seuil.
   Un passage de `ulf_sr` sans `--etape1` vérifie en plus que la chaîne tourne d'un bout à l'autre (écarts aux données
   rapportés).
4. **Plates-formes** : tests unitaires (modèle de bruit synthétique contre une version naïve, lecture du recalage,
   `reconstruire` sur un petit cas synthétique avec les poids gris ou aléatoires) sur macOS arm64 et Linux x86_64 ;
   critère 3 sur Metal et sur la RTX (CUDA), ce qui suppose d'avoir corrigé l'échec mémoire de G4.1 sur 11 Go ; durées
   rapportées.

## G2 : R_p et A_{p,a}, résultats (2026-11-30, en cours)

Code : `reechantillonnage.rs` (R_p, `Reechantillonneur`) et `operateur_sr.rs` (A_{p,a}, `OperateurSr`). Deux écarts à la
conception, sans effet sur les critères :
- **R_p** garde, par point natif, l'indice aplati du coin inférieur et deux poids par axe (bas, haut), mis à zéro quand
  le voisin sort du volume ; les huit coins s'en déduisent par décalage (environ 28 octets par point au lieu de 64 pour
  huit indices et huit poids). Les coordonnées sont calculées en `f64`.
- **A_{p,a}** contracte d'abord x (la seule ligne kxᵢ de la DFT par échantillon), puis y et z restreintes aux fréquences
  mesurées : environ 3 × 10⁹ opérations complexes par application, et non 2 × 10¹¹ (estimation de la conception, qui
  contractait y et z d'abord).

**Tests synthétiques** (`tests/reechantillonnage.rs`, `tests/operateur_sr.rs`) : contre des mises en œuvre naïves en
`f64` (boucles), avec rotation, déformation de lecture, repliement, sensibilités, grilles paires et impaires, paquets
incomplets : `f64` ≤ 9e-16, `f32` ≤ 1,7e-7 (CPU et Metal) ; produit scalaire, rapporté à ‖A u‖ ‖y‖ (Cauchy-Schwarz :
⟨A u, y⟩ peut être presque nul pour des vecteurs aléatoires), ≤ 5e-17 en `f64`, ≤ 2e-8 en `f32`.

**Cas de fmi, sub000, trois plans, Metal** (`tests/sr_cas.rs`, cas `1130-144807-medoxide-sr-cas`) :

| plan | R direct | R adjoint | R produit scalaire | A direct | A adjoint | A produit scalaire | durée A (direct / adjoint) |
|---|---|---|---|---|---|---|---|
| yz | 1,53e-5 | 1,54e-5 | 4,7e-12 | 2,0e-6 | 2,4e-6 | 1,1e-10 | 3,6 s / 3,4 s |
| xy | 2,07e-5 | 2,07e-5 | 1,7e-11 | 2,2e-6 | 2,3e-6 | 1,2e-10 | 3,3 s / 3,5 s |
| zx | 2,07e-5 | 2,07e-5 | 1,2e-11 | 2,0e-6 | 2,3e-6 | 1,6e-10 | 2,7 s / 3,0 s |

- **A_{p,a} : critère G2.2 tenu** sur sub000 (subB à faire quand les cas seront rapatriés).
- **R_p : critère G2.1 non tenu tel qu'écrit** (1,5–2,1e-5 pour un seuil de 1e-5). Cause établie avant toute
  correction, en refaisant le calcul de fmi en PyTorch sur CPU à partir du même cas :
  - avec les coordonnées en `f64` (celles de Rust), PyTorch s'écarte de la référence de 1,53e-5 / 2,07e-5 / 2,07e-5 :
    les valeurs de Rust, aux trois chiffres près ;
  - avec les coordonnées en `f32` (le calcul de fmi lui-même, mais sur CPU), il s'en écarte de 1,25e-5 / 1,67e-5 /
    1,57e-5 : la référence n'est pas reproductible entre CPU et CUDA à mieux que 1,7e-5 sur ce vecteur de test.
  Le vecteur `u_test` est un bruit blanc (variation de toute son amplitude d'un voxel au voisin) : un écart de position
  d'arrondi `f32` (environ 1e-5 voxel aux coordonnées utiles) y donne un écart relatif du même ordre.
  **Amendement proposé** : seuil de R_p (direct et adjoint) porté à 3 fois l'écart CPU–CUDA de la référence mesuré
  ci-dessus, soit 5e-5 ; produit scalaire inchangé (≤ 1e-5, tenu à 2e-11).
  **Décision (2026-11-30, François) : amendement accepté.** R_p tient G2.1 amendé sur sub000 (1,5–2,1e-5 ≤ 5e-5).
- **subB, trois plans, Metal** : R_p direct et adjoint 1,59e-5 / 2,20e-5 / 2,27e-5 (yz / xy / zx), produit scalaire
  ≤ 4e-11 ; A_{p,a} direct 2,0–2,2e-6, adjoint 2,3e-6, produit scalaire ≤ 6e-10. **G2.1 amendé et G2.2 tenus sur les
  deux sujets.**
- **Durées, critère G2.3 (Metal)** : R_p de l'ordre de la milliseconde ; A_{p,a} 2,7–3,6 s par application (les deux
  acquisitions). Itération HQS estimée sans le débruiteur : 6 pas de gradient conjugué × 3 plans × (direct + adjoint),
  plus le second membre et la mise à jour des sensibilités, environ 150 s, sous la limite de 300 s (4 × 75 s). Mesure
  sur la RTX à faire quand le calcul des enveloppes l'aura libérée.

## G3 : sensibilités, poids, initialisation, résultats (2026-11-30)

Code : `separable.rs` (flou gaussien et interpolation linéaire séparables, TF 3D centrée, par produits matriciels le
long de chaque axe), `poids.rs` (W, K), `sensibilites.rs` (sensibilités initiales, profil de lecture, mise à jour,
gains globaux), `initialisation.rs` (zéro-remplissage, passage vers la référence par le recalage inverse, support).
Tests synthétiques contre des versions naïves en `f64` (`tests/separable.rs`, `tests/poids.rs`, aller-retour du
recalage inverse) : `f64` ≤ 1e-15, `f32` ≤ 2,4e-7. Les sensibilités initiales calculent la partie BR (CPR de l'étape 1,
flou de 8 mm, phase) en `f64` sur le CPU, comme la référence (complex128), puis passent en `f32` sur le dispositif.

**Cas de fmi, deux sujets, Metal** (`tests/sr_cas.rs`, `g3_comme_fmi_sur_les_cas_de_p1`) :

| quantité | sub000 | subB | seuil |
|---|---|---|---|
| profil de lecture (G3.0) | ≤ 5,2e-8 | ≤ 4,3e-8 | 1e-5 |
| sensibilités initiales (G3.0) | ≤ 1,5e-6 | ≤ 2,0e-6 | 1e-5 |
| poids de zone W (G3.2) | ≤ 1,8e-7 | ≤ 1,9e-7 | 1e-6 |
| K (G3.2) | ≤ 4,8e-7 | ≤ 4,9e-7 | 1e-5 |
| initialisation (G3.3) | 7,6e-7 | 7,8e-7 | 1e-5 |
| support (G3.3) | exact | exact | exact |
| gains globaux (G3.1) | 5,8e-8 | 4,5e-8 | 1e-5 (absolu) |
| sensibilités mises à jour (G3.1) | 1,52e-5 / 2,07e-5 / 2,48e-5 | 6,7e-6 / 1,31e-5 / 9,0e-6 | 1e-5 |

G3.0, G3.2 et G3.3 sont tenus. G3.1 : gains tenus, sensibilités mises à jour au-dessus du seuil sur quatre plans sur
six (entrée : R_p z de Rust, lui-même à 2e-5 de fmi). **Non tenu tel qu'écrit.** Cause mesurée avant toute
correction, comme en G2.1 : la mise à jour de fmi (R_p z en coordonnées `f32`, `update_phases`, profil, gains globaux)
refaite en PyTorch `f32` sur CPU depuis le même état s'écarte de la sortie CUDA de la référence de 1,71e-5 / 1,81e-5 /
3,70e-5 (sub000, yz / xy / zx) et 1,04e-5 / 1,97e-5 / 0,98e-5 (subB) : du même ordre que Rust (quatre plans sur six en
dessous, deux au-dessus, de 15 % au plus). Les phases y passent par l'angle d'un flou de x, sensible là où |G(x)| est
petit.
**Amendement proposé** : seuil des sensibilités mises à jour porté à 3 fois la dispersion CPU–CUDA de la référence,
soit 1e-4 ; gains globaux inchangés (1e-5 absolu, tenus à 6e-8).
**Décision (2026-11-30, François) : amendement accepté.** G3.1 amendé tenu sur les deux sujets (≤ 2,5e-5 ≤ 1e-4).
**G3 est tenu** (G3.0 à G3.3).

## G4 : PnP-HQS, résultats (2026-11-30, en cours)

**G4.1 tenu** (`multiplan.rs` : `PlanSr`, second membre, opérateur normal, gradient conjugué ; `tests/multiplan.rs` :
solution exacte en k itérations sur un opérateur diagonal à k valeurs propres ; `tests/sr_cas.rs`,
`g4_gradient_conjugue_comme_fmi`, Metal) : depuis l'état de la première itération HQS de la référence, 6 itérations
du gradient conjugué à 3,8e-6 (sub000) et 4,8e-6 (subB) de `u_cg` (seuil 1e-4). Diagnostics : second membre 6,4e-6 /
7,1e-6, opérateur normal appliqué au bruit blanc `u_test` 1,3e-5 / 1,3e-5. Durée des 6 itérations sur Metal : 150–160 s.

**Enveloppes de la référence** (calcul `1130-144807-medoxide-sr-cas`, RTX, fmi @ 904827d ; avec a priori : trois
ré-exécutions plus la référence de P1 `1120-231000`, soit quatre ; sans a priori : deux). Écart relatif L2 du volume
final entre exécutions, et écart aux données par plan (α = 0,5) :

| | sub000 | subB |
|---|---|---|
| avec a priori, volume (α = 0,5 ; α = 1) | ≤ 1,55e-7 ; ≤ 1,46e-7 | ≤ 1,44e-7 ; ≤ 1,39e-7 |
| avec a priori, écart aux données yz / xy / zx | 1,4598 / 1,7734 / 1,4991 (identiques) | 1,3598 / 1,3998 / 1,5783 (identiques) |
| sans a priori, volume | 1,52e-6 | 0,93e-6 |
| sans a priori, écart aux données yz / xy / zx | 1,3694 / 1,6954 / 1,4248 | 1,2743 / 1,3211 / 1,5099 |

Sur un même GPU, la référence est presque déterministe : les additions atomiques ne la font varier qu'à 1e-7 (avec a
priori) ou 1e-6 (sans). Conséquences :
- **G4.3** : seuil tel qu'écrit, 1e-3 (3 fois l'écart entre exécutions, 4,6e-6, est plus petit).
- **G4.4 n'est pas applicable tel qu'écrit** : « ≤ 3 fois le plus grand écart entre exécutions » donnerait 4,7e-7,
  alors que chaque opérateur de Rust s'écarte de fmi de 1e-5 (et fmi lui-même de 2e-5 entre CPU et CUDA, G2.1 et
  G3.1). L'enveloppe mesure la reproductibilité sur un dispositif, pas la tolérance entre deux mises en œuvre.
  **Amendement proposé (avant le portage du DRUNet)** : remplacer l'enveloppe des ré-exécutions par la sensibilité de
  la chaîne à un écart de la taille de celui de Rust, mesurée sur la référence elle-même : deux exécutions de fmi avec
  les coordonnées de R_p calculées en `f64` au lieu de `f32` (la cause, établie en G2.1, d'un écart de 2e-5 par
  application). Critère : écart relatif du volume final (α = 0,5) à la référence ≤ 3 fois l'écart de ces exécutions à
  la référence ; écart aux données de chaque plan à ± 0,5 % de la référence (inchangé). Coût : environ 1 h sur la RTX
  (deux sujets, deux exécutions).
  **Décision (2026-11-30, François) : amendement accepté.**

**Seuil de G4.4 mesuré** (même calcul, deux exécutions de fmi par sujet avec les coordonnées de R_p en `f64`,
`scripts/sr_coord64.py`) : écart relatif du volume final à la référence de P1, identique pour les deux exécutions,
1,48e-6 (sub000) et 0,90e-6 (subB) à α = 0,5 (1,35e-6 et 0,74e-6 à α = 1) ; écarts aux données identiques à la
référence au quatrième chiffre. La chaîne amortit l'écart de 2e-5 par application de R_p d'un facteur 10 environ.
**Seuils de G4.4 (α = 0,5) : 4,4e-6 (sub000), 2,7e-6 (subB)** ; écart aux données de chaque plan à ± 0,5 % de la
référence. Ces seuils sont plus fins que l'écart de chaque opérateur de Rust à fmi (≈ 1e-5) : s'ils ne sont pas
tenus, on s'arrête pour décider, comme le veut la règle.

**G4.3 tenu** (`hqs.rs` : `pnp_hqs`, `mettre_a_jour_sensibilites`, `melange`, `ecart_aux_donnees` ;
`tests/sr_cas.rs`, `g4_pnp_hqs_comme_fmi`, Metal), PnP-HQS complet sans a priori (12 itérations, sensibilités mises à
jour à chaque itération) depuis l'état de départ du cas :

| | sub000 | subB |
|---|---|---|
| volume final, écart aux deux exécutions (α = 1 et 0,5) | 1,84e-5 | 2,34e-5 |
| écart aux données yz / xy / zx (exécutions de fmi) | 1,3703 / 1,6961 / 1,4248 (1,3694 / 1,6954 / 1,4248) | 1,2758 / 1,3215 / 1,5098 (1,2743 / 1,3211 / 1,5099) |
| gains globaux des plans (dernière itération) | 1,003 / 1,014 / 0,984 | 1,023 / 0,926 / 1,056 |

Seuils tenus : 1e-3 pour le volume, ± 0,5 % pour les écarts aux données (au plus 0,12 %). Durée sur Metal : 39 et
42 min (190 s par itération environ). L'écart du volume (2e-5) est celui de chaque opérateur : la chaîne sans a
priori ne l'amortit pas, alors que la référence avec a priori l'amortit d'un facteur 10 (seuil de G4.4 ci-dessus).

**G4.4 tenu** (même test, `MEDOXIDE_ULF_SR_MODE=avec`, DRUNet affiné, Metal), seuil amendé (α = 0,5) :

| | sub000 | subB |
|---|---|---|
| volume final, écart à la référence de P1, α = 0,5 (seuil) | 1,35e-6 (4,44e-6) | 0,90e-6 (2,69e-6) |
| α = 1 (seuil indicatif) | 1,25e-6 (4,05e-6) | 0,80e-6 (2,22e-6) |
| écart aux données yz / xy / zx (référence) | 1,4608 / 1,7741 / 1,4991 (1,4598 / 1,7734 / 1,4991) | 1,3613 / 1,4002 / 1,5781 (1,3598 / 1,3998 / 1,5783) |

L'écart de Rust à fmi est du même ordre que celui des exécutions de fmi en coordonnées `f64` (1,48e-6 et 0,90e-6) :
l'a priori amortit l'écart des opérateurs chez Rust comme chez fmi. Écarts aux données à 0,11 % au plus. Durée sur
Metal : 3 h 05 par sujet (débruitage 2,5D : 13 min par itération) ; la RTX reste à mesurer (G4.5), après correction
de l'échec mémoire de G4.1. **G4.1 à G4.4 sont tenus sur Metal.**

**G2.3 et G3 sur la RTX** (calcul `1130-204253-medoxide-sr-sensibilite`, CUDA) : écarts identiques à ceux de Metal
(R_p 1,5–2,3e-5, A_{p,a} 2,0–2,4e-6, sensibilités mises à jour ≤ 2,2e-5). Durées : R_p ≤ 1 ms, A_{p,a} 0,94–1,09 s par
application directe ou adjointe (Metal : 2,7–3,6 s).

**G4.1 sur la RTX : échec d'exécution, à reprendre.** Le test du gradient conjugué, lancé après ceux de G2 et G3 dans
le même processus, s'arrête sur une erreur du GPU (« The bytes were never written », allocation en échec, probablement
la mémoire de 11 Go) ; les écarts ne sont pas en cause (G4.1 tient sur Metal). À relancer seul sur la RTX, et à
corriger avant G4.3 si la mémoire manque encore.

**G4.2 tenu** (`drunet.rs` : `Drunet`, `debruiter_volume` ; `tests/drunet.rs` ; `tests/sr_cas.rs`,
`g4_drunet_comme_deepinv`, Metal), seuil 1e-4 :

| | sub000 | subB |
|---|---|---|
| lot de 8 coupes 232 × 320, poids affinés | 3,91e-7 | 3,75e-7 |
| lot de 8 coupes, poids gris de deepinv | 3,95e-7 | 3,77e-7 |
| débruitage 2,5D de max(u_cg, 0), poids affinés | 2,38e-7 | 2,29e-7 |

Durées sur Metal : 9–10 s par lot de 8 coupes, 770–790 s pour un débruitage 2,5D (780 coupes) ; c'est l'étape la plus
lente de l'itération HQS sur le Mac. Un écart à la conception : les poids ne sont pas convertis en Burnpack mais en
safetensors (`scripts/drunet_poids.py`, conversion déterministe), lus directement par `burn-store` avec renommage des
tenseurs ; le lecteur PyTorch de `burn-store` 0.22 refuse les archives des versions récentes de PyTorch (le fichier
affiné de P1), alors qu'il lit l'ancien fichier gris. Le code vérifie l'empreinte du fichier converti
(`SHA256_A_PRIORI`, source `1d8e575a…` gardée dans les métadonnées).

## G5 : chaîne `ulf_sr`, résultats (2026-12-01, en cours)

Code : `bruit.rs` (modèle de bruit, espérance de ρ), `sr.rs` (`assembler`, `reconstruire`, `lire_recalage`,
`plans_depuis_fichiers`), `etape1.rs` (méthode B et jointe sorties de `ulf_paire`, même ordre de tirages), exemple
`ulf_sr` ; scripts `recalage_h5.py`, `etape1_h5.py`, `etape1_npz.py`, `rho_fmi.py`, `g5_chaine.sh`. Un écart à la
règle, sans effet sur les critères : `Entrees` garde le k-space non fenêtré et la fenêtre, et le modèle de bruit est
calculé par l'étape 2 (`ModeleBruit::depuis_entrees`), pour que l'étape 1 n'échoue pas sur une paire sans assez de fond.

**G5.1 tenu** (`tests/sr_g5.rs`, CPU, depuis les fichiers ISMRMRD) :

| | sub000 | subB | seuil |
|---|---|---|---|
| profil du bruit (trois plans) | ≤ 2,8e-8 | ≤ 2,4e-8 | 1e-6 |
| σ_p, w_p, σ_y | ≤ 1,1e-15 | ≤ 8,9e-16 | 1e-6 |
| lignes acquises | identiques | identiques | |
| acq | ≤ 4,8e-9 | ≤ 4,1e-9 | 1e-6 |
| ρ de Rust (espérance) | 1,000631 | 1,000850 | |
| ρ de fmi, moyenne de 200 tirages (écart-type de l'estimateur) | 1,000628 (3,5e-5) | 1,000848 (3,8e-5) | |
| écart en erreurs-types | 1,24 | 1,03 | 3 |

Le profil de référence est en `float32` dans les cas : l'écart de 2e-8 est l'arrondi. La référence a tiré ρ = 1,000577
et 1,000813 : σ_HR de Rust est plus grand de 5e-5 et 4e-5 en relatif, dans la dispersion de l'estimateur de fmi.

**G5.2 tenu** (`tests/sr_g5.rs`, Metal) : depuis les fichiers ISMRMRD, l'étape 1 de P1 et le fichier de recalage,
les états de départ des cas de G4 : profil de lecture ≤ 2,6e-8, sensibilités initiales ≤ 2,0e-6, K_p ≤ 4,9e-7, R_p
direct ≤ 2,3e-5 (seuil 5e-5), A_{p,a} assemblé (b0 à 1 mm, acq) ≤ 2,5e-6, mesures identiques, initialisation 7,3e-7 /
7,5e-7, support identique, w_p et σ_y au 1e-15 (seuils 1e-5 et 1e-6).

**G5.4, tests unitaires** (`tests/bruit.rs`, `tests/sr.rs`, CPU, sans données ni poids privés) : médiane et MAD,
lissage, profil synthétique dans le fond, ρ contre un zéro-remplissage explicite par rustfft (≤ 1e-12) ; recalage HDF5
(aller-retour, refus) ; plans refusés ; `reconstruire` sur un cas synthétique (grille fine 64³), avec et sans DRUNet aux
poids aléatoires : volumes finis, écart aux données moyen 51,4 à l'initialisation, 38,6 après trois itérations. Tenus
sur macOS arm64 ; Linux x86_64 avec le calcul de G5.3.

Durée de `ulf_sr` sur Metal, une itération sans a priori (sub000) : assemblage 10 s, itération 153 s.

**G4.1 sur la RTX, relancé seul** (calcul `1201-075133-medoxide-g5-chaine`, CUDA) : 3,82e-6 (sub000) et 4,82e-6 (subB),
seuil 1e-4 ; 47 s pour les 6 itérations. L'échec mémoire venait de l'enchaînement des tests de G2 à G4.1 dans un même
processus.

**G5.3, sub000 : tenu sur CUDA et sur Metal** (calcul `1201-082454-medoxide-g5-chaine`, `scripts/g5_chaine.sh` ;
comparaison `scripts/compare_g5.py`). Étape 1 de Rust (`ulf_paire`, graine 0, CUDA : 47 + 102 s par plan, comme en
P6), la même pour fmi (`p1_etape2.py`, a priori affiné) et pour `ulf_sr --etape1` :

| | CUDA (RTX) | Metal | seuil |
|---|---|---|---|
| volume final, écart à fmi, α = 0,5 | 2,38e-6 | 2,39e-6 | 4,44e-6 |
| α = 1 | 1,96e-6 | 1,96e-6 | |
| écart aux données yz / xy / zx (fmi : 1,4641 / 1,7737 / 1,4972) | 1,4651 / 1,7744 / 1,4972 | identiques | ± 0,5 % |
| durée de `ulf_sr` (assemblage + PnP-HQS) | 47 + 6649 s | 13 + 12215 s | |

Écart dû à l'étape 1, sans seuil : fmi nourri par l'étape 1 de Rust s'écarte de la référence de P1 de 1,18e-2 sur le
volume (α = 0,5) ; écarts aux données 1,4641 / 1,7737 / 1,4972 contre 1,4598 / 1,7734 / 1,4991 (≤ 0,3 %). Durée : fmi
fait la SR en 15 min sur la RTX, `ulf_sr` en 1 h 52. Le débruitage 2,5D par le DRUNet en prend l'essentiel (≈ 490 s sur
554 par itération, estimé à partir de G4.1 à G4.4), ce que confirme la mesure ci-dessous.

**Durée du DRUNet sur la RTX** (calcul `1201-210053-medoxide-mesure-drunet`, `scripts/mesure_drunet.sh` : coupes
232 × 320, débruitage 2,5D d'un volume 230 × 230 × 320, soit 780 coupes en lots de 8) :

| | par coupe (lots de 8 / 16 / 32) | débruitage 2,5D |
|---|---|---|
| Burn 0.22.1, CUDA, tel quel | 662 / 686 / 701 ms | 494 s |
| avec `autotune` | 687 / 713 / 725 ms | 499 s |
| avec `autotune` et `fusion` | 651 / 674 / 694 ms | 481 s |
| PyTorch 2.10 (cuDNN 9.10) | 23 / 18 / 18 ms | 16,5 s |

`autotune` et `fusion` ne changent rien (± 3 %) : on ne les active pas, et G4.2 et G4.4 restent valables tels quels.
Burn est 30 fois plus lent que PyTorch sur ce réseau, et le coût par coupe croît avec la taille du lot.

**Profil par couche** (calcul `1202-000153-medoxide-profil-drunet`, exemple `profil_drunet`, `scripts/profil_drunet.sh`,
lot de 8 coupes 232 × 320, RTX). Les 56 convolutions 3 × 3 prennent 4,98 s des 5,11 s d'un passage (97 %) : 88 ms
chacune à tous les niveaux, soit 490 Gflop/s. En `f32`, burn 0.22 n'a pour elles qu'un noyau direct ; ses GEMM
implicites passent par les tensor cores, que la 2080 Ti n'offre pas en `f32`, d'où l'absence d'effet d'`autotune`.
cuDNN fait la même convolution en 2,1 à 2,9 ms (15 à 20 « Tflop/s » nominaux, au-delà du pic `f32` de la carte :
Winograd). Le reste (ReLU et sommes, convolutions 2 × 2, transposées) pèse 130 ms.

| convolution 3 × 3, lot de 8 | niveau 0 (64) | 1 (128) | 2 (256) | 3 (512) | écart à `conv2d` f32 |
|---|---|---|---|---|---|
| `conv2d` f32 (direct) | 88,2 ms | 88,8 ms | 88,2 ms | 91,6 ms | |
| im2col par 9 tranches décalées + `matmul`, f32 | 35,8 ms | 19,0 ms | 13,9 ms | 9,4 ms | 5e-7 à 1,5e-6 |
| `conv2d` f16 avec `autotune` (tensor cores) | 3,9 ms | 2,1 ms | 1,9 ms | 1,9 ms | 3,4e-4 |
| PyTorch f32 (cuDNN) | 2,5 ms | 2,1 ms | 2,3 ms | 2,9 ms | |

Le f16 dépasse à lui seul le seuil de G4.2 (1e-4) : écarté. L'im2col en f32 garde la précision et ramènerait un passage
à ≈ 1,3 s (débruitage 2,5D ≈ 125 s au lieu de 494, `ulf_sr` ≈ 40 min au lieu de 1 h 52 sur la RTX) ; il demande
1,4 Go de mémoire de travail au niveau 0. Sur Metal, même gain aux niveaux 1 à 3 (800 Gflop/s contre 220 à 280), pas
au niveau 0 (43 ms contre 15).

**DRUNet en im2col, adopté le 2026-12-02** (`drunet::conv3_im2col` pour les convolutions des blocs résiduels ; tête,
queue, convolutions 2 × 2 et transposées inchangées ; test `conv3_im2col_comme_conv2d`). Critères repris :

| | avant | im2col | seuil |
|---|---|---|---|
| G4.2, lot de 8, poids affinés (sub000 / subB, Metal) | 3,91e-7 / 3,75e-7 | 3,91e-7 / 3,74e-7 | 1e-4 |
| G4.2, débruitage 2,5D (Metal) | 2,38e-7 / 2,29e-7 | 2,37e-7 / 2,29e-7 | 1e-4 |
| G4.4 / G5.3, volume α = 0,5 (CUDA, même étape 1 que fmi) | 2,38e-6 / 2,39e-6 | 2,39e-6 / 2,38e-6 | 4,44e-6 / 2,69e-6 |
| écarts aux données (CUDA) | | identiques au 4ᵉ chiffre | ± 0,5 % |

Durées (calcul `1202-003319-medoxide-g5-im2col`, RTX) : lot de 8 coupes 1,35 s au lieu de 5,30 (168 ms par coupe,
débruitage 2,5D ≈ 131 s au lieu de 494) ; itération PnP-HQS 181 s au lieu de 555 ; `ulf_sr` sur une étape 1 donnée
2230 s (sub000) et 2249 s (subB) au lieu de 6696 et 6689, soit 37 min contre 15 pour fmi. Sur Metal, débruitage 2,5D
363–380 s au lieu de 770–790. Mémoire : la matrice im2col fait 9 fois l'entrée de la convolution ; au niveau 0,
1,4 Go pour un lot de 8 (taille de `debruiter_volume`), 5,5 Go pour un lot de 32, qui ne passe plus sur les 11 Go de la
RTX (`mesure_drunet --lots 32` en échec d'allocation). Le reste de l'écart à PyTorch tient à cuDNN (Winograd).

**G5.3, subB : tenu sur CUDA** (même calcul) : volume à 2,39e-6 de fmi à α = 0,5 (seuil 2,69e-6), 2,23e-6 à α = 1 ;
écarts aux données 1,3615 / 1,4017 / 1,5910 contre 1,3600 / 1,4012 / 1,5911 pour fmi (≤ 0,11 %) ; `ulf_sr` 62 + 6627 s.

**De bout en bout (`ulf_sr` sans `--etape1`), rapporté sans seuil.** sub000, CUDA : volume à 1,05e-2 de fmi nourri par
l'étape 1 de `ulf_paire` (9,0e-3 à α = 1) ; écarts aux données 1,4606 / 1,7740 / 1,4969 (≤ 0,24 % de fmi) ; 441 s
d'étape 1 pour les trois plans, durée totale 2 h. L'écart vient de l'étape 1, pas de l'étape 2 : `ulf_sr` tire la
graine une fois pour les trois plans, `ulf_paire` une fois par plan, et la méthode B part d'une initialisation
aléatoire. Les deux étapes 1 atteignent des pertes à ± 1 % l'une de l'autre (méthode B, yz : −0,3667 contre −0,3635 ;
jointe : −1,9075e-2 contre −1,9013e-2) mais des minima différents : b0 à 49 % / 3,6 % / 38 % (yz / xy / zx), u à
4,3 % / 0,31 % / 3,0 %. La SR en hérite à 1 % près, l'ordre de l'écart entre l'étape 1 de Rust et celle de P1
(1,18e-2). subB : volume à 1,15e-2 (1,08e-2 à α = 1) ; écarts aux données 1,3594 / 1,4019 / 1,6182 contre 1,3600 /
1,4012 / 1,5911 (zx + 1,7 %) ; étape 1 : pertes à ± 0,8 %, b0 à 32 % / 4,7 % / 33 %, u à 9,7 % / 4,8 % / 8,1 % ;
762 s d'étape 1, durée totale 2 h 08. Cette variabilité de l'étape 1 est celle de fmi (initialisation aléatoire de la
méthode B) ; elle n'est pas un critère du portage. Pour spinloop : l'étape 1 ne fixe la SR qu'à 1 % près
(déterminisme à graine égale non vérifié sur GPU).

## G6 : recalage des plans, conception (validée le 2026-12-02)

Rien n'est codé. Sans G6, `ulf_sr` prend le recalage dans un fichier HDF5 converti depuis fmi : spinloop ne peut pas
reconstruire un sujet sans passer par fmi. G6 porte le calcul du recalage, sur le modèle de G2 à G5 : critères écrits
avant le code, chaque étage comparé à fmi à entrées identiques, puis la chaîne rapportée sans seuil. La GNL (G1) reste
reportée.

### Ce qu'on porte

La chaîne de fmi @ `904827d` qui produit les recalages de la SR de référence (`registration_fine` pour sub000,
`registration_warp` pour subB) :

| Étage | Script de fmi | Entrées | Inconnues, coût |
|---|---|---|---|
| G6.1 rigide | `mo_register.py` | \|u\| de l'étape 1 des trois plans, grille isotrope 2 mm (115³, zéro-remplissage de l'axe épais) | par plan xy, zx : 8 retournements testés (translation entière par corrélation croisée FFT sur les volumes floutés à 4 mm), puis 3 angles et 3 translations par Adam sur la NCC dans le masque (flou 4 mm puis 2 mm, 150 pas chacun) |
| G6.2 échelle κ | `mo_register.py --kappa` (`register_readout_scale`) | sortie de G6.1 | κ de lecture commun aux trois plans et transformations rigides, Adam sur la somme des NCC (flou 4 puis 2 mm, 200 pas chacun) |
| SR intermédiaire 1 | `mo_sr1mm.py --registration registration_kappa.pt` | G6.2 | `ulf_sr` existant, réglages de fmi pour ce passage (α = 1) |
| G6.3 recalage fin | `mo_register_fine.py` | SR intermédiaire 1, sensibilités ré-estimées une fois | par plan xy, zx : δθ, δt, δκ_p, Adam (40 pas) sur l'attache aux données à 1 mm, blocs de 16 lignes de lecture |
| SR intermédiaire 2 | `mo_sr1mm.py --registration registration_fine.pt` (plancher 0,1, λ = 0,05, α = 1) | G6.3 | `ulf_sr` |
| G6.4 déformation | `mo_register_warp.py` | SR intermédiaire 2 | par plan (yz compris) : 18 coefficients du polynôme de degré ≤ 3 le long de la lecture native, Adam (60 pas, β = 1e-3) sur l'attache pondérée par W_p, gradient par blocs depuis le résidu pondéré |

Hors de G6 : `mo_register_dense.py` (piste non retenue par la référence), le recalage fin sur l'étape 1 de P1 de la
branche fmi `g0/sr-gnl` (en cours), et les options d'étude de `mo_sr1mm`.

Ce qui existe déjà : R_p avec rotation, translation, κ et déformation (G2), A_{p,a}, sensibilités, poids W_p (G3),
`sr::reconstruire` (G5), l'autodiff de Burn et l'Adam de l'étape 1. Reste à écrire : rééchantillonnage trilinéaire
dérivable (`grid_sample`, bords à zéro, `align_corners=True`), NCC, corrélation croisée par FFT, recherche des
retournements, et les trois boucles d'optimisation.

### API proposée (module `recalage`)

- `recaler(plans: &[PlanEntree sans recalage], reglages: ReglagesRecalage, a_priori, device, suivi)
  -> Result<BTreeMap<String, Recalage>, ErreurRecalage>` : G6.1 → G6.2 → SR 1 → G6.3 → SR 2 → G6.4 ; option pour
  s'arrêter après G6.3 (sub000 de la référence) ;
- chaque étage public à part (`rigide`, `echelle_lecture`, `fin`, `deformation`), pour les critères et pour spinloop ;
- `ulf_sr` sans fichier de recalage : appelle `recaler` ; avec `--recalage <h5>`, garde le comportement actuel ;
  `--ecrire-recalage <h5>` écrit le résultat.

### Critères proposés

Principe : chaque étage, nourri des entrées de fmi (les `joint_none.pt` des trois plans, les sorties de l'étage
précédent de fmi et la SR de départ sont sur Garage ou se recalculent avec fmi), est comparé à la sortie de fmi pour
les mêmes entrées. Les optimiseurs d'Adam sur 150 à 400 pas amplifient les petits écarts ; on mesure donc d'abord la
dispersion de fmi lui-même (CPU contre CUDA, et deux graines si un tirage intervient), et chaque seuil vaut
**max(seuil fixe, 2 × dispersion de fmi)**, règle fixée maintenant pour éviter les amendements de G2.1, G3.1 et G4.4.

1. **G6.1 rigide**, deux sujets, plans xy et zx : même retournement que fmi ; même translation entière ; puis angles
   ≤ 0,02° et translations ≤ 0,02 mm de fmi, NCC finale ≤ 1e-5 relatif. Avant les 300 pas : la perte au point de
   départ ≤ 1e-5 relatif et son gradient ≤ 1e-4 (amendé le 2026-12-02, voir les résultats de G6.3 et G6.4) ; isole
   le rééchantillonnage et la NCC de l'optimiseur.
2. **G6.2 échelle κ** : κ ≤ 1e-5 relatif ; transformations comme en 1 ; même vérification de la perte et du gradient
   au départ.
3. **G6.3 recalage fin**, à SR de départ et sensibilités identiques : perte au départ ≤ 1e-5, gradient ≤ 1e-4 relatif ;
   après 40 pas, δθ ≤ 0,01°, δt ≤ 0,01 mm, δκ_p ≤ 1e-5 relatif ; ou le déplacement induit sur la grille native,
   max ≤ 0,01 mm, qui résume les trois.
4. **G6.4 déformation**, à SR de départ identique : perte au départ ≤ 1e-5, gradient ≤ 1e-4 relatif ; après 60 pas,
   déplacement de lecture induit sur la grille native, max ≤ 0,01 mm.
5. **Chaîne** : `recaler` depuis l'étape 1 de P1 (la même que G5.3), puis `ulf_sr`, contre la SR de G5.3 (recalage de
   fmi). Écart du volume et écarts aux données rapportés, **sans seuil** : les SR intermédiaires et les 400 pas d'Adam
   cumulent les écarts admis à chaque étage. Durées rapportées (RTX, Metal).
6. **Plates-formes** : tests unitaires sur cas synthétiques (rééchantillonnage contre une version naïve, NCC,
   corrélation croisée, retrouver une transformation connue appliquée à un volume) sur macOS arm64 et Linux x86_64 ;
   critères 1 à 4 sur Metal et sur la RTX.

### Décisions (validées toutes les quatre par François le 2026-12-02)

1. **Périmètre** : les quatre étages et les deux SR intermédiaires tels quels, `mo_register_dense` exclu.
2. **sub000** : la référence s'arrête à `registration_fine` (sans déformation) ; la différence entre sujets est gardée
   (option de `recaler`).
3. **Règle des seuils** : max(seuil fixe, 2 × dispersion de fmi), dispersion mesurée avant le code (environ 1 h de RTX
   par sujet pour les deux étages à SR, quelques minutes pour G6.1 et G6.2).
4. **Entrée de G6.1** : la référence a recalé les `joint_none.pt` de `mo_joint` (étape 1 antérieure à P1), pas
   l'étape 1 de P1. Les critères 1 et 2 prennent ces fichiers ; la chaîne (5) part de l'étape 1 de P1, comme
   spinloop le fera.

## G6.1 et G6.2 : résultats (2026-12-02, en cours)

Calcul `1202-082606-medoxide-g6-cas` (RTX, `scripts/cas_recalage.sh` puis l'exemple `cas_recalage`) : fmi @ 904827d sur
CPU et sur CUDA, Rust (CUDA) nourri des entrées de fmi CUDA ; seuil = max(seuil fixe, 2 × écart CPU–CUDA de fmi).

| Mesure (Rust − fmi) | sub000 xy | sub000 zx | subB xy | subB zx |
|---|---|---|---|---|
| retournement, translation entière | identiques | identiques | identiques | identiques |
| angles (°, max) | 2,9e-5 | 8,0e-6 | 2,8e-3 | 5,0e-4 |
| translations (mm, max) | 2,1e-5 | 4,2e-5 | 4,3e-3 | 3,0e-4 |
| NCC finale (relatif) | 2,1e-7 | 2,1e-7 | 2,5e-7 | 7,2e-8 |
| perte au départ (relatif) | 0 | 1,3e-7 | 2,2e-7 | 6,7e-8 |
| gradient au départ (L2 relatif) | **7,6e-2** (seuil 4,2e-2) | **2,7e-1** (2,5e-2) | 2,0e-2 (3,3e-2) | **7,4e-2** (5,2e-2) |

G6.2 (depuis la sortie rigide de fmi) : tenu partout. κ à 1,5e-8 (sub000) et 2,9e-7 (subB) en relatif ; angles
≤ 2,5e-4°, translations ≤ 3,4e-4 mm, NCC ≤ 2,6e-7 ; perte et gradient au départ ≤ 6,6e-6. Le zéro-remplissage
(`iso2mm`) est identique à celui de fmi (écart nul en `f32`).

**Le gradient au départ de G6.1 n'est pas une mesure bien posée.** Au départ, les angles sont nuls, la permutation est
signée et la translation est un multiple entier du pas : toutes les positions rééchantillonnées tombent exactement sur
des nœuds de la grille, là où l'interpolation trilinéaire n'est pas dérivable. Le gradient y vaut la dérivée à droite
ou à gauche selon l'arrondi de chaque position : Rust prend la dérivée à droite (partie entière exacte), fmi l'une ou
l'autre selon l'arrondi des coordonnées normalisées de `grid_sample`. D'où la dispersion de fmi lui-même (1,3e-2 à
2,6e-2 entre CPU et CUDA), sans commune mesure avec celle de la perte (≤ 4e-6). Le point de départ de G6.2 n'est pas sur
les nœuds : son gradient tient à 7e-6. **Amendement (validé par François le
2026-12-02)** : la perte et le gradient de G6.1 sont évalués en un point hors des nœuds (départ décalé de
(0,37 ; −0,53 ; 0,29) mm et angles (0,01 ; −0,008 ; 0,012) rad), seuils inchangés.

**Durées** du premier passage (RTX) : 165 s par plan pour G6.1 et 670 s pour G6.2, contre 1,6 s et 6 s pour fmi. Cause :
la rétropropagation de l'autodiff de Burn sur l'interpolation (0,8 s par pas). Remplacée par le gradient analytique
(dérivées de l'interpolation, gradient de la NCC, réductions, règle de chaîne sur l'hôte en `f64`).

**Second passage, critère amendé** (calcul `1202-101650-medoxide-g6-cas2`, gradient analytique, réductions en `f32`) :
53 mesures tenues sur 54. G6.1 en 6 s par plan, G6.2 en 34 s (fmi : 1,6 s et 6 s).

| Mesure (Rust − fmi) | sub000 xy | sub000 zx | subB xy | subB zx |
|---|---|---|---|---|
| angles (°, max) | 2,9e-5 | 3,0e-5 | 3,2e-3 | 9,1e-5 |
| translations (mm, max) | 3,1e-5 | 8,2e-5 | 4,3e-3 | 3,7e-4 |
| NCC finale (relatif) | 1,6e-7 | 1,4e-7 | 2,1e-7 | 9,8e-8 |
| perte hors des nœuds (relatif) | 1,2e-9 | 5,6e-8 | 3,5e-7 | 3,4e-8 |
| gradient hors des nœuds (L2 relatif) | 8,8e-6 | 2,1e-6 | 4,5e-7 | **1,6e-5** (seuil 1,1e-5) |

G6.2 : κ à 1,2e-8 (sub000) et 7,7e-7 (subB) ; perte et gradient au départ ≤ 9,1e-7 ; angles ≤ 3,4e-4°, translations
≤ 3,0e-4 mm, NCC ≤ 2,7e-6 : tenu partout. La mesure manquée (gradient de subB zx, 1,6e-5 pour 1,1e-5) est de l'ordre
des écarts de sommation en `f32` sur 1,5 million de points (fmi lui-même : 5e-6 à 2,8e-5 selon le plan) ; les
réductions sont désormais accumulées en `f64` sur CPU et CUDA (pas sur Metal, qui n'a pas de `f64`). À refaire avec
elles.

**Troisième passage** (calculs `1202-134516-medoxide-g6-cas3` à `1202-135432-medoxide-g6-cas5`, mêmes cas de fmi) :
les réductions accumulées en `f64` sur CUDA ne changent les écarts à fmi qu'au-delà du deuxième chiffre (gradient de
subB zx : 1,62e-5 en `f64` comme en `f32`) ; les sommes ne sont donc pas en cause, et le `f64` est gardé pour le CPU
seulement. Mesure ajoutée, rapportée sans seuil : le gradient de Rust au même point, translation décalée de 1e-5 voxel
(2e-5 mm), change de 3,8e-6 (sub000 xy), 5,9e-6 (sub000 zx), 1,1e-4 (subB xy) et 7,2e-6 (subB zx) en relatif. La
dérivée de l'interpolation saute aux nœuds, et l'arrondi `f32` des coordonnées (≈ 6e-6 voxel vers l'indice 100), fait
dans un ordre différent par fmi (`grid_sample`, coordonnées normalisées) et par Rust (indices), décide du côté pour
les points tout proches : l'écart de 1,6e-5 est de cet ordre, comme la dispersion de fmi (5e-6 à 2,8e-5 selon le
plan). Durées : 11 s par plan pour G6.1 et 77 s pour G6.2, GPU partagé avec la chaîne G6.5 (6 s et 34 s seul).

## G6.3 et G6.4 : résultats (2026-12-02)

Calculs `1202-105310-medoxide-g6-fin` (fmi CUDA sur la RTX, recalage fin) et `1202-162221-medoxide-g6-fin3`
(`scripts/g6_fin2.sh`). L'optimisation de fmi sur CPU prend plus d'une journée pour la déformation (environ 10 min par
pas et par plan), et `mo_register_warp` ne tient pas sur CUDA dans les 11 Go de la RTX : la seconde exécution de fmi
est celle de la PGX (`registration_fine.pt`, `registration_warp.pt` de la référence, mêmes entrées), reprise par
`cas_recalage_fin.py --reference`, qui ne recalcule que la perte et le gradient au départ (ici sur CPU). Pour le
recalage fin, fmi sur la RTX et fmi sur la PGX concordent à 2e-5° et 2e-5 mm près. La norme du bruit `n2` de fmi est
tirée sur le dispositif (graine 0, suites différentes sur CPU et CUDA, ≈ 1e-3 relatif) : la perte et le gradient de
l'autre exécution sont ramenés au même `n2` avant de mesurer la dispersion (sans quoi elle valait 1e-3 partout).

Seuil = max(seuil fixe, 2 × dispersion de fmi). G6.3 : Rust contre fmi CUDA de la RTX ; G6.4 (subB) : Rust contre la
sortie de la PGX, perte et gradient au départ de fmi sur CUDA (RTX), dispersion = même calcul sur CPU.

| Mesure (Rust − fmi) | G6.3 sub000 xy | sub000 zx | subB xy | subB zx | G6.4 subB yz | subB xy | subB zx |
|---|---|---|---|---|---|---|---|
| perte au départ (relatif) | 2,9e-8 | 3,8e-8 | 2,7e-7 | 6,9e-7 | 5,2e-7 | 3,6e-8 | 8,4e-8 |
| gradient au départ (L2 relatif) | 3,3e-5 (seuil 1,7e-4) | 3,7e-5 (1,8e-3) | **6,3e-5 (5,0e-5)** | 3,5e-5 (9,0e-4) | 4,4e-6 (9,6e-3) | 4,8e-5 (7,0e-5) | 7,0e-5 (7,1e-4) |
| gradient de Rust, décalage 1e-5 voxel (rapporté) | 1,4e-5 | 2,5e-5 | 5,8e-5 | 1,0e-4 | 1,8e-5 | 1,1e-4 | 2,0e-4 |
| déplacement induit (mm, max ; seuil 0,01) | 3,4e-5 | 5,4e-5 | 6,4e-5 | 8,9e-5 | 2,1e-3 | 1,8e-3 | 2,1e-4 |

20 mesures tenues sur 21. Rotation, translation et échelle de lecture (rapportées) : G6.3 ≤ 1,3e-5°, 1,7e-5 mm,
2,6e-7 ; G6.4 ≤ 3,8e-5°, 5,8e-5 mm, 2,1e-6. Durées (RTX) : G6.3 90 s par plan (fmi 107 à 116 s) ; G6.4 140 s par
plan (fmi : ne tient pas sur la RTX en CUDA). Le déplacement induit de G6.4 (2e-3 mm) est plus grand que celui de G6.3
parce que la sortie de comparaison est celle de la PGX (blocs de 16 lignes, autre GPU), mais reste à 1/5 du seuil.

La mesure manquée (gradient au départ de subB xy en G6.3, 6,3e-5 pour 5,0e-5) est, comme celle de G6.1 (subB zx,
1,6e-5 pour 1,1e-5), du même ordre que la variation du gradient de Rust lui-même quand on décale toutes les positions
de 1e-5 voxel (5,8e-5 ici) : la dérivée de l'interpolation trilinéaire saute aux nœuds, et fmi et Rust n'arrondissent
pas les positions dans le même ordre. Le gradient au départ ne peut donc pas être comparé plus finement que quelques
1e-5, quelle que soit la précision des sommes (essayé : `f64`), alors que les transformations finales concordent à
1e-4 mm près.

**Amendement proposé** : seuil fixe du gradient au départ (G6.1 hors des nœuds, G6.2, G6.3,
G6.4) porté de 1e-5 à 1e-4, règle max(seuil fixe, 2 × dispersion de fmi) inchangée. Justification : la sensibilité du
gradient de Rust à un décalage de 1e-5 voxel atteint 2e-4 (G6.4 zx), et la dispersion de fmi lui-même 9e-4 (G6.3
sub000 zx). Avec cet amendement, G6.1 à G6.4 tiennent toutes leurs mesures (75 sur 75) ; sans lui, 73 sur 75.
**Décision (2026-12-02, François) : amendement accepté.** G6.1 à G6.4 amendés tenus (75 mesures sur 75) ; seuil
porté dans les exemples `cas_recalage` et `cas_recalage_fin`.

## G6.5 : chaîne `recaler` → `ulf_sr`, résultats (2026-12-02)

Calcul `1202-110934-medoxide-g6-chaine` (RTX, `scripts/g6_chaine.sh`) : `ulf_sr <sujet> calcul`, depuis l'étape 1 de
P1 (`etape1_rust` de G5.3), réglages par défaut ; sub000 sans déformation (`--sans-deformation`), subB avec. Comparé à
G5.3 (même étape 1, recalage de fmi). Sans seuil (critère 5).

| Mesure (G6.5 − G5.3) | sub000 | subB |
|---|---|---|
| positions, écart au recalage de fmi (mm, max / rms) | yz 0,12 / 0,07 ; xy 0,20 / 0,09 ; zx 0,14 / 0,08 | yz 0,23 / 0,04 ; xy 0,75 / 0,28 ; zx 0,22 / 0,08 |
| SR, écart relatif L2 (α = 1 ; α = 0,5) | 7,5e-3 ; 7,6e-3 | 1,5e-2 ; 1,5e-2 |
| écart aux données (relatif à G5.3, par plan) | +0,09 à +0,14 % | −0,02 à −0,28 % |
| durée : recalage ; SR finale ; total | 2530 s ; 2169 s ; 4764 s | 5492 s ; 2163 s ; 7736 s |

Lecture : le recalage de Rust, parti d'une étape 1 différente de celle de la référence (P1 contre `joint_none.pt` de
`mo_joint`, décision 4), retombe à quelques dixièmes de millimètre de celui de fmi (pas de la grille BR : 2 mm) ;
l'écart est le plus grand sur subB xy, le plan au plus grand mouvement (≈ 12 mm de translation). L'écart aux données
est du même ordre qu'avec le recalage de fmi, un peu meilleur pour subB. Durées sur la RTX avec le GPU partagé
(déformation de fmi sur le CPU, calculs courts de G6.1 sur le GPU) ; reprises sur la RTX libre le 2026-12-03 (section
suivante).

## G6 : critère 6 et durées sur la RTX libre (2026-12-03)

**Critère 6 : tenu.**

- **Tests synthétiques** (`tests/recalage.rs`) : verts sur Linux x86_64 et macOS arm64. CI de `main` après la fusion de
  G6, `cargo test --release`.
- **Critères 1 à 4 sur Metal** (Mac, `--dispositif wgpu`), sur les mêmes cas de fmi que sur la RTX : 75 mesures tenues
  sur 75, seuils amendés compris.
  - G6.1 et G6.2 : 27 sur 27 par sujet.
  - G6.3 : 6 sur 6 par sujet.
  - G6.4 : 9 sur 9.
  - Écarts du même ordre que sur CUDA : déplacement induit ≤ 1,1e-4 mm en G6.3 et ≤ 2,1e-3 mm en G6.4 ; gradient au
    départ ≤ 7,0e-5.

**Durées, GPU seul** : calcul `1203-083342-medoxide-g6-durees` sur la RTX, `main` @ a97c0cd, mêmes cas. Durées
par plan, sauf G6.2 (par sujet) et G6.5 (total par sujet).

| Étage | RTX (CUDA) | Mac (Metal) | fmi |
|---|---|---|---|
| G6.1 rigide | 5,4 – 6,0 s | 6,5 – 6,8 s | 1,6 – 1,7 s (RTX) |
| G6.2 κ | 34 s | 74 – 78 s | 5,8 – 6,1 s (RTX) |
| G6.3 recalage fin, 40 pas | 91 – 92 s | 204 – 216 s | 107 – 116 s (RTX) |
| G6.4 déformation, 60 pas | 140 – 143 s | 319 – 321 s | hors mémoire sur la RTX |
| G6.5 recalage (`recaler`), sub000 / subB | 2508 s / 5208 s | — | — |
| G6.5 total (recalage, assemblage, PnP-HQS), sub000 / subB | 4734 s / 7446 s | — | — |

G6.5 seul sur la RTX redonne les mêmes écarts que le 2026-12-02, à l'arrondi près :

- positions à 0,20 mm (sub000) et 0,74 mm (subB) au plus ;
- SR à 7,5e-3 et 1,5e-2 de G5.3 ;
- écarts aux données de +0,09 à +0,14 % et de −0,02 à −0,28 %.

Le partage du GPU ne coûtait donc presque rien : de 30 à 290 s sur le total. Dans le recalage, les SR intermédiaires
(≈ 2280 s chacune, PnP-HQS ; une pour sub000, qui s'arrête au recalage fin, deux pour subB) pèsent bien plus que les
étages G6.1 à G6.4 réunis (≈ 230 s pour sub000, ≈ 660 s pour subB).

G6.1 et G6.2 restent plus lents que fmi (non analysé : quelques dizaines de secondes par sujet). G6.3 est plus rapide
que fmi sur CUDA. Sur Metal, les étages sur l'attache aux données prennent environ 2,3 fois la durée sur CUDA.

## S1.1 : commande `medx ulf` (conception, 2026-12-03)

Premier jalon du branchement de la chaîne ULF sur oxide (S1, mi-janvier 2027) : la chaîne de `ulf_sr` (étape 1 de
chaque plan, `recalage::recaler`, `sr::reconstruire`, écriture) devient une fonction de bibliothèque de `medoxide-ulf`
(module `chaine`), que l'exemple `ulf_sr` et la nouvelle sous-commande `medx ulf` appellent toutes deux. Aucune méthode
ne change : les volumes doivent être ceux de `ulf_sr`.

### Ce qui change

- **`medoxide_ulf::chaine`** : `executer(ismrmrd, sortie, options, a_priori, device, journal)` ; options : graine,
  nombre d'itérations, déformation de lecture, dossier de l'étape 1 et fichier de recalage facultatifs (pour reprendre).
  Écrit toutes les sorties, y compris l'étape 1 et le recalage quand ils sont donnés (le dossier de sortie se suffit
  pour reprendre), et `provenance.json`. Les noms de fichiers viennent de `medoxide_core::contrat` (source unique,
  comme pour les commandes BIDS).
- **`medx ulf <dossier ISMRMRD> -o <sortie>`** : options `--device`, `--seed`, `--iterations`, `--stage1 <dossier>`,
  `--registration <h5>`, `--no-deformation`, `--no-prior`, `--weights <a priori>` (défaut : `MEDOXIDE_ULF_A_PRIORI`,
  vérifié par SHA-256). Noms d'options en anglais comme le reste de `medx` (`--stage1` et `--registration` pour
  `--etape1` et `--recalage` de `ulf_sr`).
- **Sorties** (dans `<sortie>`) : `sr_a1.nii.gz`, `sr_a0.5.nii.gz` (affine actuelle : diagonale, pas de 1 mm ; le repère
  de la machine et le RAS de l'ADR 0029 de Spinloop feront une PR suivante), `sr.tsv`, `recalage.h5`,
  `etape1/<plan>.h5`, `provenance.json`.
- **`medx --describe`** : entrée `ulf`. Le schéma `oxide-describe/1` ne décrit aujourd'hui que des commandes BIDS
  (guioxide, `docs/donnees.md`, section 5, « Portée ») ; `medx ulf` n'en a pas (les données ISMRMRD ne sont pas du
  BIDS). Ajouts proposés, sans changer de version (champs et valeurs nouveaux seulement) : `"bids": {"mode": "none"}`,
  cardinalités `run` (un fichier par exécution, motif relatif au dossier `-o`) et `per_plane` (`{plane}` parmi les plans
  trouvés), natures `registration` et `reconstruction` (fichiers HDF5). À faire valider côté guioxide.
- **Feature cargo `ulf` de `medx`**, activée par défaut (décision structurante, voir plus bas).

### Critères (écrits avant le code)

Règle des seuils de G6 : max(seuil fixe, 2 × dispersion), la dispersion étant celle de `ulf_sr` lui-même sur GPU
(additions atomiques).

1. **(a) Mêmes volumes que `ulf_sr`.** sub000, PGX, CUDA, depuis l'étape 1 de Rust de G5.3 (`--stage1`), sans
   déformation (comme G6.5) : `medx ulf` (branche) contre `ulf_sr <dossier> calcul` de `main` (a97c0cd), et deux
   exécutions de ce `ulf_sr` pour la dispersion. Volume (α = 1 et 0,5) : écart relatif L2 ≤ max(1e-6, 2 × dispersion) ;
   positions du recalage sur la grille native, max ≤ max(1e-4 mm, 2 × dispersion) ; écarts aux données par plan
   ≤ max(1e-6, 2 × dispersion) en relatif. Rapporté sans seuil : écart à G6.5 (même calcul, RTX).
2. **(b) Sorties déclarées écrites.** Chaque sortie de `ulf` dans `medx --describe` (table `medoxide_core::contrat`)
   existe après une exécution, sur le cas synthétique (test) et sur l'essai réel ; les fichiers écrits sont tous
   déclarés.
3. **(c) Provenance.** `provenance.json` contient : outil, version et commit de medoxide, ligne de commande et options,
   graine, dispositif, SHA-256 de chaque fichier d'entrée (ISMRMRD, et étape 1 et recalage s'ils sont donnés) et des
   poids de l'a priori, durées par étape (étape 1 par plan, recalage, assemblage, PnP-HQS, total) ; vérifié par test.
4. **(d) Plates-formes.** Tests sans données privées (cas synthétique de `tests/sr.rs` : chaîne avec étape 1 et recalage
   donnés, sorties, provenance, reprise) verts sur macOS arm64 et Linux x86_64 (CI) et Linux aarch64 (PGX) ;
   `cargo fmt`, `clippy -D warnings`.
5. **Essai réel** : `medx ulf` de bout en bout (étape 1 calculée, graine 0) sur sub000, PGX, CUDA ; durées par étape
   et écarts à G6.5 rapportés, sans seuil.

### Décision structurante : feature `ulf` de `medx`

`medx` dépendrait de `medoxide-ulf`, donc de `hdf5-metno` statique : la compilation de HDF5 demande `cmake`, que la
RTX n'a pas (`bench/chaine.sh` y compile `medx`). Proposition : feature `ulf` activée par défaut (`medx` complet
partout où `cmake` existe : Mac, PGX, CI) ; `--no-default-features` donne le `medx` d'avant (sans HDF5) là où `cmake`
manque. Autres voies : feature désactivée par défaut (aucune machine ne change, mais `medx ulf` absent d'un build
ordinaire), binaire séparé, ou `cmake` installé sur la RTX (`setup/install.sh`).

**Décision (2026-12-03, François)** : feature `ulf` activée par défaut, et `cmake` installé par `setup/install.sh`
d'oxide sur les trois architectures (apt sous Linux, Homebrew sous macOS), vérifié par `bin/oxide doctor`.

## S1.1 : résultats (2026-12-04)

Code : `chaine.rs` (`executer`, `OptionsChaine`, `APriori`, `Lancement`), sous-commande `medx ulf`, entrée `ulf` de
`medoxide_core::contrat` et de `medx --describe` ; l'exemple `ulf_sr` garde ses options et appelle `executer` ; test
`tests/chaine.rs` ; scripts `s11_essai.sh`, `s11_c.sh`, `compare_s11.py`.

**(a) Mêmes volumes que `ulf_sr` : tenu, 11 mesures sur 11** (calcul `1203-094912-medoxide-s11-essai`, PGX, CUDA,
sub000, étape 1 de G5.3, sans déformation). B : `medx ulf` (7c8c340) ; A1, A2 : `ulf_sr` de `main` (a97c0cd), lancés
en même temps ; seuil max(seuil fixe, 2 × |A2 − A1|).

| Mesure | B − A1 | A2 − A1 (dispersion) | seuil |
|---|---|---|---|
| positions yz / xy / zx (mm, max) | 6,3e-6 / 1,7e-4 / 1,6e-4 | 8,8e-6 / 1,6e-4 / 1,5e-4 | 1e-4 / 3,2e-4 / 2,9e-4 |
| volume, α = 1 / 0,5 (L2 relatif) | 7,1e-6 / 6,7e-6 | 6,4e-6 / 5,9e-6 | 1,3e-5 / 1,2e-5 |
| écarts aux données (relatif, six) | ≤ 5,4e-7 | ≤ 4,4e-7 | 1e-6 |

Sur GPU, deux exécutions de `ulf_sr` ne sont pas identiques (additions atomiques) : l'écart de `medx ulf` à `ulf_sr`
est de l'ordre de cette dispersion. Rapporté sans seuil : B (PGX) contre G6.5 (même calcul, RTX) : positions
≤ 7,2e-5 mm, volume 1,7e-5 / 1,5e-5, écarts aux données ≤ 1,1e-6 ; la chaîne est reproductible d'un GPU à l'autre au
niveau de la dispersion.

**(b) Sorties déclarées écrites : tenu.** Test `la_chaine_ecrit_les_sorties_declarees_et_la_provenance` : les fichiers du
dossier de sortie sont exactement ceux de la table (trois plans), en exécution comme en reprise ; essais réels B et C :
`sr_a1.nii.gz`, `sr_a0.5.nii.gz`, `sr.tsv`, `recalage.h5`, `etape1/{yz,xy,zx}.h5`, `provenance.json`, rien d'autre.

**(c) Provenance : tenu.** `provenance.json` : outil, version et commit (`7c8c34032fc2` pour B), ligne de commande,
options (graine, itérations, extension, plancher, α, déformation, reprise, a priori), dispositif, plans, SHA-256 des six
fichiers ISMRMRD, des étapes 1 reprises et du recalage repris, chemin et SHA-256 des poids de l'a priori, durées
(étape 1 par plan, recalage, assemblage, PnP-HQS, total). Vérifié par le test sur le cas synthétique et lu sur B et C.

**(d) Plates-formes : tenu.** `cargo fmt`, `clippy -D warnings` (avec et sans `--no-default-features` pour `medx`),
`cargo test --release` : CI verte (macOS arm64, Linux x86_64), vert sur la PGX (Linux aarch64, calcul
`1203-092832-medoxide-s11-tests`).

**Essai réel, durées par machine** (sub000, CUDA, sans déformation ; rapportées sans seuil) :

| Exécution | Machine | Étape 1 (3 plans) | Recalage | SR finale (assemblage + PnP-HQS) | Total |
|---|---|---|---|---|---|
| B, `medx ulf --stage1` | PGX (CPU chargé par des `surfx run`) | reprise | 5605 s | 21 + 4894 s | 10 547 s |
| A1, A2, `ulf_sr` de `main` | PGX, deux à la fois | reprise | 13 778 / 13 918 s | 42 + 12 932 / 43 + 12 971 s | 26 820 / 26 970 s |
| C, `medx ulf` puis reprise `--stage1` | RTX (libre) | 169 + 179 + 199 s | 3781 s | 64 + 3252 s | 546 + 7111 s |
| G6.5, `ulf_sr` (rappel) | RTX (GPU partagé) | reprise | 2530 s | 2169 s | 4764 s |

Le GB10 de la PGX est ici 1,5 à 2 fois plus lent que la 2080 Ti pour la SR (itération PnP-HQS ≈ 400 s contre
≈ 270 s), avec un CPU partagé ; la RTX libre est elle-même plus lente que lors de G6.5 (recalage 3781 s contre 2530 s),
sans explication pour l'instant.

**C contre G6.5** (étape 1 calculée par `medx ulf`, graine 0, au lieu de celle de G5.3) : positions à 0,05 / 0,63 /
0,43 mm (yz / xy / zx), volume à 1,3e-2 / 1,4e-2 (α = 1 / 0,5), écarts aux données à moins de 0,5 % (1,5048 / 1,8061 /
1,5275 à α = 1). C'est l'ordre déjà vu en G5 (« de bout en bout ») : l'étape 1 fixe la SR à 1 % près.

**Mémoire sur la RTX (11 Go) : limite connue, non corrigée.** La chaîne d'un seul tenant (étape 1 calculée puis
recalage dans le même processus) manque de mémoire GPU dans la première SR intermédiaire du recalage : calculs
`1203-173317-medoxide-s11-c` (154 Mo refusés) et `1204-204303-medoxide-s11-c4` (1,37 Go refusés, étape 1 en
150 + 145 + 145 s, RTX seule). `ulf_sr` a la même limite (même ordre des étapes) ; G6.5 n'y était pas exposé, son
étape 1 étant reprise. Essayé sans succès : `device.memory_cleanup()` après l'étape 1 (68d4251, annulé ensuite) ; les
pools de CubeCL gardent ce que l'étape 1 a alloué. Contournement : deux appels, l'étape 1 puis la reprise
`--stage1 <sortie>/etape1` dans un nouveau processus (C : calculs `1203-173317-medoxide-s11-c` puis
`1203-175159-medoxide-s11-c2`). Sur la PGX (128 Go) et sur Metal, la question ne se pose pas. Suite possible :
`medx ulf` qui lance l'étape 1 dans un processus fils.

## G1 : GNL (non-linéarité des gradients), conception (2026-12-04)

Rien n'est codé. La GNL entre dans la chaîne de `medx ulf`. Le modèle est celui de Lucile, v2-final : un fichier JSON
privé, harmoniques solides réelles l ≤ 4, R0 = 160 mm, repère des voies de gradient. Il n'est **jamais** dans le dépôt
ni dans un message : medoxide lit un chemin donné (`--gnl <modele.json>` ou `MEDOXIDE_ULF_GNL`), et seule son empreinte
SHA-256 va dans `provenance.json`.

### Références

- **Modèle et évaluation** : fmi `main`, `jungle/lucile/distortion_correction/gnl_clean/`. `gnlcal/harmonics.py` définit
  S_lm(r) = (|r|/R0)^l Y_lm(θ, φ) avec les harmoniques sphériques réelles orthonormées (m > 0 : √2 (−1)^m Re Y_l^m ;
  m < 0 : √2 (−1)^m Im Y_l^|m| ; S_1,−1 ∝ y, S_10 ∝ z, S_11 ∝ x). Le déplacement est d_k(r) = Σ c[k][lm] S_lm(r), en mm,
  pris à la position vraie r ; la position encodée est q = r + d(r).
- **Correction par paire** (« two-step ») : `gnlcal/correct.py`, `run_correction.py`. L'image de la paire, B0 retiré et
  GNL encore présente sur la grille encodée q, est ramenée par out(r) = I(q(r)) · det ∇q, avec q = r + d(r), une seule
  interpolation B-spline cubique (`scipy.ndimage.map_coordinates`, ordre 3).
- **GNL dans R_p** (variante A de G0) : fmi `g0/sr-gnl` @ `bea9a12`, `jungle/francois/super_resolution/mo_gnl.py`. R_p lit
  u (positions vraies) en chaque voxel natif q par r(q) = G⁻¹(q), avec G(r) = r + d(r) inversé par Newton (jacobien par
  différences centrées, h = 0,5 mm) sur une grille grossière de 4 mm. Le déplacement r − q et le poids
  1 / det ∇G(r(q)) sont ensuite interpolés de façon trilinéaire. Le poids est nul là où det ∇G ≤ 0,1 ou là où Newton
  ne converge pas (au-delà de x ≈ +105 mm). L'option `x_max` ramène la correction à zéro (raccord cosinus).

### Décisions (François, 2026-12-04)

1. **Les deux.** La variante A de G0 entre dans R_p de la SR : l'attache reste aux k-spaces bruts. Le « two-step » de
   Lucile sert de sortie de contrôle par plan, en parité avec `run_correction.py`.
2. **l ≥ 2 seulement dans R_p.** Les termes l = 1 ne sont pas appliqués ; κ du recalage G6 les absorbe, comme dans G0
   (κ ≈ moment de phase joué ×1,107 de la TSE de Magripy, `oxide/claude/ulf-modele-direct-unifie.md`). `l_min` reste
   un réglage (défaut 2).
3. **Validation sur les séances fantôme Spinloop** (Garage, postérieures à la calibration du 29/10), contre le CT de
   référence (`garage:spinloop/exams/references/promri-170-90/ground-truth-2026-07/`), sans attendre les séances
   TSEv2 du 2/11. **Voir « Données de validation » plus bas : aucune séance du 9 au 12/11 ne s'y prête.**

### Remise à l'échelle des termes l = 1 : pas nécessaire, mais il reste une question d'échelle

Avec l ≥ 2 seulement, la partie linéaire du modèle n'est pas appliquée : il n'y a rien à ramener à l'échelle de l'état
calibré. Il reste un effet du second ordre. Les termes l ≥ 2 sont évalués aux positions natives nominales, et ces
positions dépendent de l'échelle d'encodage de la séquence.
- Pour la TSEv2 de Magripy, qui a servi à l'ajustement, le moment de phase joué vaut 1,107 fois le moment demandé.
- Pour Spinloop, il vaut le moment demandé à 0,2 % près (`docs/machine/phase-moment-report.md`).

Le modèle est ajusté en positions vraies : l'effet ne porte que sur le point où d est lu, pas sur ses coefficients. Il
reste borné par |∇d| × (κ − 1) × |r|. Il sera mesuré (critère 2) et noté.

### Conception

- **Module `gnl`** dans `medoxide-ulf`. `ModeleGnl` (lecture du JSON, contrôle du repère, `l_min`), évaluation des S_lm
  en `f64` sur l'hôte (polynômes homogènes de degré ≤ 4 : formules fermées, ou récurrence des fonctions de Legendre
  associées), `deplacement(r)`, jacobien.
- **R_p.** `GnlNative` comme dans G0 : inversion de G par Newton sur une grille grossière de 4 mm qui couvre la grille
  native, puis interpolation trilinéaire du déplacement et du poids. C'est le point d'insertion prévu dans le calcul des
  coordonnées sources de R_p depuis G2. L'adjoint suit sans changement (même interpolation, même poids).
- **Contrôle « two-step »** : pour chaque plan, u de l'étape 1 ramenée par q = r + d(r), B-spline cubique, × det ∇q.
  Sortie `gnl/<plan>.nii.gz` de `medx ulf --gnl`, avec le déplacement `gnl/<plan>_d_mm.nii.gz`. `l_min` est réglable pour
  la parité (1 comme `run_correction.py`, 2 comme R_p).
- **`medx ulf --gnl <modele.json> [--gnl-lmin 2] [--gnl-xmax <mm>]`** ; `provenance.json` reçoit l'empreinte du modèle,
  `l_min` et `x_max`, jamais les coefficients.
- **Lecture du JSON.** Le workspace n'a pas de lecteur JSON (`medoxide_core::json` ne fait qu'écrire). Deux voies :
  `serde_json` en dépendance directe (il est déjà dans `Cargo.lock`, tiré par Burn), ou un petit lecteur dans
  `medoxide_core::json`. **Décision (François, 2026-12-04, 21:34 UTC) : `serde_json`** en dépendance directe de
  `medoxide-ulf` (déjà dans `Cargo.lock` par Burn).

### Critères (écrits avant le code)

1. **Harmoniques** : S_lm de Rust contre `harmonics.solid_harmonics` (scipy) sur 2000 points tirés dans une boule de
   200 mm (cas versionné, `scripts/cas_gnl.py`), l ≤ 4 : écart ≤ 1e-12 relatif en `f64`. d(r) du modèle v2-final : ≤ 1e-12 mm près.
2. **Carte de déplacement et inversion** : sur la grille native de chaque plan de sub000 (géométrie seule),
   déplacement r(q) − q de `GnlNative` contre celui de `mo_gnl.GnlNative.displace` (fmi `g0/sr-gnl`) : ≤ 1e-6 mm
   (max) ; poids ≤ 1e-6 relatif ; mêmes voxels à poids nul. Rapporté sans seuil : l'effet d'une erreur d'échelle
   d'encodage de 10,7 % (κ − 1) sur d, dans la région de la tête (x ≤ 105 mm).
3. **R_p avec GNL** : contre `FoldedResampler` de fmi `g0/sr-gnl` (même recalage, l_min = 2), direct et adjoint
   ≤ 1e-5 relatif (seuil de G2.1) ; produit scalaire ≤ 1e-12 en `f64`.
4. **Contrôle « two-step »** : à u de l'étape 1 identique, image ramenée contre `correct.correct_volume` (two-step) :
   seuil fixé après une mesure `f32` / `f64` de la référence elle-même (attendu : ≤ 1e-5 relatif dans l'objet).
5. **SR avec GNL** : sur sub000 (données antérieures à la calibration, comme G0), `ulf_sr` / `medx ulf --gnl` avec le
   recalage de fmi contre `mo_sr1mm --gnl` de G0 : critère de G4.4 (enveloppe des ré-exécutions de fmi). Isole le
   portage de la question de validité des données.
6. **Validation géométrique** : erreur aux patchs du CT, comme dans `correction_results.ipynb`, sur une séance
   postérieure à la calibration ; **en attente de données** (plus bas).
7. **Plates-formes** : tests sans données privées (S_lm contre des formules cartésiennes, inversion sur un modèle
   synthétique, R_p avec un champ synthétique, produit scalaire) sur les trois architectures.

### Données de validation : aucune séance multi-plans reg/inv du 9 au 12/11

Inventaire des `raw.h5` de `garage:spinloop/exams/phantom/promri-170-90` (en-têtes ISMRMRD : matrice, `axes`,
`read_sign`), du 9 au 12/11 :
- les acquisitions 3D (115 × 115 × 45 ou 230 × 115 × 45) sont toutes dans le seul plan `yzx`, et toutes en lecture
  normale (`read_sign` = 1) : ce sont des répétitions, pas des paires reg/inv ;
- les seules paires de polarités opposées sont `x-read-pos` / `x-read-neg` : 115 × 32 × 16, axes `xyz`, basse
  résolution, un plan.

Il n'y a donc ni paire reg/inv en 3D, ni trois plans : ni l'étape 1 (qui veut une paire), ni la SR (qui veut trois
plans) ne tournent sur ces séances. Plus tard, le 27/11 (séances `T0715`, `T0753`, `T0824`, `T1143` / `T1217`), il y a
des paires 3D reg/inv 230 × 115 × 45 (lecture suréchantillonnée ×2), dans le seul plan `yzx`. Elles permettraient une
validation par plan (étape 1, contrôle « two-step », erreur aux patchs du CT), pas la SR. Le choix est posé à François.

**Décision (François, 2026-12-04, 21:34 UTC) : (a) + (b).** Tout de suite, validation plan par plan sur les paires 3D
reg/inv `yzx` du 27/11 : étape 1, contrôle « two-step », erreur aux patchs du CT. La validation de la SR avec GNL se
fera sur une séance fantôme Spinloop dédiée, trois plans en reg/inv : celle du jalon S1, à préparer côté Spinloop.
Le critère 6 se lit donc par plan pour l'instant.

## G1 : résultats (2026-12-04, en cours)

**Critère 1, harmoniques : tenu** (`tests/gnl.rs`, cas `tests/donnees/gnl_harmoniques.h5` écrit par
`scripts/cas_gnl.py` avec fmi `main`) : écart relatif L2 à `solid_harmonics` 6,8e-16 sur 2000 points, l ≤ 4, origine
comprise. Évaluation par la récurrence cartésienne (sans angles), contrôlée aussi contre les formules de l ≤ 2 (1e-15),
le laplacien nul et l'homogénéité de degré l. Le déplacement d(r) du modèle v2-final attend la lecture du JSON
(décision sur `serde_json`).

**Critère 2, G⁻¹ sur la grille native : tenu** (calcul `1204-223957-medoxide-g1-c2`, RTX ; cas
`scripts/cas_gnl_native.py`, fmi `g0/sr-gnl` @ bea9a12, en `float64`, modèle v2-final, l_min = 2 ; fichiers de cas
privés, hors du dépôt). Grilles natives étendues de G0 (yz 230 × 230 × 320, xy 230³, zx 230 × 320 × 230), un point sur
cinq :

| | yz | xy | zx | seuil |
|---|---|---|---|---|
| position vraie, écart max (mm), sans x_max | 5,6e-8 | 3,2e-14 | 5,6e-8 | 1e-6 |
| idem, x_max = 105 mm (raccord 20 mm) | 1,1e-13 | 3,2e-14 | 1,1e-13 | 1e-6 |
| poids, écart relatif max (sans x_max ; avec) | 2,2e-13 ; 1,1e-14 | 1,5e-13 ; 6,8e-15 | 2,2e-13 ; 1,1e-14 | 1e-6 |
| poids nuls différents | 0 | 0 | 0 | 0 |
| grille grossière sans antécédent fiable | 0,39 % | 0 | 0,39 % | |

L'écart de 5,6e-8 mm est la tolérance de Newton (1e-6 mm) traversée dans un ordre d'opérations différent, aux points
proches de la zone non inversible. Inversion : 3 à 4 s par plan sur un cœur.

**Échelle d'encodage (rapporté sans seuil).** Sur une boule de 100 mm (x ≤ 105 mm), le modèle donne |d| (l ≥ 2) de
1,29 mm en médiane et de 7,9 mm au plus. Si les positions natives nominales sont fausses de 10,7 %, d change :
- sur l'axe y seul : 0,11 mm en médiane, 0,53 mm au P95, 0,94 mm au plus ;
- sur l'axe z seul : 0,14 / 0,73 / 1,31 mm ;
- sur les trois axes : 0,45 / 1,31 / 2,91 mm.

Pour les séances Spinloop (moment de phase à 0,2 %), les positions nominales sont justes : la remise à l'échelle n'est
pas nécessaire, comme décidé. Pour les données de la TSE de Magripy (sub000, subB, comme dans G0), d est lu à des
positions de phase fausses de 10,7 %. C'est une erreur de l'ordre du demi-millimètre, que la variante A de G0 avait
aussi ; le critère 5 la reproduit à l'identique.

**Critère 3, R_p avec GNL : non tenu tel qu'écrit, tenu au seuil amendé de G2.1** (calcul
`1204-224828-medoxide-g1-c3b`, RTX, CPU ; cas `scripts/cas_gnl_rp.py`, `FoldedResampler(..., gnl=GnlNative(...))` de
fmi `g0/sr-gnl` en `float32`, recalage de fmi de sub000, grille de référence étendue à 320, l_min = 2, sans x_max ;
fichier de cas privé) :

| | yz | xy | zx | seuil écrit | seuil amendé de G2.1 |
|---|---|---|---|---|---|
| direct (L2 relatif) | 4,6e-6 | 5,7e-6 | 5,6e-6 | 1e-5 | 5e-5 |
| adjoint | 1,19e-5 | 1,18e-5 | 1,45e-5 | 1e-5 | 5e-5 |
| produit scalaire, `f64` (modèle synthétique, `rp_gnl_produit_scalaire`) | ≤ 1e-12 | | | 1e-12 | |

Le critère renvoyait au « seuil de G2.1 » en recopiant sa valeur d'origine (1e-5). G2.1 a été amendé à 5e-5 le 30/11
pour la même cause : fmi calcule les coordonnées de `grid_sample` en `float32`, alors que Rust les calcule en `f64`
(sans GNL, R_p était à 1,5–2,1e-5 de fmi). Avec la GNL, la position vraie interpolée par `GnlNative` passe aussi par le
`float32` de PyTorch dans fmi. **Amendement proposé** : seuil du critère 3 = celui de G2.1 amendé (5e-5), produit
scalaire inchangé.
**Décision (François, 2026-12-05, 06:54 UTC) : amendement accepté.** Critère 3 tenu au seuil de 5e-5 (direct 5,7e-6,
adjoint 1,5e-5 au plus).

**Critère 4, contrôle « two-step » : tenu.** `gnl::corriger_two_step` : q = r + d(r) en chaque voxel, det ∇q par
`numpy.gradient`, B-spline cubique de `scipy.ndimage.map_coordinates(order=3, mode="constant")` reproduite (préfiltre
de bord en miroir, coefficients prolongés en miroir, zéro hors de [0, n − 1]). Les deux calculs sont en `f64` : la
mesure `f32` / `f64` prévue pour fixer le seuil n'a pas lieu d'être.
- B-spline seule contre scipy, 500 points dedans et dehors : 1,1e-15.
- Cas synthétique versionné (`scripts/cas_gnl_two_step.py synthetique`, modèle synthétique) : image 7,8e-16 (l_min = 1)
  et 7,5e-16 (l_min = 2), det ∇q 3e-15.
- Étape 1 de sub000, plan yz, modèle réel, l_min = 1 comme `run_correction.py` (calcul `1205-075756-medoxide-g1-c4`,
  cas privé) : 1,0e-15, en 0,2 s.

**`medx ulf --gnl <modele.json> [--gnl-lmin 2] [--gnl-xmax <mm>]`** (ou `MEDOXIDE_ULF_GNL`) : la GNL entre dans R_p de
toutes les SR de la chaîne (finale et intermédiaires du recalage) ; chaque plan reçoit le contrôle `gnl/<plan>.nii.gz`
(module de l'étape 1 corrigée, ordre x, y, z du repère des gradients, pas natifs). Sortie facultative de la table du
contrat (`requise: false`). La GNL exclut la déformation de lecture (refus sans `--no-deformation`). `provenance.json` :
chemin et SHA-256 du modèle, `l_min`, `x_max`, durée du contrôle ; jamais les coefficients (test
`la_chaine_avec_gnl_ecrit_le_controle_two_step`).

**Critère 6 par plan : mesure précisée avant le calcul (2026-12-05).** Le notebook de Lucile ne chiffre pas d'erreur
aux patchs ; son README compare les images corrigées à l'IRM 1,5 T posée (NCC, Dice). Mesure retenue, celle de
`mo_phantom_deformation.py` de G0 (blocs) adaptée à un seul plan :
- **Images.** Pour chaque paire 3D reg/inv `yzx` du 27/11 : |u| de l'étape 1 (B0 retiré, GNL présente) et |u| corrigée
  par le « two-step » (l_min = 2), rééchantillonnées à 1 mm dans le repère des gradients (B-spline cubique).
- **Référence.** L'IRM 1,5 T du fantôme sur la grille du CT (`phantom_MRI04_iso1mm_N4.nii.gz`, vérité terrain
  2026-07). Elle est posée sur chaque image par un recalage rigide (48 permutations signées essayées par corrélation,
  puis affinage SimpleITK), dans la région x ≤ 105 mm.
- **Blocs.** Blocs de 24 mm tous les 8 mm dans le fantôme ; décalage par corrélation croisée (recherche ± 12 mm,
  affinage parabolique) ; on garde les blocs structurés (pic de NCC > 0,6), comme G0.
- **Ce qu'on rapporte.** RMS, P95 et maximum de |d| sur les blocs x ≤ 105 mm, avant et après la GNL, par paire.
- **Critère.** Le RMS après la GNL est plus petit qu'avant sur chaque paire. Les chiffres sont rapportés tels quels.
  L'erreur résiduelle mêle B0 et recalage rigide ; il n'y a pas de seuil absolu, faute de référence de dispersion.


## Tour de Spinloop et G1 (GNL) : conception et critères (2026-12-03)

Demande de François (projet Spinloop, 3 déc.) : reconstruire de bout en bout un tour de référence joué par Spinloop
(S31, 3 déc., fantôme : trois orientations, une paire T1w A et une paire TSEv4 Leiden dans chacune, 12 volumes sur 12),
avec la GNL de l'équipe. Deux écarts à ce que la chaîne savait faire, et la GNL.

**1. Les orientations de Spinloop.** La chaîne ne connaissait que les plans de fmi (`yz`, `xy`, `zx` : lectures selon
y, x et z). Le tour de Spinloop ne lit jamais selon x : o1 = `yz`, o2 = `zx`, o3 = `yx` (lecture y, phase 1 x, phase 2 z).
La permutation des axes ([`recalage::permutation_plan`]) et l'axe replié ([`sr::axe_repli`]) ne sont plus une table :
ils se déduisent des lettres du plan ([`sr::axes_du_plan`] : lecture, phase 1, puis l'axe restant ; la référence est
rangée (y, z, x) comme le plan yz, et l'axe replié est celui qui code x en phase). Les trois plans de fmi redonnent
exactement l'ancienne table (test `plans_de_spinloop`), donc rien ne change pour eux. Les six permutations sont
acceptées ; `yz` reste la référence obligatoire. Pour `yx`, x est la phase 1 (axe natif 1, replié), le plan est carré
(115 × 115 × 45) comme l'exige `iso2mm`.

**2. G1 : la GNL appliquée au volume super-résolu** (module [`gnl`], options `--gnl…` de `ulf_sr`). La conception de
G2 prévoyait d'insérer la GNL dans le calcul des coordonnées sources de R_p. Plus simple et équivalent au rééchantillonnage
près : le déplacement d(r) vient des seules bobines, il est le même pour les trois plans (lus ou codés en phase) et ne
change pas avec la polarité (Baldwin 2007 ; Quillien, fmi). Les plans étant recalés sur le plan yz, lui-même déformé, la
SR rend l'objet vu à travers d : on le ramène sur la grille vraie par rappel, V(r) = V_d(r + d(r)) · det(I + ∇d(r)),
comme `correct_pair.py` de fmi sans son terme B0 (déjà traité par A_{p,a}). Convention : celle de `spinloop_calib.gnl`
(ADR 0035 de Spinloop : harmoniques solides réelles sans phase de Condon-Shortley, signes par axe), modèle désigné par
son empreinte (`--gnl-sha256`), jamais versionné. Repère de la référence : axes (y, z, x) de la machine, 1 mm, indice
N/2 au centre du champ de vue (`--gnl-centre`, l'isocentre par défaut), indice croissant avec la coordonnée de la
machine (convention de l'export de Spinloop, `spinloop_recon.ulf_pairs` : phases tournées pour que l'indice croisse
avec k). Au-delà de `--gnl-limite-x` le long du tunnel (valeur de la machine, privée), d est gelé à sa valeur à la limite.
`--gnl-sans-lineaire` retire les termes l = 1 : ils sont relatifs aux échelles des gradients des données de l'ajustement
(TSEv2), alors que l'état calibré de Spinloop porte ses propres échelles (M11) ; la lecture, elle, est en plus recalée
par κ.

Ce qui n'est pas vérifié : que l'indice de la référence croisse bien avec chaque coordonnée de la machine pour des
fichiers de Spinloop (un signe faux sur un axe appliquerait d au point symétrique). Sur le fantôme centré de S31, d reste
sous le millimètre (moins de 1 mm à moins de 80 mm de l'isocentre selon le modèle) : la correction y est petite, et
cette donnée ne peut pas trancher le signe ; un placement décentré le pourrait.

**Critères (écrits avant le code).**

1. Parité de d(r) avec `spinloop_calib.gnl` : coefficients synthétiques et d(r) attendus versionnés dans les deux dépôts
   (`tests/donnees/gnl_parite.json`, `python/spinloop-calib/tests/data/gnl_parity.json` de Spinloop), deux jeux de signes,
   26 points : ≤ 1e-9 mm.
2. Correction d'un volume : un modèle nul rend le volume ; un modèle d'échelle pure (l = 1) donne la dilatation attendue,
   jacobien compris (≤ 1e-5 relatif) ; au-delà de la limite, le déplacement est gelé.
3. Plans : les permutations et axes repliés de fmi inchangés ; `yx` → permutation [0, 2, 1], axe replié 1.
4. Le modèle est refusé s'il n'a pas l'empreinte demandée, avant tout calcul.
5. Tour S31 sur la RTX (`scripts/ulf_tour.sh`, lancé par `spinloop_recon.tour run`), rapporté sans seuil : écart aux
   données par plan, recalage (NCC, κ), bilan de la GNL (|d| max et rms dans l'objet, det min).

**Résultats des critères 1 à 4 (2026-12-03)** : `tests/gnl.rs`, 6 tests verts (Linux x86_64, CPU) ; parité au 1e-9 mm
sur les 52 valeurs (26 points × 2 jeux de signes) ; dilatation à 1e-5 près, det = 1 + a à 1e-9.

## M1 : profil de bruit en miroir pour inv, conception (validée le 2026-12-03)

fmi a changé l'estimation du profil de bruit le long de la lecture (commit `ae6d2e7`, branche
`fix/noise-profile-mirror`, pas encore dans `main` de fmi). Le portage suit fmi @ 904827d, qui précède ce changement.

**Pourquoi.** inv est acquise avec la lecture inversée. Le profil du filtre du récepteur y est donc le miroir de celui
de reg (x ↔ N−1−x). fmi le mesure ainsi :

- corrélation des profils propres de reg et de inv : 0,99 – 1,00 après miroir, contre 0,71 – 0,91 au même indice ;
- mesure faite en yz et zx, sur les deux sujets.

L'ancienne estimation regroupait reg[x] et inv[x], et appliquait aux deux acquisitions ce profil symétrisé, faux pour
chacune.

**Référence.** fmi @ 904827d, plus les seules parties de `ae6d2e7` qui touchent la chaîne : `utils_denoise.py` et
`super_resolution/mo_sr1mm.py`. Le correctif s'applique sans conflit sur 904827d (vérifié). Les cas de test sont
produits par `cas_sr.sh`, avec une option qui applique le correctif à l'extraction de fmi.

### Ce qui change dans medoxide-ulf

Inventaire, fait sur 904827d plus le correctif :

1. **`bruit::profil_bruit`** : regroupe reg[x] et inv[N−1−x]. L'image et le fond de inv sont retournés le long de la
   lecture. Le profil est rendu dans l'orientation de reg.
2. **`ModeleBruit::profil_de(acq)`** : `reg` (tel quel), `inv` (retourné) ou `paire` (moyenne quadratique des deux :
   √((p² + p̃²)/2), où p̃ est le profil retourné).
3. **σ dans l'objet** (`sigma_objet`, donc w_p et σ_y) : calculé avec le profil `paire`, comme `estimate_sigma` de fmi.
   Il change, parce que le masque de l'objet n'est pas symétrique le long de la lecture.
4. **Profil appliqué aux sensibilités** : un profil par acquisition. Celui de inv est retourné sur la grille BR (115
   positions), puis interpolé sur la grille 1 mm, comme `Plane.readout_profiles` de fmi. Concerne :
   - la SR (`MultiPlan.profil` devient une paire) ;
   - le recalage fin et la déformation, qui reprennent ces sensibilités.
5. **Code inchangé, valeurs changées**, puisque le profil estimé change :
   - ρ (`rapport_sigma_hr` : fmi tire le bruit de reg) ;
   - normes du bruit (écart aux données, `n2` du recalage) : elles ne dépendent que de la somme de p², que le miroir
     conserve.
6. **Non touchés** :
   - l'étape 1, qui ne lit pas le modèle de bruit ;
   - les simulations de fmi (`--simulate-from`, `utils_sim`…), qui ne sont pas portées.

### Critères (écrits avant le code)

Règle de G6 : max(seuil fixe, 2 × dispersion de fmi entre CPU et CUDA).

1. **Modèle de bruit**, deux sujets, trois plans, contre fmi corrigé :
   - profil ≤ 1e-6 ;
   - σ_p, w_p et σ_y ≤ 1e-6 ;
   - ρ comme au critère 1 de G5.
2. **Sensibilités** :
   - initiales, avec les profils reg et inv : ≤ 1e-5 (G3.0) ;
   - mises à jour : ≤ 1e-4 (G3.1 amendé) ;
   - état de départ des cas de G4 : ≤ 1e-5 (critère 2 de G5).
3. **Recalage fin et déformation** : perte au départ ≤ 1e-5 et gradient au départ ≤ 1e-4, comme G6.3 et G6.4 amendés,
   sur des cas refaits avec fmi corrigé.
4. **Synthétique**, tests sans données :
   - un profil asymétrique tiré pour reg et retourné pour inv est retrouvé (corrélation > 0,99, comme le contrôle
     synthétique de `check_noise_profile.py` de fmi) ;
   - `profil_de` contre une version naïve ;
   - un profil symétrique donne le même résultat qu'avant le changement.
5. **Chaîne**, rapportée sans seuil. `ulf_sr` (étape 1 de G5.3, recalage de fmi) est comparé :
   - à la même chaîne sans le miroir (G5.3) : effet du changement sur le volume et sur les écarts aux données par plan ;
   - à `p1_etape2.py` de fmi corrigé, nourri par la même étape 1 : critère de G4.4 amendé, si une exécution de fmi
     par sujet sur la RTX (≈ 1 h) est retenue.
6. **Plates-formes** : tests verts sur la CI (Linux x86_64, macOS) ; critères 1 à 3 sur la RTX (CUDA) et sur Metal.

### Décisions (validées par François le 2026-12-03)

- **Option ou remplacement.** Retenu : le miroir remplace l'ancienne estimation, sans option, comme dans fmi.
  Alternative écartée : une option `--profil-commun` pour retrouver les sorties d'avant ; G5.3 et G6.5 resteraient alors
  reproductibles sans revenir à un ancien commit.
- **Référence de la chaîne (critère 5).** Retenu : fmi corrigé est exécuté sur la RTX (≈ 1 h par sujet), en plus de
  l'effet du miroir (Rust contre Rust).
- **Moment de la fusion.** S1.1 (`ulf/medx-ulf`, en cours dans une autre session) touche `sr.rs` et `ulf_sr`. M1 sera
  rebasé sur S1.1 si S1.1 est fusionné avant.

## M1 : résultats (2026-12-03 au 2026-12-06)

Calculs sur la RTX : `1203-135014-medoxide-m1` (`scripts/m1.sh`, critères 1, 2, 3 et 5) et
`1204-220711-medoxide-m1-sensibilite` (`scripts/sensibilite_m1.sh`, sensibilité de la chaîne de fmi corrigé).
Branche `ulf/profil-miroir`. Dans les cas de fmi corrigé, le profil de inv s'écarte de 12 à 24 % de celui de reg et
vaut celui de reg retourné à 1 % près : le miroir est bien exercé.

**Critère 1 tenu** (G5.1, CPU, `f64` ; identique sur la RTX et sur le Mac) : profil ≤ 3,0e-8 ; σ_p, w_p et σ_y
≤ 2,3e-15 ; ρ 1,000612 / 1,000610 contre la moyenne de fmi 1,000609 / 1,000607, soit 1,26 et 1,02 erreur-type (seuil
3). Avant le miroir, ρ valait 1,000631 / 1,000850.

**Critère 2 tenu** (G5.2 et G3), CUDA et Metal :

| | sub000 (CUDA / Metal) | subB (CUDA / Metal) | seuil |
|---|---|---|---|
| profils de lecture reg et inv | ≤ 2,7e-8 / ≤ 2,7e-8 | ≤ 2,6e-8 / ≤ 2,6e-8 | 1e-5 |
| sensibilités initiales | ≤ 1,5e-6 / ≤ 1,5e-6 | ≤ 2,0e-6 / ≤ 2,0e-6 | 1e-5 |
| R_p direct | ≤ 2,1e-5 / ≤ 2,1e-5 | ≤ 2,3e-5 / ≤ 2,3e-5 | 5e-5 |
| initialisation (G5.2 / G3) | 7,3e-7 / 7,6e-7 | 7,5e-7 / 7,8e-7 | 1e-5 |
| sensibilités mises à jour (G3) | ≤ 2,2e-5 / ≤ 2,4e-5 | ≤ 2,1e-5 / ≤ 1,3e-5 | 1e-4 |
| gains globaux (G3) | ≤ 2,2e-8 / 8,1e-8 | ≤ 2,2e-8 / 6,8e-8 | 1e-5 (absolu) |

σ_HR : 0,062762 contre 0,062758 pour fmi (sub000), 0,087497 contre 0,087493 (subB). Les écarts des opérateurs sont
ceux d'avant le miroir (G3.1 amendé : 1,5 à 2,5e-5).

**Critère 3 tenu sur CUDA** (recalage fin, cas refaits avec fmi corrigé, seuils fixes) : 6 mesures sur 6 par sujet ;
perte au départ ≤ 5,4e-7 (seuil 1e-5), gradient au départ ≤ 6,7e-5 (seuil 1e-4), déplacement induit ≤ 7,2e-5 mm.
La déformation (G6.4) n'est pas refaite ici : fmi ne l'optimise pas sur CUDA dans les 11 Go de la RTX. Elle l'est
le 2026-12-06, avec un point de contrôle (section suivante).

**Critère 4 tenu** (`tests/bruit.rs`, sans données) : profil asymétrique retrouvé (corrélation > 0,99), `profil_de`
contre une version naïve, profil symétrique identique à l'ancien estimateur.

**Critère 5.** Effet du miroir (Rust contre Rust de G5.3, même étape 1 et même recalage), sans seuil :

| | sub000 | subB |
|---|---|---|
| volume, écart relatif L2 (α = 1 / 0,5) | 2,18e-2 / 2,19e-2 | 4,40e-2 / 4,40e-2 |
| σ des plans yz / xy / zx | +1,1 / −0,3 / +0,5 % | +0,1 / −8,4 / +0,2 % |
| poids w_p xy / zx | +1,4 / +0,6 % | +9,2 / −0,1 % |
| écart aux données yz / xy / zx (α = 0,5) | +2,5 / +5,6 / +3,2 % | +4,0 / +9,5 / −0,5 % |
| gains globaux yz / xy / zx | −1,8 / +2,6 / −0,7 % | −3,6 / +8,8 / −4,6 % |

Sur subB, les gains finaux des plans passent de 1,025 / 0,923 / 1,057 à 0,988 / 1,004 / 1,008 : le miroir réduit
l'écart entre plans que le gain global compensait.

Rust contre fmi corrigé, nourri par la même étape 1 (CUDA) :

| | sub000 | subB |
|---|---|---|
| volume, α = 0,5 (α = 1) | 2,61e-6 (2,13e-6) | 3,23e-6 (3,01e-6) |
| seuil de G4.4 d'avant le miroir | 4,44e-6 | 2,69e-6, non tenu |
| sensibilité de fmi corrigé (coordonnées de R_p en `float64`), α = 0,5 | 1,46e-6 | 1,00e-6 |
| rapport Rust / sensibilité (avant le miroir) | 1,79 (1,61) | 3,23 (2,66) |
| écarts aux données yz / xy / zx | +0,07 / +0,04 / +0,00 % | +0,11 / +0,04 / +0,02 % |

Gains des plans identiques à fmi au 3ᵉ chiffre à chaque itération. Le seuil de G4.4 (3 fois la sensibilité) n'est pas
tenu sur subB, ni avec la sensibilité d'avant le miroir (2,69e-6), ni avec celle de la chaîne corrigée (3,00e-6). Les
opérateurs restent aussi proches de fmi qu'avant (critère 2) : la chaîne corrigée, où le plan xy de subB pèse 9 % de
plus, amplifie l'écart des opérateurs de 10 à 20 % de plus, et la sensibilité en `float64` ne représente que l'écart
de R_p, pas celui des sensibilités mises à jour.

**Amendement (décidé par François le 2026-12-05)** : pour le critère 5 de M1, seuil du volume (α = 0,5) porté à
4 fois la sensibilité de la chaîne de fmi corrigé, soit 5,8e-6 (sub000) et 4,0e-6 (subB) ; écarts aux données à
± 0,5 % inchangés. **Critère 5 tenu** avec ce seuil sur les deux sujets.

Durées (RTX, CUDA) : `ulf_sr --etape1` 2228 s (sub000) et 2244 s (subB), comme avant le miroir ; fmi corrigé 15 min
par sujet.

**Critère 3 tenu sur Metal** (cas de fmi corrigé refaits sur CUDA, calcul `1206-160016-medoxide-m1-cas-fin` ; Rust
`cas_recalage_fin --dispositif wgpu`) : 6 mesures sur 6 par sujet ; perte au départ ≤ 5,4e-7, gradient au départ
≤ 6,7e-5, déplacement induit ≤ 8,1e-5 mm. 201 à 217 s par plan (fmi sur CUDA : 107 à 116 s).

**Critère 6** : critères 1 à 3 tenus sur la RTX (CUDA) et sur le Mac (Metal) ; CI à l'ouverture de la PR.

## G6.4 refait avec le profil en miroir (2026-12-06)

Script `scripts/g64_miroir.sh` (subB seulement : sub000 n'a pas de déformation dans sa référence), sur la RTX, contre fmi
@ 904827d corrigé du miroir.

**Mémoire.** `mo_register_warp` ne tenait pas dans les 11 Go de la RTX, même par blocs d'une ligne de lecture : le pic
vient du déplacement de lecture (`readout_displacement`, 18 monômes sur toute la grille native 230 × 230 × 320), dont
l'autodiff garde chaque intermédiaire (66 Mo). `cas_recalage_fin.py` le fait passer, avec `MEDOXIDE_ULF_FMI_RECALCUL=1`,
par un point de contrôle (`torch.utils.checkpoint`) : les intermédiaires sont recalculés à la rétropropagation par les
mêmes opérations, fmi n'est pas modifié. fmi optimise alors la déformation sur CUDA en 400 à 490 s par plan (blocs de
4 lignes). C'est la première fois que les deux exécutions de G6.4 tournent sur la même machine.

**Critère tenu, 9 mesures sur 9** (calcul `1206-224357-medoxide-g64-miroir-a`, Rust contre fmi corrigé, CUDA, seuils
fixes) :

| Mesure (Rust − fmi) | yz | xy | zx | seuil |
|---|---|---|---|---|
| perte au départ (relatif) | 5,1e-7 | 5,5e-9 | 6,2e-8 | 1e-5 |
| gradient au départ (L2 relatif) | 4,6e-6 | 4,9e-5 | 6,9e-5 | 1e-4 |
| gradient de Rust, décalage 1e-5 voxel (rapporté) | 1,8e-5 | 9,1e-5 | 2,0e-4 | |
| déplacement induit (mm, max) | 3,7e-4 | 2,3e-4 | 1,4e-4 | 0,01 |

Rotation, translation et échelle de lecture (rapportées) : ≤ 8,3e-6°, 6,7e-6 mm, 1,4e-7. Les déplacements induits sont
cinq à quinze fois plus petits qu'avant le miroir (2,1e-3 mm au plus), où la sortie de comparaison était celle de la
PGX (blocs de 16 lignes, autre GPU). Durées : Rust 140 à 143 s par plan, fmi 399 à 488 s.

**Cas repris** (calcul `1206-213319-medoxide-g64-miroir`) : la perte et le gradient au départ de fmi corrigé, sur CUDA,
avec la dispersion CUDA / CPU, sont tenus (6 sur 6 : perte ≤ 5,3e-7, gradient ≤ 6,8e-5). Les sorties de la PGX
d'avant le miroir s'écartent des transformations finales de Rust de 0,23 mm (yz), 0,49 mm (xy) et 0,15 mm (zx) au
plus. C'est l'effet du miroir sur la déformation, rapporté sans seuil.

## G1 : suite (2026-12-05 au 2026-12-07)

**Après la fusion de `main` (#33, G1 « tour de Spinloop » : GNL appliquée au volume super-résolu).** Le modèle de GNL
est celui de `gnl.rs` de `main` : convention de l'ADR 0035, signes des axes, empreinte. Le code de la variante A
(inversion de G, `GnlNative`, R_p avec GNL, « two-step », B-spline cubique) passe dans `gnl_rp.rs` et s'appuie sur ce
modèle ; `l_min` = 2 s'y obtient par `sans_lineaire`. Les deux corrections coexistent dans la chaîne :
- `--gnl` (R_p et contrôle par plan) ;
- `gnl_volume` (volume super-résolu, `ulf_sr --gnl` de `main`).

**Décision (François, 2026-12-07, 09:29 UTC)** : garder les deux corrections, en options séparées de la chaîne.

Critères relancés après ce déplacement (calcul `1207-102527-medoxide-g1-c234`, RTX) :
- **critère 1** : harmoniques de `main` à 7,3e-16 de fmi ;
- **critère 2** : G⁻¹ natif à au plus 9,3e-8 mm (seuil 1e-6), poids à 2,8e-13 ;
- **critère 3** : R_p direct à au plus 5,7e-6, adjoint à au plus 1,45e-5 (seuil 5e-5) ;
- **critère 4** : « two-step » réel à 1,1e-15.

Les quatre restent tenus.

**Critère 5, SR de sub000 avec GNL contre G0 : non tenu tel qu'écrit** (calcul `1205-080659-medoxide-g1-sr`, PGX,
CUDA). `medx ulf --stage1 --registration --gnl --gnl-lmin 2 --gnl-xmax 105` a été comparé à `mo_sr1mm --gnl` de G0
(calcul `1125-225405`, RTX), avec l'étape 1 de P1, `registration_fine` et le même a priori.
- Volume à α = 1 : 1,67e-5 en L2 relatif, pour un seuil de G4.4 de 4,44e-6 (3 × la dispersion de fmi sans GNL).
- Écarts aux données (Rust) : 1,5024 / 1,8137 / 1,5367 (yz / xy / zx, α = 1).
- Cause probable, à vérifier avant tout amendement : la même que pour le critère 3. fmi calcule en `float32` les
  positions vraies que `GnlNative` interpole (R_p avec GNL à 1,2–1,5e-5 de fmi en adjoint), et le PnP-HQS les traverse
  à chaque itération. L'enveloppe de G4.4 a été mesurée sans GNL.
- À décider : mesurer la dispersion de fmi avec GNL (deux ré-exécutions de G0), ou porter le seuil à celui que donnent
  les écarts de R_p.
- **Décision (François, 2026-12-07, 09:29 UTC)** : mesurer la dispersion de fmi avec GNL (deux ré-exécutions de G0
  sur la RTX), recalculer le seuil comme pour G4.4 (3 × le plus grand écart entre exécutions), puis conclure.

**Critère 6 par plan : étape 1 et « two-step » faits, mesure contre l'IRM 1,5 T à lancer** (calcul
`1205-080606-medoxide-g1-plans3`, PGX ; la RTX manquait de mémoire, partagée avec un autre `ulf_sr`). Les cinq paires
3D `yzx` du 27/11 ont été lues : plan dérivé de `axes`, lecture inversée retournée comme l'écrivain de fmi. Étape 1 :
3400 à 5150 s par paire sur un GB10 partagé (grille de lecture de 230 points, suréchantillonnée ×2) ; « two-step » en
0,3 à 0,5 s.

**Critère 6 par plan : non tenu** (calcul `1207-103850-medoxide-g1-c6-blocs`, PGX, `scripts/g1_eval_plans.py` ; images
du calcul `1205-080606-medoxide-g1-plans3` ; référence : IRM 1,5 T `phantom_MRI04_iso1mm_N4`). Déplacements de blocs,
x ≤ 105 mm :

| paire (27/11) | blocs avant / après | RMS avant → après (mm) | P95 avant → après (mm) | critère |
|---|---|---|---|---|
| T0715 a2-read | 2145 / 2149 | 1,818 → 1,802 | 3,40 → 3,41 | tenu |
| T0753 o1-t1w | 2113 / 2130 | 1,786 → 1,799 | 3,28 → 3,13 | non tenu |
| T0753 o1-t2w | 2149 / 2161 | 2,383 → 2,414 | 4,52 → 4,53 | non tenu |
| T0824 t1-o1-t2w | 2154 / 2195 | 2,331 → 2,336 | 4,34 → 4,38 | non tenu |
| T1143/T1217 t2wa16 | 618 / 656 | 3,043 → 3,122 | 5,34 → 5,38 | non tenu |

La correction ne change le RMS que de −1 % à +3 %, alors que |d| (l ≥ 2) vaut 1,3 mm en médiane dans la tête : la
mesure ne voit pas la GNL, dans un sens comme dans l'autre. Hypothèses, non vérifiées :
1. **Signes des axes.** Le modèle est appliqué avec les signes (1, 1, 1), et la convention des axes des séances Spinloop
   antérieures au contrat multiplane-1 (axes, `phase_sign`) n'est pas établie (ADR 0035 : `signes`).
2. **Sensibilité de la mesure.** Les erreurs propres à la mesure (B0 résiduel, contraste IRM 1,5 T contre ULF, pose
   rigide, voxel de 5 mm selon x) sont peut-être de l'ordre de |d|.

Diagnostics proposés, sans toucher au critère : appliquer une GNL connue à la référence elle-même pour vérifier que la
mesure la retrouve ; puis essayer les 8 combinaisons de signes sur une paire.

**Critère 5 avec le seuil mesuré : non tenu** (décision du 7/12 ; deux ré-exécutions de G0 avec GNL, calcul
`1207-103834-fridge-magnet-imaging-g1-c5-g0x2`, RTX, mêmes entrées que `1125-225405`).

| | écart relatif L2, volume α = 1 |
|---|---|
| fmi : G0 − exécution 1 / G0 − exécution 2 / exécution 1 − exécution 2 | 1,34e-7 / 1,25e-7 / 1,27e-7 |
| seuil (3 × le plus grand, règle de G4.4) | 4,0e-7 |
| Rust (`1205-080659-medoxide-g1-sr`) − G0 / exécution 1 / exécution 2 | 1,673e-5 / 1,674e-5 / 1,673e-5 |

Écarts aux données (α = 1, yz / xy / zx) : Rust 1,5024 / 1,8137 / 1,5367, contre 1,5028 / 1,8143 / 1,5364 pour fmi, soit
au plus 0,04 %. Avec GNL, fmi est reproductible à 1e-7 près ; l'écart de Rust (1,7e-5) est donc systématique, et non un
bruit de GPU. Sans GNL, le même portage était à 2,4e-6 de fmi (G5.3) : la GNL ajoute environ 1,6e-5.

Cause probable, à vérifier : les positions vraies que fmi interpole en `float32` (`GnlNative.displace` puis
`grid_sample`), contre `f64` dans Rust. R_p avec GNL est à 5,7e-6 en direct et 1,45e-5 en adjoint du R_p de fmi
(critère 3), et les douze itérations PnP-HQS traversent R_p et son adjoint. **Diagnostic proposé** : refaire G0 avec
les coordonnées de `_grid` et de `GnlNative._interp` en `float64` (correctif local de fmi, comme pour G2.1), puis
comparer à Rust. Si l'écart tombe sous 4e-7, la cause est établie : amender le critère 5 comme G2.1 et le critère 3.
Sinon, chercher la différence de méthode.

**Diagnostics du critère 6** (décision du 2026-12-07, 10:19 UTC ; calcul `1207-112005-medoxide-g1-c6-diag`, PGX,
`scripts/g1_diag_c6.py`, paire T0715 a2-read) :

(a) **Sensibilité de la mesure.** Dans le fantôme posé (x ≤ 105 mm), la GNL (l ≥ 2) vaut |d| = 0,93 mm en RMS,
1,78 mm au P95 et 2,97 mm au plus. On applique cette GNL connue à la référence posée.

| comparaison | blocs | RMS (mm) | P95 (mm) | max (mm) |
|---|---|---|---|---|
| référence contre elle-même | 2613 | 0,000 | 0,000 | 0,000 |
| référence déformée contre référence | 2609 | 0,567 | 1,117 | 2,296 |
| référence déformée, mesure complète (pose comprise) | 2609 | 0,566 | 1,137 | 2,179 |

La mesure voit la GNL (les blocs de 24 mm en lissent une partie : 0,57 mm pour 0,93 mm en RMS), et la pose rigide ne
l'absorbe pas. Mais sur les images du 27/11, le RMS sans correction vaut déjà 1,82 mm. Si les deux sources d'erreur
sont indépendantes, il reste √(1,82² − 0,57²) ≈ 1,73 mm qui ne viennent pas de la GNL. Corriger la GNL au mieux ne
ferait donc baisser le RMS que d'environ 5 %, au niveau des écarts entre paires et entre images (−1 % à +3 % mesurés).

(b) **Signes des axes** (« two-step » de |u|, l ≥ 2) :

| signes (x, y, z) | sans GNL | +++ | ++− | +−+ | +−− | −++ | −+− | −−+ | −−− |
|---|---|---|---|---|---|---|---|---|---|
| RMS (mm) | 1,818 | 1,804 | 1,826 | 1,807 | 1,824 | 1,783 | 1,841 | 1,775 | 1,792 |
| P95 (mm) | 3,40 | 3,43 | 3,41 | 3,34 | 3,42 | 3,23 | 3,42 | 3,29 | 3,26 |

Les huit combinaisons restent à ±2 % les unes des autres : la mesure ne sépare pas les signes. Les plus bas sont −−+
et −++ (x négatif), un indice sans plus.

**Lecture.** Le critère 6 n'est pas tenu parce que, sur ces images, la mesure par blocs est dominée par d'autres
erreurs, d'environ 1,7 mm : B0 résiduel le long de la lecture, contraste IRM 1,5 T contre ULF, voxel de 5 mm selon x.
Il ne l'est pas parce que la GNL serait mal appliquée. Les données du 27/11 ne permettent pas de trancher, ni sur la
GNL, ni sur les signes. Voies possibles :
- les composantes de phase seules (sans le B0 de lecture), comme l'ajustement de Lucile ;
- les patchs du CT de `gnlcal.features` ;
- la séance dédiée trois plans du jalon S1, où la SR réduit le B0 résiduel.
Ces voies sont à décider.

**Critère 6, nouvelle mesure (décision de François, 2026-12-07, 11:15 UTC ; écrite avant le calcul).** (1) Tout de
suite, sur les paires du 27/11 : composantes de phase seules, patchs du CT comme l'ajustement de Lucile
(`gnlcal.features`, fmi `main`). (2) Validation finale sur la séance fantôme trois plans du jalon S1.

Mesure (1), `scripts/g1_patchs_ct.py`, par paire :
- **Volumes.** u de l'étape 1 (complexe, B0 retiré, GNL présente), mis dans l'ordre (x, y, z) ; u corrigée par le
  « two-step » (`correct_volume`, l ≥ 2, en `float64` : identique à `gnl_rp` à 1e-15). Ce sont les analogues des
  volumes `corrected_<lecture>` de `group_volumes`.
- **Pose et patchs.** Le CT seuillé (vérité terrain 2026-07) donne le gabarit d'eau et les patchs
  (`ct_template_and_features`, réglages `ct` et `matching` de `config.json` de Lucile). Le fantôme est posé
  rigidement sur chaque volume, séparément (`find_pose`, 48 orientations, score par patchs). Les patchs sont mesurés à
  deux niveaux (`measure_volume`, `match_readout` = None comme pour un volume corrigé de B0).
- **Composantes retenues.** On ne garde que les composantes des patchs le long des deux axes de phase (pas la lecture,
  où le B0 résiduel domine), patchs acceptés (`reason` = 0), x ≤ 105 mm. Résidu = position mesurée − position du CT
  posé.
- **Critère.** Sur chaque paire, le RMS des composantes de phase après la GNL est au plus 0,85 fois celui d'avant
  (réduction d'au moins 15 %). Ce seuil vient d'un ordre de grandeur posé avant la mesure : |d| ≈ 0,5 mm par
  composante dans le fantôme, et un résidu de l'ordre de 0,6 mm par composante dans la validation de Lucile.
- **Rapporté sans seuil.** Nombre de patchs, RMS avant et après, corrélation entre le résidu avant correction et la
  prédiction d du modèle aux mêmes points.

**Diagnostic f64 du critère 5** (décision du 2026-12-07, 11:14 UTC). G0 a été refait sur la PGX avec le R_p de fmi en
`float64` (`scripts/fmi_rp_f64.py` sur une copie de fmi @ bea9a12 : grille, poids de la GNL, `grid_sample` direct et
adjoint ; sorties ramenées en `float32`). Mêmes entrées que G0.

| comparaison (volume, α = 1, L2 relatif) | écart |
|---|---|
| fmi R_p `f64` − G0 (R_p `f32`) | 4,46e-5 |
| Rust − fmi R_p `f64` | 4,32e-5 |
| Rust − G0 | 1,67e-5 |
| ré-exécutions de G0 entre elles (même arithmétique) | 1,3e-7 |

Écarts aux données de fmi en `f64` : 1,5029 / 1,8144 / 1,5362 (α = 1), à 0,01 % de G0.

**Lecture.** L'écart ne tombe pas sous 4e-7, et il ne s'explique pas par un passage de fmi en `f64` qui rapprocherait
fmi de Rust. Le seul changement de précision de R_p déplace fmi lui-même de 4,5e-5, soit trois fois plus que l'écart
de Rust à G0. Le résultat de la SR avec GNL est donc sensible, à quelques 1e-5 près, à l'arrondi de R_p : le PnP-HQS et
le DRUNet amplifient les écarts au fil des douze itérations. Les ré-exécutions de fmi (1,3e-7) ne mesurent que la
reproductibilité à arithmétique identique, pas cette sensibilité. Rust, qui garde ses poids d'interpolation en `f32`,
est entre les deux variantes de fmi (1,7e-5 de l'une, 4,3e-5 de l'autre).

Aucune différence de méthode n'apparaît : les écarts aux données concordent à 0,04 %, et les critères 2 à 4 tiennent
opérateur par opérateur. **Amendement proposé** : seuil du critère 5 = l'écart de fmi à lui-même quand seule la
précision de R_p change, 4,5e-5, au lieu de la dispersion des ré-exécutions. Rust (1,67e-5) le tient.
**Décision (François, 2026-12-07, 14:18 UTC) : amendement accepté.** Critère 5 tenu au seuil de 4,5e-5 (Rust à
1,67e-5 de G0).

**Critère 6, mesure par les patchs du CT (composantes de phase) : non tenu, tenu sur 1 paire sur 5** (calcul
`1207-121900-medoxide-g1-c6-patchs`, PGX, `scripts/g1_patchs_ct.py`) :

| paire (27/11) | patchs avant / après | RMS phase avant → après (mm) | rapport | corrélation résidu–d avant / après | critère (≤ 0,85) |
|---|---|---|---|---|---|
| T0715 a2-read | 1305 / 1294 | 2,146 → 1,710 | 0,797 | +0,61 / +0,32 | tenu |
| T0753 o1-t1w | 1282 / 1291 | 1,940 → 1,774 | 0,914 | +0,42 / +0,03 | non tenu |
| T0753 o1-t2w | 928 / 928 | 3,410 → 3,946 | 1,157 | −0,40 / −0,54 | non tenu |
| T0824 t1-o1-t2w | 967 / 956 | 3,282 → 3,841 | 1,170 | −0,43 / −0,57 | non tenu |
| T1143/T1217 t2wa16 | 305 / 262 | 6,873 → 5,931 | 0,863 | −0,55 / −0,65 | non tenu |

**Lecture.** Les deux paires T1w se comportent comme on l'attend si la GNL est juste. Avant la correction, le résidu
suit la prédiction d du modèle (corrélation +0,61 et +0,42). Après, cette corrélation tombe (+0,32 et +0,03), et le
RMS baisse de 20 % et de 9 %. Les trois paires T2w montrent l'inverse : le résidu est anticorrélé à d (−0,40 à −0,55),
la correction l'aggrave, et le RMS de départ est grand (3,3 à 6,9 mm).

Hypothèse, non vérifiée : sur les T2w, la pose de 48 orientations tombe sur le demi-tour autour de x. Le README de
Lucile le signale : le fantôme est presque symétrique par un demi-tour autour de x, le score ne sépare pas 0° de 180°,
et la rotation doit être donnée. Un demi-tour change le signe des composantes de phase du résidu, ce qui donne une
anticorrélation. **Diagnostic proposé** : imposer aux paires T2w la pose (orientation, miroir) trouvée sur la paire
T1w de la même séance, puis remesurer, sans toucher au critère.

## Information mutuelle pour le B0 de l'étape 1 (E83, 2026-12-07)

Demande de François du 2026-12-07 : remplacer la LNCC par l'information mutuelle (IM) dans la fonction de coût, et
vérifier si c'est plus robuste. Robin a fait des essais : IM locale dans les seuls termes B0, carnets
`jungle/robin/RoRecon/5_*_MI*` de fmi. Décision de François (14:19 UTC) : la robustesse est mesurée d'abord en Python,
dans fmi ; on ne porte en Rust que si le verdict est positif. Protocole et verdict écrits avant les calculs : fmi,
branche `im/robustesse`, `jungle/francois/im_robustesse/README.md`.

Dans medoxide-ulf, la LNCC sert aux termes `b0` de la méthode B et de l'étage joint (`pertes.rs`), et à l'ancrage
`image` de l'étage joint. Le recalage G6 utilise une NCC globale, et la SR l'attache aux k-spaces. Le portage éventuel
porterait sur les deux termes `b0` (option `--cout lncc|im` de `medx ulf`) ; l'IM dérivable est à écrire en Burn
(histogramme joint doux, sans dépendance nouvelle).

**Diagnostic de pose du critère 6** (décision du 2026-12-07, 14:19 UTC ; calcul `1207-152025-medoxide-g1-c6-pose`,
PGX). Les paires T2w reçoivent l'orientation (rotation, miroir) trouvée sur la paire T1w de T0753, avec une recherche
réduite à ± 10° autour de x. Seule T0753 o1-t2w est de la même séance ; T0824 et T1143 sont des séances voisines.

| paire | RMS phase avant → après (mm) | rapport | corrélation résidu–d avant / après |
|---|---|---|---|
| T0753 o1-t2w | 3,318 → 3,847 | 1,159 | −0,44 / −0,57 |
| T0824 t1-o1-t2w | 3,145 → 3,805 | 1,210 | −0,44 / −0,58 |
| T1143/T1217 t2wa16 | 7,583 → 7,006 | 0,924 | −0,52 / −0,58 |

Avec la pose imposée, les résultats ne changent presque pas : **l'hypothèse du demi-tour est écartée.** Les T2w restent
anticorrélées à d, alors que les T1w sont corrélées. Sur les T2w, l'image se comporte donc comme si la GNL y jouait avec
le signe opposé, ou comme si un autre déplacement, anticorrélé à d, s'y ajoutait. Pistes, non vérifiées :
- un signe de codage de phase propre à la séquence T2w (`phase_sign`, axes) ;
- une inversion reg/inv dans ces séances ;
- un B0 résiduel corrélé à d.

À examiner sur les en-têtes et les tables d'événements de Spinloop, avant toute conclusion sur la GNL des T2w.

**En-têtes Spinloop des paires du 27/11, en lecture seule** (décision du 2026-12-07, 16:47 UTC). Sources : les
`raw.h5`, `sequence.seq` ([DEFINITIONS]), `plan.json`, `calibration.toml` et `timing.json` de T0715 (a2-read),
T0753 (o1-t1w, o1-t2w), T0824 (t1-o1-t2w), T1143 et T1217 (t2wa16).

| | T1w (T0715 a2-read, T0753 o1-t1w) | T2w (T0753 o1-t2w, T0824, T1143/T1217) |
|---|---|---|
| `axes`, `PhaseSign`, `phase_sign` | yzx, 1, 1 | yzx, 1, 1 |
| `read_sign` reg / inv, `ReadPolarity` | 1 / −1, 1 | 1 / −1, 1 |
| FOV (m), suréchantillonnage de lecture, dwell | 0,23 × 0,46 × 0,23, ×2, 25 µs | identiques |
| ordre reg/inv | `-pos` = reg, `-neg` = inv (`interleaved_pair` pos/neg pour T0753) | identique |
| séquence | `spinloop_t1w_a`, `PhaseLobes long`, train de 8, espacement 15,04 ms, TE 15 ms, TR 0,6 s | `spinloop_t2w_a`, `PhaseLobes short`, train de 32, espacement 11,6 ms, TE effectif 104 ms, TR 2,7 s |
| calibration | même état (`dac_full_scale_mT_per_m`, gains) ; shim et porteuse de la séance | idem (shim à 0,015 mT/m près de la T1w de T0753) |

Aucun signe de codage propre à la T2w n'apparaît dans les métadonnées. Axes, signes de phase et de lecture, champ de
vue, polarité et ordre reg/inv sont identiques aux T1w. Ce qui diffère, c'est la séquence :
- lobes de codage de phase courts (« short ») au lieu de longs ;
- train de 32 échos au lieu de 8, à 11,6 ms d'espacement ;
- TE effectif de 104 ms.

L'anticorrélation des T2w avec d ne vient donc pas d'une convention d'écriture, ni d'une inversion reg/inv.
Hypothèses, non vérifiées :
- des courants de Foucault ou des champs concomitants propres aux lobes de phase courts du long train T2w, qui
  déplaceraient l'image dans les directions de phase avec une structure spatiale proche de celle de la GNL ;
- une fidélité de codage de phase différente entre les deux séquences (moments joués), que le rapport de moments de
  phase de Spinloop (`docs/machine/phase-moment-report.md`) mesure pour la TSE de Magripy, pas encore pour
  `spinloop_t2w_a`.

**Conséquence pour le contrat multiplane-1 et la séance trois plans.** Pas de champ d'en-tête à ajouter pour le signe :
il est le même. En revanche, la validation de la GNL ne peut pas mélanger les séquences : à valider séquence par
séquence (T1w `spinloop_t1w_a` d'abord, où la GNL est vue et corrigée), et la séance trois plans du jalon S1 devrait
jouer la même séquence dans les trois plans. Pour la T2w, il faudrait mesurer les moments de phase joués et la
réponse en courant de Foucault des lobes courts avant de conclure.

**Point du 2026-12-08 (07:55 UTC), information mutuelle : résultats partiels**, détail dans fmi `im/robustesse`
(`jungle/francois/im_robustesse/README.md`). Sur six paires de même contraste, l'IM divise la dispersion du B0 entre
graines par 2,7 en médiane (rapport 0,37), mais l'augmente sur sub000-xy (1,15) et subB-xy (2,78). L'écart aux données
reste à moins de 2 %. La paire mixte et le plan laissé dehors ne sont pas encore calculés : verdict dans environ un jour.

**Verdict du 2026-12-09 (11:15 UTC), information mutuelle : non retenue, pas de portage.** Détail dans fmi
`im/robustesse` (`jungle/francois/im_robustesse/README.md`, commit a178c1b). Toutes les paires sont calculées sur
5 graines ; verdict appliqué tel qu'écrit avant les calculs :
- (a) rapport médian des dispersions IM / LNCC de 0,418 sur les 9 paires de même contraste : tenu. Mais l'IM ne gagne
  qu'en yz (0,24 à 0,42) et perd sur toutes les paires xy et zx (1,15 à 2,88). Sans t2wa16, dont la dispersion IM
  (0,005 Hz, calcul RTX où la graine ne change presque rien) est suspecte, le rapport médian vaut 0,785 ;
- (b) écart aux données de l'IM de 0,884 à 1,018 fois celui de la LNCC : tenu. Plan laissé dehors en cours sur la
  RTX (`1209-110915-fridge-magnet-imaging-im-loo`), sans effet sur le verdict ;
- (c) paire mixte (T1w reg + T2w inv) : l'IM met le B0 à **2,25 pixels de lecture** de la référence T1+T1
  (< 0,5 demandé), plus loin que la LNCC (1,33). **Non tenu.**

L'IM est stable entre graines sur la paire mixte, mais sur un B0 décalé d'environ +240 Hz : l'hypothèse « la LNCC
échoue sur des contrastes différents, l'IM y réussit » n'est pas confirmée. La LNCC reste le coût des termes `b0` de
`medx ulf`.

**Suite du verdict (2026-12-09 au 2026-12-15).** Comparaison avec le code de Robin (fmi `im/robustesse`, README) :
- le code de l'IM est le même ;
- les données diffèrent : Robin travaille sur Kea TSEv4 sub002 du 27/11, pas sur la séance Spinloop T0753 ;
- la graine de `lancer.py` n'agissait pas (`fmi.core.nets._network` fixe `seed=0`). La mesure 1 ne voyait donc que le
  non-déterminisme du GPU.

Refaite avec des graines effectives sur quatre plans, la dispersion du B0 entre 5 graines vaut, de la LNCC à l'IM :

| plan | LNCC (Hz) | IM (Hz) | rapport |
|---|---|---|---|
| sub000-yz | 33,4 | 6,9 | 0,21 |
| sub000-xy | 20,8 | 6,6 | 0,32 |
| subB-yz | 17,2 | 11,2 | 0,65 |
| subB-xy | 21,3 | 8,3 | 0,39 |

Le rapport médian vaut 0,35. Le plan laissé dehors tient (b) sur les six plans (rapport de 0,987 à 1,013). (c) reste
non tenu, mais il est discutable sur ces données : les B0 T1+T1 et T2+T2 de la même séance diffèrent déjà de 1,04 pixel.

## Information mutuelle dans medoxide : option `--cout im` (conception, 2026-12-15)

**Décision de François (2026-12-15, 11:35 UTC) : porter l'IM malgré (c).** L'IM est portée en Rust dans les deux
termes B0 (méthode B et terme `b0` de l'étage joint). La LNCC reste le défaut. (c) sera refait sur les données sub002
de Robin quand elles arriveront. Branche `ulf/info-mutuelle`.

### Ce qu'on porte

La référence est l'IM locale de Robin, dans fmi `main` (f14429b, `fmi.methods.inr_joint_b0.utils`) :
`soft_histogram_weights`, `weighted_mutual_information`, `intensity_range`, `gaussian_windows` et
`local_mutual_information` ; `losses.make_pair_loss("mi", …)` et `pair_mi_loss`.

**Préparation**, une fois par paire, dans `Donnees`, sur les données normalisées :
- **bornes d'intensité** : centiles 1 et 99 de |F⁻¹k| dans le masque de support, pour reg et pour inv. Interpolation
  linéaire, comme `torch.quantile` ;
- **fenêtres gaussiennes** de σ = `--im-sigma-mm` (25 mm par défaut), en voxels σ/h par axe :
  - centres espacés de 1,5 σ et centrés sur la boîte englobante du masque ;
  - boîte coupée à ± 2 σ, aux bornes tronquées comme `int()` en Python ;
  - poids = gaussienne × masque ;
  - une fenêtre de masse < 2000 voxels est écartée.

**Terme** : −IM(|Aᴴ(+b0)k_reg|, |Aᴴ(−b0)k_inv|).
- Chaque image est ramenée à [0, 1] par ses bornes, puis écrêtée.
- Histogramme doux à `--im-classes` classes (16 par défaut) : centres (k + ½)/n, poids exp(−½((x − c)·n)²)
  normalisés par voxel.
- Dans chaque fenêtre : p = (wa · m)ᵀ wb / Σm, et IM = H(a) + H(b) − H(a, b), avec q log max(q, 1e-12).
- Moyenne des fenêtres pondérée par leur masse.

Le calcul se fait en Burn, avec les opérations existantes (exp, écrêtage, produit matriciel, log, tranches) et sans
dépendance nouvelle. Le gradient vient de l'autodiff, en amont de la coupure du graphe, comme pour la LNCC. Le terme
`image` de la jointe reste en LNCC, comme chez Robin.

**Interface** :
- `medx ulf --cout lncc|im --im-sigma-mm 25 --im-classes 16`, réglages écrits dans la provenance ;
- les mêmes options pour l'exemple `ulf_paire` ;
- `OptionsChaine::cout`.

La jointe tourne aussi en IM, comme dans l'étude E83. Pour une paire de contrastes différents, Robin s'arrête à
l'étage 1 : c'est hors de cette étape.

### Critères (écrits avant le code)

1. **Parité de la fonction IM** contre le Python de Robin (fmi `main`, f14429b). Les entrées sont deux images réelles,
   un masque et un espacement. Le cas synthétique est versionné (`scripts/cas_im.py`) ; un cas réel s'ajoute par
   variable d'environnement. On vérifie :
   - les bornes à ≤ 1e-12 (relatif) ;
   - les fenêtres identiques en nombre et en boîtes, poids à ≤ 1e-12 ;
   - la valeur et les gradients par rapport aux deux images à **≤ 1e-12 en `f64`** et **≤ 1e-5 en `f32`** (écart
     relatif L2).
2. **Parité du terme B0 en IM** à travers la coupure du graphe (méthode B `evaluer_b0` et terme `b0` de `evaluer`).
   La référence est `pair_mi_loss(correct_pair(…))` de fmi, valeur et ∂/∂b0, sur le cas synthétique de P4 bis
   (`pertes_synthetique`). Les seuils sont ceux du terme `b0` LNCC au critère 3 de P4 bis : 1e-10 et 1e-8 en `f64` ;
   1e-5 et 1e-4 en `f32`, ou deux fois l'écart de PyTorch f32 au f64. Le modèle CPR limite l'accord en deçà.
3. **Durée, mesurée avant le bout en bout**, sur un plan réel de la taille de sub000 :
   - une évaluation du terme B0 et de son gradient, en IM et en LNCC, sur CPU (Mac), puis sur GPU ;
   - les durées de l'étape 1 complète, rapportées.

   Si l'étape 1 en IM dépasse deux fois celle en LNCC, on s'arrête et on demande à François.
4. **Étape 1 de bout en bout, dans le bruit des vraies graines.** Calcul `ulf_paire`, `f32`, GPU, sur quatre plans
   (sub000-yz, sub000-xy, subB-yz, subB-xy), 5 graines en LNCC et 5 en IM. La référence est fmi `im/robustesse`
   (`FMI_GRAINE_INIT=1`, calculs `1210-063202` et `1210-063205`, 5 vraies graines par méthode).
   - **Contrôle LNCC** : le B0 moyen des 5 chaînes de Rust est à moins du plus grand écart RMS (dans l'objet) entre
     deux chaînes de fmi, du B0 moyen de fmi. Si ce contrôle échoue, on s'arrête : l'écart ne viendrait pas de l'IM.
   - **IM** : même règle. En plus, la dispersion des 5 chaînes de Rust en IM est au plus égale à 1,5 fois celle de
     fmi en IM, et son rapport à la dispersion de Rust en LNCC est ≤ 0,70 en médiane (le résultat de fmi se reproduit).
5. **Tests sans données réelles** (dépôt public) : seuls les cas synthétiques sont versionnés.
6. **Plateformes** : compilation et tests sur macOS arm64 et sur Linux x86_64 (RTX).

Mutations à noter : une classe de moins dans l'histogramme ; σ des fenêtres en mm au lieu de voxels ; masse minimale
omise ; bornes sans le masque.

### Résultats (2026-12-15)

**Critère 1 : tenu.** Fonction IM contre le Python de Robin (`tests/im.rs`, cas `im_fonction.h5`, 40 × 36 × 24, deux
réglages : σ 25 mm et 16 classes ; σ 12 mm et 8 classes). Résultats :
- bornes, boîtes, masses et moments des fenêtres égaux à 5e-15 près ;
- en `f64`, valeur et gradients à 9e-15 au plus ;
- en `f32`, à 1,8e-6 au plus. PyTorch float32 est à 2,3e-6 de son float64.

**Critère 2 : tenu.** Le terme B0 en IM passe par la coupure du graphe, en méthode B et dans la jointe :

| cas | `f64` (valeur ; ∂/∂b0) | `f32` (valeur ; ∂/∂b0) | PyTorch f32 |
|---|---|---|---|
| synthétique de P4 bis (σ 25 mm et σ 8 mm) | ≤ 1e-14 ; ≤ 5e-15 | ≤ 7e-6 ; ≤ 1,4e-6 | 1,9e-6 ; 2,1e-5 |
| sub000_xy de P1 (160 et 3495 fenêtres) | ≤ 5e-15 ; ≤ 6e-15 | ≤ 8e-7 ; ≤ 2,1e-6 | 7,4e-6 ; 6,8e-6 |
| sub002_yz de P1 (128 et 2495 fenêtres) | ≤ 1,1e-14 ; ≤ 6e-15 | ≤ 2,3e-6 ; ≤ 1,6e-6 | 1,5e-5 ; 5,8e-6 |

Le contrôle LNCC de `cas_im.py terme` redonne au bit près le `terme_b0` de `pertes_synthetique.h5` : le modèle CPR de
fmi `main` est celui de P4 bis. Pour les plans réels, `MEDOXIDE_ULF_P1_IM` désigne le dossier `p1-im` de
`ulf-fixtures`.

Les mutations prévues font toutes échouer les deux cas synthétiques. En plus d'elles, ôter le masque du calcul sur le
dispositif échoue aussi. Les mutations : une classe de moins ; σ en mm au lieu de voxels ; masse minimale omise ;
bornes sans le masque.

**Critère 3 : durée, mesurée sur le Mac (M-series, Metal, `f32`), sub000_xy (115 × 115 × 45).**
- Première version, une boucle sur les 160 fenêtres : 5,2 s par évaluation du terme B0 avec son gradient, contre
  0,17 s en LNCC, soit 30 fois plus.
- Réécriture : les histogrammes joints de toutes les fenêtres sont calculés à la fois. Le poids d'une fenêtre est un
  produit de trois gaussiennes 1D tronquées ; on le calcule par trois contractions, une par axe (produits
  matriciels). Les fenêtres trop légères sont écartées ensuite. Le résultat est inchangé (critères 1 et 2 refaits).

| | LNCC | IM |
|---|---|---|
| terme B0 + gradient, CPU (flex) | 1,07 s | 1,22 s |
| terme B0 + gradient, Metal | 0,134 s | 0,226 s |
| étape 1 complète, Metal (`ulf_paire`) | 432 s (B 131, jointe 301) | 548 s (B 204, jointe 343) |

L'étape 1 en IM prend 1,27 fois celle en LNCC, sous le seuil de 2 : tenu. Sur ce plan, le B0 final en IM s'écarte de
celui en LNCC de −3,4 Hz en moyenne dans l'objet (28,7 Hz RMS). L'écart aux données est le même : fidélité 6,3e-4
contre 6,2e-4. Exemple de mesure : `chrono_im`.

**Critère 4 : tenu.** Calcul `1215-125721-medoxide-im-e83` : RTX, CUDA, `f32`, 40 étapes 1 (4 plans × 5 graines ×
2 coûts), 160 s par étape 1 dans les deux coûts. Lancé sur la demande écrite de François le 2026-12-15. Jugé par
`scripts/compare_im_e83.py` contre fmi `im/robustesse` (`1210-063202` et `1210-063205`). Dispersions dans le support de
fmi :

| plan | coût | dispersion Rust | dispersion fmi | ‖moy. Rust − moy. fmi‖ | seuil (max RMS entre graines fmi) |
|---|---|---|---|---|---|
| sub000-yz | LNCC | 24,1 Hz | 33,4 Hz | 35,8 Hz | 114,9 Hz |
| sub000-yz | IM | 7,8 Hz | 6,9 Hz | 8,4 Hz | 18,3 Hz |
| sub000-xy | LNCC | 15,5 Hz | 20,8 Hz | 23,4 Hz | 73,5 Hz |
| sub000-xy | IM | 5,3 Hz | 6,6 Hz | 6,1 Hz | 21,1 Hz |
| subB-yz | LNCC | 14,7 Hz | 17,2 Hz | 24,5 Hz | 75,7 Hz |
| subB-yz | IM | 9,0 Hz | 11,2 Hz | 10,5 Hz | 54,7 Hz |
| subB-xy | LNCC | 16,4 Hz | 21,3 Hz | 23,8 Hz | 71,4 Hz |
| subB-xy | IM | 10,5 Hz | 8,3 Hz | 14,5 Hz | 23,3 Hz |

Résultats :
- le contrôle LNCC est tenu sur les quatre plans ;
- en IM, le B0 moyen est dans le bruit de fmi sur les quatre plans ;
- la dispersion de Rust reste au plus 1,27 fois celle de fmi (seuil 1,5), sur subB-xy ;
- le rapport IM / LNCC de Rust vaut 0,32, 0,34, 0,61 et 0,64, médiane 0,48 (seuil 0,70). fmi donnait une médiane de 0,35.

Le gain de robustesse de l'IM se reproduit en Rust. **Critères 1 à 4 tenus ; critère 6 : CI de la PR verte sur
ubuntu et macos.**

## J : reconstruction jointe T1w + T2w, conception (2026-12-08, à valider)

Demande de François du 2026-12-08 : une reconstruction jointe des deux contrastes qui corrige ensemble B0, la GNL et fait
la super-résolution. Choix du même jour : couplage par la géométrie (champ et poses communs, l'IM comme mesure de l'accord
entre contrastes) plus un terme faible sur les bords des images ; développement directement dans medoxide ; on commence par
l'étage géométrique (J1) sans attendre le verdict d'E83. Cette section ne porte que sur **J1** ; le couplage des images
(J2) aura sa propre conception.

### Données

Un tour de Spinloop à deux contrastes : pour chaque contraste c ∈ {T1w, T2w}, une paire (reg, inv) dans chacune des trois
orientations, soit 12 acquisitions, dans une même séance, sans repositionnement. Données de développement : fantôme S33b
(T1w et T2w, vérité IRM 1,5 T) et cerveau sub-004 du 2026-12-08. Les deux contrastes sont exportés comme deux tours
(`ulf_tour.sh`), chacun avec ses fichiers ISMRMRD, son étape 1, son recalage et sa SR (« J0 », la chaîne actuelle).

### Ce que J1 estime

À images fixées (les volumes u_T1 et u_T2 de J0, grille de référence de chaque contraste), J1 ajuste :
- **un champ d'aimant f commun aux 12 acquisitions**, dans le repère de la référence T1w, sur une grille grossière (≈ 4 mm)
  interpolée trilinéairement, départ = moyenne des champs de l'étape 1 ramenés dans ce repère, prolongée hors de l'objet ;
- par acquisition a, **10 coefficients** : une constante et 9 harmoniques solides de degré ≤ 2 (dérive thermique,
  champ concomitant de la lecture, saut de porteuse entre les demi-paires) : b_a = f ∘ T_p + Σ_k c_{a,k} Y_k ;
- **la transformation T2w → T1w** : rigide plus une échelle par axe (6 + 3 paramètres). L'échelle porte l'écart de
  géométrie propre à la séquence vu sur le fantôme (T1w et T2w n'ont pas la même échelle résiduelle) ; elle est estimée
  par **IM globale** entre |u_T1| et |u_T2| (histogramme joint doux, fenêtres de Parzen, 32 classes), seule mesure
  qui convient à deux contrastes, puis affinée par l'attache.

Coût : la somme des attaches pondérées de la SR (G4 : Σ_p w_p ‖K_p (y_a − A_{p,a}(b_a) R_p u_c)‖²) sur les 12 acquisitions,
plus un faible laplacien de f − f₀ (comme `b0_single_joint.py` de fmi, qui fait la même chose sur un seul contraste et
sert de référence de méthode). Adam, ≈ 120 pas.

**GNL.** Le déplacement de la GNL est le même pour les 12 acquisitions (G1) : toutes les images et le champ peuvent donc
vivre dans le même repère déformé, comme aujourd'hui, sans erreur de modèle ; la GNL reste appliquée une fois à la fin, aux
deux volumes. Seule la base Y_k est évaluée aux positions vraies (r = q − d(r), point fixe), pour que « degré ≤ 2 » ait un
sens physique.

**Ce qui manque dans le code.** `OperateurSr` fige b0 à la construction et n'a pas de gradient par rapport à lui. J1 a
besoin de ∂L/∂b0(r) : pour chaque échantillon de lecture i, la phase exp(−2iπ b0 tᵢ) multiplie u avant la DFT, donc
∂L/∂b0(r) = Σᵢ 4π tᵢ · Im[ conj(u_i(r)) · (A_iᴴ K r_i)(r) ] (u_i : u déphasé à tᵢ ; r_i : résidu de l'échantillon i),
calculé dans la même boucle par paquets que l'adjoint (formule et signe vérifiés par le critère 1). Gradient analytique, comme `recalage` (pas d'autodiff de Burn).

### Découpage

- J1.1 : gradient de l'attache par rapport à b0 dans `operateur_sr` ;
- J1.2 : IM globale et son gradient, recalage T2w → T1w (rigide + échelles) ;
- J1.3 : champ commun + coefficients par acquisition, boucle d'Adam (module `jointe_contrastes`) ;
- J1.4 : SR de chaque contraste avec les champs de J1 (chaîne existante, étape 1 remplacée), GNL, sorties ;
- J1.5 : commande (`medx ulf --tours t1w,t2w`) et `ulf_tour.sh`.

### Critères (écrits avant le code, à valider)

1. **Gradient b0** : contre les différences finies centrées, en `f64`, sur un petit cas : erreur relative ≤ 1e-4.
2. **IM** : gradient contre différences finies ≤ 1e-4 ; sur S33b, recalage T2w → T1w retrouvé à 0,5 mm et 0,5° près
   après une perturbation connue (5 mm, 5°, 3 % d'échelle).
3. **Simulation** : 12 acquisitions simulées depuis les volumes J0 de S33b avec un champ connu (moyenne des champs de
   l'étape 1 + un gradient selon y de la taille de celui mesuré par la paire de contrôle de la séance + coefficients
   connus) et le modèle de bruit ; J1 retrouve le champ à ≤ 15 Hz RMS dans l'objet, la pente selon y à 10 % près, et
   fait mieux que les champs de l'étape 1 par paire.
4. **Fantôme S33b, réel** : P95 des bords des plans lus selon y ≤ 3,5 mm pour chaque contraste (≈ 5,5 avec J0) ; plan
   lu selon z pas pire que J0 de plus de 0,2 mm ; écart aux données de chaque acquisition ≤ 1,02 × J0 ; plan laissé dehors
   ≤ 1,00 × J0. Mesures par les outils de fmi (bords, déformation contre la vérité, plan laissé dehors).
5. **Cerveau sub-004, réel** : écart aux données ≤ 1,02 × J0 et plan laissé dehors ≤ 1,00 × J0, pour chaque contraste.
6. **Durée** : J1 (hors SR) ≤ 30 min sur la RTX libre.

J1 est retenu si 1 à 5 tiennent. Sinon la chaîne J0 reste, et cette section dit pourquoi.

### J1.1 et J1.2 : résultats (2026-12-08)

**J1.1, critère 1 tenu.** `OperateurSr` accepte un champ par acquisition (`avec_b0_par_acquisition`) et rend
∂L/∂b0_a (`gradient_b0`) par un adjoint pondéré par le temps, comme `OperateurCpr::gradient_direct` de l'étape 1. Contre
les différences finies centrées en `f64` (champs reg et inv différents, sensibilités, paquets incomplets) : écart relatif
≤ 1e-4 (`tests/operateur_sr.rs`). Toute la suite de `medoxide-ulf` reste verte.

**J1.2, critère 2 tenu** (module `contrastes`, `tests/contrastes.rs`) :
- ∂IM/∂b contre les différences finies en `f64` : 7,1e-7 au pire (12 voxels) ;
- gradient de la perte du recalage, en `f32`, en un point hors des nœuds : écart relatif 6,0e-4 (angles), 7,0e-5
  (translation), 5,0e-4 (échelles) ;
- fantôme synthétique à deux contrastes (ordre des intensités changé), perturbation de 5°/3°/2°, (5, −3, 2) mm et
  échelles (1,03 ; 0,98 ; 1) : déplacement RMS 0,16 mm dans l'objet, angles à 0,04° près, échelles à 0,5 % près
  (1,025 ; 0,976 ; 0,996).

**Écart à la conception.** L'IM est calculée sur toute la grille de la référence, fond compris. Restreinte à la tête de
la référence (masque de G6.1), elle était biaisée : son maximum était un mobile rétréci de 2 à 4 % (IM au vrai 1,531 contre
1,541 au point trouvé, sans flou), et le recalage s'arrêtait à 0,90 mm RMS. Le bord flou de la tête de la référence
s'appariait alors au fond du mobile. Le critère sur S33b réel reste à mesurer (J1.3 et suivants, sur la RTX).

### J1.3 : résultats sur cas synthétique (2026-12-08)

Module `jointe_contrastes` (`ProblemeJ1`, `estimer`) : champ commun f sur une grille grossière centrée sur la référence
du premier contraste, porté dans chaque plan par un `Reechantillonneur` (recalage du plan composé avec la
transformation de son contraste vers le premier), plus 9 harmoniques de degré ≤ 2 par acquisition ; Adam sur l'hôte ;
sensibilités remises à jour à u fixé au départ (comme `b0_single_joint.py`).

**Écart à la conception** : 9 coefficients par acquisition (harmoniques de degré 0 à 2, constante comprise), pas 10 :
la conception comptait la constante deux fois. Les harmoniques sont évaluées en coordonnées natives du plan (mm / 100),
comme `sh_basis` de fmi, et non aux positions vraies (sans la GNL) : leurs coefficients étant libres par acquisition,
le repère ne change que leur valeur, pas l'espace qu'elles engendrent, à la déformation de lecture près.

Cas synthétique (`tests/jointe_contrastes.rs`, `f64`) : deux contrastes × deux plans (le second lu selon un autre axe,
le second contraste tourné de 1,1° et décalé), mesures simulées avec un champ connu (champ commun non polynomial +
degré ≤ 2 propre à chaque acquisition), départ dans des champs « étape 1 » faux de 19 Hz RMS :
- gradient en f et en c contre les différences finies centrées : écart relatif ≤ 1,2e-9 ;
- 250 pas : erreur des champs posés 18,97 → 1,12 Hz RMS dans l'objet ; attache des quatre plans de 0,73–2,37 (champs
  faux) à 0,002–0,005.

Le critère 3 de J1 (simulation depuis les volumes J0 de S33b, avec le modèle de bruit) et les critères 4 à 6 demandent les
données réelles et la RTX : ils viennent avec J1.4 et J1.5.

**Lien avec le verdict E83 (2026-12-09).** Le verdict « IM non retenue » porte sur l'estimation du B0 d'une paire
(étape 1, paire mixte T1w reg + T2w inv). J1.2 se sert de l'IM pour autre chose : le recalage rigide + échelles entre
deux volumes SR de contrastes différents, usage classique de l'IM ; le champ de J1.3 reste estimé par l'attache aux
données, pas par l'IM. Sur S33b réel (RTX, 2026-12-09) : IM 0,439 à l'identité → 0,517 au recalage, échelles
(0,986 ; 0,983 ; 1,052).

### J1.4 et J1.5 : chaîne jointe (2026-12-08)

Module `chaine_jointe` (`executer_jointe`) et exemple `ulf_jointe` : la chaîne part des sorties J0 de chaque contraste
(recalage des plans, champs de l'étape 1, volume SR `sr_a1`), recale le second contraste sur le premier par IM (J1.2, sur
des volumes ramenés à 2 mm), estime le champ joint (J1.3), puis refait la SR de chaque contraste avec ses champs J1
(`sr::reconstruire_assemble`) et applique la GNL au volume final. Sorties : `j1.json`, `champ_j1.nii.gz`,
`<contraste>/sr_a*.nii.gz`, `sr_a*_gnl.nii.gz`, `sr.tsv`.

```
cargo run --release --example ulf_jointe -- <sortie> \
  --tour t1w:<t1w.h5>:<sortie J0 T1w> --tour t2w:<t2w.h5>:<sortie J0 T2w> [--gnl …]
```

**Écart à la conception** : l'entrée est l'exemple `ulf_jointe`, pas encore une sous-commande `medx ulf --tours` ni
`scripts/ulf_tour.sh` (à brancher après l'évaluation sur données réelles).

**Garde-fou du recalage entre contrastes.** Sur le fantôme synthétique en blocs du test de bout en bout, l'IM trouvait des
échelles de 1,10 : un fantôme fait de blocs laisse l'IM presque plate en échelle. `recaler_contrastes` compare donc l'IM
finale à l'IM de l'identité et garde l'identité si le recalage ne l'améliore pas (`identite_gardee` dans `j1.json` et le
journal). Sur ce test l'identité n'est pas gardée (0,1268 contre 0,1357 au point trouvé).

**Point à surveiller.** Dans le test de bout en bout, le vrai champ est nul, et J1 baisse pourtant l'attache d'environ 13 % :
le champ absorbe une part des erreurs de l'image (ici une SR d'une seule itération). Sur données réelles, les critères 4
(bords) et 5 (attache et plan laissé de côté) diront si ce gain est géométrique ou s'il compense des défauts de la SR.

### J1 : résultats sur données réelles (2026-12-10)

Deux passages de `scripts/ulf_jointe.sh` sur la PGX (la RTX, 11 Go, ne tient pas deux contrastes assemblés en même
temps) : fantôme S33b (J0 = sorties `ulf_tour.sh` T1w et T2w du 5 déc.) et cerveau sub-004 (`vol1208`, J0 du 9 déc.).
Orientation PLI, GNL appliquée au volume final.

**Recalage T2w → T1w (J1.2).** S33b : IM 0,439 (identité) → 0,517, échelles (0,986 ; 0,983 ; 1,052). sub-004 : échelles
(1,097 ; 1,080 ; 1,034), alors qu'un recalage indépendant (SuperSynth) donne environ (1,06 ; 1,05 ; 1,06) : l'IM
surestime l'échelle sur les deux premiers axes.

**Champ joint (J1.3), attache par plan, S33b** (étape 1 par paire / départ J1 / fin J1) :

| contraste | plan | étape 1 | départ | fin |
|---|---|---|---|---|
| T1w | yz | 5,69 | 6,25 | 5,58 |
| T1w | zx | 6,40 | 7,62 | 6,43 |
| T1w | yx | 7,33 | 7,86 | 7,14 |
| T2w | yz | 1,90 | 2,02 | 1,88 |
| T2w | zx | 1,81 | 2,06 | 1,89 |
| T2w | yx | 1,82 | 1,91 | 1,80 |

Le champ commun fait mieux que les champs par paire sur 4 plans sur 6. Sur sub-004 il fait moins bien sur les 6 plans ;
l'attache oscille fortement au début (12,6 → 55) avant de redescendre à 11,97 en fin de course (Adam, 120 pas).

**SR finale, écart aux données (critère 4 et 5, J1 contre J0)** :

| cas | contraste | J1 / J0 |
|---|---|---|
| S33b | T1w | 1,85/1,83/2,00 contre 1,51/1,61/1,62 (+14 à +24 %) |
| S33b | T2w | 1,16/1,13/1,14 contre 1,06/1,06/1,05 (+6 à +10 %) |
| sub-004 | T1w | +2 à +5 % sur les trois plans |
| sub-004 | T2w | −1 % (yz), −3 % (zx), +0,7 % (yx) |

**Verdict des critères.** 1 et 2 tiennent (synthétique). 3 (simulation) n'a pas tourné. 4 : échoue sur l'attache
(≥ 1,06 × J0, seuil 1,02) ; bords et plan laissé dehors pas encore mesurés. 5 : échoue en T1w, tient en T2w sur deux plans
sur trois. 6 : J1 seul a pris 12 846 s sur sub-004 (PGX partagée, en `f64`), loin des 30 min ; non mesuré sur la RTX libre.
**J1 n'est donc pas retenu en l'état : la chaîne J0 reste.**

**Pistes, dans l'ordre.** (a) Le départ de J1 est pire que l'étape 1 sur tous les plans : partir des champs de l'étape 1
(champ commun = leur moyenne, harmoniques par acquisition = l'écart à cette moyenne) au lieu d'un champ projeté. (b) La SR
finale perd plus que J1 ne gagne : vérifier que la SR jointe garde le recalage par plan de J0 et ne repart pas avec des
paramètres figés au mauvais point. (c) Pas d'Adam plus petit ou décroissant, et plus de pas, pour supprimer l'oscillation
sur sub-004. (d) Échelles de l'IM bornées par un a priori (SuperSynth ou l'échelle mesurée sur fantôme). J2 attend que J1
batte J0 au moins sur S33b.

### J1, départ corrigé (2026-12-10)

Validé par François après le bilan ci-dessus : J1 part désormais **exactement** des champs de l'étape 1. Chaque
acquisition garde son champ de l'étape 1 comme terme fixe, et J1 n'y ajoute qu'une correction commune lisse (grille de
4 mm) et ses 9 harmoniques, qui partent de 0 : b_a = b_a⁽¹⁾ + F_p f + Σ_k c_{a,k} Y_k (`DepartJ1::Etape1`, par défaut).
L'ancien départ projeté reste disponible (`--depart-j1 projete`). Le pas d'Adam décroît en cosinus de 3 à 0,3 Hz
(`--lr-j1 3:0.3`), et J1 rend le meilleur point visité (`best_step` dans `j1.json`) : sa perte ne peut plus finir
au-dessus du départ. Sur le cas synthétique, l'erreur des champs passe de 18,97 à 4,81 Hz RMS.

**Témoin.** Sur S33b, l'attache à image fixée de J1 était proche de l'étape 1 (± 2 %), alors que la SR finale perdait
14 à 24 %. L'écart vient donc peut-être de la SR refaite dans `ulf_jointe` (sensibilités remises à jour à u de J0,
assemblage) plutôt que des champs. `--pas-j1 0` refait la SR jointe avec les champs de l'étape 1 inchangés : si elle
perd déjà contre J0, le défaut est dans cette SR, pas dans J1. Ordre des passages sur la PGX : témoin S33b, puis J1
corrigé S33b.

**Résultats du 10 déc. (S33b, PGX, c7086f6).** Le témoin (`--pas-j1 0`) redonne, à 1e-4 près, une J0 refaite au même
code (`ulf_sr` avec le recalage et l'étape 1 des J0 du 5 déc.). L'écart du 9 déc. ne venait donc pas de la jointe, mais
du code : les J0 du 5 déc. (0ea9141) n'avaient pas le modèle de bruit en miroir (M1). Avec M1, σ monte de 3 à 4 % et
l'écart aux données de +0,2 à +0,4 en T1w et d'environ +0,08 en T2w. **La base de J1 est la J0 refaite au code actuel**,
jamais un calcul d'un autre code.

| contraste | plan | J0 actuelle | J1 corrigé | J1 / J0 |
|---|---|---|---|---|
| T1w | yz | 1,872 | 1,860 | 0,994 |
| T1w | zx | 1,830 | 1,817 | 0,993 |
| T1w | yx | 2,026 | 2,014 | 0,994 |
| T2w | yz | 1,163 | 1,159 | 0,997 |
| T2w | zx | 1,122 | 1,117 | 0,996 |
| T2w | yx | 1,136 | 1,135 | 0,999 |

(écart aux données à α = 1 ; à α = 0,5, mêmes rapports.) Attache de J1 à image fixée : −1,7 à −3,3 % par plan ; perte
24,95 → 24,34, pic à 72,8 au pas 2 (pas de départ de 3 Hz trop grand), repassée sous le départ vers le pas 40, meilleur
point au dernier pas (120). Correction commune : 3,5 Hz RMS dans l'objet, 8,6 Hz au plus. Durée de J1 : 5 996 s sur la
PGX (GPU partagé).

**Verdict provisoire.** Critère 4, attache : tenu (≤ 1,02 × J0 ; J1 fait même un peu mieux sur les 6 plans). Le gain
reste faible (−0,6 % en T1w, −0,1 à −0,4 % en T2w) : c'est la mesure des bords des plans lus selon y (outils de fmi) qui
dira si la correction commune est géométrique. Restent à faire : bords S33b, plan laissé dehors, puis sub-004 (critère 5)
avec ce départ, et un pas de départ plus petit (1 Hz) pour supprimer le pic.

### J1 sur les cerveaux sub-004 (2026-12-12/13)

Passages sur la PGX au commit 5d5a52e, départ étape 1, `--lr-j1 1:0.1`, 160 pas, comparés à un témoin (`--pas-j1 0`) et
à des J0 refaites au même code. Écart aux données à α = 1 (J1 / témoin / J0) :

| séance | contraste | yz | zx | yx |
|---|---|---|---|---|
| 10 déc. (T1w recadrée à 230 mm) | T1w | 1,5214 / 1,5231 / 1,5243 | 1,5421 / 1,5512 / 1,5586 | 1,3879 / 1,3880 / 1,3891 |
| 10 déc. | T2w | 1,0937 / 1,0941 / 1,0941 | 1,1736 / 1,1738 / 1,1738 | 1,1521 / 1,1524 / 1,1524 |
| 8 déc. | T1w | 1,3123 / 1,3122 / 1,3121 | 1,3919 / 1,3916 / 1,3948 | 1,2524 / 1,2526 / 1,2524 |
| 8 déc. | T2w | 1,4608 / 1,4606 / 1,4606 | 1,1724 / 1,1728 / 1,1729 | 1,3437 / 1,3435 / 1,3436 |

- La correction commune de J1 est minuscule sur le cerveau : 0,2 à 0,4 Hz RMS, 2 Hz au plus. Elle était de 3,5 Hz sur
  S33b. Son attache baisse de 0,3 à 0,5 % ; le meilleur point est au dernier pas, mais la pente y est d'environ 1e-6
  par pas. Plus de pas n'y changerait rien.
- Le peu de gain contre J0 (au plus −1 % en T1w zx) vient surtout de la SR jointe elle-même (le témoin), pas du champ
  commun.
- Recalage T2w → T1w (J1.2) : sur le 8 déc., l'IM trouve des échelles (1,097 ; 1,080 ; 1,034), cohérentes avec
  SuperSynth (≈ 5 % d'écart d'échelle entre contrastes). Sur le 10 déc., elle trouve (1,143 ; 1,253 ; 1,007), ce qui
  n'est pas plausible. La jointe ne réduit pas cet écart d'échelle (Dice SuperSynth T1w/T2w 0,818 avec ou sans J1).

**Verdict.** Critères 4 et 5 sur l'attache : tenus (J1 ≤ J0 partout à 2e-4 près). Mais **J1 n'apporte presque rien** :
avec les champs de l'étape 1 comme départ, le champ commun n'a presque plus rien à corriger. Le défaut géométrique qui
reste entre contrastes est une **échelle d'environ 5 % propre à chaque séquence**. Les mesures sur le fantôme du 7 déc.
la montraient déjà, et elle est la même chaque jour (T1w x +5,7 %, T2w y +4 %). Un champ B0 lisse ne la représente pas.

## K : échelle propre à chaque séquence (conception, 2026-12-13, à valider)

Choix de François (13 déc.) après J1 : traiter d'abord l'écart d'échelle entre séquences, avant de coupler les images
(J2). Fait de départ : contre la vérité TSE du fantôme (7 déc., outils de fmi), le volume SR + GNL garde une échelle
affine résiduelle, la même chaque jour. Elle vaut x +5,7 / y +2,5 / z −2,2 % en T1w, et y +4 % seulement en T2w. Sur le
cerveau du 8 déc., T2w → T1w donne environ 5 % (IM et SuperSynth d'accord). Un champ B0 lisse ne la représente pas (J1).

### Hypothèses à départager

- **H1, gradients par axe machine** : un gain de gradient faux par axe, appliqué par chaque séquence à sa façon (état
  calibré M11 de Spinloop, échelles des gradients de lecture et de phase), qui donne une échelle par séquence et par axe
  machine, la même pour les trois plans.
- **H2, rôle lecture / phase** : l'échelle dépend du rôle de l'axe dans le plan (lecture contre phase : κ ne recale que
  la lecture). Elle change alors d'un plan à l'autre pour un même axe machine.
- **H3, termes l = 1 de la GNL** : `--gnl-sans-lineaire` retire les termes linéaires du modèle GNL, parce qu'ils sont
  relatifs aux échelles de la TSEv2. Une partie de l'écart pourrait être ces termes.

### Découpage

- **K1, diagnostic (aucun code de méthode)** : sur S33b, recaler par affine (12 paramètres) l'image de chaque plan
  (étape 1, `u` de la paire, déjà à la géométrie de la machine) et le volume SR + GNL sur la vérité TSE (MRI01 pour T1w,
  MRI02 pour T2w), avec l'outil de fmi (`mo_phantom_deformation`). H1 prédit une échelle par axe machine commune aux
  trois plans ; H2 prédit qu'elle suit le rôle lecture / phase. Refaire avec et sans `--gnl-sans-lineaire` (H3).
- **K2, modèle** : selon K1, une matrice diagonale S_q (H1, par séquence q, 3 paramètres) appliquée dans R_p de toutes
  les acquisitions de la séquence, ou une échelle par rôle (H2, 2 paramètres par séquence), estimée sur le fantôme contre
  la vérité. Elle est rangée comme le modèle GNL : un fichier privé désigné par son empreinte, une entrée par
  séquence (générateur et version). Si H3 l'explique, garder les termes l = 1 suffit, sans modèle nouveau.
- **K3, application** : refaire J0 S33b et sub-004 (8 et 10 déc.) avec la correction, au même code que leurs témoins.

### Critères (écrits avant le code, à valider)

1. **K1 tranche** : les échelles par plan d'une même séquence sont égales à 0,5 % près par axe machine (H1), ou suivent
   le rôle à 0,5 % près (H2). Sinon, on s'arrête et on le dit.
2. **Fantôme S33b** : échelle affine résiduelle contre la vérité ≤ 1 % par axe pour T1w et T2w (5,7 % au pire
   aujourd'hui), sans que le P95 des bords se dégrade de plus de 0,2 mm ; écart aux données ≤ 1,01 × J0 au même code.
3. **Stabilité** : la correction estimée sur S33b, appliquée à une autre séance de fantôme (S31 ou S32), y laisse ≤ 1,5 %.
4. **Cerveau sub-004** : échelles T2w → T1w trouvées par SuperSynth ≤ 1,5 % de 1 par axe sur les 8 et 10 déc. (≈ 5 %
   aujourd'hui) ; Dice SuperSynth T1w/T2w en hausse.
5. **Pas de valeur de la machine dans le dépôt** : la calibration ne vit que dans le fichier privé.

### K1 : résultats (2026-12-13)

Fantôme S33b, J0 du 5 déc. Échelle − 1 (%) par axe machine, recalage affine de fmi (`mo_phantom_deformation`) contre la
TSE (MRI01 pour T1w, MRI02 pour T2w). L = lecture, P1 = phase dans le plan, P2 = phase entre coupes. Les plans de chaque
volume sont pris un par un (u de l'étape 1, à 1 mm, GNL comprise).

| | x | y | z |
|---|---|---|---|
| T1w SR + GNL (sans l = 1) | +6,2 | +1,7 | −0,3 |
| T1w SR sans GNL | +8,7 | +2,3 | +0,1 |
| T1w SR + GNL avec l = 1 | +5,4 | +1,9 | +0,3 |
| T1w plan yz | +8,3 (P2) | +1,4 (L) | +0,1 (P1) |
| T1w plan zx | +8,7 (P1) | +2,3 (P2) | −1,0 (L) |
| T1w plan yx | +8,5 (P1) | +1,2 (L) | +0,9 (P2) |
| T2w SR + GNL (sans l = 1) | +1,5 | +3,1 | −0,4 |
| T2w SR sans GNL | +4,0 | +3,9 | +0,1 |
| T2w SR + GNL avec l = 1 | +0,7 | +3,4 | +0,2 |
| T2w plan yz | +1,8 (P2) | −0,7 (L) | +0,9 (P1) |
| T2w plan zx | +4,4 (P1) | +2,9 (P2) | −4,9 (L) |
| T2w plan yx | +4,3 (P1) | −0,3 (L) | −0,9 (P2) |

- **L'écart est porté par x, toujours codé en phase.** En T1w, l'échelle de x est la même dans les trois plans
  (+8,3 à +8,7 %) : H1 tient pour x. En T2w, elle vaut +4,3 à +4,4 % en phase dans le plan, mais +1,8 % en phase entre
  coupes (plan yz) : elle dépend du rôle, ce qui va dans le sens de H2. Même bobine, deux séquences, deux échelles : l'écart
  vient du codage de phase de chaque séquence, pas du gradient lui-même.
- **La lecture est proche de 1** une fois le B0 corrigé (κ), sauf z lu dans zx en T2w (−4,9 %), que le recalage de la
  SR absorbe (z de la SR : −0,4 %).
- **H3 écartée** : les termes l = 1 de la GNL pèsent au plus 0,7 % par axe.
- Non expliqué : y de la SR (+2,3 % en T1w, +3,9 % en T2w sans GNL) est plus grand que y lu dans le plan yz.
- Les valeurs absolues dépendent de l'outil et de la vérité : jusqu'à 2 points en x avec `spinloop_recon` contre la SWI
  (les chiffres du 7 déc. venaient de cet outil-là, pas de fmi). L'écart de 4 à 5 points entre T1w et T2w en x se
  retrouve avec tous.

**Critère 1** : tenu pour T1w (H1, 0,4 point d'écart entre plans), pas pour T2w (2,6 points entre P1 et P2 pour x).
La cause probable est en amont, dans le codage de phase de x propre à chaque séquence (échelles des gradients de l'état
calibré pour la T1w A de Spinloop, calibration de la conversion Magripy pour la TSEv4), et pas dans la reconstruction.

### K2a : la cause est en amont, dans la séquence T2w jouée (2026-12-13)

Analyse hors machine des séquences réellement jouées à S33b. L'étirement ne suit pas l'amplitude des lobes : en T1w, il
est le même pour des lobes de 2,65 et de 1,03 mT/m, et la T2w, aux lobes plus hauts, s'étire moins. Il ne suit pas non
plus leur durée. Il vient d'un **champ de vue codé différent du champ de vue supposé** :

- la T2w (TSEv4 convertie depuis Magripy) code 249,9 mm en lecture, 240,3 mm en phase 1 et 244,2 mm en phase 2, alors que
  la reconstruction suppose 230 mm. La conversion relit des comptes calculés avec les pleines échelles de Magripy à l'aide
  de celles d'un autre état, et la permutation des voies ne les remet pas à l'échelle ;
- la T1w A code bien 230 mm, mais elle est compilée avec un autre état calibré que la T2w.

Un modèle sans paramètre ajusté, échelle = (230 / champ codé) × (pleine échelle vraie / pleine échelle de l'état),
prédit la T2w à partir de la T1w. Pour x, il prédit +1,8 en phase 2 (mesuré +1,8) et +3,6 à +3,8 en phase 1 (mesuré
+4,3 à +4,4). Pour y, il tient à 0,4 point près. Pour z, il reste 2 à 3 points non expliqués. L'étirement de la T1w
elle-même (+8,5 % en x) désigne la pleine échelle de x de son état, à vérifier sur le fantôme.

Conséquence pour K2 : la correction à la source se fait dans Spinloop (conversion de la TSEv4, contrôle du Δk de chaque
séquence contre son champ de vue, pleine échelle de x). Dans medoxide, il ne reste qu'à corriger les données déjà
acquises : un facteur par axe et par plan, déduit des séquences jouées, plutôt qu'estimé sur l'image.

## MS : super-résolution multi-séances, conception (2026-12-17, validée le 2026-12-17) ; non retenue (2026-12-20)

Demande de François (17 déc.) : combiner les trois séances longues du même sujet (sub-004, 8, 10 et 16 déc.) dans une
seule super-résolution, pour gagner en rapport signal sur bruit. Un essai sans code a précédé : la moyenne des trois
volumes SR (8 et 10 déc. recalés par affine sur le 16) est plus lisse mais pas plus nette, et en T2w elle perd en
netteté. Moyenner des volumes déjà débruités par l'a priori n'apporte presque rien ; il faut combiner les **données**.

### Données

Pour un contraste, une paire (reg, inv) par plan et par séance : 3 séances × 3 plans × 2 = 18 acquisitions. Chaque
séance a déjà sa chaîne J0 (`ulf_tour.sh`) : fichiers ISMRMRD, étape 1 (`etape1/<plan>.h5`), recalage intra-séance
(`recalage.h5`, avec déformation de lecture) et volume `sr_a1.nii.gz` sur la grille de référence (avant GNL).

Ce qui change d'une séance à l'autre :
- la **pose de la tête** (le sujet est réinstallé) ;
- l'**échelle par axe** : les 8 et 10 déc., les pleines échelles des gradients de l'état calibré étaient fausses
  (K2a, K3) ; les volumes sont étirés de 5 à 9 % en x et y. Un essai par affine (12 paramètres, IM, SimpleITK) des SR
  du 8 et du 10 sur celle du 16 trouve, en T1w, 1,08 / 1,06 / 1,00 et 1,09 / 1,05 / 1,00 (y / z / x de la machine
  dans l'ordre de la grille) ;
- le **champ B0** (shim, dérive) : déjà propre à chaque paire, estimé par l'étape 1 ;
- le **gain** de chaque acquisition : déjà estimé par plan dans PnP-HQS ;
- en T2w, un **contraste** un peu différent (TSEv4 des 8 et 10 déc. sans la calibration B1 du jour).

### Modèle

Le volume u vit dans la grille de référence de la séance de référence s₀ (celle donnée en premier, ici le 16 déc.).
Pour l'acquisition (s, p), le recalage devient la composition de la pose de séance et du recalage intra-séance :

x_ref = A_s (M_{s,p} (g + d_{s,p}(g) e₀) + t_{s,p}) + b_s,

soit M' = A_s M_{s,p} et t' = A_s t_{s,p} + b_s, la déformation de lecture restant dans le repère natif. (A_s, b_s) est
une affine (12 paramètres) qui porte la pose et l'échelle de la séance ; A_{s₀} = I. Le reste de l'assemblage ne change
pas : sensibilités, K_p, poids w_p = σ_ref / σ_{s,p} (une séance plus bruitée pèse moins), gains par acquisition.
σ_HR suit le nombre total de paires (√9 au lieu de √3), puisque `assembler` divise déjà par √(nombre de paires).

**Pose de séance.** Estimée hors de la SR, par affine IM (SimpleITK, trois niveaux) du `sr_a1.nii.gz` de la séance
sur celui de s₀, sur la grille d'indices (pas de 1 mm, origine au centre, sans tenir compte des en-têtes, qui
diffèrent entre versions). `scripts/pose_seance.py` écrit (A_s, b_s) dans le repère de la grille (axes y, z, x). Pas
d'affinage dans la SR dans cette première version.

**GNL.** Dans J0, la GNL n'est pas dans R_p : elle corrige le volume après la SR. Les volumes avant GNL sont donc dans
le repère déformé de la machine, et la tête n'est pas au même endroit d'une séance à l'autre : l'affine de séance ne
représente la différence de GNL qu'à l'ordre 1. On le garde pour cette version (erreur attendue ≤ 1 mm, à mesurer par
le critère 4) ; la GNL est appliquée au volume final avec la géométrie de s₀. Une version suivante mettrait la GNL dans
R_p (variante A de G0), ce qui demande des recalages intra-séance sans déformation de lecture.

### Ce qui change dans medoxide-ulf

- `sr` : un plan est nommé `<séance>/<plan>` (`1216/yz`) ; [`PLANS`] reste la liste des plans, lue sur la partie après
  la dernière barre. `assembler` trie par plan en gardant l'ordre des séances, refuse un nom en double (et non plus un
  plan en double), prend la géométrie (replis, grille de référence, GNL native) sur le plan. Sans préfixe, rien ne
  change.
- `seances` (nouveau) : `Seance` (nom, dossier ISMRMRD, recalage, étape 1, pose), composition de la pose et du
  recalage, construction des plans de toutes les séances, et `executer` (SR, volumes, GNL du volume, `sr.tsv`,
  `provenance.json`, `poses.tsv`) ; les fonctions d'écriture de `chaine` sont partagées.
- exemple `ulf_sr_seances` ; script `scripts/pose_seance.py` ; script `scripts/ulf_seances.sh` (poses puis SR).

### Critères (écrits avant le code, à valider)

1. **Rien ne change à une séance** : `ulf_sr_seances` avec la seule séance s₀ donne le volume de `ulf_sr` avec le même
   recalage et la même étape 1, au même code, à 1e-5 près (relatif, max).
2. **Composition** : test unitaire, pose connue (rotation, échelle, translation) : le point natif tombe au même endroit
   de la référence par la composition que par les deux transformations l'une après l'autre (1e-9 mm).
3. **Synthétique** : deux séances simulées depuis un même volume, la seconde déplacée par une pose connue, bruit
   indépendant : la SR à deux séances (pose vraie) a une erreur RMS contre le volume vrai plus petite que celle d'une
   séance seule, et le bruit dans un fond homogène baisse d'au moins 25 % (√2 attendu sans a priori).
4. **Cerveau sub-004, réel**, contre le témoin = SR du 16 déc. seul au même code (critère 1) :
   - écart aux données de chaque acquisition du 16 déc. ≤ 1,03 × témoin, et pour chaque acquisition des 8 et 10 déc.
     ≤ 1,10 × l'écart de sa propre SR J0 (pose et échelle bien rendues) ;
   - netteté : P95 de la largeur des bords cerveau / LCR (outils de fmi) pas pire que le témoin de plus de 0,2 mm ;
   - bruit : écart type dans la substance blanche (masque SuperSynth érodé, champ lent retiré) en baisse d'au moins 20 %
     en T1w ;
   - contraste SG/SB (CNR, masques SuperSynth) au moins égal au témoin.
5. **Durée et mémoire** : 18 acquisitions tiennent sur la PGX (mémoire unifiée) ; durée notée. La RTX (11 Go) n'est
   pas visée.

La SR multi-séances est retenue pour un contraste si 1 à 4 tiennent. Sinon on garde la SR d'une séance, et cette section
dit pourquoi.

### MS : résultats sur sub-004 (2026-12-19/20), non retenue

Trois séances (8, 10 et 16 déc.), référence le 16, sur la PGX (`scripts/ulf_seances.sh`, 105f532). Le témoin (16 déc.
seul, même code) redonne la SR J0 à 1e-4 près (critère 1 tenu). Mesures sur `sr_a1_gnl` dans les masques SuperSynth de
la SR du 16 (SB 2+41, SG 3+42, érodés d'un voxel, champ lent retiré) :

| | T1w témoin | T1w 3 séances | T2w témoin | T2w 3 séances |
|---|---|---|---|---|
| écart type relatif dans la SB | 3,86 % | 4,17 % | 16,3 % | 15,3 % |
| contraste SG/SB | +0,58 % | +0,53 % | +38,3 % | +35,6 % |
| CNR SG/SB | 0,203 | 0,207 | 2,89 | 2,81 |
| gradient p99 / SB | 0,306 | 0,298 | 1,206 | 1,090 |
| écart aux données des acquisitions du 16 | 1 | × 1,05–1,06 | 1 | × 1,02–1,03 |
| durée PGX (GPU partagé) | 5 h 23 | 12 h 43 | 7 h 33 | 15 h 43 |

Poses de séance (affine IM des `sr_a1`) : déterminant 0,85 et 0,91 en T1w (l'erreur d'échelle des 8 et 10 déc.),
0,98 et 1,07 en T2w, translations jusqu'à 9,6 mm. La séance du 8 déc. colle nettement moins bien à ses données en T2w
(1,54 et 1,40 contre 1,11–1,21).

**Verdict** : critère 4 non tenu pour les deux contrastes. La SR à trois séances est plus lisse (gradients −3 % en
T1w, −10 % en T2w), le contraste baisse, et le bruit ne baisse qu'en T2w (−6 %, loin des 40 % attendus). Causes
probables, non départagées :
- les poses : une affine par séance, estimée sur des volumes avant GNL, avec la tête à ± 10 mm d'une séance à l'autre,
  ne remet pas les plans en correspondance au voxel près ;
- σ_HR suit le nombre de paires (14,2 → 8,2) : l'a priori débruite moins, et ce que les séances ont d'incohérent
  reste comme du grain fin ;
- en T2w, le contraste des 8 et 10 déc. diffère (TSEv4 sans la calibration B1 du jour).

On garde la SR d'une séance. Une suite éventuelle demanderait d'affiner les poses par plan et par séance dans la SR et de
mettre la GNL dans R_p ; elle n'est pas engagée. Le code (`seances`, `ulf_sr_seances`) reste, sans effet sur la chaîne
d'une séance.

## S1.2 : lecture des séances au contrat multiplane-1 (2026-12-25)

L'ADR 0029 de Spinloop (acceptée le 2026-12-03) fixe ce qu'une acquisition destinée à la reconstruction multi-plans porte
dans ses paramètres utilisateur : `acquisition_contract` = `multiplane-1`, puis `plane` (`yz`, `xy`, `zx`), `polarity`
(`reg` : lecture +, `inv` : lecture −), `pair` et `series`. Jusqu'ici, medoxide déduisait le plan des deux premiers axes de
`axes` et la polarité de `read_sign` ; cette lecture reste celle des séances antérieures au contrat (« à leurs risques »).

### Ce qui change
- `medoxide-ismrmrd` lit le contrat quand `acquisition_contract` est présent : `plane`, `polarity`, `pair`, `series` vont dans
  `Acquisition::multiplans`, et `plane` dans `Acquisition::plan`.
- `paires_du_dossier` apparie par `pair` quand les fichiers portent le contrat, et par plan sinon (inchangé).
- Hors de cette étape : `noise_ref`, `calibration_sha256`, `encoding_scale_xyz`, `tuning_id`, `partial_fourier` et les autres
  champs de la section 2 de l'ADR (lus plus tard, quand une étape s'en servira) ; le contrôle « une série a ses trois plans »
  (la séance du 27/11 n'a qu'un plan : medoxide doit encore accepter un plan seul).

### Critères (écrits avant le code)
1. **Lecture** : un fichier au contrat donne `plan`, polarité, `pair` et `series` exactement comme écrits ; un fichier sans
   `acquisition_contract` est lu comme avant (fixture `spinloop.h5` et ses valeurs attendues inchangées).
2. **Refus** (message qui nomme le champ), chacun couvert par un test :
   (a) `acquisition_contract` autre que `multiplane-1` ;
   (b) un des quatre champs absent ou vide ; `plane` hors de `yz`, `xy`, `zx` ; `polarity` hors de `reg`, `inv` ;
   (c) `plane` ≠ les deux premiers caractères de `axes` ;
   (d) `polarity` en désaccord avec `read_sign` (`reg` ↔ 1, `inv` ↔ −1), ou `read_sign` absent.
3. **Appariement** : avec le contrat, une paire = exactement une `reg` et une `inv` de même `pair` et même `plane` ; refus
   sinon, et refus d'un dossier qui mêle fichiers au contrat et fichiers sans contrat. Deux paires du même plan dans un
   dossier sont refusées (la chaîne prend un plan une fois). Les clés de sortie restent les noms de plans.
4. **Pas de régression** : `cargo test -p medoxide-ismrmrd -p medoxide-ulf` vert ; `cargo clippy -D warnings` vert.

## S1.3 : lecture d'une séance Spinloop importée (2026-12-25)

Spinloop range une séance importée dans un dossier qui porte `manifest.json`, une acquisition par sous-dossier
`acq-NN_<slug>/raw.h5`, le bruit et les autres rôles à côté des volumes multi-plans. `medx ulf` attendait un dossier à plat
qui ne contienne que les six fichiers : il fallait les rassembler à la main.

### Ce qui change

- `medoxide-ismrmrd::contrat_annonce` lit `acquisition_contract` de l'en-tête sans lire les données.
- `medoxide-ulf::sr::fichiers_ismrmrd` : un dossier avec `manifest.json` est une séance Spinloop ; on y retient les
  `acq-*/raw.h5` qui annoncent un contrat, les autres sont laissés de côté. Sans `manifest.json`, rien ne change (les `.h5`
  du dossier, tous lus). `paires_du_dossier` passe par là, donc `medx ulf <séance>` aussi.
- Une séance qui tient deux séries est refusée par l'appariement (deux paires du même plan) : choisir la série est pour
  plus tard.

### Critères (écrits avant le code)

1. Dossier à plat : mêmes fichiers qu'avant ; séance : seuls les `raw.h5` au contrat, triés ; séance sans contrat :
   refus qui nomme `multiplane-1` (tests `tests_seance`).
2. Sur la première séance jouée par `seance_multiplans`, `medx ulf <dossier de séance> -o <sortie>` va jusqu'au volume
   super-résolu sans copie à la main (à faire après la séance).

Sur la PGX ou la RTX, la même lecture passe par `lance` : `scripts/ulf_seance.sh garage:spinloop/exams/<…>/ses-<…>`
copie la séance depuis Garage, compile medx, prépare l'a priori et écrit la sortie de `medx ulf` dans `$SORTIE/ulf`
(préférer la PGX : sur la RTX, étape 1 et recalage dans un même processus manquent de mémoire).
