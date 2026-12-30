# medx svr : reconstruction coupe-vers-volume

> **En développement.** `medx svr recon` fonctionne de bout en bout et a été évalué
> ([Validation](validation.md#svr-reconstruction-coupe-vers-volume)), mais sur un
> seul jeu de données et sans vérité terrain sur des acquisitions réelles. Lisez les
> [limites](#limites) avant de l'utiliser.

En IRM fœtale, on acquiert plusieurs **stacks** de coupes 2D épaisses (par exemple un
stack axial, un coronal et un sagittal). Le fœtus bouge entre deux coupes : chaque
coupe est donc dans une position légèrement différente. `medx svr recon` estime le
mouvement de chaque coupe, puis reconstruit **un volume 3D** à partir de toutes les
coupes. Les méthodes sont décrites dans
[Algorithmes et références](algorithmes.md#svr-reconstruction-coupe-vers-volume).

## Reconstruire un volume

Il faut **au moins deux stacks de plans différents** et **un masque cérébral par
stack**. Les masques s'obtiennent avec [`medx fetalbet`](fetalbet.md) :

```bash
for plan in ax cor sag; do
  ./target/release/medx fetalbet --input stack_$plan.nii.gz --output masque_$plan.nii.gz
done

./target/release/medx svr recon \
  --input stack_ax.nii.gz stack_cor.nii.gz stack_sag.nii.gz \
  --mask  masque_ax.nii.gz masque_cor.nii.gz masque_sag.nii.gz \
  --output volume.nii.gz --poses poses.tsv
```

La commande écrit sur la sortie d'erreur le nombre de stacks et de coupes, l'algorithme et
le device de calcul, puis `Volume écrit dans "…" en N s`.

| Option | Rôle | Défaut |
|---|---|---|
| `--input` | Deux stacks NIfTI au moins (`.nii` ou `.nii.gz`). | requis |
| `--mask` | Un masque cérébral par stack, **dans le même ordre**, sur la même grille que le stack. | requis |
| `--output` | Volume reconstruit (NIfTI `float32`, compressé si le nom finit par `.gz`). Son dossier doit exister. | requis |
| `--poses` | Écrit aussi le mouvement estimé de chaque coupe ([format](#fichier-de-poses)). | aucun |
| `--motion` | Estimation du mouvement : `s2s` (coupe-coupe) ou `s2v` (coupe-volume). | `s2s` |
| `--device` | Où se font les calculs : `cpu` ou `wgpu` (GPU). | CPU, voir [ci-dessous](#cpu-ou-gpu) |
| `--resolution-mm` | Côté des voxels du volume reconstruit. | 0,8 |
| `--alpha` | Poids de la régularisation (lissage) : plus il est grand, plus le volume est lisse. Trop faible, le volume garde un hachurage régulier et des valeurs négatives ; trop fort, il devient flou. Le défaut (0,05) donne une netteté comparable à celle de SVRTK ; à 0,03 une texture bruitée apparaît sur les sujets très agités, à 0,1 et plus le volume est nettement plus lisse. | 0,05 |
| `--s2s-highpass-mm` | Avec `s2s` : passe-haut des profils d'intensité comparés (écart type, en mm, du lissage soustrait) pour ignorer les variations lentes d'intensité entre stacks (champ de biais, gain). Sans lui, `s2s` s'effondre en simulation avec un biais de 30 % ; 0 : aucun. | 25 |
| `--s2s-coarse-sigma`, `--s2s-coarse-sweeps`, `--s2s-coarse-levels` | Balayages préliminaires du gros vers le fin (coupes floutées de σ pixels, flou divisé par 2 à chaque niveau) qui élargissent la portée de capture. **Défaut σ = 1, 3 balayages, 2 niveaux** : sur données réelles, avec une référence indépendante et trois graines, la part des coupes retrouvées passe de 29 à 66 % pour une perturbation indépendante de ±3 mm. Un flou plus fort (σ = 6, réglé sur la simulation) **réduit** la portée réelle et dégrade la concordance : à éviter. 0 pour σ : désactivé. Voir [Validation](validation.md#un-flou-adapté-aux-données-réelles-la-portée-de-capture-mesurée-avec-une-référence-de-consensus). | 1, 3, 2 |
| `--min-stack-coverage` | Nombre minimal de stacks qui doivent atteindre un voxel pour qu'il soit reconstruit. Avec 2 (défaut), les zones vues par un seul stack, souvent des coupes mal placées qui forment des « languettes » hors du cerveau, ne sont pas reconstruites ; 1 : tous les voxels touchés. | 2 |
| `--edge-kappa` | **Expérimental.** Reconstruction préservant les contours (Huber, trois repondérations) : seuil relatif κ, un contour étant une différence entre voxels voisins supérieure à κ fois la différence médiane ; 0 : lissage de Tikhonov seul. Sur données réelles, aucun gain démontré (voir [Validation](validation.md#régularisation-préservant-les-contours)). | 0 |
| `--quality` | Écrit un fichier d'indicateurs par coupe ([format](#fichier-de-qualité)). | aucun |
| `--s2s-block-levels`, `--s2s-block-sweeps`, `--s2s-block-search-mm` | Alignement par stack ou par paquets avant les balayages par coupe (niveau 0 : stack entier ; niveau *l* : 2^*l* blocs de coupes consécutives ; recherche exhaustive de ±`search` mm puis Adam). Corrige les décalages de stack de 4 à 10 mm en simulation et rapproche `s2s` de NiftyMIC et SVRTK sur un sujet agité réel, sans régression sur trois sujets calmes ; coûte environ 1,5 fois le temps de calcul ; 0 niveau : désactivé. Sans effet sur le sujet très agité testé ; 3 niveaux n'aident que pour un décalage de stack **avec** biais d'intensité. Voir [Validation](validation.md#alignement-par-stack-ou-par-paquets). | 1, 2, 12 |
| `--s2s-bias-rounds`, `--s2s-bias-min-reduction` | Correction du champ de biais par stack : nombre d'alternances « estimer le champ de chaque stack (polynôme de degré 3, sans volume), diviser les stacks, recaler » ; le volume est reconstruit à partir des stacks corrigés. La correction n'est appliquée que si elle réduit d'au moins `min-reduction` (10 %) l'incohérence d'intensité entre stacks : sans biais, rien ne change. En simulation avec un biais de 30 %, de 3 à 75 % (mouvement lisse) et de 71 à 79 % (indépendant) des coupes à ≤ 1,5 mm avec l'alignement par stack ; sur données réelles, concordance inchangée à 0,01 près sur 6 sujets et sujet très agité remis au consensus de NiftyMIC et NeSVoR. 0 alternance : désactivé. Voir [Validation](validation.md#correction-du-champ-de-biais-par-stack). | 1, 0,1 |
| `--s2s-temporal-weight` | Régularisation temporelle : les coupes d'un stack sont acquises l'une après l'autre (≈ 1 s), donc deux voisines de stack ont presque le même mouvement. Le coût d'une coupe est la concordance moins λ fois l'écart quadratique moyen (mm²) entre ses points déplacés par sa pose et par le mouvement prédit par ses deux voisines directes. Réglé à 0,01 par le plus petit λ satisfaisant cinq critères fixés avant la mesure (voir [Validation](validation.md#régularisation-temporelle)) : sur un sujet calme (banc) de 23 à 85 % (mouvement lisse ±6 mm) et de 66 à 90 % (indépendant ±3 mm) des coupes à ≤ 1,5 mm ; concordance réelle à 0,002 près, temps CPU +5 % en moyenne. 0 : désactivé. | 0,01 |
| `--s2s-temporal-robust-mm`, `--s2s-temporal-robust-start-mm` | Pénalité temporelle **robuste** de Geman-McClure (`d²/(1 + d²/c²)` par point, `c` en mm) au lieu de la quadratique ; avec un départ `c0 > 0`, l'échelle décroît géométriquement de `c0` à `c` au fil des balayages. Désactivées par défaut (0) : sur le banc semi-synthétique elles corrigent le cas d'un mouvement indépendant d'une coupe à l'autre (de 42 % à 85 % des coupes à ≤ 1,5 mm avec `c0 = 8`, `c = 2`), mais sur le banc de portée réel (mouvement lisse de ±6 mm) elles tombent de 85 % à 45 % : un petit `c` final ne corrige plus les grands décalages. Voir [Validation](validation.md#régularisation-temporelle). | 0, 0 |
| `--s2s-temporal-info-exponent` | Pondère le poids temporel de chaque coupe par son information : `λ_k = λ · clamp((N_médian / N_k)^γ, ¼, 4)`, `N_k` étant son nombre de points d'intersection valides (une coupe de bord, peu contrainte, serait tirée plus fort vers ses voisines). Désactivé par défaut (0) : sur le banc semi-synthétique, γ = 0,5 et γ = 1 ne gagnent rien en lisse ±6 mm (31 et 26 % contre 29 %) et perdent jusqu'à 9 points en sauts. Voir [Validation](validation.md#régularisation-temporelle). | 0 |
| `--s2v-refine-cycles`, `--s2v-refine-resolution-mm` | Raffinement coupe-volume après le coupe-coupe : `N` cycles de la boucle coupe-volume partant des poses du coupe-coupe, sur les stacks corrigés du biais, avec une reconstruction à la résolution indiquée (2 mm, pour borner le coût) ; la reconstruction finale se fait ensuite à la résolution demandée. **Désactivé par défaut (0)** : sur le banc semi-synthétique il gagne +27 à +48 points (mouvements difficiles) sans dégrader la médiane, mais sur six sujets réels l'accord des poses avec SVRTK, NeSVoR et NiftyMIC baisse légèrement (part de coupes à plus de 3 mm de 20,6 à 24,2 % en moyenne) et la concordance de 0,813 à 0,773. Voir [Validation](validation.md#régularisation-temporelle). | 0, 2 |
| `--s2s-exclude-fraction` | Écarte de la RECONSTRUCTION la fraction indiquée (0 à 1) des coupes recalées de plus faible concordance finale (masque de coupe vidé ; les poses ne changent pas). **Désactivé par défaut (0)** : la concordance finale prédit modérément l'échec de pose (AUC 0,72 à 0,86 sur le banc semi-synthétique), mais exclure 15 % des coupes dégrade la netteté de 2 à 4 % et le juge hors échantillon sur trois sujets. Voir [Validation](validation.md#régularisation-temporelle). | 0 |
| `--s2s-consensus` | Consensus de graines (F4.1.3, **désactivé par défaut : gain non établi**) : `median` fait K lancements complets du coupe-coupe (graines `--s2s-seed`, `--s2s-seed` + 1…, en parallèle, chacun avec ⌊N/K⌋ fils), les met dans un même repère (Kabsch sur les pixels de masque) puis prend, coupe par coupe, la médiane des poses (rotation : médiane de Fréchet sur SO(3) ; translation : médiane géométrique du centre de la coupe) ; `best` garde le lancement le plus central, sans fusion (témoin). Le reste de la chaîne est fait une fois. Mémoire du coupe-coupe multipliée par K. Sur trois sujets agités, il rend les exécutions un peu plus reproductibles sans rien coûter en concordance ni en netteté, mais pas assez pour le critère fixé avant la mesure ; voir [Validation](validation.md#consensus-de-graines--gain-non-établi-f413). | `none` |
| `--s2s-consensus-runs` | Avec `--s2s-consensus` : nombre de lancements K (au moins 2 ; au moins 3 pour `median`, la médiane de deux poses n'étant pas unique). | 3 |
| `--s2s-sweeps` | Avec `s2s` : nombre de balayages de toutes les coupes. | 3 |
| `--s2s-update` | Avec `s2s` : mise à jour des poses pendant un balayage. `gauss-seidel` : les coupes sont recalées l'une après l'autre, chacune voit les poses déjà mises à jour (séquentiel). `jacobi` : toutes les coupes d'un balayage sont recalées en parallèle contre les poses du balayage précédent. Voir [ci-dessous](#gauss-seidel-ou-jacobi). | `gauss-seidel` |
| `--s2s-block-parallel-gradient` | **Expérimental.** Avec `s2s` : dans l'alignement par blocs, calcule le gradient du coût d'un bloc coupe par coupe en parallèle (un graphe d'autodiff par coupe, libéré aussitôt), puis le somme dans l'ordre des coupes. Le résultat ne dépend pas du nombre de threads, mais l'ordre des sommes flottantes change : les poses diffèrent légèrement de celles du graphe unique. Voir [ci-dessous](#gradient-parallèle-des-blocs). | désactivé |
| `--s2v-cycles` | Avec `s2v` : nombre de cycles « recaler puis reconstruire ». | 6 |

## Dans une arborescence BIDS

Avec `--bids`, la commande lit et écrit dans les dossiers que lit [guioxide](https://github.com/rousseau/guioxide),
sans nommer un fichier. Les piles sont les `*_T2w.nii.gz` de `sub-X[/ses-Y]/anat/` ; leurs masques sont ceux de
`medx fetalbet --bids` (`derivatives/medx-fetalbet/…/<entités de la pile>_desc-brain_mask.nii.gz`).

```bash
./target/release/medx fetalbet --bids /chemin/jeu --participant 01 --session 1
./target/release/medx svr recon --bids /chemin/jeu --participant 01 --session 1
```

`<étude>` désigne la racine du jeu, ou son parent si elle s'appelle `sourcedata` (buckets Garage : `sourcedata/` et
`derivatives/` côte à côte) ; `--output-dir <dossier>` la remplace, pour les masques comme pour les résultats.
`--input` restreint la liste des piles (au moins deux). Les résultats vont dans
`<étude>/derivatives/medx-svr/sub-X[/ses-Y]/anat/` :

| Fichier | Contenu |
|---|---|
| `sub-X_ses-Y_desc-svr_T2w.nii.gz` | volume reconstruit (`sform` et `qform` écrits) |
| `sub-X_ses-Y_desc-svr_T2w.json` | résolution, mode de mouvement, réglages, arrêt du solveur (`Solver` : itérations, résidu relatif, `Converged`), piles utilisées (noms sans extension), ligne de commande |
| `sub-X_ses-Y_desc-svr_motion.tsv` | mouvement estimé de chaque coupe |
| `sub-X_ses-Y_desc-svr_slicequality.tsv` | qualité de chaque coupe |

et `<étude>/derivatives/medx-svr/dataset_description.json` (`DatasetType: derivative`, `GeneratedBy` : nom, version,
commit, ligne de commande). `--output`, `--mask`, `--poses` et `--quality` servent hors BIDS et sont refusés avec `--bids`.

L'affine d'un stack (et de son masque) suit la règle de nibabel et de guioxide : le `sform` s'il est défini, sinon le `qform`, sinon la diagonale des `pixdim` (volume centré sur l'origine). Un stack qui n'a qu'un `qform` est donc lu, et non refusé.

## Choisir l'estimation du mouvement

| `--motion` | Principe | Durée | À retenir |
|---|---|---|---|
| `s2s` (défaut) | Chaque coupe est recalée contre les coupes des **autres stacks** qui la croisent, sans reconstruire de volume intermédiaire. | environ 4 minutes pour 3 stacks (98 coupes), sur un Mac à 12 cœurs (2,5 minutes sans l'alignement par stack) | Rapide. Sur nos six sujets, la qualité de la reconstruction est comparable à celle de `s2v`. |
| `s2v` | Chaque coupe est recalée contre une référence calculée à partir des **autres** coupes (elle ne contient pas la coupe recalée), en 6 cycles ; le volume n'est reconstruit qu'à la fin, avec les poses finales. | environ 2,5 minutes pour 3 stacks (98 coupes) sur un Mac à 12 cœurs | Plus lent. Méthode classique de l'état de l'art (coupe-volume). |

Les deux méthodes produisent les mêmes sorties (une transformation rigide par coupe),
et la reconstruction du volume est la même.

## Gauss–Seidel ou Jacobi

Le recalage coupe-coupe fait plusieurs balayages de toutes les coupes. Par défaut (`--s2s-update gauss-seidel`) il les recale **une à une** : la phase est séquentielle (un seul cœur) et ses résultats sont ceux de toutes les mesures de cette page. `--s2s-update jacobi` recale toutes les coupes d'un balayage **en parallèle**, contre les poses figées au début du balayage, puis les met à jour ensemble. Le résultat ne dépend ni de l'ordre des coupes ni du nombre de threads (poses identiques au bit près avec 1, 3 ou 8 threads).

Mesures (3 stacks, 6 balayages nets, un lancement par cas, Mac à 12 cœurs partagé avec d'autres calculs ; `scripts/analyse_jacobi.py`) :

| Jeu | Durée totale GS / Jacobi | Par balayage net | Erreur médiane de pose | Concordance finale |
|---|---|---|---|---|
| Réel (un sujet, trois stacks trufi) | 913 / 479 s | 48 / 9 s | (pas de vérité) | 0,866 / 0,867 |
| Simulé, mouvement lisse de 4 mm | 960 / 471 s | 50 / 9 s | 0,46 / 0,48 mm | 0,914 / 0,915 |
| Simulé, mouvement lisse de 8 mm | 974 / 599 s | 51 / 15 s | 3,75 / 4,32 mm | 0,668 / 0,617 |
| Simulé, mouvement non lisse de 8 mm | 839 / 455 s | 40 / 9 s | 9,19 / 10,09 mm | 0,268 / 0,249 |

Pour un mouvement modéré, Jacobi donne la même qualité en deux fois moins de temps (le balayage est 4 à 5 fois plus rapide, mais l'alignement par blocs, séquentiel, reste). Il consomme environ 1,4 fois plus de CPU au total. Pour un mouvement de 8 mm, **aucune des deux variantes ne corrige correctement** (l'erreur dépasse même celle sans correction pour le mouvement non lisse), et Jacobi est un peu moins bon. Il converge aussi plus lentement (déplacement moyen sous 0,1 mm au balayage 2 contre 1 sur le sujet réel). Il n'a pas été validé sur les six sujets réels : c'est pourquoi Gauss–Seidel reste le défaut.

Profil par phase (3 stacks réels trufi, réglages par défaut, un Mac à 12 cœurs ; `MEDX_S2S_TRACE=1` affiche la durée de chaque phase) :

| Phase | Avant la recherche parallèle (Gauss–Seidel ; phases estimées par des mesures isolées) | Gauss–Seidel | Jacobi |
|---|---|---|---|
| Alignement par blocs | ≈ 340 s | 140 s | 134 s |
| 9 balayages (6 grossiers, 3 nets) | ≈ 420 s | 432 s (48 s chacun) | 80 s (9 s chacun) |
| Champ de biais (2 fois) | 2 s | 2 s | 2 s |
| Reconstruction du volume | 25 s | 25 s | 25 s |
| **Total mesuré** (horloge du programme) | **775 s** | **603 s** | **242 s** |

La recherche exhaustive de l'alignement par blocs (686 évaluations indépendantes par bloc) est évaluée en parallèle ; les poses de Gauss–Seidel sont identiques au bit près à celles d'avant (comparées sur ce calcul complet). Avec Jacobi, l'alignement par blocs pèse 55 % du temps, les balayages 33 % et la reconstruction 10 % ; le CPU moyen est de 5,4 cœurs sur 12. Le temps affiché par `/usr/bin/time` inclut une éventuelle mise en veille de la machine, pas celui du programme (un lancement a affiché 1326 s pour 603 s de calcul).

**Validation de Jacobi sur six sujets réels.** Critères fixés avant la mesure : (J1) aucune baisse de concordance finale supérieure à 0,01 par sujet et baisse moyenne d'au plus 0,005 ; (J2) accord des poses avec SVRTK, NeSVoR et NiftyMIC non dégradé (part de coupes à plus de 3 mm de la référence : au plus +2 points ; désaccord médian : au plus +0,3 mm) ; (J3) au moins 1,5 fois plus rapide ; Jacobi ne devient le défaut que si les trois sont tenus. Un lancement par sujet et par variante, réglages par défaut, piles TRUFI (3 piles pour cinq sujets, 4 pour le sixième) ; concordance mesurée de la même façon pour les deux (`scripts/analyse_accord_poses.py` pour l'accord).

| Sujet | Piles | Concordance GS / Jacobi | Temps GS / Jacobi |
|---|---|---|---|
| 1 | 3 | 0,866 / 0,867 | 571 / 236 s |
| 2 | 4 | 0,818 / 0,801 | 972 / 396 s |
| 3 | 3 | 0,721 / 0,724 | 427 / 176 s |
| 4 | 3 | 0,906 / 0,908 | 514 / 210 s |
| 5 | 3 | 0,887 / 0,887 | 492 / 203 s |
| 6 | 3 | 0,701 / 0,696 | 490 / 199 s |

- **J1 : non tenu.** Le sujet 2 baisse de 0,017 (au-delà de 0,01), les cinq autres de moins de 0,006 ou montent ; la baisse moyenne est de 0,003. Les poses de ce sujet restent pourtant très proches de celles de Gauss–Seidel (désaccord médian 0,2 mm, aucune coupe à plus de 3 mm) : la baisse de concordance vient de petites différences de pose, pas d'un recalage différent.
- **J2 : tenu.** Part de coupes à plus de 3 mm de la référence, moyenne sur les six sujets et les trois références : 20,6 % pour Gauss–Seidel, 20,2 % pour Jacobi ; désaccord médian moyen : 2,21 mm contre 2,16 mm. Ces moyennes sont dominées par deux sujets difficiles, où les références elles-mêmes divergent de plus de 3 mm entre elles pour 26 à 100 % des coupes.
- **J3 : tenu.** Jacobi est de 2,4 à 2,5 fois plus rapide sur les six sujets.

**Test de bruit sur le sujet 2** (règle écrite avant la mesure : si l'étendue de Gauss–Seidel selon la graine de l'ordre des coupes, `--s2s-seed`, atteint l'écart observé de 0,017, cet écart est dans sa variabilité propre). Gauss–Seidel avec quatre graines : concordance 0,818 / 0,825 / 0,820 / 0,800, soit une étendue de 0,025 ; Jacobi (0,801, sans dépendance à la graine) tombe dans cet intervalle, à 1,3 écart type sous la moyenne de Gauss–Seidel (0,816). **L'écart de J1 est donc dans le bruit de Gauss–Seidel** : J1 n'est plus un argument contre Jacobi, et les trois critères sont tenus au sens de cette règle.

Jacobi reste néanmoins une **option**, par prudence : changer le défaut modifierait les poses de tout le monde (la garantie « poses identiques au bit près » ne vaudrait plus pour le défaut), et sur les jeux simulés de 8 mm Jacobi est un peu moins bon que Gauss–Seidel (voir plus haut). La décision de changer le défaut est à prendre explicitement.

**Jacobi pour l'alignement par blocs : essayé, non retenu.** Les blocs d'un même niveau ont aussi été recalés en parallèle contre les poses figées au début du balayage (branche `s2s-jacobi-blocs`, non fusionnée). Avec trois stacks, le niveau 0 n'a que deux blocs indépendants (le premier stack est l'ancre), donc le gain est borné : 142 à 108 s pour l'alignement par blocs et environ 10 % du total. La qualité baisse sur les cas faciles, parce que deux stacks qui se corrigent l'un l'autre contre des poses périmées se dépassent mutuellement (3 stacks, 3 balayages, un lancement par cas, jeux de `scripts/analyse_jacobi_blocs.py`) :

| Jeu | Variante (coupes–blocs) | Total | Concordance finale | Erreur médiane | Coupes ≤ 1,5 mm |
|---|---|---|---|---|---|
| Réel | GS–GS / Jacobi–GS / Jacobi–Jacobi | 597 / 248 / 223 s | 0,866 / 0,867 / 0,863 | (pas de vérité) | |
| Simulé lisse 4 mm | GS–GS / Jacobi–GS / Jacobi–Jacobi | 621 / 242 / 219 s | 0,914 / 0,914 / 0,878 | 0,45 / 0,52 / 0,63 mm | 96 / 93 / 85 % |
| Simulé lisse 8 mm | GS–GS / Jacobi–GS / Jacobi–Jacobi | 570 / 238 / 219 s | 0,619 / 0,564 / 0,602 | 4,12 / 4,72 / 3,32 mm | 0 / 0 / 0 % |
| Simulé non lisse 8 mm | GS–GS / Jacobi–GS / Jacobi–Jacobi | 565 / 308 / 316 s | 0,266 / 0,236 / 0,198 | 9,12 / 9,64 / 10,33 mm | 0 / 0 / 0 % |

À 8 mm de mouvement lisse, Jacobi par blocs fait mieux sur l'erreur de pose (3,32 mm), mais aucune variante ne corrige correctement ces jeux (voir ci-dessus).

### Gradient parallèle des blocs

Les 120 itérations d'Adam de chaque bloc construisaient un seul graphe d'autodiff pour toutes les coupes du bloc (une trentaine), séquentiellement. `--s2s-block-parallel-gradient` calcule la valeur et le gradient de chaque coupe en parallèle, puis les somme dans l'ordre des coupes et les donne à l'Adam de Burn par une perte de substitution. L'alignement par blocs passe de 142 à 85 s sur le sujet réel (−40 %), et le total de 248 à 199 s avec Jacobi (597 à 556 s en Gauss–Seidel).

Les poses ne sont **pas** identiques à celles du graphe unique : sur un cas convergé l'écart est de 1,5e-6 sur les paramètres, mais l'optimisation par blocs n'est pas convexe, et sur les cas difficiles ce bruit d'arrondi suffit à changer l'issue (3 stacks, 3 balayages, un lancement par cas, `scripts/analyse_adam_blocs.py`) :

| Jeu | Variante (coupes–blocs) | Total | Concordance finale | Erreur médiane | Coupes ≤ 1,5 mm |
|---|---|---|---|---|---|
| Réel | GS / GS+parallèle / Jacobi / Jacobi+parallèle | 597 / 556 / 248 / 199 s | 0,866 / 0,867 / 0,867 / 0,867 | (pas de vérité) | |
| Simulé lisse 4 mm | idem | 621 / 571 / 242 / 198 s | 0,914 / 0,908 / 0,914 / 0,901 | 0,45 / 0,46 / 0,52 / 0,58 mm | 96 / 95 / 93 / 91 % |
| Simulé lisse 8 mm | idem | 570 / 552 / 238 / 243 s | 0,619 / 0,722 / 0,564 / 0,639 | 4,12 / 2,84 / 4,72 / 3,06 mm | 0 / 1 / 0 / 0 % |
| Simulé non lisse 8 mm | idem | 565 / 754 / 308 / 262 s | 0,266 / 0,228 / 0,236 / 0,208 | 9,12 / 14,99 / 9,64 / 14,97 mm | 0 / 0 / 0 / 0 % |

Sur le sujet réel la qualité est la même ; sur les simulés faciles elle baisse très légèrement (concordance de 0,914 à 0,908 et 0,901) ; sur les jeux de 8 mm, que ni l'une ni l'autre ne corrige, l'issue change dans les deux sens (mieux sur le lisse, nettement pire sur le non lisse : 14,99 mm contre 7,95 mm sans correction). Faute de plus d'échantillons, on ne sait pas séparer l'effet du calcul de celui du hasard sur ces cas. L'option reste donc désactivée par défaut, et le comportement par défaut est inchangé au bit près. Les temps totaux de la dernière ligne varient aussi avec la durée de la reconstruction, qui dépend des poses.

`MEDX_S2S_TRACE=1` affiche aussi une ligne par balayage (nombre de mises à jour, concordance, déplacement moyen, durée) et la concordance finale mesurée de la même façon pour les deux variantes ; `MEDX_S2S_TRACE_DIR=<dossier>` écrit les poses après chaque balayage.

## Chaîne à briques déclarée : `--briques`

`medx svr recon --briques plan.toml` lit dans un fichier la **variante de chaque brique** de la chaîne, au lieu des options de réglage. Pour comparer deux chaînes, deux fichiers qui diffèrent d'une ligne suffisent.

```bash
medx svr briques > plan.toml      # le plan par défaut, commenté, avec les autres variantes possibles
medx svr recon --input a.nii.gz b.nii.gz c.nii.gz --mask ma.nii.gz mb.nii.gz mc.nii.gz \
  --output volume.nii.gz --briques plan.toml
```

Une brique ou une clé absente garde son défaut : ce plan ne change que la reconstruction, et un plan réduit à `version = 1` donne exactement le volume du réglage par défaut.

```toml
version = 1

[representation]
variante = "huber"
kappa = 1.5
```

| Brique | Variantes (la première est le défaut) | Options équivalentes |
|---|---|---|
| `[masque]` (B0) | `fourni` | `--mask` |
| `[intensite]` (B1) | `biais` : `champ-par-pile`, `aucun` ; `echelle` : `par-coupe`, `aucune` | `--s2s-bias-rounds`, `--s2s-bias-min-reduction`, `--slice-scale-rounds` |
| `[depart]` (B2) | `pile-entiere`, `blocs`, `en-tete` | `--s2s-block-…`, `--s2v-init` |
| `[mouvement]` (B3) | `s2s`, `s2s-consensus`, `s2v`, `poses-externes` | `--motion`, `--s2s-…`, `--s2v-…`, `--slice-timing`, `--poses-externes`, `--format` |
| `[rejet]` (B4) | `aucun`, `coupes-faibles`, `residus` | `--s2s-exclude-fraction`, `--robust-…` |
| `[modele]` (B5) | `psf-gaussienne` ; `epaisseur` : `espacement`, `json` | `--slice-thickness` |
| `[representation]` (B6) | `tikhonov`, `huber` | `--alpha`, `--edge-kappa` |
| `[grille]` (B7) | `piles` | `--resolution-mm`, `--min-stack-coverage` |
| `[post_traitement]` (B8) | `aucun` | |
| `[boucle]` (B9) | `gros-vers-fin`, `directe`, `raffinement-s2v` | `--s2s-coarse-…`, `--s2v-refine-…` |

- **Une seule source par réglage** : `--briques` exclut toutes les options de réglage. Restent permises les entrées, les sorties, `--device`, `--s2s-seed` et `--s2s-anchor-stack`.
- **Rien n'est ignoré en silence** : une clé inconnue, une valeur hors de son domaine ou une combinaison sans effet (par exemple `coupes-faibles` ou `[boucle]` avec `s2v`) est refusée avant toute lecture d'image, avec le nom de la brique. Avec `s2v`, `en-tete` demande `biais = "aucun"` : un départ depuis l'en-tête ne corrige pas le biais.
- **Poses externes** : le plan donne `format`, et soit `fichier`, soit l'option `--poses-externes`, pour qu'un même plan serve à plusieurs sujets. Un chemin relatif part du dossier courant, comme pour les options.
- **Trace** : le fichier voisin du volume (`.json`, écrit aussi hors BIDS avec `--briques`) reçoit un objet `Bricks` : l'empreinte SHA-256 du fichier donné (`PlanSha256`) et le plan complet, défauts compris (`Plan`). Pour refaire la même chaîne : `--briques volume.json`, avec la même `--s2s-seed` (écrite dans `Settings`).

## CPU ou GPU

Par défaut, les calculs se font sur **le CPU de la machine**. Le choix du device est fait **par
algorithme** : pour l'instant, c'est le CPU pour les deux. Le recalage coupe par coupe lance un
très grand nombre de petits calculs, que le GPU (`--device wgpu`, Metal sur Mac) traite
**plus lentement** que le CPU, avec des poses de même qualité :

| Mesure | CPU | GPU (wgpu) |
|---|---|---|
| `s2s`, stacks simulés | 18 s | 118 s |
| `s2s`, un sujet réel (3 stacks) | 150 s | 556 s |
| `s2v`, un sujet réel (3 stacks) | 151 s | 349 s (recalage par lots) |

Les poses obtenues sur GPU diffèrent un peu de celles du CPU sur quelques coupes (calcul en
`f32` sur GPU : le minimum local trouvé n'est pas toujours le même), sans être moins bonnes.
Sur le CPU, le résultat est **reproductible** : deux exécutions donnent exactement les mêmes poses.
Pour le coupe-volume, le calcul sur GPU coupe par coupe a été interrompu après 90 minutes ; avec `--device wgpu`, la commande recale les coupes **par lots** (toutes les coupes d'un stack dans un seul calcul), ce qui ramène la durée à 349 s, toujours plus que les 151 s du CPU.

## Fichier de poses

Avec `--poses` (ou `_desc-svr_motion.tsv` en BIDS), un fichier TSV est écrit : une ligne d'en-tête, puis **une ligne par coupe**, terminé par un saut de ligne.

```text
stack<TAB>slice<TAB>m00<TAB>m10<TAB>m20<TAB>m30<TAB>m01<TAB>m11 … m33
```

`stack` est le **nom du fichier du stack sans extension** (`sub-X_ses-Y_acq-ax_run-1_T2w`) : deux stacks de même nom sont refusés. `slice` est l'indice de la coupe dans son stack (0 = première).
Les 16 valeurs sont la matrice `M` de 4 × 4 **en ordre colonne** (`m<ligne><colonne>`) : le mouvement rigide de la coupe, en coordonnées monde (mm, RAS+),
**absolu** par rapport à la géométrie d'en-tête de son stack. La coupe `k` d'un stack d'affine d'en-tête `A` est placée par `M · A · T(0, 0, k)`, où `T(0, 0, k)` est la translation de `k` voxels le long de la troisième
colonne de `A` : `M` est composé **après** l'affine de l'en-tête. En BIDS, ce sens est aussi écrit dans `_desc-svr_T2w.json` (clé `MotionConvention`). En Python :

```python
m = np.array([float(v) for v in champs[2:]]).reshape(4, 4, order="F")
```

Les nombres sont écrits avec assez de chiffres pour être relus exactement. Avant cette version, le fichier n'avait pas d'en-tête et `stack` était la position du stack dans `--input` ; les scripts de `scripts/` lisent les deux formes.

## Reconstruire aux poses d'un autre outil : `--poses-externes`

Pour séparer la part « estimation du mouvement » de la part « reconstruction » d'un écart entre deux méthodes, `medx svr recon`
peut reconstruire un volume aux poses par coupe **calculées par un autre outil**, figées : aucune estimation du mouvement.

```bash
./target/release/medx svr recon --input ax.nii.gz cor.nii.gz sag.nii.gz --mask max.nii.gz mcor.nii.gz msag.nii.gz \
    --output svrtk_recon_medx.nii.gz --poses poses_calees.tsv \
    --poses-externes sortie_svrtk_debug/ --format svrtk
```

| `--format` | `--poses-externes` | Ce qui est lu |
|---|---|---|
| `svrtk` | dossier de `mirtk reconstruct … -debug` | `transformationN.dof` (binaire MIRTK, rigide, décodé sans MIRTK) ; la coupe `N` est rattachée à (stack, coupe) par `sliceN.nii.gz` |
| `niftymic` | dossier `motion_correction` (`--write-motion-correction 1`) | `<stack>_slice<k>.tfm` (ITK, LPS, converti en RAS) ; le stack est cherché par son nom de fichier, sinon `stack0`, `stack1`… |
| `nesvor` | dossier de `--output-slices` | l'affine de chaque coupe `N.nii.gz` (axe x de NeSVoR inversé) ; la numérotation suit les coupes non vides des masques **tels que NeSVoR les a reçus** |
| `tsv` | fichier de `--poses` | le format de la section précédente, pile désignée par son nom ou par son rang dans `--input` |

Les stacks et les masques doivent être ceux que l'outil a reçus, dans le même ordre. Ensuite :

1. **calage sur l'en-tête** : chaque outil rend ses poses dans son propre repère (pile modèle de SVRTK, volume de NiftyMIC ou de
   NeSVoR), décalé de celui de medoxide d'un déplacement rigide global. Les poses sont composées à gauche par la transformation
   rigide `G` qui ramène au mieux (Kabsch, moindres carrés sur les centres des pixels de masque) les coupes posées sur leur place à
   l'en-tête ; la grille de reconstruction (boîte des masques à l'en-tête, plus 10 mm) contient alors le cerveau. `G` ne change
   ni la concordance aux intersections, ni la netteté ;
2. **coupes absentes exclues** : une coupe sans pose dans le fichier (rejetée par NiftyMIC, hors du masque de NeSVoR…) est retirée
   du masque, jamais placée à l'identité ;
3. la fin de la chaîne coupe-coupe aux réglages donnés : champ de biais estimé aux poses, reconstruction, échelle par coupe.

La commande imprime la couverture (coupes à masque qui ont une pose, stacks touchés) et le calage `G` (angle, translation). Une case
de la matrice croisée n'est évaluée que si les poses couvrent au moins 50 % des coupes à masque et au moins deux stacks (« non
évaluable » sinon). Avec `--poses`, ce sont les poses **calées** des coupes présentes qui sont écrites.

Dans l'autre sens, `medx svr export-poses` écrit des poses (TSV) au format d'entrée de l'outil, pour qu'il reconstruise à nos poses :
`--format svrtk` (des `transformationN.dof` pour `-transformations`, numérotés d'après un passage `-debug` de référence,
`--svrtk-reference`), `niftymic` (des `.tfm` pour `--dir-input-mc`), `nesvor` (des coupes pour `--input-slices`).

## Fichier de qualité

Avec `--quality` (ou `_desc-svr_slicequality.tsv` en BIDS), un fichier TSV est écrit : une ligne d'en-tête, puis **une ligne par coupe**, terminé par un saut de ligne. En-tête : `stack slice registered score_before score_after n_registrations correction_rms_mm excluded reason`.

| Colonne | Sens |
|---|---|
| `stack` | nom du fichier du stack sans extension (comme dans le fichier de poses) |
| `slice` | indice de la coupe dans son stack (0 = première) |
| `registered` | 1 si la coupe a été recalée ; 0 si elle a moins de 500 pixels de masque (elle garde sa pose) |
| `score_before`, `score_after` | avec `s2s`, concordance des profils d'intersection avant et après le dernier balayage ; avec `s2v`, corrélation avec la référence ; de −1 à 1, plus grand = mieux. `n/a` pour une coupe non recalée |
| `n_registrations` | nombre de recalages |
| `correction_rms_mm` | déplacement quadratique moyen des pixels de masque entre la pose de départ et la pose finale |
| `excluded` | 1 si la coupe est retirée de la reconstruction, sinon 0 |
| `reason` | motif d'exclusion, `n/a` sinon : `faible_concordance` (écartée par `--s2s-exclude-fraction`) ou `hors_masque` (aucun pixel de masque : elle ne contribue pas) |

Une valeur absente s'écrit `n/a`. Ces indicateurs, étudiés seulement avec `s2s`, permettent de reconnaître le **régime** (peu ou presque toutes les coupes mal recalées), pas de compter les coupes mal recalées de façon fiable ([Validation](validation.md#combien-de-coupes-sont-mal-recalées)). Avant cette version, l'en-tête était `stack coupe recalee score_avant …`, `stack` était un indice et une coupe non recalée avait des scores nuls.

## Contrôle qualité avant reconstruction

`medx svr qc` contrôle les acquisitions **avant** de lancer une reconstruction d'une dizaine de minutes ou plus. Il lit les mêmes piles et masques que `svr recon` (`--bids …`, ou `--input … --mask … --output q.tsv`), n'estime aucun mouvement et ne modifie rien : il informe seulement. Il écrit `…_desc-acq_slicequality.tsv` à côté du fichier de qualité du SVR (et son fichier voisin `.json`, qui décrit les colonnes et les seuils). Les 9 colonnes sont celles de [`slicequality.tsv`](#fichier-de-qualité), plus `mask_pixels`, `mean_signal` et `n_partners`.

| Colonne | Sens |
|---|---|
| `registered` | toujours 0 : rien n'est recalé à ce stade |
| `score_before` | concordance aux intersections aux poses d'en-tête (−1 à 1, plus grand = mieux), `n/a` sans partenaire ou masque insuffisant ; indicateur du mouvement à corriger |
| `score_after`, `n_registrations`, `correction_rms_mm` | `n/a`, 0, `n/a` |
| `excluded`, `reason` | 1 si la coupe est **signalée** (à écarter ou à vérifier), avec son motif : `hors_masque` (aucun pixel de masque), `masque_insuffisant` (moins de 500 pixels), `sans_partenaire` (aucune coupe d'une autre pile ne la croise) ; ces trois-là sont exactement les coupes que le SVR ne recale pas ; `signal_faible` (creux de signal) |
| `mask_pixels`, `mean_signal`, `n_partners` | pixels de masque, intensité moyenne dans le masque, coupes d'autres piles qui croisent la coupe |

Un creux de signal est une coupe dont le signal moyen est inférieur à 0,6 fois celui du plus faible de ses deux coupes adjacentes (signal perdu par le mouvement, coupe sombre ou vide). Les coupes de bord d'une pile, et celles voisines d'une coupe inexploitable, ne peuvent donc pas être signalées pour le signal. Une première règle (rapport à la médiane des coupes à ±2) a été écartée après sa première exécution : elle signalait 7 coupes sur 36 d'un jeu sans défaut, parce que le signal baisse naturellement vers les bords du cerveau.

**Validation** (critères fixés avant de coder ; `scripts/valider_qc_acquisition.py`, six jeux simulés avec vérité et un jeu réel de trois stacks) :

| Critère | Résultat |
|---|---|
| C1 : « coupe non recalée » prédite = `registered = 0` du SVR, ≥ 99 % | **atteint** : 100 % sur les 6 jeux simulés (108 coupes chacun) et le jeu réel (98 coupes) |
| C2 : rappel de `signal_faible` sur des coupes assombries (×0,3) ou vidées injectées, ≥ 90 % | **atteint** : 36 sur 36 (6 jeux, 2 défauts par pile), sans signalement en plus |
| C3 : faux positifs de `signal_faible` ≤ 2 % sur les jeux sans défaut | **atteint** : 0 sur 108 coupes pour chaque jeu simulé, 0 sur 98 pour le jeu réel |
| C4 : AUC de `score_before` pour détecter une coupe à plus de 1,5 mm de sa vraie pose d'en-tête, moyenne ≥ 0,8 | **NON atteint** : 0,78 en moyenne sur les trois jeux où elle se mesure (0,65 pour un mouvement lisse de 2 mm, 0,78 de 8 mm, 0,91 non lisse de 4 mm) ; sur les deux autres jeux toutes les coupes sont à plus de 1,5 mm, il n'y a pas de bonnes coupes à distinguer |

`score_before` est donc un indicateur grossier du mouvement, pas un classificateur fiable de coupe à coupe ; les motifs du contrôle (masque, partenaires, creux de signal) sont, eux, validés. Les défauts injectés sont des défauts d'intensité simples : le contrôle ne détecte pas d'artefacts d'image (rayures, repliement, bruit), qui n'ont pas été traités.

## Épaisseur de coupe et écart entre coupes : `--slice-thickness auto`

Par défaut, la PSF hors plan prend l'espacement entre coupes comme épaisseur (coupes jointives). Quand l'acquisition
laisse un écart entre coupes, cette épaisseur est trop grande et le modèle floute trop. `medx svr recon
--slice-thickness auto` lit `SliceThickness` dans le JSON voisin de chaque stack ; un stack sans cette clé garde
l'espacement. La position des coupes ne change pas.

## Décrire des stacks : `medx svr info`

Avant de reconstruire, `medx svr info` affiche la géométrie de chacun des stacks (dimensions,
espacement, normale des coupes, boîte dans le monde) et, avec des masques, repère les stacks qui
ne partagent pas un repère (écart de plus de 18 mm entre barycentres de masques, réglable par
`--group-gap-mm`).

```bash
./target/release/medx svr info --input stack_ax.nii.gz stack_cor.nii.gz --mask masque_ax.nii.gz masque_cor.nii.gz
```

## Simuler des piles avec une vérité connue : `medx svr simulate`

Pour juger une reconstruction contre une vérité, il faut des piles dont on connaît le contenu et le mouvement. `medx svr simulate` en fabrique à partir d'un volume source (une reconstruction de haute qualité) :

```
medx svr simulate --source V.nii.gz --source-mask M.nii.gz \
    --template pile1.nii.gz pile2.nii.gz pile3.nii.gz --output-dir sortie/ \
    --motion smooth --amplitude 6 --interleaved --noise-pct 5 --bias-pct 5 --seed 7
```

Les piles gabarits ne donnent que leur géométrie (orientation, pas, épaisseur, nombre de coupes) ; elles sont translatées pour que leur centre moyen tombe sur le centre du cerveau de la source, et la commande rapporte la part du cerveau que chacune couvre (alerte sous 99 %). Sont écrits dans `--output-dir` : `<nom>_acq-<n>_T2w.nii.gz` et son masque `<nom>_acq-<n>_mask.nii.gz`, `<nom>_acq-<n>_T2w.json` (`SliceTiming`) avec `--interleaved`, et `<nom>_poses_vraies.tsv`, au même format que `medx svr recon --poses` (le mouvement est composé après l'affine d'en-tête), donc comparable aux poses estimées.

| Option | Rôle |
|---|---|
| `--motion` | `none` (défaut), `independent`, `smooth` (marche autorégressive, ρ = 0,9), `jumps` (lisse avec sauts de probabilité 0,08) ou `per-stack` |
| `--amplitude` | borne des tirages, en degrés et en mm (défaut 3) |
| `--interleaved` | coupes paires puis impaires : le mouvement lisse l'est dans le temps d'acquisition |
| `--noise-pct` | écart type du bruit de Rice, en % de l'intensité moyenne du tissu (défaut 0) |
| `--bias-pct` | amplitude du biais multiplicatif lisse (défaut 0) |
| `--slice-scale-pct` | écart type, en %, du logarithme du facteur d'échelle de chaque coupe (défaut 0) |
| `--seed` | graine de tout le tirage ; même graine, mêmes fichiers (défaut 1) |
| `--slice-profile-factor` | facteur appliqué à la largeur à mi-hauteur du profil de coupe (1 : l'épaisseur nominale ; défaut 1) : calibrage sur des piles réelles |
| `--inplane-blur-mm` | écart type, en mm, d'un flou gaussien isotrope ajouté dans le plan de la coupe (défaut 0 : aucun, résultat identique bit à bit) ; refusé avec `--forward-model reconstruction`. Les piles réelles sont plus floues que le noyau nominal : ce flou est une **compensation calibrée** (F4.0.1, amendement 2), non un modèle de l'acquisition, dont la cause reste inconnue |
| `--no-recenter` | garde les gabarits à leur position au lieu de les recentrer sur le cerveau de la source (comparaison à de vraies piles au même emplacement) ; un gabarit qui ne recoupe pas la source donne l'erreur `EmptyMask` |
| `--forward-model` | `independent` (défaut) : B-spline cubique, profil de coupe et noyau dans le plan en sinc fenêtré de Hann, indépendants du modèle direct de la reconstruction ; `reconstruction` : le modèle direct de la reconstruction lui-même (PSF gaussienne, interpolation trilinéaire), pour mesurer ce que le « crime inverse » lui fait gagner |

Rien n'est modifié par défaut : sans option, les piles sont à leur pose d'en-tête, sans bruit ni biais.

## Limites

- **Un masque par stack est obligatoire** et sa qualité compte : le recalage et la reconstruction ne
  regardent que les pixels du masque. Le volume n'est donc défini que là où des pixels de masque
  l'atteignent (le cerveau et un peu autour) ; les coupes sans pixel de masque (hors du cerveau) ne
  contribuent pas, et les coupes de moins de 500 pixels de masque ne sont pas recalées (elles gardent la
  pose de leur en-tête).
- **Repère du volume** : le volume est ancré par les données. Avec `s2s`, rien ne fixe le repère (la solution
  est définie à un mouvement rigide commun près), donc la position et l'orientation du volume dans le repère du
  scanner ne sont pas garanties. Pour le comparer à un autre volume ou à un atlas, recalez-le rigidement.
- **Correction d'intensité partielle** : un champ de biais polynomial par stack est corrigé (voir `--s2s-bias-rounds`), puis un tour de mise à l'échelle par coupe après la reconstruction (`--slice-scale-rounds`, défaut 1 : aucun des six sujets de développement n'y perd, gain de 0,008 à 0,010 de juge sur deux agités). Il n'y a pas de pondération douce des coupes et pixels aberrants comme dans SVRTK : l'option `--robust-rounds` écarte durement les pixels et coupes incohérents avec le volume, et reste désactivée par défaut. Sur nos données TRUFI, les
  facteurs d'échelle mesurés sont petits, mais ce n'est pas démontré pour d'autres contrastes (HASTE :
  non évalué).
- **Fœtus très agités** : sur deux de nos six sujets, aucune méthode testée (la nôtre, SVRTK, NeSVoR)
  ne prédit mieux des coupes jamais vues que de ne pas corriger le mouvement avec le protocole à deux stacks. Les méthodes y
  divergent entre elles de 6 à 13 mm : le mouvement dépasse la portée de capture des recalages locaux (environ ±4 mm en simulation),
  et l'élargir demande de traiter d'abord les incohérences d'intensité entre stacks ([explication](validation.md#pourquoi-certains-sujets-très-agités-ne-sont-pas-corrigés)).
- **Netteté** : avec le défaut α = 0,05, le hachurage régulier des premières versions a disparu et la netteté (gradient moyen normalisé) est du même ordre que celle de SVRTK ; à α = 0,1 (ancien défaut) nos volumes étaient 30 à 40 % moins nets. Descendre à 0,03 rend l'image encore plus nette mais fait apparaître une texture bruitée sur les sujets très agités. SVRTK préserve mieux les contours (lissage adaptatif) ; une régularisation qui préserve les contours est prévue.
- **Un seul jeu de données** (TRUFI, six sujets) ; pas de vérité terrain sur des acquisitions réelles.
- Seul un Mac avec CPU Apple a été testé. La commande est destinée à la **recherche**, pas à un usage
  médical ou diagnostique.

## Erreurs

La commande se termine par le code 0 si tout va bien, 1 en cas d'échec (message préfixé par
`medx svr recon :`), 2 si les arguments sont invalides.

| Message | Cause |
|---|---|
| `N masque(s) pour M stack(s) : il en faut un par stack` | `--mask` n'a pas autant de fichiers que `--input`. |
| `au moins deux stacks sont nécessaires pour estimer le mouvement` | Un seul stack : rien à croiser. |
| `… : masque incompatible avec le stack (…)` | Le masque n'est pas sur la grille du stack (dimensions ou affine). |
| `… : masque vide` | Le masque ne contient aucun voxel. |
| `… : écriture impossible : …` | Dossier de sortie absent ou non inscriptible. |
