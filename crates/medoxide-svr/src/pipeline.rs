//! Chaîne complète de reconstruction : de stacks avec masques à un volume et des poses par coupe.
//!
//! Ce module rassemble les réglages (jusqu'ici dispersés dans des variables d'environnement
//! `MEDOXIDE_*` lues par des tests) en une seule structure, [`ReconstructionConfig`], que la ligne de
//! commande `medx svr` remplit.

use std::path::Path;

use burn::prelude::Device;
use ndarray::Array3;
use nifti::{writer::WriterOptions, NiftiHeader};

use crate::align::{reconstruct_with_motion_correction, AlignmentReport, LoopConfig, SliceReport};
use crate::bias::{estimate_bias_fields, BiasConfig, BiasFields};
use crate::consensus::{fuse_runs, S2sConsensus};
use crate::diff::RobustConfig;
use crate::poses_externes::PosesExternes;
use crate::recon::{reconstruction_grid, Convergence, GridSpec, ReconstructionProblem, SlicePoses};
use crate::s2s::{phase, register_slices_s2s, S2sConfig};
use crate::{Stack, SvrError};

/// Où se font les calculs de tenseurs (recalage et reconstruction).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceKind {
    /// GPU, par `wgpu` (Metal sur Mac) ; à demander explicitement, il est aujourd'hui plus lent (voir [`default_device_kind`]).
    Wgpu,
    /// CPU de la machine, par le backend `flex` de Burn (Rust pur, déterministe).
    Cpu,
    /// GPU NVIDIA par CUDA (crate compilé avec la feature `cuda`) ; à demander explicitement, comme `Wgpu`.
    Cuda,
}

/// Device par défaut d'un algorithme de mouvement : le CPU de la machine pour les deux, le choix étant fait **par algorithme** (le `match` oblige à décider pour tout nouvel algorithme).
///
/// Mesures (étude 06, §41) : le recalage coupe par coupe lance un grand nombre de petits calculs, que le GPU (`wgpu`) traite plus lentement que le CPU (coupe-coupe : 118 s contre 18 s sur des
/// stacks simulés, 556 s contre 150 s sur un sujet réel, avec des poses de même qualité). Coupe-volume, sujet réel à trois stacks : 151 s sur CPU ; sur GPU 349 s avec le recalage par lots (`s2v_batched`), après avoir dépassé 90 min coupe par coupe : le CPU reste le plus rapide.
/// Quel que soit ce choix, le départ du coupe-volume ([`s2v_start`], un recalage coupe-coupe) se calcule sur CPU.
pub fn default_device_kind(motion: Motion) -> DeviceKind {
    match motion {
        Motion::SliceToSlice => DeviceKind::Cpu,
        Motion::SliceToVolume => DeviceKind::Cpu,
    }
}

/// Le device de calcul demandé, avec la différentiation automatique activée (nécessaire au recalage).
///
/// # Panique
/// Pour [`DeviceKind::Cuda`] si le crate est compilé sans la feature `cuda` (`medx` le refuse avant).
pub fn autodiff_device(kind: DeviceKind) -> Device {
    match kind {
        DeviceKind::Wgpu => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice).autodiff(),
        DeviceKind::Cpu => Device::flex().autodiff(),
        #[cfg(feature = "cuda")]
        DeviceKind::Cuda => Device::cuda(0).autodiff(),
        #[cfg(not(feature = "cuda"))]
        DeviceKind::Cuda => panic!("medoxide-svr compilé sans la feature cuda"),
    }
}

/// Comment le mouvement de chaque coupe est estimé.
///
/// Les deux méthodes produisent les mêmes poses (une transformation rigide par coupe) ; la reconstruction
/// sur grille les utilise ensuite de la même façon.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Motion {
    /// Coupe-coupe : chaque coupe est recalée contre les coupes des autres stacks qui la croisent, **sans volume**
    /// ([`crate::s2s`]). Rapide (30 à 90 s pour trois stacks) ; à qualité de reconstruction mesurée comparable.
    SliceToSlice,
    /// Coupe-volume : chaque coupe est recalée contre un volume reconstruit qui ne la contient pas, puis le volume est
    /// reconstruit avec les nouvelles poses, en boucle ([`crate::align::reconstruct_with_motion_correction`]).
    /// Lent (12 à 21 min pour trois stacks).
    SliceToVolume,
}

/// D'où part la boucle coupe-volume (`Motion::SliceToVolume`) : les poses de départ et les stacks sur lesquels elle travaille.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum S2vInit {
    /// Poses de l'en-tête, stacks tels quels (comportement historique ; portée de capture réelle ≈ ±2 mm).
    Header,
    /// Poses d'un alignement par stack entier (profils d'intersection, sans recalage par coupe) ; stacks tels quels.
    Stacks,
    /// Comme `Stacks`, sur des stacks corrigés du champ de biais d'intensité (estimé aux poses de l'en-tête avant l'alignement, puis aux poses alignées).
    StacksBias,
}

/// Réglages de la chaîne de reconstruction. [`Default`] donne la configuration retenue après les mesures sur données réelles.
#[derive(Debug, Clone)]
pub struct ReconstructionConfig {
    /// Méthode d'estimation du mouvement.
    pub motion: Motion,
    /// Côté des voxels isotropes de la grille de reconstruction, en mm.
    pub resolution_mm: f64,
    /// Marge ajoutée autour de la boîte des masques cérébraux pour définir la grille, en mm.
    pub margin_mm: f64,
    /// Poids `α` de la régularisation de la reconstruction (voir [`crate::recon::ReconstructionProblem`]).
    /// Défaut 0,05. Historique : 0,01 laissait un hachurage et des valeurs négatives ; 0,1 avait été choisi par le juge hors échantillon (qui favorise le lissage), mais donnait des volumes 30 à 40 % moins nets que SVRTK ;
    /// 0,05 donne une netteté comparable à celle de SVRTK, améliore la reproductibilité de la segmentation entre repliements sur les six sujets de réglage, et garde un juge à netteté égale très supérieur (voir la validation du livre).
    /// À 0,03 une texture bruitée apparaît sur les sujets très agités. L'optimum dépend du sujet (≈ 0,05 pour un sujet calme, ≥ 0,3 pour un sujet très agité au sens du juge seul).
    pub alpha: f64,
    /// Itérations maximales du gradient conjugué à chaque reconstruction.
    pub cg_max_iterations: usize,
    /// Tolérance relative du gradient conjugué.
    pub cg_tolerance: f64,
    /// Nombre minimal de stacks qui doivent atteindre un voxel pour qu'il soit reconstruit (les zones vues par un seul stack, souvent des coupes mal placées, forment des « languettes » hors du cerveau) ; 0 ou 1 : aucune restriction.
    pub min_stack_coverage: usize,
    /// Reconstruction préservant les contours : seuil de Huber relatif `κ` (`δ = κ ×` la médiane des différences entre voxels voisins) ; 0 : régularisation de Tikhonov seule. Voir
    /// [`crate::recon::ReconstructionProblem::conjugate_gradient_edge_preserving`].
    pub edge_kappa: f64,
    /// Nombre de repondérations de Huber (avec `edge_kappa > 0`).
    pub edge_outer: usize,
    /// Coupe-coupe, gros vers fin : écart type (pixels) du flou des coupes pour les premiers balayages, qui élargit la portée de capture ; 0 : pas de passe grossière. Défaut 1 (avec 3 balayages et 2 niveaux : σ = 1 puis 0,5) : sur données réelles (sujet calme, référence de consensus, perturbation aléatoire par coupe), la part des coupes retrouvées à ≤ 1,5 mm passe de 29 à 66 % à ±3 mm (référence SVRTK, trois graines ; le flou σ = 6 tiré de la simulation, lui, la réduit à 15 %) ; concordance en hausse sur six sujets réels sur six.
    pub s2s_coarse_sigma_pixels: f64,
    /// Coupe-coupe : nombre de balayages avec les images floutées (avec `s2s_coarse_sigma_pixels > 0`), à chaque niveau.
    pub s2s_coarse_sweeps: usize,
    /// Coupe-coupe : passe-haut des profils d'intensité (écart type en mm du lissage soustrait) pour ignorer le champ de biais et le gain entre stacks ; 0 : aucun. Défaut 25 mm : en simulation avec un biais de 30 %, `s2s` s'effondre sans lui (±4 mm lisse : 3 % des
    /// coupes à ≤ 1,5 mm contre 59 % avec) ; sans biais il ne change rien (73 % dans les deux cas) ; sur données réelles, juge à 4 stacks +0,015 et à 2 stacks +0,002 en moyenne (5 sujets sur 6).
    pub s2s_highpass_mm: f64,
    /// Coupe-coupe : alignement par blocs avant les balayages par coupe : nombre de niveaux hiérarchiques (stack entier, puis 2, 4… blocs de coupes consécutives par stack) ; 0 : aucun. Défaut 1 (stack entier) : en simulation, 0 → 88 % des coupes à ≤ 1,5 mm pour un décalage de stack de 10°/8 mm ; sur données réelles, juge à 4 stacks +0,016 (sujet agité) et à 2 stacks −0,001, +0,006 et +0,020 sur trois sujets calmes, pour environ 1,5 fois le temps de calcul.
    pub s2s_block_levels: usize,
    /// Coupe-coupe : balayages par niveau de blocs.
    pub s2s_block_sweeps: usize,
    /// Coupe-coupe : nombre d'alternances « estimer le champ de biais de chaque stack, corriger les stacks, recaler » (voir [`crate::bias`]) ; 0 : aucune correction de biais. Le volume est reconstruit à partir des stacks corrigés aux poses finales. Défaut 1 : en simulation avec un biais de 30 % (±4 mm), part des coupes à ≤ 1,5 mm de 3 → 75 % (mouvement lisse) et 71 → 79 % (indépendant) avec l'alignement par stack, sans changement sans biais (garde `s2s_bias_min_reduction`) ; sur données réelles, concordance aux intersections inchangée à 0,01 près sur 6 sujets et décalages de stack de l'alignement par blocs ramenés au consensus de NiftyMIC et NeSVoR sur le sujet le plus agité.
    pub s2s_bias_rounds: usize,
    /// Coupe-coupe : poids λ (1/mm²) de la régularisation temporelle (pénalité sur l'écart entre le mouvement d'une coupe et celui de ses voisines directes du stack, voir [`crate::s2s::IntersectionProblem::with_temporal_prior`]) ; 0 : aucune. Défaut 0,01, le plus petit des λ essayés (0,005 / 0,01 / 0,02) qui satisfait cinq critères fixés avant la mesure : sur un sujet réel (référence SVRTK, trois graines), part des coupes à ≤ 1,5 mm de 23 % (sans) → 85 % pour un mouvement lisse de ±6 mm et de 66 → 90 % pour un mouvement indépendant de ±3 mm ; sur six sujets réels, concordance moyenne 0,8125 contre 0,8148 (0,8003 à λ = 0,02), accord des poses avec SVRTK, NeSVoR et NiftyMIC égal ou meilleur sauf une dégradation marginale (voir `docs/RECHERCHE_MULTISTART.md`, §11) ; temps CPU +5 % en moyenne (+0,5 % et +9 % sur deux répétitions).
    pub s2s_temporal_weight: f64,
    /// Coupe-coupe : échelle `c` (mm) de la pénalité robuste de Geman-McClure de la régularisation temporelle (voir [`crate::s2s::IntersectionProblem::with_temporal_robustness`]) ; 0 : pénalité quadratique.
    pub s2s_temporal_robust_mm: f64,
    /// Coupe-coupe : échelle robuste de départ (mm) de la régularisation temporelle ; > 0 : l'échelle décroît géométriquement de cette valeur à `s2s_temporal_robust_mm` au fil des balayages (0 : échelle constante).
    pub s2s_temporal_robust_start_mm: f64,
    /// Coupe-coupe : exposant de la pondération du poids temporel par l'information de la coupe (nombre de points d'intersection valides) ; 0 : poids constant.
    pub s2s_temporal_info_exponent: f64,
    /// Coupe-coupe : stack d'ancrage (indice dans la liste des stacks). Si `Some(a)`, seules les paires de coupes dont l'une est dans le stack `a` servent à estimer le mouvement ; les paires entre deux autres stacks restent
    /// inutilisées et permettent de mesurer la cohérence des poses (concordance aux intersections) sans circularité. L'estimation dispose alors de moins d'information : option d'évaluation, `None` (toutes les paires) par défaut.
    /// L'estimation du champ de biais d'intensité utilise, elle, toutes les paires (aux poses courantes) : la mesure reste donc très peu dépendante, mais pas strictement indépendante, de ces paires.
    pub s2s_anchor_stack: Option<usize>,
    /// Coupe-coupe : nombre de cycles coupe-volume qui suivent le coupe-coupe (partant de ses poses, sur les stacks corrigés du biais), reconstruits à la résolution `s2v_refine_resolution_mm` ; 0 : aucun (défaut, option).
    pub s2v_refine_cycles: usize,
    /// Coupe-coupe : fraction (0 à 1, exclue) des coupes recalées ayant la plus faible concordance finale qui sont écartées de la RECONSTRUCTION (masque de coupe vidé ; les poses ne changent pas) ; 0 : aucune (défaut, option).
    pub s2s_exclude_fraction: f64,
    /// Résolution de la reconstruction des cycles coupe-volume de raffinement (mm).
    pub s2v_refine_resolution_mm: f64,
    /// Coupe-coupe : réduction relative minimale de l'incohérence d'intensité entre stacks (`1 − après / avant`, voir [`BiasFields::inconsistency_reduction`]) pour que la correction de biais estimée soit appliquée ; en deçà, le champ ne fait que s'ajuster au bruit d'anatomie (un mesuré : 0,4 % sans biais, 35 % avec un biais de 30 %) et les stacks restent inchangés. 0 : toujours appliquer.
    pub s2s_bias_min_reduction: f64,
    /// Coupe-coupe : demi-étendue (mm) de la recherche exhaustive d'un bloc (translations puis rotations en mm équivalents) ; 0 : pas de recherche.
    pub s2s_block_search_mm: f64,
    /// Coupe-coupe : nombre de niveaux grossiers (le flou est divisé par 2 à chaque niveau) ; 1 : un seul niveau.
    pub s2s_coarse_levels: usize,
    /// Coupe-coupe : nombre de balayages (chaque balayage recale toutes les coupes une fois).
    pub s2s_sweeps: usize,
    /// Coupe-coupe : mise à jour des poses pendant un balayage, Gauss–Seidel (séquentiel, défaut) ou Jacobi (parallèle), voir [`crate::s2s::S2sUpdate`].
    pub s2s_update: crate::s2s::S2sUpdate,
    /// Coupe-coupe : graine de l'ordre aléatoire des coupes de chaque balayage (Gauss–Seidel ; sans effet avec Jacobi, dont le résultat ne dépend pas de l'ordre). Défaut 1.
    pub s2s_seed: u64,
    /// Coupe-coupe : consensus de graines (F4.1.3, voir [`crate::consensus`]) : `s2s_consensus_runs` lancements complets du coupe-coupe (avec leurs tours de biais), de graines `s2s_seed`, `s2s_seed + 1`…, en
    /// parallèle, fusionnés en un seul jeu de poses ; le reste de la chaîne est fait une fois. Défaut `None` : un seul lancement, chemin de code inchangé (option à l'essai, non retenue par défaut).
    pub s2s_consensus: S2sConsensus,
    /// Coupe-coupe : nombre de lancements du consensus (au moins 2, au moins 3 pour `Median` : avec deux, la médiane n'est pas unique) ; sans effet avec `s2s_consensus = None`.
    pub s2s_consensus_runs: usize,
    /// Coupe-coupe, alignement par blocs : gradient calculé coupe par coupe en parallèle (voir [`crate::s2s::S2sConfig::block_parallel_gradient`]).
    pub s2s_block_parallel_gradient: bool,
    /// Coupe-volume : nombre de cycles « recaler puis reconstruire ».
    pub s2v_cycles: usize,
    /// Coupe-volume : nombre de poses de départ supplémentaires pour une coupe mal recalée.
    pub s2v_extra_starts: usize,
    /// Coupe-volume : amplitude (mm) de ces poses de départ.
    pub s2v_start_amplitude_mm: f64,
    /// Coupe-volume : seuil de corrélation finale en dessous duquel une coupe est relancée depuis d'autres poses.
    pub s2v_suspect_ncc: f64,
    /// Coupe-volume : chaque coupe est recalée contre une reconstruction qui **ne la contient pas** (`true`, la meilleure option mesurée sur données réelles),
    /// ou contre une reconstruction faite sans son stack entier (`false`, l'ancienne boucle).
    pub s2v_leave_slice_out: bool,
    /// Coupe-volume : recaler toutes les coupes d'un stack par lots (voir [`crate::diff::register_slices_robust_batch`]). Même calcul ; bien plus rapide sur GPU, sans gain sur CPU.
    pub s2v_batched: bool,
    /// Coupe-volume : ne pas reconstruire aux cycles intermédiaires (avec `s2v_leave_slice_out`, ces volumes ne servent pas au recalage) ; seule la reconstruction finale est faite. Sans effet sur les poses.
    pub s2v_skip_unused_reconstructions: bool,
    /// Coupe-volume (`Motion::SliceToVolume`) : poses de départ et stacks de la boucle, voir [`S2vInit`]. Défaut `StacksBias` (F2.2 ; `Header` était le défaut historique). Sur six sujets réels le départ depuis l'en-tête est
    /// moins bon que l'alignement coupe-coupe grossier seul sur les six, et sous les poses de l'en-tête elles-mêmes sur les deux sujets les plus agités (voir `docs/ROADMAP.md`, F2.1).
    pub s2v_init: S2vInit,
    /// Coupe-volume : poids λ (1/mm²) de l'a priori temporel du recalage de chaque coupe (pénalité sur l'écart entre son mouvement et celui de ses voisines directes du stack, voir [`crate::diff::TemporalPrior`]) ; 0 : aucun (historique). Défaut 0,01 (F2.3 : résiduel de mouvement par coupe ramené à celui du coupe-coupe sur les agités). Sans effet avec `s2v_batched` ou sans `s2v_leave_slice_out`.
    pub s2v_temporal_weight: f64,
    /// Coupe-volume : mesure de similarité du recalage de chaque coupe, voir [`crate::diff::Similarity`]. Défaut `Ncc` (historique) ; `Lncc` est une option mesurée en F3.1 (`docs/ROADMAP.md`). Sans effet sans `s2v_leave_slice_out` ; avec `Lncc`, le seuil `s2v_suspect_ncc` s'applique à la corrélation des images normalisées (non recalibré).
    pub s2v_similarity: crate::diff::Similarity,
    /// Rejet robuste après la reconstruction finale (voir [`trim_outliers`]) : nombre de tours « écarter les pixels et les coupes incohérents avec le volume, reconstruire de nouveau » ; 0 : aucun (défaut, option).
    pub robust_rounds: usize,
    /// Rejet robuste : un pixel est écarté si son résidu dépasse ce nombre d'écarts types robustes (1,4826 × médiane des écarts absolus du stack).
    pub robust_threshold: f64,
    /// Échelle d'intensité par coupe après la reconstruction finale (voir [`scale_refinement`]) : nombre de tours « estimer le facteur de chaque coupe contre le volume, diviser, reconstruire de nouveau » ; 0 : aucun. Défaut 1 (F2.4.2 : aucun des six sujets de développement n'y perd, gain de 0,008 à 0,010 de juge sur deux agités, en coupe-coupe comme en coupe-volume).
    pub slice_scale_rounds: usize,
}

impl Default for ReconstructionConfig {
    fn default() -> Self {
        ReconstructionConfig {
            motion: Motion::SliceToSlice,
            resolution_mm: 0.8,
            margin_mm: 10.0,
            alpha: 0.05,
            min_stack_coverage: 2,
            edge_kappa: 0.0,
            edge_outer: 3,
            cg_max_iterations: 300,
            cg_tolerance: 1e-4,
            s2s_sweeps: 3,
            s2s_update: crate::s2s::S2sUpdate::GaussSeidel,
            s2s_seed: 1,
            s2s_block_parallel_gradient: false,
            s2s_consensus: S2sConsensus::None,
            s2s_consensus_runs: 3,
            s2s_coarse_sigma_pixels: 1.0,
            s2s_coarse_sweeps: 3,
            s2s_coarse_levels: 2,
            s2s_highpass_mm: 25.0,
            s2s_block_levels: 1,
            s2s_block_sweeps: 2,
            s2s_bias_rounds: 1,
            s2s_temporal_weight: 0.01,
            s2s_temporal_robust_mm: 0.0,
            s2s_temporal_robust_start_mm: 0.0,
            s2s_temporal_info_exponent: 0.0,
            s2s_anchor_stack: None,
            s2v_refine_cycles: 0,
            s2s_exclude_fraction: 0.0,
            s2v_refine_resolution_mm: 2.0,
            s2s_bias_min_reduction: 0.1,
            s2s_block_search_mm: 12.0,
            s2v_cycles: 6,
            s2v_extra_starts: 6,
            s2v_start_amplitude_mm: 5.0,
            s2v_suspect_ncc: 0.9,
            s2v_leave_slice_out: true,
            s2v_batched: false,
            s2v_skip_unused_reconstructions: true,
            s2v_init: S2vInit::StacksBias,
            s2v_temporal_weight: 0.01,
            s2v_similarity: crate::diff::Similarity::Ncc,
            robust_rounds: 0,
            robust_threshold: 3.0,
            slice_scale_rounds: 1,
        }
    }
}

/// Résultat de [`reconstruct`].
#[derive(Debug, Clone)]
pub struct ReconstructionOutput {
    /// Géométrie de la grille du volume.
    pub grid: GridSpec,
    /// Volume reconstruit, sur `grid`.
    pub volume: Array3<f64>,
    /// Mouvement estimé de chaque coupe (composé après l'affine d'en-tête).
    pub poses: SlicePoses,
    /// Rapport du dernier recalage de chaque coupe, dans l'ordre des stacks puis des coupes : `ncc_first` et `ncc_final` sont, avec `s2s`, la concordance aux intersections avant et après le recalage, avec `s2v` la corrélation avec la
    /// référence ; `registered` vaut `false` pour une coupe non recalée. Sert d'indicateur de qualité (voir [`ReconstructionOutput::write_quality`]).
    pub slices: Vec<SliceReport>,
    /// Coupes `(stack, coupe)` retirées de la reconstruction pour leur faible concordance (`s2s_exclude_fraction`, voir `slices_to_exclude`), triées ; vide si l'option est désactivée ou si le mouvement est estimé par coupe-volume.
    pub excluded: Vec<(usize, usize)>,
    /// Arrêt du gradient conjugué de la dernière reconstruction, celle qui donne `volume`. `converged = false` : le volume n'est pas résolu à `cg_tolerance`.
    pub convergence: Convergence,
}

/// Un volume et l'arrêt du gradient conjugué qui l'a donné.
#[derive(Debug, Clone)]
pub(crate) struct Reconstruction {
    pub(crate) volume: Array3<f64>,
    pub(crate) convergence: Convergence,
}

impl ReconstructionOutput {
    /// Écrit le volume au format NIfTI (`float32`), dans le repère monde de la grille (`sform` et `qform` cohérents, voir [`medoxide_core::definir_affine`]) ; le fichier est compressé si `path` finit par `.gz`.
    ///
    /// # Erreurs
    /// [`SvrError::Write`] si le fichier ne peut pas être écrit (dossier absent, droits).
    pub fn write_volume(&self, path: &Path) -> Result<(), SvrError> {
        let mut header = NiftiHeader::default();
        // `sform` ET `qform` cohérents : certains outils (MIRTK) lisent le `qform`, d'autres (nibabel, FSL) le `sform`
        medoxide_core::definir_affine(
            &mut header,
            std::array::from_fn(|l| std::array::from_fn(|c| self.grid.affine[(l, c)])),
        );
        WriterOptions::new(path)
            .reference_header(&header)
            .write_nifti(&self.volume.mapv(|v| v as f32))
            .map_err(|e| SvrError::Write {
                path: path.to_path_buf(),
                message: e.to_string(),
            })
    }

    /// Écrit la qualité de chaque coupe : un fichier TSV, une ligne par coupe dans l'ordre des stacks puis des coupes, terminé par un saut de ligne.
    /// En-tête : `stack slice registered score_before score_after n_registrations correction_rms_mm excluded reason`.
    ///
    /// - `stack` : nom du fichier du stack sans extension ([`medoxide_core::bids::nom_de_pile`]) ; `slice` : indice de la coupe.
    /// - `registered` : 1 si la coupe a été recalée, 0 sinon (moins de [`crate::align::MIN_MASK_PIXELS`] pixels de masque : elle garde sa pose). Une coupe non recalée n'a pas de score : `n/a`.
    /// - `score_before`, `score_after` : avec `s2s`, concordance aux intersections (corrélation des profils des coupes qui se croisent, de −1 à 1) avant et après le recalage ; avec `s2v`, corrélation avec la référence.
    /// - `n_registrations` : nombre de recalages ; `correction_rms_mm` : déplacement quadratique moyen des pixels de masque entre la pose de départ et la pose finale (mm).
    /// - `excluded` : 1 si la coupe est retirée de la reconstruction, avec son motif dans `reason` : `faible_concordance` (écartée par `s2s_exclude_fraction`) ou `hors_masque` (aucun pixel de masque : elle ne contribue pas) ; sinon `excluded` vaut 0 et `reason` `n/a`.
    ///
    /// Une valeur absente ou non finie s'écrit `n/a`.
    ///
    /// # Erreurs
    /// [`SvrError::PoseMismatch`] si `stacks` n'a pas les stacks du rapport ; [`SvrError::DuplicateStackName`] si deux stacks ont le même nom ; [`SvrError::Write`] si le fichier ne peut pas être écrit.
    pub fn write_quality(&self, stacks: &[Stack], path: &Path) -> Result<(), SvrError> {
        if self
            .slices
            .iter()
            .any(|r| stacks.get(r.stack).is_none_or(|s| r.slice >= s.dim().2))
        {
            return Err(SvrError::PoseMismatch);
        }
        let noms = stack_names(stacks)?;
        // valeur absente ou non finie : n/a ; `{:?}` donne la représentation la plus courte qui se relit exactement
        let reel = |v: f64| {
            if v.is_finite() {
                format!("{v:?}")
            } else {
                "n/a".to_string()
            }
        };
        let mut lignes = vec![
            "stack\tslice\tregistered\tscore_before\tscore_after\tn_registrations\tcorrection_rms_mm\texcluded\treason"
                .to_string(),
        ];
        for r in &self.slices {
            let (score_avant, score_apres) = if r.registered {
                (reel(r.ncc_first), reel(r.ncc_final))
            } else {
                ("n/a".to_string(), "n/a".to_string())
            };
            let sans_masque = stacks[r.stack]
                .brain_mask()
                .is_some_and(|m| !m.voxels().index_axis(ndarray::Axis(2), r.slice).iter().any(|&v| v));
            let motif = if sans_masque {
                Some("hors_masque")
            } else if self.excluded.binary_search(&(r.stack, r.slice)).is_ok() {
                Some("faible_concordance")
            } else {
                None
            };
            lignes.push(format!(
                "{}\t{}\t{}\t{score_avant}\t{score_apres}\t{}\t{}\t{}\t{}",
                noms[r.stack],
                r.slice,
                u8::from(r.registered),
                r.runs,
                reel(r.correction_rms_mm),
                u8::from(motif.is_some()),
                motif.unwrap_or("n/a")
            ));
        }
        std::fs::write(path, lignes.join("\n") + "\n").map_err(|e| SvrError::Write {
            path: path.to_path_buf(),
            message: e.to_string(),
        })
    }

    /// Écrit le mouvement de chaque coupe : un fichier TSV, une ligne par coupe dans l'ordre des stacks puis des coupes, terminé par un saut de ligne.
    /// En-tête : `stack slice m00 m10 m20 m30 m01 m11 … m33`. `stack` est le nom du fichier du stack sans extension ([`medoxide_core::bids::nom_de_pile`]), `slice` l'indice de la coupe, puis les 16 valeurs de la matrice 4 × 4 `M` **en ordre colonne** (`m<ligne><colonne>` ;
    /// lisible en Python par `reshape(4, 4, order="F")`).
    ///
    /// `M` est le mouvement rigide de la coupe, **absolu** par rapport à la géométrie d'en-tête de son stack et composé dans le repère monde : la coupe `k` du stack d'affine d'en-tête `A` est placée par `M · A · T(0, 0, k)` (voir [`crate::Slice::with_motion`]).
    /// Les nombres sont écrits avec leur représentation décimale la plus courte qui se relit exactement.
    ///
    /// `stacks` donne les stacks de `poses`, dans le même ordre.
    ///
    /// # Erreurs
    /// [`SvrError::PoseMismatch`] si `stacks` n'a pas la forme des poses ; [`SvrError::DuplicateStackName`] si deux stacks ont le même nom ; [`SvrError::Write`] si le fichier ne peut pas être écrit.
    pub fn write_poses(&self, stacks: &[Stack], path: &Path) -> Result<(), SvrError> {
        if !self.poses.matches(stacks) {
            return Err(SvrError::PoseMismatch);
        }
        let noms = stack_names(stacks)?;
        // ordre colonne : m00 m10 m20 m30 m01 …
        let colonnes: Vec<String> = (0..4).flat_map(|c| (0..4).map(move |l| format!("m{l}{c}"))).collect();
        let mut lines = vec![format!("stack\tslice\t{}", colonnes.join("\t"))];
        for (s, stack) in stacks.iter().enumerate() {
            for k in 0..stack.dim().2 {
                let values: Vec<String> = self.poses.get(s, k).iter().map(|v| format!("{v:?}")).collect();
                lines.push(format!("{}\t{k}\t{}", noms[s], values.join("\t")));
            }
        }
        std::fs::write(path, lines.join("\n") + "\n").map_err(|e| SvrError::Write {
            path: path.to_path_buf(),
            message: e.to_string(),
        })
    }
}

/// Noms des `stacks` (nom de fichier sans extension), qui doivent être deux à deux différents : un tableau de sortie désigne un stack par son nom.
///
/// # Erreurs
/// [`SvrError::DuplicateStackName`] avec le nom répété.
/// Noms des stacks dans les fichiers de sortie (nom de fichier sans extension), dans leur ordre. À appeler avant le calcul quand des tableaux seront écrits.
///
/// # Erreurs
/// [`SvrError::DuplicateStackName`] si deux stacks ont le même nom.
pub fn stack_names(stacks: &[Stack]) -> Result<Vec<String>, SvrError> {
    let noms: Vec<String> = stacks
        .iter()
        .map(|s| medoxide_core::bids::nom_de_pile(s.path()))
        .collect();
    for (i, nom) in noms.iter().enumerate() {
        if noms[..i].contains(nom) {
            return Err(SvrError::DuplicateStackName(nom.clone()));
        }
    }
    Ok(noms)
}

/// **Reconstruit un volume** à partir de stacks (avec masque cérébral) : définit la grille, estime le mouvement de chaque coupe selon
/// [`ReconstructionConfig::motion`], puis reconstruit le volume avec ces poses (gradient conjugué, Tikhonov d'ordre 1).
///
/// `device` doit avoir l'autodiff activé.
///
/// # Erreurs
/// [`SvrError::NotEnoughStacks`] si moins de deux stacks ; [`SvrError::NoMask`] si un stack n'a pas de masque ; celles de
/// [`reconstruction_grid`] et de [`ReconstructionProblem::with_poses`] (réglages invalides).
pub fn reconstruct(
    stacks: &[Stack],
    config: &ReconstructionConfig,
    device: &Device,
) -> Result<ReconstructionOutput, SvrError> {
    reconstruct_from(stacks, &SlicePoses::identity(stacks), config, device)
}

/// [`reconstruct`], mais l'estimation du mouvement **part des poses `departs`** au lieu de l'en-tête (l'identité) : par
/// exemple celles d'un réseau qui prédit la pose de chaque coupe ([`PosesExternes::poses_de_depart`]). Tout le reste est
/// inchangé : champ de biais estimé aux poses courantes, alignement par stack, balayages, reconstruction. Avec le
/// coupe-volume, les poses de départ entrent dans [`ReconstructionConfig::s2v_init`] à la place de l'en-tête.
///
/// La grille reste la boîte des masques à l'en-tête : `departs` doit être calé sur l'en-tête.
///
/// # Erreurs
/// Celles de [`reconstruct`] ; [`SvrError::PoseMismatch`] si `departs` n'a pas la forme des `stacks`.
pub fn reconstruct_from(
    stacks: &[Stack],
    departs: &SlicePoses,
    config: &ReconstructionConfig,
    device: &Device,
) -> Result<ReconstructionOutput, SvrError> {
    if stacks.len() < 2 {
        return Err(SvrError::NotEnoughStacks);
    }
    if !departs.matches(stacks) {
        return Err(SvrError::PoseMismatch);
    }
    check_consensus(config)?;
    let grid = reconstruction_grid(stacks, config.resolution_mm, config.margin_mm)?;
    match config.motion {
        Motion::SliceToSlice => {
            if config.s2s_bias_rounds == 0 {
                let rapport = s2s_motion(stacks, departs, config, device)?;
                let (poses, slices) =
                    refine_with_slice_to_volume(stacks, rapport.poses, rapport.slices, config, device)?;
                let volume = reconstruct_with_poses(
                    &grid,
                    &without_excluded_slices(stacks, &slices, config.s2s_exclude_fraction),
                    &poses,
                    config,
                )?;
                let (utilises, volume) = scale_refinement(
                    &grid,
                    without_excluded_slices(stacks, &slices, config.s2s_exclude_fraction),
                    &poses,
                    volume,
                    config,
                )?;
                let volume = robust_refinement(&grid, &utilises, &poses, volume, config)?;
                let excluded = slices_to_exclude(&slices, config.s2s_exclude_fraction);
                return Ok(ReconstructionOutput {
                    grid,
                    volume: volume.volume,
                    poses,
                    slices,
                    excluded,
                    convergence: volume.convergence,
                });
            }
            let biais = BiasConfig::default();
            let AlignmentReport { poses, slices } = s2s_motion(stacks, departs, config, device)?;
            let corriges = phase("champ de biais (aux poses finales)", || -> Result<_, SvrError> {
                Ok(correct_stacks(
                    stacks,
                    &estimate_bias_fields(stacks, &poses, &biais)?,
                    config.s2s_bias_min_reduction,
                ))
            })?;
            let (poses, slices) = refine_with_slice_to_volume(&corriges, poses, slices, config, device)?;
            let volume = phase("reconstruction du volume", || {
                reconstruct_with_poses(
                    &grid,
                    &without_excluded_slices(&corriges, &slices, config.s2s_exclude_fraction),
                    &poses,
                    config,
                )
            })?;
            let (utilises, volume) = scale_refinement(
                &grid,
                without_excluded_slices(&corriges, &slices, config.s2s_exclude_fraction),
                &poses,
                volume,
                config,
            )?;
            let volume = robust_refinement(&grid, &utilises, &poses, volume, config)?;
            let excluded = slices_to_exclude(&slices, config.s2s_exclude_fraction);
            Ok(ReconstructionOutput {
                grid,
                volume: volume.volume,
                poses,
                slices,
                excluded,
                convergence: volume.convergence,
            })
        }
        Motion::SliceToVolume => {
            let loop_config = loop_config(config);
            let (stacks, departs) = s2v_start(stacks, departs.clone(), config)?;
            let stacks = stacks.as_slice();
            let result =
                reconstruct_with_motion_correction(&grid, stacks, &departs, loop_config, device, |_, _, _| {})?;
            // la boucle rend une reconstruction de Tikhonov ; avec `edge_kappa > 0`, la reconstruction finale est refaite préservant les contours, aux poses finales
            let volume = if config.edge_kappa > 0.0 {
                reconstruct_with_poses(&grid, stacks, &result.poses, config)?
            } else {
                Reconstruction {
                    volume: result.volume,
                    convergence: result.convergence,
                }
            };
            let (utilises, volume) = scale_refinement(&grid, stacks.to_vec(), &result.poses, volume, config)?;
            let volume = robust_refinement(&grid, &utilises, &result.poses, volume, config)?;
            let slices = result.cycles.last().map(|r| r.slices.clone()).unwrap_or_default();
            Ok(ReconstructionOutput {
                grid,
                volume: volume.volume,
                poses: result.poses,
                slices,
                excluded: Vec::new(),
                convergence: volume.convergence,
            })
        }
    }
}

/// **Reconstruit un volume aux poses figées d'un autre outil** (matrice croisée de F5.2.1, colonne « reconstruction de
/// medoxide ») : aucune estimation du mouvement. Étapes :
///
/// 1. grille de [`reconstruction_grid`] (boîte des masques **à l'en-tête**, plus la marge) ;
/// 2. poses recalées rigidement sur l'en-tête ([`PosesExternes::calees_sur_en_tete`], Kabsch), pour que cette grille
///    contienne le cerveau quel que soit le repère de sortie de l'outil ;
/// 3. coupes absentes du fichier retirées du masque (jamais placées à l'identité) ; un stack sans aucune coupe présente est
///    retiré ;
/// 4. la fin de la chaîne coupe-coupe aux réglages de `config` : champ de biais de chaque stack estimé aux poses et
///    corrigé (si `s2s_bias_rounds > 0` et s'il reste deux stacks, avec le garde `s2s_bias_min_reduction`), reconstruction (Tikhonov, ou Huber
///    si `edge_kappa > 0`), échelle par coupe (`slice_scale_rounds`), rejet robuste (`robust_rounds`).
///
/// Les réglages du mouvement (`motion`, `s2s_*` hors biais, `s2v_*`) sont sans effet. Le rapport par coupe est vide ;
/// `excluded` liste les coupes absentes. Les poses rendues sont les poses calées (l'identité calée pour une coupe
/// absente).
///
/// # Erreurs
/// [`SvrError::NotEnoughStacks`] ; [`SvrError::PoseMismatch`] ; celles de [`PosesExternes::calees_sur_en_tete`], du
/// champ de biais et de la reconstruction.
pub fn reconstruct_with_external_poses(
    stacks: &[Stack],
    externes: &PosesExternes,
    config: &ReconstructionConfig,
) -> Result<ReconstructionOutput, SvrError> {
    if stacks.len() < 2 {
        return Err(SvrError::NotEnoughStacks);
    }
    let grid = reconstruction_grid(stacks, config.resolution_mm, config.margin_mm)?;
    let (calees, _) = externes.calees_sur_en_tete(stacks)?;
    let utiles = calees.sans_les_absentes(stacks)?;
    let mut poses = calees.poses().clone();
    // les coupes absentes gardent le seul calage (l'identité calée) : elles ne contribuent pas
    let g = externes.calage_sur_en_tete(stacks)?;
    for (s, stack) in stacks.iter().enumerate() {
        for k in calees.absentes(s) {
            debug_assert!(k < stack.dim().2);
            poses.set(s, k, g);
        }
    }
    // un stack sans aucune coupe présente (rejeté en entier par l'outil) ne contribue pas : il est retiré de la suite (le champ
    // de biais d'un stack sans pixel n'existe pas)
    let gardes: Vec<usize> = (0..stacks.len())
        .filter(|&s| utiles[s].brain_mask().is_some_and(|m| m.voxels().iter().any(|&v| v)))
        .collect();
    if gardes.is_empty() {
        return Err(SvrError::ExternalPoses {
            path: stacks[0].path().to_path_buf(),
            detail: "aucune coupe à masque n'a de pose".to_string(),
        });
    }
    let utiles: Vec<Stack> = gardes.iter().map(|&s| utiles[s].clone()).collect();
    let poses_gardees = poses.select(&gardes);
    // le champ de biais s'estime aux intersections entre stacks : il en faut deux
    let corriges = if config.s2s_bias_rounds > 0 && utiles.len() >= 2 {
        phase("champ de biais (aux poses externes)", || -> Result<_, SvrError> {
            Ok(correct_stacks(
                &utiles,
                &estimate_bias_fields(&utiles, &poses_gardees, &BiasConfig::default())?,
                config.s2s_bias_min_reduction,
            ))
        })?
    } else {
        utiles
    };
    let volume = phase("reconstruction du volume", || {
        reconstruct_with_poses(&grid, &corriges, &poses_gardees, config)
    })?;
    let (utilises, volume) = scale_refinement(&grid, corriges, &poses_gardees, volume, config)?;
    let volume = robust_refinement(&grid, &utilises, &poses_gardees, volume, config)?;
    let excluded = (0..stacks.len())
        .flat_map(|s| calees.absentes(s).into_iter().map(move |k| (s, k)))
        .collect();
    Ok(ReconstructionOutput {
        grid,
        volume: volume.volume,
        poses,
        slices: Vec::new(),
        excluded,
        convergence: volume.convergence,
    })
}

/// Refuse les réglages de consensus incohérents : consensus avec le coupe-volume, moins de deux lancements, médiane à deux lancements.
///
/// # Erreurs
/// [`SvrError::InvalidConsensus`].
pub fn check_consensus(config: &ReconstructionConfig) -> Result<(), SvrError> {
    match config.s2s_consensus {
        S2sConsensus::None => Ok(()),
        _ if config.motion != Motion::SliceToSlice => Err(SvrError::InvalidConsensus(
            "le consensus de graines n'existe que pour le coupe-coupe (--motion s2s)",
        )),
        _ if config.s2s_consensus_runs < 2 => Err(SvrError::InvalidConsensus("au moins deux lancements requis")),
        S2sConsensus::Median if config.s2s_consensus_runs < 3 => Err(SvrError::InvalidConsensus(
            "la médiane demande au moins trois lancements (à deux, elle n'est pas unique)",
        )),
        _ => Ok(()),
    }
}

/// Un lancement complet de l'estimation du mouvement coupe-coupe, depuis les poses `departs` (celles de l'en-tête, sauf avec [`reconstruct_from`]) : sans correction de biais (`s2s_bias_rounds = 0`) un recalage sur les stacks bruts ; sinon les alternances
/// « champ de biais estimé aux poses courantes (`departs` au début), stacks corrigés, recalage depuis les poses courantes ».
fn s2s_chain(
    stacks: &[Stack],
    departs: &SlicePoses,
    config: &ReconstructionConfig,
    device: &Device,
) -> Result<AlignmentReport, SvrError> {
    if config.s2s_bias_rounds == 0 {
        return register_slices_s2s(stacks, departs, &s2s_config(config), device);
    }
    let biais = BiasConfig::default();
    let mut rapport = AlignmentReport {
        poses: departs.clone(),
        slices: Vec::new(),
    };
    for _ in 0..config.s2s_bias_rounds {
        let corriges = phase("champ de biais (avant recalage)", || -> Result<_, SvrError> {
            Ok(correct_stacks(
                stacks,
                &estimate_bias_fields(stacks, &rapport.poses, &biais)?,
                config.s2s_bias_min_reduction,
            ))
        })?;
        rapport = phase("recalage coupe-coupe (total)", || {
            register_slices_s2s(&corriges, &rapport.poses, &s2s_config(config), device)
        })?;
    }
    Ok(rapport)
}

/// **Mouvement coupe-coupe**, avec ou sans consensus de graines. Sans consensus : un lancement de [`s2s_chain`] (chemin historique). Avec : `s2s_consensus_runs` lancements de graines `s2s_seed + j`, chacun dans
/// son propre fil (`std::thread::scope`) et son propre pool rayon de ⌊N / K⌋ fils (N : fils du pool courant), pour qu'ils ne se disputent pas le pool global ; puis [`fuse_runs`] dans l'ordre des graines.
/// Le résultat ne dépend pas de l'ordonnancement : chaque lancement est déterministe à graine fixée (ses boucles parallèles rendent leurs résultats dans l'ordre), et la fusion lit les lancements dans
/// l'ordre des graines.
///
/// # Erreurs
/// Celles de [`s2s_chain`] (la première dans l'ordre des graines) et de [`fuse_runs`].
fn s2s_motion(
    stacks: &[Stack],
    departs: &SlicePoses,
    config: &ReconstructionConfig,
    device: &Device,
) -> Result<AlignmentReport, SvrError> {
    if config.s2s_consensus == S2sConsensus::None {
        return s2s_chain(stacks, departs, config, device);
    }
    let k = config.s2s_consensus_runs;
    let fils = (rayon::current_num_threads() / k).max(1);
    let lancements: Vec<Result<AlignmentReport, SvrError>> = std::thread::scope(|portee| {
        let taches: Vec<_> = (0..k)
            .map(|j| {
                let config_j = ReconstructionConfig {
                    s2s_seed: config.s2s_seed + j as u64,
                    ..config.clone()
                };
                portee.spawn(move || {
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(fils)
                        .build()
                        .expect("pool rayon du consensus");
                    pool.install(|| s2s_chain(stacks, departs, &config_j, device))
                })
            })
            .collect();
        taches
            .into_iter()
            .map(|t| t.join().unwrap_or_else(|panique| std::panic::resume_unwind(panique)))
            .collect()
    });
    let lancements = lancements.into_iter().collect::<Result<Vec<_>, _>>()?;
    let consensus = phase("consensus de graines (fusion)", || {
        fuse_runs(stacks, &lancements, config.s2s_consensus)
    })?;
    if !consensus.flagged.is_empty() {
        eprintln!(
            "consensus de graines : {} coupe(s) dont les lancements s'écartent de plus de 90°, pose du lancement central gardée",
            consensus.flagged.len()
        );
    }
    Ok(consensus.report)
}

/// Stacks et poses de départ de la boucle coupe-volume selon `config.s2v_init` : `Header` rend les `stacks` et les poses de l'en-tête tels quels ; `Stacks` et `StacksBias` font d'abord l'alignement par stack entier du coupe-coupe (`block_levels = 1`, aucun balayage par coupe, grossier compris), `StacksBias` sur des stacks corrigés du biais, estimé aux poses de l'en-tête puis réestimé aux poses alignées (les stacks rendus sont alors corrigés). Le gradient des blocs y est toujours calculé en parallèle, quel que soit `s2s_block_parallel_gradient`.
///
/// Toujours sur CPU, quel que soit le device de la boucle : c'est un recalage coupe-coupe (beaucoup de petits calculs, plus lents sur GPU, voir [`default_device_kind`]),
/// et son gradient parallèle lance une passe avant et arrière par coupe sur chaque fil. Sur GPU (`wgpu`), ce départ prenait à lui seul 852 s sur la PGX (séance de développement, trois stacks), contre 337 s
/// pour toute la reconstruction coupe-volume sur CPU. Les poses rendues sont des `f64` ordinaires : la boucle les reprend sur son propre device sans conversion.
pub(crate) fn s2v_start(
    stacks: &[Stack],
    header_poses: SlicePoses,
    config: &ReconstructionConfig,
) -> Result<(Vec<Stack>, SlicePoses), SvrError> {
    if config.s2v_init == S2vInit::Header {
        return Ok((stacks.to_vec(), header_poses));
    }
    let biais = BiasConfig::default();
    let avec_biais = config.s2v_init == S2vInit::StacksBias;
    let a_aligner = if avec_biais {
        correct_stacks(
            stacks,
            &estimate_bias_fields(stacks, &header_poses, &biais)?,
            config.s2s_bias_min_reduction,
        )
    } else {
        stacks.to_vec()
    };
    let alignement = S2sConfig {
        sweeps: 0,
        coarse_sweeps: 0,
        block_levels: config.s2s_block_levels.max(1),
        // gradient des blocs coupe par coupe en parallèle : −15 % de temps mural sur le s2v complet, juge, netteté et concordance inchangés (mesure B1, 6 sujets de développement)
        block_parallel_gradient: true,
        ..s2s_config(config)
    };
    let cpu = autodiff_device(DeviceKind::Cpu);
    let poses = phase("alignement par stack (départ coupe-volume)", || {
        register_slices_s2s(&a_aligner, &header_poses, &alignement, &cpu)
    })?
    .poses;
    if !avec_biais {
        return Ok((a_aligner, poses));
    }
    let corriges = correct_stacks(
        stacks,
        &estimate_bias_fields(stacks, &poses, &biais)?,
        config.s2s_bias_min_reduction,
    );
    Ok((corriges, poses))
}

/// Part minimale de pixels cohérents avec le volume pour qu'une coupe soit gardée par [`trim_outliers`].
const ROBUST_MIN_SLICE_FRACTION: f64 = 0.5;
/// Nombre minimal de pixels évalués pour qu'une coupe puisse être écartée entière par [`trim_outliers`].
const ROBUST_MIN_SLICE_PIXELS: usize = 50;

/// Ce que [`trim_outliers`] a écarté.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TrimStats {
    /// Pixels de masque avant le rejet.
    pub(crate) pixels: usize,
    /// Pixels écartés (coupes écartées entières comprises).
    pub(crate) removed: usize,
    /// Coupes écartées entières.
    pub(crate) slices_removed: usize,
}

/// Médiane d'une liste non vide (tri sur place).
fn mediane_de(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[v.len() / 2]
}

/// **Rejet robuste « dur »** (version simplifiée des statistiques robustes EM de SVRTK) : pour chaque stack, le résidu `y − A x` de chaque pixel de masque est calculé avec le volume `x` aux poses `poses` ; l'écart type robuste du stack est `σ̂ = 1,4826 × médiane |r|` et un pixel est écarté si `|r| > threshold · σ̂`.
/// Une coupe dont moins de la moitié des pixels évalués restent est écartée entière. Ne sont évalués que les pixels dont la PSF est entièrement dans la grille (couverture ≥ 0,99) et dans le domaine reconstruit (les voxels de `x` nuls sont hors domaine) : sur les bords du domaine le volume vaut 0 et le résidu n'a pas de sens.
/// Rend des copies des `stacks` aux masques réduits (les autres propriétés sont conservées) et les comptes. Un stack dont `σ̂` est nul est rendu tel quel.
pub(crate) fn trim_outliers(
    grid: &GridSpec,
    stacks: &[Stack],
    poses: &SlicePoses,
    x: &Array3<f64>,
    threshold: f64,
) -> (Vec<Stack>, TrimStats) {
    let volume = crate::Volume::new(x.mapv(|v| v as f32), grid.affine).expect("l'affine d'une grille est inversible");
    let domaine = crate::Volume::new(x.mapv(|v| if v != 0.0 { 1.0_f32 } else { 0.0 }), grid.affine)
        .expect("l'affine d'une grille est inversible");
    let mut bilan = TrimStats {
        pixels: 0,
        removed: 0,
        slices_removed: 0,
    };
    let reduits = stacks
        .iter()
        .enumerate()
        .map(|(si, stack)| {
            let masque = stack.brain_mask().expect("le masque a été vérifié").voxels();
            let (mut residus, mut par_coupe) = (Vec::new(), Vec::new());
            for coupe in stack.slices() {
                let k = coupe.index();
                let posee = coupe.with_motion(*poses.get(si, k));
                let m = masque.index_axis(ndarray::Axis(2), k);
                let simulee = volume.simulate_slice_masked(&posee, &posee.psf(), m);
                let dedans = domaine.simulate_slice_masked(&posee, &posee.psf(), m);
                let donnees = posee.data();
                let mut evalues = Vec::new();
                for ((i, j), &dans_masque) in m.indexed_iter() {
                    if dans_masque && simulee.coverage[[i, j]] >= 0.99 && dedans.values[[i, j]] >= 0.95 {
                        let r = (f64::from(donnees[[i, j]]) - f64::from(simulee.values[[i, j]])).abs();
                        residus.push(r);
                        evalues.push((i, j, r));
                    }
                }
                par_coupe.push((k, evalues));
            }
            bilan.pixels += masque.iter().filter(|&&v| v).count();
            if residus.is_empty() {
                return stack.clone();
            }
            let sigma = 1.4826 * mediane_de(&mut residus);
            if !(sigma > 0.0) {
                return stack.clone();
            }
            let mut ecartes = Array3::<bool>::from_elem(masque.dim(), false);
            for (k, evalues) in par_coupe {
                let hors: Vec<&(usize, usize, f64)> = evalues.iter().filter(|e| e.2 > threshold * sigma).collect();
                let coupe_entiere = evalues.len() >= ROBUST_MIN_SLICE_PIXELS
                    && ((evalues.len() - hors.len()) as f64) < ROBUST_MIN_SLICE_FRACTION * evalues.len() as f64;
                if coupe_entiere {
                    ecartes.index_axis_mut(ndarray::Axis(2), k).fill(true);
                    bilan.slices_removed += 1;
                } else {
                    for &&(i, j, _) in &hors {
                        ecartes[[i, j, k]] = true;
                    }
                }
            }
            let retires = ecartes.iter().zip(masque.iter()).filter(|(&e, &m)| e && m).count();
            bilan.removed += retires;
            stack.with_pixels_removed(&ecartes)
        })
        .collect();
    (reduits, bilan)
}

/// Échelle d'intensité par coupe après la reconstruction finale : `config.slice_scale_rounds` tours de « [`estimate_slice_scales`] contre le volume courant aux poses `poses`, division de chaque coupe par son facteur, reconstruction sur les stacks ainsi corrigés ». Les facteurs s'accumulent d'un tour à l'autre (chaque tour corrige le résidu du précédent). Rend les stacks corrigés (à utiliser pour la suite) et le volume ; `stacks` et `volume` sont rendus tels quels si `slice_scale_rounds = 0`. Avec `MEDX_S2S_TRACE`, affiche l'écart type de ln s de chaque tour.
pub(crate) fn scale_refinement(
    grid: &GridSpec,
    stacks: Vec<Stack>,
    poses: &SlicePoses,
    volume: Reconstruction,
    config: &ReconstructionConfig,
) -> Result<(Vec<Stack>, Reconstruction), SvrError> {
    let (mut courants, mut courant) = (stacks, volume);
    for tour in 0..config.slice_scale_rounds {
        let ref_volume = crate::Volume::new(courant.volume.mapv(|v| v as f32), grid.affine)
            .expect("l'affine d'une grille est inversible");
        let echelles = crate::recon::estimate_slice_scales(&courants, poses, &ref_volume)?;
        if std::env::var_os("MEDX_S2S_TRACE").is_some() {
            let ln: Vec<f64> = echelles.iter().flatten().map(|s| s.ln()).collect();
            let moyenne = ln.iter().sum::<f64>() / ln.len().max(1) as f64;
            let ecart = (ln.iter().map(|v| (v - moyenne).powi(2)).sum::<f64>() / ln.len().max(1) as f64).sqrt();
            eprintln!(
                "échelle par coupe, tour {} : écart type de ln s = {ecart:.4} sur {} coupes",
                tour + 1,
                ln.len()
            );
        }
        courants = courants
            .iter()
            .zip(&echelles)
            .map(|(s, f)| s.divided_by_slice_scales(f))
            .collect::<Result<_, _>>()?;
        courant = reconstruct_with_poses(grid, &courants, poses, config)?;
    }
    Ok((courants, courant))
}

/// Rejet robuste après la reconstruction finale : `config.robust_rounds` tours de « [`trim_outliers`] depuis les masques d'origine avec le volume courant, puis reconstruction sur les masques réduits » (les masques sont réévalués à chaque tour, pas cumulés). `volume` est rendu tel quel si `robust_rounds = 0`. Avec `MEDX_S2S_TRACE`, affiche sur la sortie d'erreur la part écartée de chaque tour.
pub(crate) fn robust_refinement(
    grid: &GridSpec,
    stacks: &[Stack],
    poses: &SlicePoses,
    volume: Reconstruction,
    config: &ReconstructionConfig,
) -> Result<Reconstruction, SvrError> {
    let mut courant = volume;
    for tour in 0..config.robust_rounds {
        let (reduits, bilan) = trim_outliers(grid, stacks, poses, &courant.volume, config.robust_threshold);
        if std::env::var_os("MEDX_S2S_TRACE").is_some() {
            eprintln!(
                "rejet robuste, tour {} : {} pixels sur {} écartés ({:.2} %), {} coupes entières",
                tour + 1,
                bilan.removed,
                bilan.pixels,
                100.0 * bilan.removed as f64 / bilan.pixels.max(1) as f64,
                bilan.slices_removed
            );
        }
        courant = reconstruct_with_poses(grid, &reduits, poses, config)?;
    }
    Ok(courant)
}

/// Coupes à écarter de la reconstruction : parmi les coupes recalées (`registered`), la fraction `fraction` (partie entière du produit par leur nombre) ayant la plus faible concordance finale, `(stack, coupe)` triés ; égalités départagées par `(stack, coupe)`. Vide si `fraction <= 0`.
pub(crate) fn slices_to_exclude(slices: &[SliceReport], fraction: f64) -> Vec<(usize, usize)> {
    if fraction <= 0.0 {
        return Vec::new();
    }
    let mut recalees: Vec<&SliceReport> = slices.iter().filter(|s| s.registered).collect();
    recalees.sort_by(|a, b| {
        a.ncc_final
            .partial_cmp(&b.ncc_final)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then((a.stack, a.slice).cmp(&(b.stack, b.slice)))
    });
    let n = (fraction.min(1.0) * recalees.len() as f64).floor() as usize;
    let mut exclues: Vec<(usize, usize)> = recalees.iter().take(n).map(|s| (s.stack, s.slice)).collect();
    exclues.sort_unstable();
    exclues
}

/// Copie des `stacks` dont les coupes désignées par [`slices_to_exclude`] sont retirées du masque (ne contribuent plus à la reconstruction) ; `stacks` copiés tels quels si `fraction <= 0`.
pub(crate) fn without_excluded_slices(stacks: &[Stack], slices: &[SliceReport], fraction: f64) -> Vec<Stack> {
    let exclues = slices_to_exclude(slices, fraction);
    stacks
        .iter()
        .enumerate()
        .map(|(si, s)| {
            s.without_slices(
                &exclues
                    .iter()
                    .filter(|(st, _)| *st == si)
                    .map(|(_, k)| *k)
                    .collect::<Vec<_>>(),
            )
        })
        .collect()
}

/// **Raffinement coupe-volume** après le coupe-coupe : `config.s2v_refine_cycles` cycles de la boucle coupe-volume ([`reconstruct_with_motion_correction`]) partant des `poses` du coupe-coupe, avec une reconstruction à la résolution `config.s2v_refine_resolution_mm` (grossière, pour borner le temps). Rend les poses finales et le rapport par coupe du dernier cycle
/// (`slices` inchangé si aucun cycle n'a de rapport). Sans effet (poses et rapport rendus tels quels) si `s2v_refine_cycles = 0`.
pub(crate) fn refine_with_slice_to_volume(
    stacks: &[Stack],
    poses: SlicePoses,
    slices: Vec<SliceReport>,
    config: &ReconstructionConfig,
    device: &Device,
) -> Result<(SlicePoses, Vec<SliceReport>), SvrError> {
    if config.s2v_refine_cycles == 0 {
        return Ok((poses, slices));
    }
    let grille = reconstruction_grid(stacks, config.s2v_refine_resolution_mm, config.margin_mm)?;
    let reglages = loop_config(&ReconstructionConfig {
        s2v_cycles: config.s2v_refine_cycles,
        ..config.clone()
    });
    let resultat = reconstruct_with_motion_correction(&grille, stacks, &poses, reglages, device, |_, _, _| {})?;
    let slices = resultat.cycles.last().map(|r| r.slices.clone()).unwrap_or(slices);
    Ok((resultat.poses, slices))
}

/// Copie des `stacks` corrigés du champ de biais `champs` (chaque stack divisé par l'exponentielle de son champ, aux positions nominales) si la correction réduit l'incohérence d'intensité d'au moins `min_reduction` (voir [`BiasFields::inconsistency_reduction`]) ; sinon copie inchangée.
pub(crate) fn correct_stacks(stacks: &[Stack], champs: &BiasFields, min_reduction: f64) -> Vec<Stack> {
    if champs.inconsistency_reduction() < min_reduction {
        return stacks.to_vec();
    }
    stacks
        .iter()
        .enumerate()
        .map(|(s, stack)| stack.divided_by_log_field(|x| champs.log_field(s, x)))
        .collect()
}

/// Réglages de la boucle coupe-volume correspondant à `config` ; les options expérimentales non retenues (flou grossier, rejet des poses aberrantes) sont désactivées.
pub(crate) fn loop_config(config: &ReconstructionConfig) -> LoopConfig {
    let cycles = config.s2v_cycles;
    LoopConfig {
        skip_unused_reconstructions: config.s2v_skip_unused_reconstructions && config.s2v_leave_slice_out,
        min_stack_coverage: config.min_stack_coverage,
        cycles,
        alpha: config.alpha,
        cg_max_iterations: config.cg_max_iterations,
        cg_tolerance: config.cg_tolerance,
        robust: RobustConfig {
            extra_starts: config.s2v_extra_starts,
            start_amplitude_mm: config.s2v_start_amplitude_mm,
            batched: config.s2v_batched,
            temporal_weight: config.s2v_temporal_weight,
            similarity: config.s2v_similarity,
            ..RobustConfig::new(config.s2v_suspect_ncc)
        },
        leave_one_stack_out_cycles: if config.s2v_leave_slice_out { 0 } else { cycles },
        coarse_sigma_voxels: 0.0,
        leave_one_slice_out_cycles: if config.s2v_leave_slice_out { cycles } else { 0 },
        leave_slice_out_window: 0,
        pose_outlier_window: 0,
        pose_outlier_max_mm: 5.0,
        pose_outlier_max_deg: 10.0,
    }
}

/// Volume reconstruit sur `grid` avec des poses données : gradient conjugué (réglages `alpha`, `cg_max_iterations` et `cg_tolerance` de `config`) depuis l'adjoint normalisé.
pub(crate) fn reconstruct_with_poses(
    grid: &GridSpec,
    stacks: &[Stack],
    poses: &SlicePoses,
    config: &ReconstructionConfig,
) -> Result<Reconstruction, SvrError> {
    let mut problem =
        ReconstructionProblem::with_poses_covered(grid, stacks, poses, config.alpha, config.min_stack_coverage)?;
    let x0 = problem.initial_guess();
    let resultat = if config.edge_kappa > 0.0 {
        problem.conjugate_gradient_edge_preserving(
            &x0,
            config.cg_max_iterations,
            config.cg_tolerance,
            config.edge_outer,
            config.edge_kappa,
        )
    } else {
        problem.conjugate_gradient(&x0, config.cg_max_iterations, config.cg_tolerance)
    };
    Ok(Reconstruction {
        convergence: resultat.convergence(),
        volume: resultat.x,
    })
}

/// Réglages du recalage coupe-coupe correspondant à `config`.
pub(crate) fn s2s_config(config: &ReconstructionConfig) -> S2sConfig {
    S2sConfig {
        update: config.s2s_update,
        seed: config.s2s_seed,
        block_parallel_gradient: config.s2s_block_parallel_gradient,
        sweeps: config.s2s_sweeps,
        coarse_sigma_pixels: config.s2s_coarse_sigma_pixels,
        coarse_sweeps: config.s2s_coarse_sweeps,
        coarse_levels: config.s2s_coarse_levels,
        block_levels: config.s2s_block_levels,
        block_sweeps: config.s2s_block_sweeps,
        block_search_mm: config.s2s_block_search_mm,
        temporal_weight: config.s2s_temporal_weight,
        temporal_robust_mm: config.s2s_temporal_robust_mm,
        temporal_robust_start_mm: config.s2s_temporal_robust_start_mm,
        temporal_info_exponent: config.s2s_temporal_info_exponent,
        intersection: crate::s2s::IntersectionConfig {
            highpass_sigma_mm: config.s2s_highpass_mm,
            anchor_stack: config.s2s_anchor_stack,
            ..Default::default()
        },
        ..Default::default()
    }
}
