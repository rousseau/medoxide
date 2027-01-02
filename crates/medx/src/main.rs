//! `medx` : point d'entrée CLI unique de medoxide.
//!
//! Chaque module (mask, recon, register, ...) devient une sous-commande,
//! sur le modèle `git <sous-commande>` / `cargo <sous-commande>`.
//! Sous-commandes : `fetalbet`, nommée d'après l'algorithme (Fetal-BET, extraction cérébrale en
//! IRM fœtale), `svr` (reconstruction coupe-vers-volume, en développement), et `ulf` (super-résolution IRM ultra-bas
//! champ, feature `ulf`, activée par défaut).

mod describe;

use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use medoxide_svr::briques::{self, Chaine, Epaisseur, Ordre, Plan, PLAN_PAR_DEFAUT};
use medoxide_svr::pipeline::{DeviceKind, Motion, ReconstructionConfig};
use medoxide_svr::poses_externes::{self, FormatPoses};

#[derive(Parser)]
#[command(
    name = "medx",
    version,
    about = "Boîte à outils medoxide pour l'imagerie médicale",
    arg_required_else_help = true
)]
struct Cli {
    /// Imprime sur la sortie standard la description JSON des commandes que guioxide peut lancer (schéma
    /// `oxide-describe/1`) et sort ; ne lit ni n'écrit rien d'autre
    #[arg(long)]
    describe: bool,
    #[command(subcommand)]
    command: Option<Command>,
}

/// Estimation du mouvement, telle qu'écrite sur la ligne de commande (`--motion`).
#[derive(Clone, Copy, ValueEnum)]
enum MotionArg {
    /// Coupe-coupe : sans volume intermédiaire, rapide
    S2s,
    /// Coupe-volume : coupes recalées contre un volume reconstruit, en boucle, lent
    S2v,
}

impl From<MotionArg> for Motion {
    fn from(m: MotionArg) -> Motion {
        match m {
            MotionArg::S2s => Motion::SliceToSlice,
            MotionArg::S2v => Motion::SliceToVolume,
        }
    }
}

/// Format des poses d'un autre outil (`--format` de `medx svr recon --poses-externes` et de `medx svr export-poses`).
#[derive(Clone, Copy, ValueEnum)]
enum FormatPosesArg {
    /// SVRTK : dossier de sortie de `mirtk reconstruct … -debug` (`transformationN.dof`, `sliceN.nii.gz`)
    Svrtk,
    /// NiftyMIC : dossier `motion_correction` (`<stack>.tfm`, `<stack>_slice<k>.tfm`)
    Niftymic,
    /// NeSVoR : dossier des coupes de sortie (`--output-slices`)
    Nesvor,
    /// medoxide : fichier de `medx svr recon --poses` (pile par son nom, ou par son rang dans `--input`)
    Tsv,
}

impl From<FormatPosesArg> for FormatPoses {
    fn from(f: FormatPosesArg) -> FormatPoses {
        match f {
            FormatPosesArg::Svrtk => FormatPoses::Svrtk,
            FormatPosesArg::Niftymic => FormatPoses::Niftymic,
            FormatPosesArg::Nesvor => FormatPoses::Nesvor,
            FormatPosesArg::Tsv => FormatPoses::Tsv,
        }
    }
}

/// Mise à jour des poses pendant un balayage coupe-coupe, telle qu'écrite sur la ligne de commande (`--s2s-update`).
#[derive(Clone, Copy, ValueEnum)]
enum UpdateArg {
    /// Coupes recalées l'une après l'autre, chacune voit les poses déjà mises à jour (séquentiel)
    GaussSeidel,
    /// Toutes les coupes d'un balayage recalées contre les poses du balayage précédent, en parallèle
    Jacobi,
}

impl From<UpdateArg> for medoxide_svr::s2s::S2sUpdate {
    fn from(u: UpdateArg) -> Self {
        match u {
            UpdateArg::GaussSeidel => Self::GaussSeidel,
            UpdateArg::Jacobi => Self::Jacobi,
        }
    }
}

/// Consensus de graines du coupe-coupe, tel qu'écrit sur la ligne de commande (`--s2s-consensus`).
#[derive(Clone, Copy, ValueEnum)]
enum ConsensusArg {
    /// Un seul lancement
    None,
    /// Médiane, coupe par coupe, des poses de plusieurs lancements à graines différentes
    Median,
    /// Poses du lancement le plus central, sans fusion (témoin)
    Best,
}

impl From<ConsensusArg> for medoxide_svr::consensus::S2sConsensus {
    fn from(c: ConsensusArg) -> Self {
        match c {
            ConsensusArg::None => Self::None,
            ConsensusArg::Median => Self::Median,
            ConsensusArg::Best => Self::Best,
        }
    }
}

/// Départ de la boucle coupe-volume, tel qu'écrit sur la ligne de commande (`--s2v-init`).
#[derive(Clone, Copy, ValueEnum)]
enum S2vInitArg {
    /// Poses de l'en-tête
    Header,
    /// Alignement par stack entier, sans recalage par coupe
    Stacks,
    /// Alignement par stack entier sur des stacks corrigés du champ de biais
    StacksBias,
}

impl From<medoxide_svr::pipeline::S2vInit> for S2vInitArg {
    fn from(i: medoxide_svr::pipeline::S2vInit) -> Self {
        match i {
            medoxide_svr::pipeline::S2vInit::Header => Self::Header,
            medoxide_svr::pipeline::S2vInit::Stacks => Self::Stacks,
            medoxide_svr::pipeline::S2vInit::StacksBias => Self::StacksBias,
        }
    }
}

impl From<S2vInitArg> for medoxide_svr::pipeline::S2vInit {
    fn from(i: S2vInitArg) -> Self {
        match i {
            S2vInitArg::Header => Self::Header,
            S2vInitArg::Stacks => Self::Stacks,
            S2vInitArg::StacksBias => Self::StacksBias,
        }
    }
}

/// Mesure de similarité du recalage coupe-volume, telle qu'écrite sur la ligne de commande (`--s2v-similarity`).
#[derive(Clone, Copy, ValueEnum)]
enum S2vSimilarityArg {
    /// Corrélation normalisée globale des intensités
    Ncc,
    /// Corrélation des images normalisées localement (moyenne et variance locales)
    Lncc,
}

impl From<medoxide_svr::diff::Similarity> for S2vSimilarityArg {
    fn from(i: medoxide_svr::diff::Similarity) -> Self {
        match i {
            medoxide_svr::diff::Similarity::Ncc => Self::Ncc,
            medoxide_svr::diff::Similarity::Lncc => Self::Lncc,
        }
    }
}

impl From<S2vSimilarityArg> for medoxide_svr::diff::Similarity {
    fn from(i: S2vSimilarityArg) -> Self {
        match i {
            S2vSimilarityArg::Ncc => Self::Ncc,
            S2vSimilarityArg::Lncc => Self::Lncc,
        }
    }
}

/// Ordre d'acquisition des coupes pour l'a priori temporel, tel qu'écrit sur la ligne de commande (`--slice-timing`).
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SliceTimingArg {
    /// Les voisines temporelles d'une coupe sont ses voisines d'indice (acquisition séquentielle supposée)
    Index,
    /// Ordre lu dans le `SliceTiming` du JSON voisin de chaque stack, quand il y en a un (sinon : indices)
    Auto,
}

/// Épaisseur de coupe de la PSF, telle qu'écrite sur la ligne de commande (`--slice-thickness`).
#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum SliceThicknessArg {
    /// L'espacement entre coupes (`pixdim[3]`) : coupes jointives supposées
    Spacing,
    /// `SliceThickness` du JSON voisin de chaque stack, quand il y en a un (sinon : l'espacement)
    Auto,
}

/// Modèle de mouvement vrai de `medx svr simulate` (`--motion`).
#[derive(Clone, Copy, ValueEnum)]
enum MouvementSimule {
    /// Aucun mouvement : les piles sont à leur pose d'en-tête
    None,
    /// Une pose tirée au hasard, indépendamment, pour chaque coupe
    Independent,
    /// Marche autorégressive le long de chaque pile (coupes voisines dans le temps : poses proches)
    Smooth,
    /// Marche lisse avec des sauts (probabilité 0,08 par coupe)
    Jumps,
    /// Un seul décalage rigide par pile
    PerStack,
}

/// Moteur des valeurs sans bruit de `medx svr simulate` (`--forward-model`).
#[derive(Clone, Copy, ValueEnum)]
enum MoteurSimule {
    /// B-spline cubique, profil de coupe et noyau dans le plan en sinc fenêtré : indépendant de la reconstruction
    Independent,
    /// Modèle direct de la reconstruction (PSF gaussienne, trilinéaire) : pour mesurer le « crime inverse »
    Reconstruction,
}

/// Réglages du simulateur d'après les arguments de `medx svr simulate`.
#[allow(clippy::too_many_arguments)]
fn config_simulation(
    motion: MouvementSimule,
    amplitude: f64,
    interleaved: bool,
    noise_pct: f64,
    bias_pct: f64,
    slice_scale_pct: f64,
    seed: u64,
    forward_model: MoteurSimule,
    slice_profile_factor: f64,
    inplane_blur_mm: f64,
    no_recenter: bool,
) -> medoxide_svr::simulation::ConfigSimulation {
    use medoxide_svr::simulation::{ConfigSimulation, Moteur};
    ConfigSimulation {
        mouvement: match motion {
            MouvementSimule::None => "aucun",
            MouvementSimule::Independent => "independante",
            MouvementSimule::Smooth => "lisse",
            MouvementSimule::Jumps => "sauts",
            MouvementSimule::PerStack => "stack",
        }
        .into(),
        amplitude,
        entrelace: interleaved,
        bruit_pct: noise_pct,
        biais_pct: bias_pct,
        echelle_coupe_pct: slice_scale_pct,
        graine: seed,
        moteur: match forward_model {
            MoteurSimule::Independent => Moteur::Independant,
            MoteurSimule::Reconstruction => Moteur::ModeleDirect,
        },
        facteur_profil: slice_profile_factor,
        flou_plan_mm: inplane_blur_mm,
        recentrer: !no_recenter,
    }
}

/// Coût des termes B0 de l'étape 1 de `medx ulf` (`--cout`).
#[cfg(feature = "ulf")]
#[derive(Clone, Copy, ValueEnum)]
enum CoutArg {
    /// Corrélation croisée normalisée locale (même contraste)
    Lncc,
    /// Information mutuelle locale (contrastes différents)
    Im,
}

/// Où se font les calculs, tel qu'écrit sur la ligne de commande (`--device`).
#[derive(Clone, Copy, ValueEnum)]
enum DeviceArg {
    /// GPU (wgpu : Metal sur Mac, Vulkan sous Linux)
    Wgpu,
    /// CPU de la machine (backend flex, déterministe)
    Cpu,
    /// GPU NVIDIA par CUDA (medx compilé avec `--features cuda`)
    Cuda,
}

impl DeviceArg {
    /// Refuse `--device cuda` quand medx est compilé sans CUDA, avec un message qui dit comment l'obtenir.
    fn verifie(self) -> Result<DeviceArg, String> {
        if matches!(self, DeviceArg::Cuda) && !cfg!(feature = "cuda") {
            return Err(
                "--device cuda : medx est compilé sans CUDA (cargo build --release --features cuda)".to_string(),
            );
        }
        Ok(self)
    }
}

impl From<DeviceArg> for medoxide_bounti::segmentation::Calcul {
    fn from(d: DeviceArg) -> Self {
        match d {
            DeviceArg::Wgpu => Self::Gpu,
            DeviceArg::Cpu => Self::Cpu,
            DeviceArg::Cuda => Self::Cuda,
        }
    }
}

impl From<DeviceArg> for DeviceKind {
    fn from(d: DeviceArg) -> DeviceKind {
        match d {
            DeviceArg::Wgpu => DeviceKind::Wgpu,
            DeviceArg::Cpu => DeviceKind::Cpu,
            DeviceArg::Cuda => DeviceKind::Cuda,
        }
    }
}

/// Machine de `medx siam` : ce que PyTorch connaît, sans rapport avec les backends de Burn ([`DeviceArg`]).
#[derive(Clone, Copy, ValueEnum)]
enum SiamDeviceArg {
    /// CUDA si un GPU NVIDIA a au moins 12 Go libres, sinon Metal, sinon le CPU
    Auto,
    /// GPU NVIDIA (12 Go libres au moins)
    Cuda,
    /// GPU Apple (Metal)
    Mps,
    /// CPU (long)
    Cpu,
}

impl From<SiamDeviceArg> for medoxide_siam::Appareil {
    fn from(d: SiamDeviceArg) -> Self {
        match d {
            SiamDeviceArg::Auto => Self::Auto,
            SiamDeviceArg::Cuda => Self::Cuda,
            SiamDeviceArg::Mps => Self::Mps,
            SiamDeviceArg::Cpu => Self::Cpu,
        }
    }
}

/// Options de `medx svr recon` qui règlent la chaîne : `--briques` les exclut toutes (une seule source par réglage).
const OPTIONS_DE_REGLAGE: [&str; 36] = [
    "motion",
    "resolution_mm",
    "alpha",
    "min_stack_coverage",
    "edge_kappa",
    "s2s_sweeps",
    "s2s_update",
    "s2s_consensus",
    "s2s_consensus_runs",
    "s2s_block_parallel_gradient",
    "s2s_coarse_sigma",
    "s2s_coarse_sweeps",
    "s2s_coarse_levels",
    "s2s_highpass_mm",
    "stack_rotation_search",
    "s2s_block_levels",
    "s2s_block_sweeps",
    "s2s_block_search_mm",
    "s2s_bias_rounds",
    "s2s_bias_min_reduction",
    "s2s_temporal_weight",
    "s2s_temporal_robust_mm",
    "s2s_temporal_robust_start_mm",
    "s2s_temporal_info_exponent",
    "slice_timing",
    "slice_thickness",
    "s2v_init",
    "s2v_temporal_weight",
    "s2v_similarity",
    "robust_rounds",
    "robust_threshold",
    "slice_scale_rounds",
    "s2v_refine_cycles",
    "s2v_refine_resolution_mm",
    "s2s_exclude_fraction",
    "s2v_cycles",
];

// `Recon` porte beaucoup d'options et `Info` très peu : l'énumération est construite une seule fois par appel du programme, boxer une variante n'apporterait rien.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum SvrAction {
    /// Reconstruit un volume 3D à partir de stacks 2D (IRM fœtale) : estime le mouvement de chaque coupe, puis reconstruit
    // le format des poses externes vient de `--format` ou du plan, jamais des deux
    #[command(group(clap::ArgGroup::new("source_du_format").args(["format", "briques"])))]
    Recon {
        /// Deux stacks NIfTI au moins (`.nii` ou `.nii.gz`), de plans différents. Avec --bids : restreint la liste des
        /// stacks (par défaut, tous les `*_T2w.nii.gz` de la session)
        #[arg(long, num_args = 2.., required_unless_present = "bids")]
        input: Vec<PathBuf>,
        /// Masques cérébraux (par exemple produits par `medx fetalbet`), un par stack et dans le même ordre. Hors BIDS
        #[arg(long, num_args = 2.., required_unless_present = "bids", conflicts_with = "bids")]
        mask: Vec<PathBuf>,
        /// Volume NIfTI reconstruit (compressé si le nom finit par `.gz`). Hors BIDS
        #[arg(long, required_unless_present = "bids", conflicts_with = "bids")]
        output: Option<PathBuf>,
        /// Écrit aussi un indicateur de qualité par coupe (texte : stack, coupe, recalée, score avant, score après, nombre de recalages, correction) : le score est la concordance aux intersections avec `s2s`. Hors BIDS
        #[arg(long, conflicts_with = "bids")]
        quality: Option<PathBuf>,
        /// Écrit aussi le mouvement estimé de chaque coupe (texte : stack, coupe, matrice 4 x 4 en ordre colonne). Hors BIDS
        #[arg(long, conflicts_with = "bids")]
        poses: Option<PathBuf>,
        /// Poses par coupe d'un autre outil (SVRTK, NiftyMIC, NeSVoR) ou d'un fichier `--poses`, **figées** : aucune
        /// estimation du mouvement ; poses recalées rigidement sur l'en-tête (Kabsch), coupes absentes exclues, puis
        /// champ de biais, reconstruction et échelle par coupe aux réglages donnés. Avec `--poses`, écrit les poses
        /// calées des coupes présentes. Hors BIDS ; demande `--format`, ou `--briques` avec un plan qui dit le format
        #[arg(long, requires = "source_du_format", conflicts_with_all = ["bids", "quality", "motion"])]
        poses_externes: Option<PathBuf>,
        /// Format de `--poses-externes`
        #[arg(long, value_enum, requires = "poses_externes")]
        format: Option<FormatPosesArg>,
        /// Plan TOML qui nomme la variante de chaque brique de la chaîne (masque, intensité, départ, mouvement, rejet, modèle
        /// direct, représentation, grille, boucle) ; `medx svr briques` en écrit un, commenté. Exclut toutes les options de
        /// réglage : restent les entrées, les sorties, `--device`, `--s2s-seed` et `--s2s-anchor-stack`. Un fichier voisin
        /// (`.json`) écrit par un passage précédent avec --briques convient aussi. Le plan complet est écrit dans le fichier
        /// voisin du volume (clé `Bricks`), hors BIDS aussi
        #[arg(long, conflicts_with_all = OPTIONS_DE_REGLAGE)]
        briques: Option<PathBuf>,
        /// Racine d'un jeu de données BIDS : lit les stacks de `sub-X/ses-Y/anat/` et leurs masques dans
        /// `<étude>/derivatives/medx-fetalbet/`, écrit dans `<étude>/derivatives/medx-svr/sub-X/ses-Y/anat/` (volume
        /// `_desc-svr_T2w.nii.gz` et son `.json`, `_desc-svr_motion.tsv`, `_desc-svr_slicequality.tsv`) ; `<étude>` est le
        /// parent de la racine si elle s'appelle `sourcedata`, sinon la racine elle-même
        #[arg(long, requires = "participant")]
        bids: Option<PathBuf>,
        /// Identifiant du participant, sans préfixe `sub-` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        participant: Option<String>,
        /// Identifiant de la session, sans préfixe `ses-` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        session: Option<String>,
        /// Dossier racine de l'étude à la place de la racine BIDS ou de son parent : les dérivées sont lues et écrites
        /// dans `<dossier>/derivatives/` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        output_dir: Option<PathBuf>,
        /// Estimation du mouvement
        #[arg(long, value_enum, default_value_t = MotionArg::S2s)]
        motion: MotionArg,
        /// Où se font les calculs. Par défaut : le CPU de la machine, choix fait par algorithme (le GPU est aujourd'hui plus lent)
        #[arg(long, value_enum)]
        device: Option<DeviceArg>,
        /// Côté des voxels du volume reconstruit, en mm
        #[arg(long, default_value_t = ReconstructionConfig::default().resolution_mm)]
        resolution_mm: f64,
        /// Poids de la régularisation (lissage)
        #[arg(long, default_value_t = ReconstructionConfig::default().alpha)]
        alpha: f64,
        /// Nombre minimal de stacks qui doivent atteindre un voxel pour qu'il soit reconstruit (1 : tous les voxels touchés ; 2 : supprime les « languettes » vues par un seul stack)
        #[arg(long, default_value_t = ReconstructionConfig::default().min_stack_coverage)]
        min_stack_coverage: usize,
        /// Reconstruction préservant les contours (Huber) : seuil relatif κ (0 : lissage de Tikhonov seul) ; un contour est une différence entre voxels voisins supérieure à κ fois la différence médiane
        #[arg(long, default_value_t = ReconstructionConfig::default().edge_kappa)]
        edge_kappa: f64,
        /// Avec `--motion s2s` : nombre de balayages de toutes les coupes
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_sweeps)]
        s2s_sweeps: usize,
        /// Avec `--motion s2s` : mise à jour des poses pendant un balayage (expérimental)
        #[arg(long, value_enum, default_value_t = UpdateArg::GaussSeidel)]
        s2s_update: UpdateArg,
        /// Avec `--motion s2s` : graine de l'ordre aléatoire des coupes (sans effet avec `--s2s-update jacobi`)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_seed)]
        s2s_seed: u64,
        /// Avec `--motion s2s` : consensus de graines (expérimental) : plusieurs lancements du coupe-coupe à graines `--s2s-seed`, `--s2s-seed` + 1…, en parallèle, fusionnés coupe par coupe
        #[arg(long, value_enum, default_value_t = ConsensusArg::None)]
        s2s_consensus: ConsensusArg,
        /// Avec `--s2s-consensus` : nombre de lancements (défaut 3 ; au moins 2, au moins 3 pour `median`)
        #[arg(long)]
        s2s_consensus_runs: Option<usize>,
        /// Avec `--motion s2s` : alignement par blocs, gradient calculé coupe par coupe en parallèle (expérimental)
        #[arg(long)]
        s2s_block_parallel_gradient: bool,
        /// Avec `--motion s2s` : écart type (en pixels) du flou des coupes pour des balayages préliminaires du gros vers le fin, qui élargissent la portée de capture (0 : aucun)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_coarse_sigma_pixels)]
        s2s_coarse_sigma: f64,
        /// Avec `--s2s-coarse-sigma` : nombre de balayages sur les coupes floutées
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_coarse_sweeps)]
        s2s_coarse_sweeps: usize,
        /// Avec `--motion s2s` : passe-haut des profils d'intensité (écart type en mm du lissage soustrait) pour ignorer le champ de biais et le gain entre stacks (0 : aucun)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_highpass_mm)]
        s2s_highpass_mm: f64,
        /// Avec `--motion s2s` : alignement par blocs avant les coupes (niveaux hiérarchiques : le stack entier, puis 2, 4… blocs de coupes consécutives par stack ; 0 : aucun)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_block_levels)]
        s2s_block_levels: usize,
        /// Avant tout recalage, mesure la rotation entre piles sur toutes les orientations et corrige leur départ si la tête a nettement tourné de plus de 25° entre deux piles ; les piles qui s'accordent bougent ensemble, et une pile impossible à orienter est signalée ; sans effet sinon (expérimental)
        #[arg(long)]
        stack_rotation_search: bool,
        /// Avec `--s2s-block-levels` : balayages par niveau
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_block_sweeps)]
        s2s_block_sweeps: usize,
        /// Avec `--s2s-block-levels` : demi-étendue en mm de la recherche exhaustive de chaque bloc (0 : aucune recherche)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_block_search_mm)]
        s2s_block_search_mm: f64,
        /// Avec `--motion s2s` : alternances « estimer le champ de biais de chaque stack, corriger, recaler » (0 : aucune correction de biais)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_bias_rounds)]
        s2s_bias_rounds: usize,
        /// Avec `--motion s2s` : poids λ (1/mm²) de la régularisation temporelle : pénalité sur l'écart entre le mouvement d'une coupe et celui de ses voisines directes du stack (0 : aucune)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_temporal_weight)]
        s2s_temporal_weight: f64,
        /// Avec `--motion s2s` : échelle c (mm) de la pénalité robuste de la régularisation temporelle (0 : quadratique)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_temporal_robust_mm)]
        s2s_temporal_robust_mm: f64,
        /// Avec `--motion s2s` : échelle robuste de départ (mm) ; > 0 : l'échelle décroît de cette valeur à `--s2s-temporal-robust-mm` au fil des balayages (0 : constante)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_temporal_robust_start_mm)]
        s2s_temporal_robust_start_mm: f64,
        /// Avec `--motion s2s` : exposant de la pondération du poids temporel par l'information de la coupe (0 : poids constant)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_temporal_info_exponent)]
        s2s_temporal_info_exponent: f64,
        /// Avec `--motion s2s` : stack d'ancrage (rang dans la liste `--input`, à partir de 0) : seules les paires de coupes qui l'impliquent servent à estimer le mouvement, les autres paires restent disponibles pour mesurer la cohérence des poses ; option d'évaluation (moins d'information), non recommandée en usage normal
        #[arg(long)]
        s2s_anchor_stack: Option<usize>,
        /// Voisines temporelles de l'a priori temporel (coupe-coupe et coupe-volume) : par indice, ou d'après l'ordre d'acquisition (`SliceTiming`) du JSON voisin de chaque stack
        #[arg(long, value_enum, default_value_t = SliceTimingArg::Index)]
        slice_timing: SliceTimingArg,
        /// Épaisseur de coupe utilisée par la PSF hors plan : l'espacement, ou `SliceThickness` du JSON voisin de chaque stack (acquisitions avec un écart entre coupes)
        #[arg(long, value_enum, default_value_t = SliceThicknessArg::Spacing)]
        slice_thickness: SliceThicknessArg,
        /// Avec `--motion s2v` : départ de la boucle (poses de l'en-tête, ou alignement par stack entier, avec ou sans correction de biais des stacks)
        #[arg(long, value_enum, default_value_t = ReconstructionConfig::default().s2v_init.into())]
        s2v_init: S2vInitArg,
        /// Avec `--motion s2v` : poids λ (1/mm²) de l'a priori temporel du recalage de chaque coupe (0 : aucun)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2v_temporal_weight)]
        s2v_temporal_weight: f64,
        /// Avec `--motion s2v` : mesure de similarité du recalage de chaque coupe (`lncc` : images normalisées localement, option mesurée en F3.1)
        #[arg(long, value_enum, default_value_t = ReconstructionConfig::default().s2v_similarity.into())]
        s2v_similarity: S2vSimilarityArg,
        /// Rejet robuste après la reconstruction : tours « écarter les pixels et coupes incohérents avec le volume, reconstruire » (0 : aucun)
        #[arg(long, default_value_t = ReconstructionConfig::default().robust_rounds)]
        robust_rounds: usize,
        /// Avec `--robust-rounds` : un pixel est écarté au-delà de ce nombre d'écarts types robustes du résidu
        #[arg(long, default_value_t = ReconstructionConfig::default().robust_threshold)]
        robust_threshold: f64,
        /// Échelle d'intensité par coupe après la reconstruction : tours « estimer le facteur de chaque coupe contre le volume, diviser, reconstruire » (0 : aucun)
        #[arg(long, default_value_t = ReconstructionConfig::default().slice_scale_rounds)]
        slice_scale_rounds: usize,
        /// Avec `--motion s2s` : cycles coupe-volume de raffinement après le coupe-coupe (0 : aucun)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2v_refine_cycles)]
        s2v_refine_cycles: usize,
        /// Avec `--motion s2s` : fraction des coupes recalées de plus faible concordance écartées de la reconstruction (0 : aucune)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_exclude_fraction)]
        s2s_exclude_fraction: f64,
        /// Avec `--s2v-refine-cycles` : résolution (mm) de la reconstruction des cycles de raffinement
        #[arg(long, default_value_t = ReconstructionConfig::default().s2v_refine_resolution_mm)]
        s2v_refine_resolution_mm: f64,
        /// Avec `--s2s-bias-rounds` : réduction relative minimale de l'incohérence d'intensité entre stacks pour appliquer la correction estimée (0 : toujours)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_bias_min_reduction)]
        s2s_bias_min_reduction: f64,
        /// Avec `--s2s-coarse-sigma` : nombre de niveaux grossiers (le flou est divisé par 2 à chaque niveau)
        #[arg(long, default_value_t = ReconstructionConfig::default().s2s_coarse_levels)]
        s2s_coarse_levels: usize,
        /// Avec `--motion s2v` : nombre de cycles « recaler puis reconstruire »
        #[arg(long, default_value_t = ReconstructionConfig::default().s2v_cycles)]
        s2v_cycles: usize,
    },
    /// Écrit sur la sortie standard le plan de briques par défaut, commenté, avec les autres variantes possibles : point de
    /// départ de `medx svr recon --briques`
    Briques,
    /// Contrôle qualité des acquisitions avant reconstruction : pixels de masque, signal, partenaires, concordance aux poses d'en-tête, par coupe
    Qc {
        /// Deux stacks NIfTI au moins. Avec --bids : restreint la liste des stacks (par défaut, tous les `*_T2w.nii.gz` de la session)
        #[arg(long, num_args = 2.., required_unless_present = "bids")]
        input: Vec<PathBuf>,
        /// Masques cérébraux, un par stack et dans le même ordre. Hors BIDS
        #[arg(long, num_args = 2.., required_unless_present = "bids", conflicts_with = "bids")]
        mask: Vec<PathBuf>,
        /// Fichier TSV de sortie (son fichier voisin `.json` est écrit à côté). Hors BIDS
        #[arg(long, required_unless_present = "bids", conflicts_with = "bids")]
        output: Option<PathBuf>,
        /// Racine d'un jeu de données BIDS : lit les stacks et leurs masques comme `medx svr recon --bids` et écrit
        /// `<étude>/derivatives/medx-svr/sub-X/ses-Y/anat/sub-X_ses-Y_desc-acq_slicequality.tsv`
        #[arg(long, requires = "participant")]
        bids: Option<PathBuf>,
        /// Identifiant du participant, sans préfixe `sub-` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        participant: Option<String>,
        /// Identifiant de la session, sans préfixe `ses-` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        session: Option<String>,
        /// Dossier racine de l'étude à la place de la racine BIDS ou de son parent (avec --bids)
        #[arg(long, conflicts_with = "output")]
        output_dir: Option<PathBuf>,
    },
    /// Affiche la géométrie de stacks NIfTI : dimensions, espacement, normale des coupes, boîte dans le monde
    Info {
        /// Un ou plusieurs stacks NIfTI (`.nii` ou `.nii.gz`)
        #[arg(long, num_args = 1.., required = true)]
        input: Vec<PathBuf>,
        /// Masques cérébraux, un par stack et dans le même ordre : permettent de repérer les stacks qui
        /// ne partagent pas un repère (groupes) d'après les barycentres des masques
        #[arg(long, num_args = 1..)]
        mask: Vec<PathBuf>,
        /// Écart maximal entre barycentres de masques, en mm, pour que deux stacks soient dans le même groupe
        #[arg(long, default_value_t = medoxide_svr::DEFAULT_GROUP_GAP_MM)]
        group_gap_mm: f64,
    },
    /// Mesure en quelques secondes la rotation de la tête entre piles, sans reconstruction : une ligne par pile (rotation et déplacement par rapport à la première pile, NCC, décision de `medx svr recon --stack-rotation-search`)
    AlignStacks {
        /// Deux stacks NIfTI au moins
        #[arg(long, num_args = 2.., required = true)]
        input: Vec<PathBuf>,
        /// Masques cérébraux, un par stack et dans le même ordre
        #[arg(long, num_args = 2.., required = true)]
        mask: Vec<PathBuf>,
        /// Écrit aussi les poses de départ (format de `medx svr recon --poses`)
        #[arg(long)]
        poses: Option<PathBuf>,
    },
    /// Écrit des poses (fichier de `medx svr recon --poses`) au format d'entrée d'un autre outil, pour qu'il reconstruise à
    /// ces poses figées (matrice croisée de F5.2.1) : SVRTK (`-transformations`), NiftyMIC (`--dir-input-mc`), NeSVoR
    /// (`--input-slices`)
    ExportPoses {
        /// Les stacks des poses, dans le même ordre (deux au moins)
        #[arg(long, num_args = 2.., required = true)]
        input: Vec<PathBuf>,
        /// Masques cérébraux, un par stack et dans le même ordre
        #[arg(long, num_args = 2.., required = true)]
        mask: Vec<PathBuf>,
        /// Poses au format de `medx svr recon --poses`
        #[arg(long)]
        poses: PathBuf,
        /// Format de sortie (svrtk, niftymic ou nesvor)
        #[arg(long, value_enum)]
        format: FormatPosesArg,
        /// Dossier de sortie (créé s'il manque)
        #[arg(long)]
        output_dir: PathBuf,
        /// Avec `--format svrtk` : dossier `-debug` d'un passage de SVRTK sur les mêmes stacks et le même masque, qui fixe
        /// la numérotation des coupes de SVRTK
        #[arg(long)]
        svrtk_reference: Option<PathBuf>,
    },
    /// Simule des piles 2D depuis un volume source (banc de vérité terrain) : mouvement vrai, biais, échelle de coupe et bruit de Rice connus ; écrit les piles, leurs masques et les poses vraies
    Simulate {
        /// Volume source NIfTI (reconstruction de haute qualité), dont le contenu est la vérité
        #[arg(long)]
        source: PathBuf,
        /// Masque du cerveau de la source : sert à centrer les piles et à vérifier qu'elles le couvrent (sinon, voxels de plus de 3 % du maximum)
        #[arg(long)]
        source_mask: Option<PathBuf>,
        /// Piles gabarits (NIfTI, par exemple trois piles réelles) : seuls leur en-tête et leurs dimensions servent (orientation, pas, épaisseur, nombre de coupes)
        #[arg(long, num_args = 1.., required = true)]
        template: Vec<PathBuf>,
        /// Dossier de sortie (créé si besoin)
        #[arg(long)]
        output_dir: PathBuf,
        /// Préfixe des fichiers écrits
        #[arg(long, default_value = "sim")]
        name: String,
        /// Modèle de mouvement vrai
        #[arg(long, value_enum, default_value = "none")]
        motion: MouvementSimule,
        /// Amplitude du mouvement, en degrés et en mm (tirages bornés par ± amplitude)
        #[arg(long, default_value_t = 3.0)]
        amplitude: f64,
        /// Acquisition entrelacée (coupes paires puis impaires) ; écrit aussi un `SliceTiming` par pile
        #[arg(long)]
        interleaved: bool,
        /// Écart type du bruit de Rice, en % de l'intensité moyenne du tissu
        #[arg(long, default_value_t = 0.0)]
        noise_pct: f64,
        /// Amplitude du biais multiplicatif lisse, en %
        #[arg(long, default_value_t = 0.0)]
        bias_pct: f64,
        /// Écart type, en %, du logarithme du facteur d'échelle de chaque coupe
        #[arg(long, default_value_t = 0.0)]
        slice_scale_pct: f64,
        /// Graine de tout le tirage (poses, bruit, biais, échelles)
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Moteur des valeurs sans bruit
        #[arg(long, value_enum, default_value = "independent")]
        forward_model: MoteurSimule,
        /// Facteur appliqué à la largeur à mi-hauteur du profil de coupe (1 : l'épaisseur nominale ; calibrage sur des piles réelles)
        #[arg(long, default_value_t = 1.0)]
        slice_profile_factor: f64,
        /// Écart type, en mm, d'un flou gaussien isotrope ajouté dans le plan de la coupe (0 : aucun ; compensation calibrée sur des piles réelles ; moteur independent seulement)
        #[arg(long, default_value_t = 0.0)]
        inplane_blur_mm: f64,
        /// Garde les piles gabarits à leur position au lieu de les recentrer sur le cerveau de la source (comparaison à des piles réelles au même emplacement)
        #[arg(long)]
        no_recenter: bool,
    },
}

// Même raison que pour `SvrAction` : l'énumération est construite une seule fois par appel du programme.
#[allow(clippy::large_enum_variant)]
#[derive(Subcommand)]
enum Command {
    /// Segmentation du cerveau fœtal en 19 tissus (portage de BOUNTI) d'une reconstruction 3D T2
    Bounti {
        /// Reconstruction 3D (NIfTI). Avec --bids : par défaut, le volume écrit par `medx svr recon --bids`
        /// (`<étude>/derivatives/medx-svr/sub-X/ses-Y/anat/sub-X_ses-Y_desc-svr_T2w.nii.gz`)
        #[arg(long, required_unless_present = "bids")]
        input: Option<PathBuf>,
        /// Étiquettes de sortie (NIfTI) ; la table `.tsv` est écrite à côté. Hors BIDS
        #[arg(long, conflicts_with = "bids", required_unless_present = "bids")]
        output: Option<PathBuf>,
        /// Masque du cerveau (NIfTI), en plus des étiquettes. Hors BIDS
        #[arg(long, conflicts_with = "bids")]
        brain_mask: Option<PathBuf>,
        /// Racine d'un jeu de données BIDS : écrit dans `<étude>/derivatives/medx-bounti/sub-X/ses-Y/anat/`
        /// (`_desc-bounti_dseg.nii.gz`, `_dseg.tsv`, `_desc-bounti_mask.nii.gz`) ; `<étude>` est le parent de la racine
        /// si elle s'appelle `sourcedata`, sinon la racine elle-même
        #[arg(long, requires = "participant")]
        bids: Option<PathBuf>,
        /// Identifiant du participant, sans préfixe `sub-` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        participant: Option<String>,
        /// Identifiant de la session, sans préfixe `ses-` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        session: Option<String>,
        /// Dossier racine de l'étude à la place de la racine BIDS ou de son parent : les dérivées vont dans
        /// `<dossier>/derivatives/` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        output_dir: Option<PathBuf>,
        /// Dossier des poids convertis. Priorité : cette option, puis la variable d'environnement
        /// MEDOXIDE_BOUNTI_WEIGHTS, puis le cache (~/.cache/medoxide/bounti), où ils sont téléchargés au premier usage depuis
        /// https://huggingface.co/rousseau/medoxide-bounti (GPL v3), vérifiés par SHA-256 et mis à jour automatiquement
        #[arg(long)]
        weights: Option<PathBuf>,
        /// Par défaut, la machine la plus rapide disponible : CUDA si medx est compilé avec et qu'un GPU NVIDIA est là, sinon
        /// le GPU sous macOS (Metal), sinon le CPU (sous Linux, Vulkan refuse les tampons de 2 Go dont les réseaux ont besoin à 256³)
        #[arg(long, value_enum)]
        device: Option<DeviceArg>,
    },
    /// Segmentation du cerveau fœtal en 43 étiquettes (portage de Multi-BOUNTI) d'une reconstruction 3D T2 à 0,5 mm
    Multibounti {
        /// Reconstruction 3D à 0,5 mm (NIfTI)
        #[arg(long)]
        input: PathBuf,
        /// Étiquettes de sortie (NIfTI)
        #[arg(long)]
        output: PathBuf,
        /// Dossier des poids convertis (`bet/`, `lr/`, `multi/`, `gabarit/` : voir docs/MULTIBOUNTI.md ; licence GPL v3, non inclus dans le
        /// dépôt). Par défaut, ils sont téléchargés au premier usage dans le cache (~/.cache/medoxide/multibounti) depuis
        /// https://huggingface.co/rousseau/medoxide-multibounti, vérifiés par SHA-256 et mis à jour automatiquement
        #[arg(long, env = "MEDOXIDE_MULTIBOUNTI_WEIGHTS")]
        weights: Option<PathBuf>,
        /// Par défaut, la machine la plus rapide disponible : CUDA si medx est compilé avec et qu'un GPU NVIDIA est là, sinon
        /// le GPU sous macOS (Metal), sinon le CPU (sous Linux, Vulkan refuse les tampons de 2 Go dont les réseaux ont besoin à 256³)
        #[arg(long, value_enum)]
        device: Option<DeviceArg>,
    },
    /// Segmentation de la tête en huit tissus et masque du cerveau, tout contraste, par SIAM v0.4 (moteur externe : demande
    /// `uv`, ou Python 3.12 ou 3.13, et environ 11 Go de disque au premier usage dans ~/.cache/medoxide/siam)
    Siam {
        /// Image 3D (NIfTI), de contraste quelconque. Hors BIDS
        #[arg(long, conflicts_with = "bids", required_unless_present = "bids")]
        input: Option<PathBuf>,
        /// Étiquettes de sortie (NIfTI) ; la table `.tsv` et les réglages `.json` sont écrits à côté. Hors BIDS
        #[arg(long, conflicts_with = "bids", required_unless_present = "bids")]
        output: Option<PathBuf>,
        /// Masque du cerveau (NIfTI), en plus des étiquettes. Hors BIDS
        #[arg(long, conflicts_with = "bids")]
        brain_mask: Option<PathBuf>,
        /// Racine d'un jeu de données BIDS : segmente tous les `*_T2w.nii.gz` de `sub-X/ses-Y/anat/`, écrit dans
        /// `<étude>/derivatives/medx-siam/sub-X/ses-Y/anat/` (`_desc-siam_dseg.nii.gz`, `_dseg.tsv`, `_dseg.json`,
        /// `_desc-siam_mask.nii.gz`) ; `<étude>` est le parent de la racine si elle s'appelle `sourcedata`, sinon la racine elle-même
        #[arg(long, requires = "participant")]
        bids: Option<PathBuf>,
        /// Identifiant du participant, sans préfixe `sub-` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        participant: Option<String>,
        /// Identifiant de la session, sans préfixe `ses-` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        session: Option<String>,
        /// Dossier racine de l'étude à la place de la racine BIDS ou de son parent : les dérivées vont dans
        /// `<dossier>/derivatives/` (avec --bids)
        #[arg(long, conflicts_with = "output")]
        output_dir: Option<PathBuf>,
        /// Premier étage seul, à 1 mm, au lieu de la cascade 1 mm puis 0,5 mm : plus rapide, moins fin
        #[arg(long)]
        lowres: bool,
        /// Régions à segmenter en plus des tissus, chacune par un modèle téléchargé à part : `none`, `all`, ou des noms séparés
        /// par des virgules (CSF, GM_AssN, GM_allen, WM, Cereb, deep_nuclei, Thal, Head, Skull, Lesion)
        #[arg(long, default_value = "none")]
        regions: String,
        /// Nombre de réseaux moyennés par modèle, de 1 (plus rapide) à 5 ; 0 : tous
        #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=5))]
        folds: u8,
        /// Facteur appliqué à la taille des voxels déclarée au réseau, pour les têtes plus petites que celles de l'entraînement
        /// (environ 1,4 pour un nouveau-né) ; 0 : aucun ; -1 : ramène les voxels à la résolution du modèle
        #[arg(long, default_value_t = 0.0, allow_negative_numbers = true)]
        zoom: f64,
        /// Écrit aussi les probabilités de chaque tissu (`_probseg.nii.gz`, NIfTI vectoriel à 5 axes, plusieurs centaines de Mo)
        #[arg(long)]
        save_proba: bool,
        /// Ne garde du cerveau que sa plus grande composante connexe, dans les étiquettes et le masque : utile quand du bruit de
        /// fond est pris pour du cerveau (ultra-bas champ)
        #[arg(long)]
        largest_component: bool,
        /// Machine de calcul
        #[arg(long, value_enum, default_value_t = SiamDeviceArg::Auto)]
        device: SiamDeviceArg,
    },
    /// Extraction du masque cérébral en IRM fœtale (portage de Fetal-BET)
    Fetalbet {
        /// Volume NIfTI d'entrée. Hors BIDS
        #[arg(long, conflicts_with = "bids", required_unless_present = "bids")]
        input: Option<PathBuf>,
        /// Masque NIfTI de sortie. Hors BIDS
        #[arg(long, conflicts_with = "bids", required_unless_present = "bids")]
        output: Option<PathBuf>,
        /// Racine d'un jeu de données BIDS : segmente les `*_T2w.nii.gz` de `sub-X/ses-Y/anat/` et écrit
        /// `<étude>/derivatives/medx-fetalbet/sub-X/ses-Y/anat/<entités de la pile>_desc-brain_mask.nii.gz` ;
        /// `<étude>` est le parent de la racine si elle s'appelle `sourcedata`, sinon la racine elle-même
        #[arg(long, requires = "participant")]
        bids: Option<PathBuf>,
        /// Identifiant du participant, sans préfixe `sub-` (avec --bids)
        #[arg(long, conflicts_with_all = ["input", "output"])]
        participant: Option<String>,
        /// Identifiant de la session, sans préfixe `ses-` (avec --bids)
        #[arg(long, conflicts_with_all = ["input", "output"])]
        session: Option<String>,
        /// Dossier racine de l'étude à la place de la racine BIDS ou de son parent : les dérivées vont dans
        /// `<dossier>/derivatives/` (avec --bids)
        #[arg(long, conflicts_with_all = ["input", "output"])]
        output_dir: Option<PathBuf>,
        /// Poids du modèle (fichier .bpk). Priorité : cette option, puis la
        /// variable d'environnement MEDOXIDE_MODEL, puis le cache
        /// (~/.cache/medoxide/attunet.bpk), où ils sont téléchargés depuis Hugging
        /// Face au premier lancement
        #[arg(long, env = "MEDOXIDE_MODEL")]
        model: Option<PathBuf>,
        /// Par défaut, la machine la plus rapide disponible : CUDA si medx est compilé avec et qu'un GPU NVIDIA est là, sinon
        /// le GPU sous macOS (Metal), sinon le CPU
        #[arg(long, value_enum)]
        device: Option<DeviceArg>,
    },
    /// Super-résolution IRM ultra-bas champ (48 mT) depuis les acquisitions ISMRMRD d'un sujet : étape 1 (B0 et image) de
    /// chaque plan, recalage des plans, super-résolution à 1 mm (docs/ULF.md)
    #[cfg(feature = "ulf")]
    Ulf {
        /// Dossier des fichiers ISMRMRD `.h5` du sujet : une acquisition normale et une inversée par plan (yz, xy, zx ;
        /// plan et polarité lus dans les fichiers), rien d'autre ; ou dossier de séance Spinloop importée
        /// (`manifest.json`) : ses acquisitions au contrat multiplane-1, les autres laissées de côté
        input: PathBuf,
        /// Dossier de sortie : `sr_a1.nii.gz`, `sr_a0.5.nii.gz`, `sr.tsv`, `recalage.h5`, `etape1/<plan>.h5`,
        /// `provenance.json`
        #[arg(short, long)]
        output: PathBuf,
        /// Par défaut, la machine la plus rapide disponible : CUDA si medx est compilé avec et qu'un GPU NVIDIA est là, sinon
        /// le GPU sous macOS (Metal), sinon le CPU (très lent : plusieurs heures)
        #[arg(long, value_enum)]
        device: Option<DeviceArg>,
        /// Graine des tirages de l'étape 1
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Itérations PnP-HQS de la super-résolution finale
        #[arg(long, default_value_t = medoxide_ulf::sr::ReglagesSr::default().hqs.n_iter)]
        iterations: usize,
        /// Recalage sans déformation de lecture (s'arrête au recalage fin)
        #[arg(long)]
        no_deformation: bool,
        /// Sans a priori : débruiteur identité
        #[arg(long)]
        no_prior: bool,
        /// Poids de l'a priori DRUNet (vérifiés par SHA-256 ; non distribués)
        #[arg(long, env = "MEDOXIDE_ULF_A_PRIORI", conflicts_with = "no_prior")]
        weights: Option<PathBuf>,
        /// Reprise : dossier des sorties de l'étape 1 (`<plan>.h5`), au lieu de les calculer
        #[arg(long)]
        stage1: Option<PathBuf>,
        /// Reprise : fichier de recalage (HDF5), au lieu de le calculer ; les plans traités sont les siens
        #[arg(long)]
        registration: Option<PathBuf>,
        /// Modèle de non-linéarité des gradients (JSON, non distribué) : GNL dans le rééchantillonnage de la SR, et
        /// contrôle par plan `gnl/<plan>.nii.gz` ; exclut la déformation de lecture (--no-deformation)
        #[arg(long, env = "MEDOXIDE_ULF_GNL")]
        gnl: Option<PathBuf>,
        /// Avec --gnl : plus petit degré des harmoniques appliqué (2 : l'échelle de lecture du recalage couvre l = 1)
        #[arg(long, default_value_t = 2)]
        gnl_lmin: usize,
        /// Avec --gnl : position x (mm) au-delà de laquelle la GNL est coupée (raccord en cosinus de 20 mm)
        #[arg(long)]
        gnl_xmax: Option<f64>,
        /// Coût des termes B0 de l'étape 1 : LNCC locale, ou information mutuelle locale (contrastes différents ;
        /// docs/ULF.md)
        #[arg(long, value_enum, default_value_t = CoutArg::Lncc)]
        cout: CoutArg,
        /// Avec --cout im : σ des fenêtres gaussiennes de l'information mutuelle (mm)
        #[arg(long, default_value_t = medoxide_ulf::im::SIGMA_IM_MM)]
        im_sigma_mm: f64,
        /// Avec --cout im : classes de l'histogramme par image
        #[arg(long, default_value_t = medoxide_ulf::im::CLASSES_IM)]
        im_classes: usize,
    },
    /// Reconstruction coupe-vers-volume en IRM fœtale (en développement)
    Svr {
        #[command(subcommand)]
        action: SvrAction,
    },
}

/// `medx ulf` : charge l'a priori, puis lance `medoxide_ulf::chaine::executer`.
#[cfg(feature = "ulf")]
fn ulf(
    entree: &std::path::Path,
    sortie: &std::path::Path,
    options: &medoxide_ulf::chaine::OptionsChaine,
    poids: Option<&std::path::Path>,
    sans_a_priori: bool,
    device: Option<DeviceArg>,
) -> ExitCode {
    use medoxide_bounti::segmentation::Calcul;
    use medoxide_ulf::chaine::{executer, APriori, Lancement};
    let calcul = match calcul_des_reseaux(device) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("medx ulf : {e}");
            return ExitCode::FAILURE;
        }
    };
    let appareil = calcul.appareil();
    let a_priori = match (sans_a_priori, poids) {
        (true, _) => None,
        (false, Some(p)) => match APriori::charger(p, &appareil) {
            Ok(a) => Some(a),
            Err(e) => {
                eprintln!("medx ulf : a priori : {e}");
                return ExitCode::FAILURE;
            }
        },
        (false, None) => {
            eprintln!("medx ulf : poids de l'a priori absents (--weights ou MEDOXIDE_ULF_A_PRIORI), ou --no-prior");
            return ExitCode::FAILURE;
        }
    };
    let lancement = Lancement {
        outil: "medx ulf".into(),
        version: env!("CARGO_PKG_VERSION").into(),
        commit: option_env!("MEDX_COMMIT").map(String::from),
        ligne_de_commande: std::env::args().collect(),
        dispositif: match calcul {
            Calcul::Cuda => "cuda",
            Calcul::Gpu => "wgpu",
            Calcul::Cpu => "cpu",
        }
        .into(),
    };
    eprintln!("calculs : {}", lancement.dispositif);
    match executer(entree, sortie, options, a_priori.as_ref(), &appareil, &lancement, |l| {
        println!("{l}")
    }) {
        Ok(b) => {
            println!("Sorties écrites dans {sortie:?} en {:.0} s", b.secondes_totales);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("medx ulf : {e}");
            ExitCode::FAILURE
        }
    }
}

/// Où `medx svr recon` écrit ses résultats.
enum DestinationSvr {
    /// Chemins donnés par l'appelant : volume, et mouvement et qualité s'ils sont demandés.
    Libre {
        volume: PathBuf,
        poses: Option<PathBuf>,
        qualite: Option<PathBuf>,
    },
    /// Arborescence BIDS dérivée (voir `medoxide_svr::sortie`).
    Bids(medoxide_svr::sortie::Fichiers),
}

impl DestinationSvr {
    /// Refuse, avant tout calcul, ce qui ferait échouer l'écriture : un dossier de sortie absent (en BIDS il est créé), ou deux
    /// stacks de même nom quand des tableaux par stack sont écrits.
    fn verifier(&self, stacks: &[medoxide_svr::Stack]) -> Result<(), medoxide_svr::SvrError> {
        let avec_tableaux = match self {
            DestinationSvr::Libre { volume, poses, qualite } => {
                for chemin in [Some(volume), poses.as_ref(), qualite.as_ref()].into_iter().flatten() {
                    let dossier = chemin.parent().filter(|d| !d.as_os_str().is_empty());
                    if dossier.is_some_and(|d| !d.is_dir()) {
                        return Err(medoxide_svr::SvrError::Write {
                            path: chemin.clone(),
                            message: "dossier de sortie introuvable".to_string(),
                        });
                    }
                }
                poses.is_some() || qualite.is_some()
            }
            DestinationSvr::Bids(fichiers) => {
                medoxide_core::bids::creer_dossier_parent(&fichiers.volume)?;
                true
            }
        };
        if avec_tableaux {
            medoxide_svr::pipeline::stack_names(stacks)?;
        }
        Ok(())
    }
}

/// Avertit si le volume n'est pas résolu à la tolérance demandée.
fn avertir_si_non_converge(c: &medoxide_svr::recon::Convergence) {
    if !c.converged {
        eprintln!(
            "attention : le gradient conjugué s'est arrêté à la limite de {} itérations sans atteindre la tolérance (résidu relatif {:.1e})",
            c.iterations, c.relative_residual
        );
    }
}

/// Chaîne demandée à `medx svr recon` : celle du plan de `--briques`, avec l'empreinte SHA-256 de ce fichier, sinon celle des options de réglage. Refuse avant toute lecture d'image un plan ou des réglages incohérents.
fn chaine_svr(action: &SvrAction) -> Result<(Chaine, Option<String>), String> {
    let SvrAction::Recon {
        quality,
        poses_externes,
        format,
        briques: fichier_de_plan,
        bids,
        motion,
        resolution_mm,
        alpha,
        min_stack_coverage,
        edge_kappa,
        s2s_sweeps,
        s2s_update,
        s2s_seed,
        s2s_consensus,
        s2s_consensus_runs,
        s2s_block_parallel_gradient,
        s2s_coarse_sigma,
        s2s_coarse_sweeps,
        s2s_coarse_levels,
        s2s_highpass_mm,
        stack_rotation_search,
        s2s_block_levels,
        s2s_block_sweeps,
        s2s_block_search_mm,
        s2s_bias_rounds,
        s2s_bias_min_reduction,
        s2s_temporal_weight,
        s2s_temporal_robust_mm,
        s2s_temporal_robust_start_mm,
        s2s_temporal_info_exponent,
        s2s_anchor_stack,
        slice_timing,
        slice_thickness,
        s2v_init,
        s2v_temporal_weight,
        s2v_similarity,
        robust_rounds,
        robust_threshold,
        slice_scale_rounds,
        s2v_refine_cycles,
        s2v_refine_resolution_mm,
        s2s_exclude_fraction,
        s2v_cycles,
        ..
    } = action
    else {
        unreachable!("appelée pour `medx svr recon` seulement")
    };
    if let Some(chemin) = fichier_de_plan {
        let texte = std::fs::read_to_string(chemin).map_err(|e| format!("plan {chemin:?} illisible : {e}"))?;
        // un volume reconstruit avec --briques porte son plan dans son fichier voisin
        let plan = if chemin.extension().is_some_and(|e| e == "json") {
            Plan::lire_trace(&texte)
        } else {
            Plan::lire(&texte)
        };
        let mut chaine = plan
            .and_then(|plan| plan.resoudre(poses_externes.as_deref()))
            .map_err(|e| format!("{chemin:?} : {e}"))?;
        // clap ne voit pas les poses externes nommées dans le plan : mêmes exclusions que pour `--poses-externes`
        if chaine.poses_externes.is_some() && (bids.is_some() || quality.is_some()) {
            return Err(format!(
                "{chemin:?} : [mouvement] poses-externes est exclusif de --bids et de --quality"
            ));
        }
        chaine.config.s2s_seed = *s2s_seed;
        chaine.config.s2s_anchor_stack = *s2s_anchor_stack;
        return Ok((chaine, Some(briques::empreinte(texte.as_bytes()))));
    }
    if s2s_consensus_runs.is_some() && matches!(s2s_consensus, ConsensusArg::None) {
        return Err("--s2s-consensus-runs demande --s2s-consensus median ou best".to_string());
    }
    if *stack_rotation_search && (*s2s_block_levels == 0 || matches!(s2v_init, S2vInitArg::Header)) {
        return Err(
            "--stack-rotation-search demande l'alignement des piles qui le suit (ni --s2s-block-levels 0, ni --s2v-init header)"
                .to_string(),
        );
    }
    let config = ReconstructionConfig {
        motion: (*motion).into(),
        resolution_mm: *resolution_mm,
        alpha: *alpha,
        min_stack_coverage: *min_stack_coverage,
        edge_kappa: *edge_kappa,
        s2s_sweeps: *s2s_sweeps,
        s2s_update: (*s2s_update).into(),
        s2s_seed: *s2s_seed,
        s2s_consensus: (*s2s_consensus).into(),
        s2s_consensus_runs: s2s_consensus_runs.unwrap_or(ReconstructionConfig::default().s2s_consensus_runs),
        s2s_block_parallel_gradient: *s2s_block_parallel_gradient,
        s2s_coarse_sigma_pixels: *s2s_coarse_sigma,
        s2s_coarse_sweeps: *s2s_coarse_sweeps,
        s2s_coarse_levels: *s2s_coarse_levels,
        s2s_highpass_mm: *s2s_highpass_mm,
        stack_rotation_search: *stack_rotation_search,
        s2s_block_levels: *s2s_block_levels,
        s2s_block_sweeps: *s2s_block_sweeps,
        s2s_block_search_mm: *s2s_block_search_mm,
        s2s_bias_rounds: *s2s_bias_rounds,
        s2s_bias_min_reduction: *s2s_bias_min_reduction,
        s2s_temporal_weight: *s2s_temporal_weight,
        s2s_temporal_robust_mm: *s2s_temporal_robust_mm,
        s2s_temporal_robust_start_mm: *s2s_temporal_robust_start_mm,
        s2s_temporal_info_exponent: *s2s_temporal_info_exponent,
        s2s_anchor_stack: *s2s_anchor_stack,
        s2v_init: (*s2v_init).into(),
        s2v_temporal_weight: *s2v_temporal_weight,
        s2v_similarity: (*s2v_similarity).into(),
        robust_rounds: *robust_rounds,
        robust_threshold: *robust_threshold,
        slice_scale_rounds: *slice_scale_rounds,
        s2v_refine_cycles: *s2v_refine_cycles,
        s2v_refine_resolution_mm: *s2v_refine_resolution_mm,
        s2s_exclude_fraction: *s2s_exclude_fraction,
        s2v_cycles: *s2v_cycles,
        ..Default::default()
    };
    medoxide_svr::pipeline::check_consensus(&config).map_err(|e| e.to_string())?;
    let chaine = Chaine {
        config,
        epaisseur: match slice_thickness {
            SliceThicknessArg::Spacing => Epaisseur::Espacement,
            SliceThicknessArg::Auto => Epaisseur::Json,
        },
        ordre: match slice_timing {
            SliceTimingArg::Index => Ordre::Indice,
            SliceTimingArg::Auto => Ordre::Json,
        },
        poses_externes: poses_externes
            .clone()
            .zip(*format)
            .map(|(p, f)| (p, FormatPoses::from(f))),
    };
    Ok((chaine, None))
}

/// Reconstruit un volume depuis des stacks : lit les stacks et leurs masques, estime le mouvement, reconstruit, écrit les résultats à `destination`.
#[allow(clippy::too_many_arguments)]
fn svr_recon(
    entrees: &[PathBuf],
    masques: &[PathBuf],
    destination: &DestinationSvr,
    device: Option<DeviceArg>,
    chaine: &Chaine,
    empreinte_du_plan: Option<&str>,
) -> ExitCode {
    let (config, externes) = (&chaine.config, chaine.poses_externes.as_ref());
    let trace = empreinte_du_plan.map(|e| briques::trace(chaine, e));
    if let Some(Err(e)) = device.map(DeviceArg::verifie) {
        eprintln!("medx svr recon : {e}");
        return ExitCode::FAILURE;
    }
    if masques.len() != entrees.len() {
        eprintln!(
            "medx svr recon : {} masque(s) pour {} stack(s) : il en faut un par stack",
            masques.len(),
            entrees.len()
        );
        return ExitCode::FAILURE;
    }
    let debut = std::time::Instant::now();
    let resultat = (|| -> Result<PathBuf, medoxide_svr::SvrError> {
        let mut stacks = medoxide_svr::read_stacks(entrees)?;
        for (s, m) in stacks.iter_mut().zip(masques) {
            s.set_brain_mask(m)?;
        }
        destination.verifier(&stacks)?;
        if chaine.ordre == Ordre::Json {
            let mut lus = 0;
            for s in &mut stacks {
                if let Some(instants) = medoxide_svr::read_slice_timing(s.path()) {
                    s.set_slice_times(instants);
                    lus += 1;
                }
            }
            eprintln!(
                "ordre d'acquisition lu dans le JSON voisin pour {lus} stack(s) sur {}",
                stacks.len()
            );
        }
        if chaine.epaisseur == Epaisseur::Json {
            for s in &mut stacks {
                match medoxide_svr::read_slice_thickness(s.path()) {
                    Some(e) => {
                        eprintln!("épaisseur de coupe {e} mm (espacement {:.2} mm)", s.spacing()[2]);
                        s.set_slice_thickness(e);
                    }
                    None => eprintln!(
                        "pas de SliceThickness : épaisseur = espacement, {:.2} mm",
                        s.spacing()[2]
                    ),
                }
            }
        }
        let n_coupes: usize = stacks.iter().map(|s| s.dim().2).sum();
        let kind = device.map_or_else(
            || medoxide_svr::pipeline::default_device_kind(config.motion),
            DeviceKind::from,
        );
        // sur GPU, le recalage coupe-volume se fait par lots (bien plus rapide) ; sur CPU, le lot n'apporte rien
        let config = &ReconstructionConfig {
            s2v_batched: kind != DeviceKind::Cpu,
            ..config.clone()
        };
        eprintln!(
            "{} stacks, {n_coupes} coupes ; mouvement {}, calculs {}",
            stacks.len(),
            if externes.is_some() {
                "figé (poses externes)".to_string()
            } else {
                format!("{:?}", config.motion)
            },
            match kind {
                DeviceKind::Wgpu => "GPU (wgpu)",
                DeviceKind::Cpu => "CPU (flex)",
                DeviceKind::Cuda => "GPU (CUDA)",
            }
        );
        if let Some((chemin, format)) = externes {
            return recon_aux_poses_externes(&stacks, masques, chemin, *format, destination, config, trace.as_ref());
        }
        let sortie_reconstruction =
            medoxide_svr::pipeline::reconstruct(&stacks, config, &medoxide_svr::pipeline::autodiff_device(kind))?;
        avertir_si_non_converge(&sortie_reconstruction.convergence);
        match destination {
            DestinationSvr::Libre { volume, poses, qualite } => {
                sortie_reconstruction.write_volume(volume)?;
                if let Some(p) = poses {
                    sortie_reconstruction.write_poses(&stacks, p)?;
                }
                if let Some(q) = qualite {
                    sortie_reconstruction.write_quality(&stacks, q)?;
                }
                if let Some(trace) = &trace {
                    medoxide_svr::sortie::ecrire_description_libre(
                        volume,
                        poses.as_deref(),
                        false,
                        &sortie_reconstruction.convergence,
                        &stacks,
                        config,
                        &generateur("medx svr recon"),
                        trace,
                    )?;
                }
                Ok(volume.clone())
            }
            DestinationSvr::Bids(fichiers) => {
                medoxide_svr::sortie::ecrire(
                    fichiers,
                    &sortie_reconstruction,
                    &stacks,
                    config,
                    &generateur("medx svr recon"),
                    trace.as_ref(),
                )?;
                Ok(fichiers.volume.clone())
            }
        }
    })();
    match resultat {
        Ok(volume) => {
            println!("Volume écrit dans {volume:?} en {:.0} s", debut.elapsed().as_secs_f64());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("medx svr recon : {e}");
            ExitCode::FAILURE
        }
    }
}

/// `medx svr export-poses` : lit les stacks, leurs masques et les poses (TSV), écrit les poses au format d'entrée de
/// l'outil (voir [`poses_externes::write_svrtk`], [`poses_externes::write_niftymic`], [`poses_externes::write_nesvor`]).
fn svr_align_stacks(entrees: &[PathBuf], masques: &[PathBuf], poses: Option<&std::path::Path>) -> ExitCode {
    use medoxide_svr::depart::{aligner_piles, Decision};
    if masques.len() != entrees.len() {
        eprintln!(
            "medx svr align-stacks : {} masque(s) pour {} stack(s)",
            masques.len(),
            entrees.len()
        );
        return ExitCode::FAILURE;
    }
    let resultat = (|| -> Result<_, medoxide_svr::SvrError> {
        let mut stacks = medoxide_svr::read_stacks(entrees)?;
        for (s, m) in stacks.iter_mut().zip(masques) {
            s.set_brain_mask(m)?;
        }
        let noms = medoxide_svr::pipeline::stack_names(&stacks)?;
        let depart = aligner_piles(&stacks)?;
        if let Some(chemin) = poses {
            poses_externes::PosesExternes::completes(depart.poses, &stacks)?.write_tsv(&stacks, chemin)?;
        }
        Ok((noms, depart.piles))
    })();
    match resultat {
        Ok((noms, piles)) => {
            println!("stack\tgroup\trotation_deg\ttranslation_mm\tncc\tncc_header\tncc_other\tdecision\tapplied_rotation_deg\tapplied_translation_mm");
            for (nom, p) in noms.iter().zip(piles) {
                let decision = match p.decision {
                    Decision::Inchangee => "unchanged",
                    Decision::Deplacee => "moved",
                    Decision::Recentree => "recentered",
                    Decision::Ambigue => "ambiguous",
                };
                println!(
                    "{nom}\t{}\t{:.1}\t{:.1}\t{:.3}\t{:.3}\t{:.3}\t{decision}\t{:.1}\t{:.1}",
                    p.groupe,
                    p.rotation_deg,
                    p.translation_mm,
                    p.ncc,
                    p.ncc_en_tete,
                    p.ncc_autre,
                    p.rotation_appliquee_deg,
                    p.translation_appliquee_mm
                );
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("medx svr align-stacks : {e}");
            ExitCode::FAILURE
        }
    }
}

fn svr_export_poses(
    entrees: &[PathBuf],
    masques: &[PathBuf],
    poses: &std::path::Path,
    format: FormatPoses,
    dossier: &std::path::Path,
    reference: Option<&std::path::Path>,
) -> ExitCode {
    if masques.len() != entrees.len() {
        eprintln!(
            "medx svr export-poses : {} masque(s) pour {} stack(s)",
            masques.len(),
            entrees.len()
        );
        return ExitCode::FAILURE;
    }
    let resultat = (|| -> Result<usize, medoxide_svr::SvrError> {
        let mut stacks = medoxide_svr::read_stacks(entrees)?;
        for (s, m) in stacks.iter_mut().zip(masques) {
            s.set_brain_mask(m)?;
        }
        let lues = poses_externes::lire_tsv(poses, &stacks)?;
        match format {
            FormatPoses::Svrtk => {
                let Some(reference) = reference else {
                    return Err(medoxide_svr::SvrError::ExternalPoses {
                        path: dossier.to_path_buf(),
                        detail: "--format svrtk demande --svrtk-reference (numérotation des coupes de SVRTK)"
                            .to_string(),
                    });
                };
                poses_externes::write_svrtk(reference, dossier, &stacks, &lues)?
            }
            FormatPoses::Niftymic => poses_externes::write_niftymic(dossier, &stacks, &lues)?,
            FormatPoses::Nesvor => poses_externes::write_nesvor(dossier, &stacks, &lues)?,
            FormatPoses::Tsv => lues.write_tsv(&stacks, &dossier.join("poses.tsv"))?,
        }
        Ok(lues.nombre())
    })();
    match resultat {
        Ok(n) => {
            println!(
                "{n} poses écrites dans {dossier:?} ({})",
                poses_externes::description(format)
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("medx svr export-poses : {e}");
            ExitCode::FAILURE
        }
    }
}

/// `medx svr recon --poses-externes` : lit les poses de l'autre outil, rapporte leur couverture et leur calage sur
/// l'en-tête, reconstruit aux poses figées ([`medoxide_svr::pipeline::reconstruct_with_external_poses`]) et écrit le
/// volume, et les poses calées des coupes présentes si `--poses` est donné. Rend le chemin du volume.
fn recon_aux_poses_externes(
    stacks: &[medoxide_svr::Stack],
    masques: &[PathBuf],
    chemin: &std::path::Path,
    format: FormatPoses,
    destination: &DestinationSvr,
    config: &ReconstructionConfig,
    trace: Option<&medoxide_core::json::Json>,
) -> Result<PathBuf, medoxide_svr::SvrError> {
    let DestinationSvr::Libre { volume, poses, .. } = destination else {
        unreachable!("--poses-externes est exclusif de --bids (clap)")
    };
    let externes = poses_externes::lire(format, chemin, stacks, masques)?;
    let c = externes.couverture(stacks)?;
    let (calees, g) = externes.calees_sur_en_tete(stacks)?;
    let angle = ((g.fixed_view::<3, 3>(0, 0).trace() - 1.0) / 2.0)
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    eprintln!(
        "poses externes ({}) : {} coupes, {} des {} coupes à masque, {} stack(s) ; case {} ; calage sur l'en-tête : {angle:.2}°, {:.2} mm",
        poses_externes::description(format),
        externes.nombre(),
        c.coupes_presentes,
        c.coupes_a_masque,
        c.piles,
        if c.evaluable() { "évaluable" } else { "non évaluable (moins de 50 % des coupes ou d'un stack)" },
        g.fixed_view::<3, 1>(0, 3).norm()
    );
    let sortie = medoxide_svr::pipeline::reconstruct_with_external_poses(stacks, &externes, config)?;
    avertir_si_non_converge(&sortie.convergence);
    sortie.write_volume(volume)?;
    if let Some(p) = poses {
        calees.write_tsv(stacks, p)?;
    }
    if let Some(trace) = trace {
        medoxide_svr::sortie::ecrire_description_libre(
            volume,
            poses.as_deref(),
            true,
            &sortie.convergence,
            stacks,
            config,
            &generateur("medx svr recon"),
            trace,
        )?;
    }
    Ok(volume.clone())
}

/// Masque de chaque pile de `medx svr recon --bids`, les mêmes règles que `medx fetalbet --bids` : les piles de la session (ou celles de `--input`) et leurs masques.
fn svr_recon_bids(
    racine: &std::path::Path,
    sortie: Option<&std::path::Path>,
    participant: &str,
    session: Option<&str>,
    restriction: &[PathBuf],
) -> Result<(Vec<PathBuf>, Vec<PathBuf>, DestinationSvr), medoxide_svr::SvrError> {
    use medoxide_svr::sortie;
    let paires = sortie::piles_et_masques(racine, sortie, participant, session, restriction)?;
    let fichiers = sortie::fichiers_bids(racine, sortie, participant, session)?;
    let (piles, masques) = paires.into_iter().unzip();
    Ok((piles, masques, DestinationSvr::Bids(fichiers)))
}

/// `medx svr qc` : lit les stacks et leurs masques, calcule le contrôle qualité par coupe et l'écrit (TSV, fichier voisin `.json`, et `dataset_description.json` en BIDS).
fn svr_qc(
    entrees: &[PathBuf],
    masques: &[PathBuf],
    tsv: &std::path::Path,
    derive: Option<&std::path::Path>,
) -> ExitCode {
    if masques.len() != entrees.len() {
        eprintln!(
            "medx svr qc : {} masque(s) pour {} stack(s) : il en faut un par stack",
            masques.len(),
            entrees.len()
        );
        return ExitCode::FAILURE;
    }
    let debut = std::time::Instant::now();
    let resultat = (|| -> Result<usize, medoxide_svr::SvrError> {
        let mut stacks = medoxide_svr::read_stacks(entrees)?;
        for (s, m) in stacks.iter_mut().zip(masques) {
            s.set_brain_mask(m)?;
        }
        let device = medoxide_svr::pipeline::autodiff_device(DeviceKind::Cpu);
        let lignes = medoxide_svr::qc::qualite_acquisition(&stacks, &medoxide_svr::s2s::S2sConfig::default(), &device)?;
        medoxide_svr::qc::ecrire(&lignes, tsv, derive, &generateur("medx svr qc"))?;
        Ok(lignes.iter().filter(|l| l.motif.is_some()).count())
    })();
    match resultat {
        Ok(signalees) => {
            println!(
                "Contrôle écrit dans {tsv:?} en {:.0} s ({signalees} coupe(s) signalée(s))",
                debut.elapsed().as_secs_f64()
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("medx svr qc : {e}");
            ExitCode::FAILURE
        }
    }
}

/// Affiche la géométrie de chaque stack, puis la boîte de l'ensemble (repère monde RAS+, mm).
/// Avec des masques cérébraux, repère aussi les groupes de stacks qui partagent un repère.
/// `medx svr simulate` : simule les piles, écrit les fichiers et rapporte la couverture du cerveau de chacune.
fn svr_simulate(
    source: &std::path::Path,
    masque_source: Option<&std::path::Path>,
    gabarits: &[PathBuf],
    dossier: &std::path::Path,
    nom: &str,
    config: &medoxide_svr::simulation::ConfigSimulation,
) -> ExitCode {
    match medoxide_svr::simulation::simuler(source, masque_source, gabarits, dossier, nom, config) {
        Ok(rapport) => {
            for (pile, couverture) in rapport.piles.iter().zip(&rapport.couverture_du_cerveau) {
                println!("{} : {:.1} % du cerveau couvert", pile.display(), 100.0 * couverture);
                if *couverture < 0.99 {
                    eprintln!(
                        "medx svr simulate : attention, {} ne couvre pas tout le cerveau de la source",
                        pile.display()
                    );
                }
            }
            println!("poses vraies : {}", rapport.poses_vraies.display());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("medx svr simulate : {e}");
            ExitCode::FAILURE
        }
    }
}

fn svr_info(chemins: &[PathBuf], masques: &[PathBuf], ecart_mm: f64) -> ExitCode {
    if !masques.is_empty() && masques.len() != chemins.len() {
        eprintln!(
            "medx svr info : {} masque(s) pour {} stack(s) : il en faut un par stack",
            masques.len(),
            chemins.len()
        );
        return ExitCode::FAILURE;
    }
    let mut stacks = match medoxide_svr::read_stacks(chemins) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("medx svr info : {e}");
            return ExitCode::FAILURE;
        }
    };
    for (s, m) in stacks.iter_mut().zip(masques) {
        if let Err(e) = s.set_brain_mask(m) {
            eprintln!("medx svr info : {e}");
            return ExitCode::FAILURE;
        }
    }
    let mut ensemble: Option<medoxide_svr::BoundingBox> = None;
    for (n, s) in stacks.iter().enumerate() {
        let (nx, ny, nz) = s.dim();
        let sp = s.spacing();
        let normale = s.slice(0).map(|c| c.normal()).unwrap_or_default();
        let gauche = s.affine().fixed_view::<3, 3>(0, 0).determinant() < 0.0;
        let b = s.world_bounding_box();
        println!("stack {}/{} : {}", n + 1, stacks.len(), s.path().display());
        println!("  dimensions   {nx} x {ny} x {nz} voxels ({nz} coupes)");
        println!("  espacement   {:.3} x {:.3} x {:.3} mm", sp[0], sp[1], sp[2]);
        println!(
            "  normale      ({:+.3}, {:+.3}, {:+.3})  sens des coupes croissantes",
            normale.x, normale.y, normale.z
        );
        println!(
            "  repère       {}",
            if gauche {
                "main gauche (déterminant < 0)"
            } else {
                "main droite (déterminant > 0)"
            }
        );
        println!("  boîte monde  {}", format_boite(&b));
        ensemble = Some(match ensemble {
            Some(e) => e.union(&b),
            None => b,
        });
    }
    if let Some(e) = ensemble {
        println!("ensemble de {} stack(s) : {}", stacks.len(), format_boite(&e));
    }
    if !masques.is_empty() {
        match medoxide_svr::group_stacks(&stacks, ecart_mm) {
            Ok(g) => {
                println!(
                    "\ngroupes de stacks (écart entre barycentres de masques <= {ecart_mm} mm, de proche en proche) :"
                );
                for (n, groupe) in g.groups.iter().enumerate() {
                    let noms: Vec<String> = groupe.iter().map(|i| (i + 1).to_string()).collect();
                    println!("  groupe {} : stacks {}", n + 1, noms.join(", "));
                }
                println!("distances entre barycentres (mm), stacks numérotés comme ci-dessus :");
                for ligne in &g.distances {
                    println!(
                        "  {}",
                        ligne.iter().map(|d| format!("{d:7.1}")).collect::<Vec<_>>().join(" ")
                    );
                }
            }
            Err(e) => {
                eprintln!("medx svr info : {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}

/// Texte d'une boîte : intervalle en x, y, z (mm).
fn format_boite(b: &medoxide_svr::BoundingBox) -> String {
    format!(
        "x [{:.1}, {:.1}]  y [{:.1}, {:.1}]  z [{:.1}, {:.1}] mm",
        b.min.x, b.max.x, b.min.y, b.max.y, b.min.z, b.max.z
    )
}

/// Générateur déclaré dans `dataset_description.json` : nom de la commande, version, commit de la compilation (voir `build.rs`) et ligne de commande de ce lancement.
fn generateur(nom: &str) -> medoxide_core::bids::Generateur {
    let ligne: Vec<String> = std::env::args().collect();
    medoxide_core::bids::Generateur::new(nom)
        .avec_commit(option_env!("MEDX_COMMIT"))
        .avec_ligne_de_commande(&ligne.join(" "))
}

/// Segmente une reconstruction en 19 tissus et écrit les résultats : les chemins de sortie et les poids sont vérifiés avant tout calcul.
fn bounti(
    entree: &std::path::Path,
    fichiers: Result<medoxide_bounti::sortie::Fichiers, medoxide_bounti::sortie::ErreurSortie>,
    poids: Option<&std::path::Path>,
    calcul: medoxide_bounti::segmentation::Calcul,
) -> ExitCode {
    use medoxide_bounti::{geometrie::Volume, poids::dossier_des_poids, segmentation, sortie};
    let fichiers = match fichiers {
        Ok(f) => f,
        Err(e) => {
            eprintln!("medx bounti : {e}");
            return ExitCode::FAILURE;
        }
    };
    let dossier = match dossier_des_poids(poids) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("medx bounti : {e}");
            return ExitCode::FAILURE;
        }
    };
    let volume = match Volume::lire(entree) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("medx bounti : {} : {e}", entree.display());
            return ExitCode::FAILURE;
        }
    };
    let appareil = calcul.appareil();
    let reseaux = segmentation::Reseaux::charger(&dossier, &appareil);
    let resultat = match segmentation::segmenter(&volume, &reseaux, &appareil) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("medx bounti : {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = sortie::ecrire(&fichiers, &resultat, &volume.affine, &generateur("medx bounti")) {
        eprintln!("medx bounti : {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "Étiquettes écrites dans {:?}, table dans {:?}",
        fichiers.etiquettes, fichiers.table
    );
    if let Some(masque) = &fichiers.masque {
        println!("Masque du cerveau écrit dans {masque:?}");
    }
    ExitCode::SUCCESS
}

/// Segmente des images par SIAM ; en BIDS, `pipeline` est la racine des dérivées, où va `dataset_description.json`.
fn siam(
    taches: &[medoxide_siam::sortie::Tache],
    pipeline: Option<&std::path::Path>,
    options: &medoxide_siam::Options,
) -> Result<(), medoxide_siam::SiamError> {
    let moteur = medoxide_siam::Moteur::preparer(options)?;
    eprintln!("medx siam : {} image(s), machine {}", taches.len(), moteur.appareil());
    if let Some(pipeline) = pipeline {
        let nom = medoxide_core::bids::PIPELINE_SIAM;
        medoxide_core::bids::ecrire_description_derivee(pipeline, nom, &generateur("medx siam"))?;
    }
    moteur.segmenter(taches, options)?;
    for t in taches {
        println!("Étiquettes écrites dans {:?}", t.fichiers.etiquettes);
        if let Some(masque) = &t.fichiers.masque {
            println!("Masque du cerveau écrit dans {masque:?}");
        }
    }
    Ok(())
}

fn multibounti(
    entree: &std::path::Path,
    sortie: &std::path::Path,
    poids: Option<&std::path::Path>,
    calcul: medoxide_bounti::segmentation::Calcul,
) -> ExitCode {
    use medoxide_bounti::{geometrie::Volume, poids::MULTIBOUNTI, segmentation_multi, sortie as ecriture};
    // Sans dossier donné : poids du cache, téléchargés ou mis à jour au besoin.
    let poids = match poids {
        Some(p) => p.to_path_buf(),
        None => match MULTIBOUNTI.dans_le_cache() {
            Ok(d) => d,
            Err(e) => {
                eprintln!("medx multibounti : {e}");
                return ExitCode::FAILURE;
            }
        },
    };
    let poids = poids.as_path();
    if let Some(dossier) = sortie.parent().filter(|d| !d.as_os_str().is_empty() && !d.is_dir()) {
        eprintln!(
            "medx multibounti : dossier de sortie introuvable : {}",
            dossier.display()
        );
        return ExitCode::FAILURE;
    }
    let manquants = segmentation_multi::fichiers_manquants(poids);
    if !manquants.is_empty() {
        eprintln!(
            "medx multibounti : poids manquants dans {} : {}",
            poids.display(),
            manquants.join(", ")
        );
        return ExitCode::FAILURE;
    }
    let volume = match Volume::lire(entree) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("medx multibounti : {} : {e}", entree.display());
            return ExitCode::FAILURE;
        }
    };
    let appareil = calcul.appareil();
    let reseaux = segmentation_multi::ReseauxMulti::charger(poids, &appareil);
    let resultat = match segmentation_multi::segmenter(&volume, &reseaux, &appareil) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("medx multibounti : {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = ecriture::ecrire_volume(sortie, &resultat.etiquettes, &volume.affine) {
        eprintln!("medx multibounti : {e}");
        return ExitCode::FAILURE;
    }
    println!("Étiquettes écrites dans {sortie:?}");
    ExitCode::SUCCESS
}

/// Machine des réseaux (Fetal-BET, BOUNTI, Multi-BOUNTI) : `--device` vérifié s'il est donné, sinon la plus rapide que la machine offre
/// ([`medoxide_bounti::segmentation::Calcul::par_defaut`]).
fn calcul_des_reseaux(device: Option<DeviceArg>) -> Result<medoxide_bounti::segmentation::Calcul, String> {
    Ok(match device {
        Some(d) => d.verifie()?.into(),
        None => medoxide_bounti::segmentation::Calcul::par_defaut(),
    })
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if cli.describe {
        print!("{}", describe::document().en_texte());
        return ExitCode::SUCCESS;
    }
    let Some(commande) = cli.command else {
        // `arg_required_else_help` écarte l'appel sans argument ; reste `--describe` seul, traité plus haut.
        let _ = <Cli as clap::CommandFactory>::command().print_help();
        return ExitCode::from(2);
    };

    match commande {
        Command::Bounti {
            input,
            output,
            brain_mask,
            bids,
            participant,
            session,
            output_dir,
            weights,
            device,
        } => {
            use medoxide_bounti::sortie;
            let entree = match (&input, &bids) {
                (Some(entree), _) => Ok(entree.clone()),
                // volume du SVR de la même session, dans la même étude
                (None, Some(racine)) => medoxide_svr::sortie::fichiers_bids(
                    racine,
                    output_dir.as_deref(),
                    participant.as_deref().unwrap_or_default(),
                    session.as_deref(),
                )
                .map(|f| f.volume),
                // clap l'interdit (`required_unless_present`) ; cas traité sans paniquer
                (None, None) => Err(medoxide_svr::SvrError::Bids(
                    medoxide_core::bids::ErreurBids::Identifiant("--input ou --bids requis".to_string()),
                )),
            };
            let entree = match entree {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("medx bounti : {e}");
                    return ExitCode::FAILURE;
                }
            };
            let fichiers = match (&bids, &output) {
                (Some(racine), _) => sortie::fichiers_bids(
                    racine,
                    output_dir.as_deref(),
                    participant.as_deref().unwrap_or_default(),
                    session.as_deref(),
                ),
                (None, Some(sortie_etiquettes)) => {
                    Ok(sortie::fichiers_libres(sortie_etiquettes, brain_mask.as_deref()))
                }
                // clap l'interdit (`required_unless_present`) ; cas traité sans paniquer
                (None, None) => Err(sortie::ErreurSortie::Identifiant(
                    "--output ou --bids requis".to_string(),
                )),
            };
            match calcul_des_reseaux(device) {
                Ok(calcul) => bounti(&entree, fichiers, weights.as_deref(), calcul),
                Err(e) => {
                    eprintln!("medx bounti : {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::Siam {
            input,
            output,
            brain_mask,
            bids,
            participant,
            session,
            output_dir,
            lowres,
            regions,
            folds,
            zoom,
            save_proba,
            largest_component,
            device,
        } => {
            use medoxide_siam::sortie::{taches_bids, Fichiers, Tache};
            let options = medoxide_siam::Options {
                basse_resolution: lowres,
                regions,
                reseaux: usize::from(folds),
                zoom,
                probabilites: save_proba,
                composante_seule: largest_component,
                appareil: device.into(),
            };
            let resultat = match (bids, input, output) {
                (Some(racine), _, _) => taches_bids(
                    &racine,
                    output_dir.as_deref(),
                    participant.as_deref().unwrap_or_default(),
                    session.as_deref(),
                )
                .and_then(|(pipeline, taches)| siam(&taches, Some(&pipeline), &options)),
                (None, Some(image), Some(etiquettes)) => {
                    let fichiers = Fichiers::libres(&etiquettes, brain_mask.as_deref());
                    siam(&[Tache { image, fichiers }], None, &options)
                }
                // clap l'interdit (`required_unless_present`) ; cas traité sans paniquer
                _ => Err(medoxide_siam::SiamError::Option(
                    "--input et --output, ou --bids, requis".to_string(),
                )),
            };
            match resultat {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("medx siam : {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::Multibounti {
            input,
            output,
            weights,
            device,
        } => match calcul_des_reseaux(device) {
            Ok(calcul) => multibounti(&input, &output, weights.as_deref(), calcul),
            Err(e) => {
                eprintln!("medx multibounti : {e}");
                ExitCode::FAILURE
            }
        },
        #[cfg(feature = "ulf")]
        Command::Ulf {
            input,
            output,
            device,
            seed,
            iterations,
            no_deformation,
            no_prior,
            weights,
            stage1,
            registration,
            gnl,
            gnl_lmin,
            gnl_xmax,
            cout,
            im_sigma_mm,
            im_classes,
        } => {
            let mut options = medoxide_ulf::chaine::OptionsChaine {
                graine: seed,
                deformation: !no_deformation,
                etape1: stage1,
                recalage: registration,
                gnl: gnl.map(|fichier| medoxide_ulf::chaine::OptionsGnl {
                    fichier,
                    l_min: gnl_lmin,
                    x_max: gnl_xmax.map(|x| (x, 20.0)),
                }),
                cout: match cout {
                    CoutArg::Lncc => medoxide_ulf::im::Cout::Lncc,
                    CoutArg::Im => medoxide_ulf::im::Cout::Im(medoxide_ulf::im::ReglagesIm {
                        sigma_mm: im_sigma_mm,
                        classes: im_classes,
                        ..Default::default()
                    }),
                },
                ..Default::default()
            };
            options.sr.hqs.n_iter = iterations;
            ulf(&input, &output, &options, weights.as_deref(), no_prior, device)
        }
        Command::Svr {
            action:
                SvrAction::Qc {
                    input,
                    mask,
                    output,
                    bids,
                    participant,
                    session,
                    output_dir,
                },
        } => match (&bids, output) {
            (Some(racine), _) => {
                let participant = participant.as_deref().unwrap_or_default();
                match svr_recon_bids(racine, output_dir.as_deref(), participant, session.as_deref(), &input) {
                    Ok((entrees, masques, DestinationSvr::Bids(fichiers))) => svr_qc(
                        &entrees,
                        &masques,
                        &fichiers.qualite_acquisition,
                        Some(&fichiers.derive),
                    ),
                    Ok(_) => unreachable!("svr_recon_bids rend toujours une destination BIDS"),
                    Err(e) => {
                        eprintln!("medx svr qc : {e}");
                        ExitCode::FAILURE
                    }
                }
            }
            (None, Some(tsv)) => svr_qc(&input, &mask, &tsv, None),
            // clap l'interdit (`required_unless_present`) ; cas traité sans paniquer
            (None, None) => {
                eprintln!("medx svr qc : --output ou --bids requis");
                ExitCode::FAILURE
            }
        },
        Command::Svr {
            action:
                SvrAction::Info {
                    input,
                    mask,
                    group_gap_mm,
                },
        } => svr_info(&input, &mask, group_gap_mm),
        Command::Svr {
            action: SvrAction::AlignStacks { input, mask, poses },
        } => svr_align_stacks(&input, &mask, poses.as_deref()),
        Command::Svr {
            action:
                SvrAction::ExportPoses {
                    input,
                    mask,
                    poses,
                    format,
                    output_dir,
                    svrtk_reference,
                },
        } => svr_export_poses(
            &input,
            &mask,
            &poses,
            format.into(),
            &output_dir,
            svrtk_reference.as_deref(),
        ),
        Command::Svr {
            action:
                SvrAction::Simulate {
                    source,
                    source_mask,
                    template,
                    output_dir,
                    name,
                    motion,
                    amplitude,
                    interleaved,
                    noise_pct,
                    bias_pct,
                    slice_scale_pct,
                    seed,
                    forward_model,
                    slice_profile_factor,
                    inplane_blur_mm,
                    no_recenter,
                },
        } => {
            let config = config_simulation(
                motion,
                amplitude,
                interleaved,
                noise_pct,
                bias_pct,
                slice_scale_pct,
                seed,
                forward_model,
                slice_profile_factor,
                inplane_blur_mm,
                no_recenter,
            );
            svr_simulate(&source, source_mask.as_deref(), &template, &output_dir, &name, &config)
        }
        Command::Svr {
            action: SvrAction::Briques,
        } => {
            print!("{PLAN_PAR_DEFAUT}");
            ExitCode::SUCCESS
        }
        Command::Svr {
            action: action @ SvrAction::Recon { .. },
        } => {
            let (chaine, empreinte_du_plan) = match chaine_svr(&action) {
                Ok(demande) => demande,
                Err(e) => {
                    eprintln!("medx svr recon : {e}");
                    return ExitCode::FAILURE;
                }
            };
            let SvrAction::Recon {
                input,
                mask,
                output,
                quality,
                poses,
                bids,
                participant,
                session,
                output_dir,
                device,
                ..
            } = action
            else {
                unreachable!("motif du bras")
            };
            let (entrees, masques, destination) = match (&bids, output) {
                (Some(racine), _) => {
                    match svr_recon_bids(
                        racine,
                        output_dir.as_deref(),
                        participant.as_deref().unwrap_or_default(),
                        session.as_deref(),
                        &input,
                    ) {
                        Ok(r) => r,
                        Err(e) => {
                            eprintln!("medx svr recon : {e}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
                (None, Some(volume)) => (
                    input,
                    mask,
                    DestinationSvr::Libre {
                        volume,
                        poses,
                        qualite: quality,
                    },
                ),
                // clap l'interdit (`required_unless_present`) ; cas traité sans paniquer
                (None, None) => {
                    eprintln!("medx svr recon : --output ou --bids requis");
                    return ExitCode::FAILURE;
                }
            };
            svr_recon(
                &entrees,
                &masques,
                &destination,
                device,
                &chaine,
                empreinte_du_plan.as_deref(),
            )
        }
        Command::Fetalbet {
            input,
            output,
            bids,
            participant,
            session,
            output_dir,
            model,
            device,
        } => match (calcul_des_reseaux(device), bids, input, output) {
            (Err(e), ..) => {
                eprintln!("medx fetalbet : {e}");
                ExitCode::FAILURE
            }
            (Ok(calcul), Some(racine), _, _) => fetalbet_bids(
                &racine,
                output_dir.as_deref(),
                participant.as_deref().unwrap_or_default(),
                session.as_deref(),
                model.as_deref(),
                calcul,
            ),
            (Ok(calcul), None, Some(entree), Some(sortie)) => {
                // `model.as_deref()` donne un `Option<&Path>` sans consommer l'`Option` ;
                // `None` : `segment` télécharge les poids par défaut au besoin.
                match medoxide_fetalbet::segment(&entree, &sortie, model.as_deref(), &calcul.appareil()) {
                    Ok(()) => {
                        println!("Masque écrit dans {sortie:?}");
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("medx fetalbet : {e}");
                        ExitCode::FAILURE
                    }
                }
            }
            // clap l'interdit (`required_unless_present`) ; cas traité sans paniquer
            _ => {
                eprintln!("medx fetalbet : --input et --output, ou --bids, requis");
                ExitCode::FAILURE
            }
        },
    }
}

/// `medx fetalbet --bids` : un masque par pile `T2w` de la session, dans `derivatives/medx-fetalbet` de l'étude, puis `dataset_description.json`. Les piles et les chemins sont déterminés avant le premier calcul.
fn fetalbet_bids(
    racine: &std::path::Path,
    sortie: Option<&std::path::Path>,
    participant: &str,
    session: Option<&str>,
    modele: Option<&std::path::Path>,
    calcul: medoxide_bounti::segmentation::Calcul,
) -> ExitCode {
    let (pipeline, taches) = match medoxide_fetalbet::taches_bids(racine, sortie, participant, session) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("medx fetalbet : {e}");
            return ExitCode::FAILURE;
        }
    };
    let appareil = calcul.appareil();
    for (n, tache) in taches.iter().enumerate() {
        eprintln!("pile {}/{} : {}", n + 1, taches.len(), tache.pile.display());
        let fait = medoxide_core::bids::creer_dossier_parent(&tache.masque)
            .map_err(medoxide_fetalbet::MaskError::from)
            .and_then(|()| medoxide_fetalbet::segment(&tache.pile, &tache.masque, modele, &appareil));
        if let Err(e) = fait {
            eprintln!("medx fetalbet : {e}");
            return ExitCode::FAILURE;
        }
        println!("Masque écrit dans {:?}", tache.masque);
    }
    if let Err(e) = medoxide_core::bids::ecrire_description_derivee(
        &pipeline,
        medoxide_core::bids::PIPELINE_FETALBET,
        &generateur("medx fetalbet"),
    ) {
        eprintln!("medx fetalbet : {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use clap::{CommandFactory, Parser};

    use super::{calcul_des_reseaux, chaine_svr, Cli, DestinationSvr, DeviceArg, OPTIONS_DE_REGLAGE};

    /// `medx svr recon` refuse avant le calcul un dossier de sortie absent, et deux stacks de même nom si des tableaux sont demandés.
    #[test]
    fn the_svr_destination_is_checked_before_the_computation() {
        use medoxide_svr::SvrError;
        let racine = std::env::temp_dir().join(format!("medx-destination-{}", std::process::id()));
        // même nom de fichier dans deux dossiers
        let chemins = ["a", "b"].map(|d| racine.join(d).join("pile_T2w.nii.gz"));
        for c in &chemins {
            std::fs::create_dir_all(c.parent().unwrap()).unwrap();
            nifti::writer::WriterOptions::new(c)
                .write_nifti(&ndarray::Array3::<f32>::ones((4, 4, 3)))
                .unwrap();
        }
        let stacks = medoxide_svr::read_stacks(&chemins).unwrap();
        let libre = |volume: &str, poses: Option<&str>| DestinationSvr::Libre {
            volume: racine.join(volume),
            poses: poses.map(|p| racine.join(p)),
            qualite: None,
        };
        assert!(libre("v.nii.gz", None).verifier(&stacks).is_ok());
        assert!(matches!(
            libre("v.nii.gz", Some("poses.tsv")).verifier(&stacks),
            Err(SvrError::DuplicateStackName(_))
        ));
        assert!(libre("v.nii.gz", Some("poses.tsv")).verifier(&stacks[..1]).is_ok());
        for (volume, poses) in [("absent/v.nii.gz", None), ("v.nii.gz", Some("absent/poses.tsv"))] {
            assert!(matches!(
                libre(volume, poses).verifier(&stacks[..1]),
                Err(SvrError::Write { .. })
            ));
        }
        std::fs::remove_dir_all(&racine).unwrap();
    }

    /// Chaîne donnée par une ligne de commande `medx svr recon`, écrite en entier (`Debug` : tous les champs).
    fn chaine_de(options: &[&str]) -> Result<String, String> {
        let base = [
            "medx", "svr", "recon", "--input", "a", "b", "--mask", "c", "d", "--output", "v.nii.gz",
        ];
        let cli = Cli::try_parse_from(base.iter().chain(options)).map_err(|e| e.to_string())?;
        match cli.command {
            Some(super::Command::Svr { action }) => chaine_svr(&action).map(|(c, _)| format!("{c:?}")),
            _ => unreachable!(),
        }
    }

    /// `--briques` (E104) : chaque variante du plan donne exactement la chaîne des options actuelles (une ligne par variante du tableau F5.1.1, réglages différents des défauts).
    #[test]
    fn each_brick_variant_is_the_chain_of_its_options() {
        let dossier = std::env::temp_dir().join(format!("medx-briques-{}", std::process::id()));
        std::fs::create_dir_all(&dossier).unwrap();
        let fichier = dossier.join("plan.toml");
        let plan = fichier.to_str().unwrap();
        let cas: &[(&str, &str)] = &[
            ("", ""),
            (super::PLAN_PAR_DEFAUT, ""),
            ("[masque]\nvariante = 'fourni'", ""),
            ("[intensite]\nbiais = 'aucun'\nechelle = 'aucune'", "--s2s-bias-rounds 0 --slice-scale-rounds 0"),
            (
                "[intensite]\nbiais = 'champ-par-pile'\ntours = 2\nreduction_min = 0.2\nechelle = 'par-coupe'\ntours_echelle = 3",
                "--s2s-bias-rounds 2 --s2s-bias-min-reduction 0.2 --slice-scale-rounds 3",
            ),
            (
                "[depart]\nvariante = 'pile-entiere'\nbalayages = 3\nrecherche_mm = 6",
                "--s2s-block-sweeps 3 --s2s-block-search-mm 6",
            ),
            (
                "[depart]\nvariante = 'blocs'\nniveaux = 3\nbalayages = 1\nrecherche_mm = 0",
                "--s2s-block-levels 3 --s2s-block-sweeps 1 --s2s-block-search-mm 0",
            ),
            ("[depart]\nvariante = 'en-tete'", "--s2s-block-levels 0"),
            (
                "[mouvement]\nvariante = 's2s'\nmise_a_jour = 'jacobi'\nbalayages = 5\npasse_haut_mm = 10\ntemporel = 0.02\ntemporel_robuste_mm = 2\ntemporel_robuste_depart_mm = 4\ntemporel_information = 0.5\nordre = 'json'",
                "--s2s-update jacobi --s2s-sweeps 5 --s2s-highpass-mm 10 --s2s-temporal-weight 0.02 --s2s-temporal-robust-mm 2 --s2s-temporal-robust-start-mm 4 --s2s-temporal-info-exponent 0.5 --slice-timing auto",
            ),
            (
                "[mouvement]\nvariante = 's2s-consensus'\nfusion = 'mediane'\nlancements = 5\nbalayages = 2",
                "--s2s-consensus median --s2s-consensus-runs 5 --s2s-sweeps 2",
            ),
            (
                "[mouvement]\nvariante = 's2s-consensus'\nfusion = 'centrale'\nlancements = 2",
                "--s2s-consensus best --s2s-consensus-runs 2",
            ),
            (
                "[mouvement]\nvariante = 's2v'\nsimilarite = 'lncc'\ncycles = 2\ntemporel = 0.05\nordre = 'json'",
                "--motion s2v --s2v-similarity lncc --s2v-cycles 2 --s2v-temporal-weight 0.05 --slice-timing auto",
            ),
            (
                "[mouvement]\nvariante = 's2v'\n[intensite]\nbiais = 'aucun'",
                "--motion s2v --s2v-init stacks",
            ),
            (
                "[mouvement]\nvariante = 's2v'\n[intensite]\nbiais = 'aucun'\n[depart]\nvariante = 'en-tete'",
                "--motion s2v --s2v-init header",
            ),
            (
                "[mouvement]\nvariante = 'poses-externes'\nformat = 'svrtk'\nfichier = 'p'",
                "--poses-externes p --format svrtk",
            ),
            (
                "[mouvement]\nvariante = 'poses-externes'\nformat = 'niftymic'\nfichier = 'p'",
                "--poses-externes p --format niftymic",
            ),
            (
                "[mouvement]\nvariante = 'poses-externes'\nformat = 'nesvor'\nfichier = 'p'",
                "--poses-externes p --format nesvor",
            ),
            (
                "[mouvement]\nvariante = 'poses-externes'\nformat = 'tsv'\nfichier = 'p'\n[intensite]\nbiais = 'aucun'",
                "--poses-externes p --format tsv --s2s-bias-rounds 0",
            ),
            ("[rejet]\nvariante = 'coupes-faibles'\nfraction = 0.1", "--s2s-exclude-fraction 0.1"),
            ("[rejet]\nvariante = 'residus'\ntours = 2\nseuil = 4", "--robust-rounds 2 --robust-threshold 4"),
            ("[modele]\nvariante = 'psf-gaussienne'\nepaisseur = 'json'", "--slice-thickness auto"),
            ("[representation]\nvariante = 'tikhonov'\nalpha = 0.1", "--alpha 0.1"),
            ("[representation]\nvariante = 'huber'\nalpha = 0.03\nkappa = 1.5", "--alpha 0.03 --edge-kappa 1.5"),
            (
                "[grille]\nvariante = 'piles'\nresolution_mm = 0.5\npiles_min = 1",
                "--resolution-mm 0.5 --min-stack-coverage 1",
            ),
            (
                "[boucle]\nvariante = 'gros-vers-fin'\nsigma_pixels = 2\nniveaux = 1\nbalayages = 4",
                "--s2s-coarse-sigma 2 --s2s-coarse-levels 1 --s2s-coarse-sweeps 4",
            ),
            ("[boucle]\nvariante = 'directe'", "--s2s-coarse-sigma 0"),
            (
                "[boucle]\nvariante = 'raffinement-s2v'\ncycles = 2\nresolution_mm = 1.5",
                "--s2v-refine-cycles 2 --s2v-refine-resolution-mm 1.5",
            ),
        ];
        for (corps, options) in cas {
            let version = if corps.contains("version") { "" } else { "version = 1\n" };
            std::fs::write(&fichier, format!("{version}{corps}")).unwrap();
            let attendue = chaine_de(&options.split_whitespace().collect::<Vec<_>>()).unwrap();
            assert_eq!(chaine_de(&["--briques", plan]).unwrap(), attendue, "{corps}\n{options}");
            // la trace du volume, donnée à la place du plan, redonne la même chaîne
            let chaine = medoxide_svr::briques::Plan::lire(&std::fs::read_to_string(&fichier).unwrap())
                .and_then(|p| p.resoudre(None))
                .unwrap();
            let voisin = medoxide_core::json::Json::objet([("Bricks", medoxide_svr::briques::trace(&chaine, "00"))]);
            let json = dossier.join("volume.json");
            std::fs::write(&json, voisin.en_texte()).unwrap();
            assert_eq!(
                chaine_de(&["--briques", json.to_str().unwrap()]).unwrap(),
                attendue,
                "{corps}"
            );
        }
        // hors du plan : graine, pile d'ancrage, et poses externes quand le plan ne nomme que leur format
        std::fs::write(&fichier, "version = 1").unwrap();
        let hors = ["--s2s-seed", "7", "--s2s-anchor-stack", "1"];
        assert_eq!(
            chaine_de(&[&["--briques", plan], &hors[..]].concat()).unwrap(),
            chaine_de(&hors).unwrap()
        );
        assert!(chaine_de(&["--briques", plan, "--poses-externes", "p"]).is_err());
        std::fs::write(
            &fichier,
            "version = 1\n[mouvement]\nvariante = 'poses-externes'\nformat = 'tsv'",
        )
        .unwrap();
        assert_eq!(
            chaine_de(&["--briques", plan, "--poses-externes", "p"]).unwrap(),
            chaine_de(&["--poses-externes", "p", "--format", "tsv"]).unwrap()
        );
        // poses externes nommées dans le plan : mêmes exclusions que l'option
        std::fs::write(
            &fichier,
            "version = 1\n[mouvement]\nvariante = 'poses-externes'\nformat = 'tsv'\nfichier = 'p'",
        )
        .unwrap();
        assert!(chaine_de(&["--briques", plan, "--quality", "q.tsv"]).is_err());
        std::fs::remove_dir_all(&dossier).unwrap();
        assert!(chaine_de(&["--briques", plan]).unwrap_err().contains("illisible"));
    }

    /// `--briques` exclut toutes les options de réglage : une option ajoutée plus tard à `medx svr recon` doit être classée ici, entrée ou sortie, ou bien réglage.
    #[test]
    fn the_brick_plan_excludes_every_tuning_option() {
        let permises = "input mask output quality poses poses_externes briques bids participant session output_dir device s2s_seed s2s_anchor_stack help";
        let commande = Cli::command();
        let recon = commande
            .find_subcommand("svr")
            .unwrap()
            .find_subcommand("recon")
            .unwrap();
        for option in recon.get_arguments() {
            let id = option.get_id().as_str();
            if permises.split(' ').any(|p| p == id) {
                continue;
            }
            assert!(
                OPTIONS_DE_REGLAGE.contains(&id) || id == "format",
                "option « {id} » non classée"
            );
            let nom = format!("--{}", option.get_long().unwrap());
            let valeur = option
                .get_possible_values()
                .first()
                .map_or("1".to_string(), |v| v.get_name().to_string());
            let mut arguments = vec!["--briques", "plan.toml", &nom];
            if option.get_action().takes_values() {
                arguments.push(&valeur);
            }
            if id == "format" {
                arguments.extend(["--poses-externes", "p"]);
            }
            let e = chaine_de(&arguments).unwrap_err();
            assert!(e.contains("cannot be used with"), "{nom} : {e}");
        }
    }

    /// `medx fetalbet` accepte `--device`, comme les autres réseaux ; sans lui, la machine par défaut ne demande pas de GPU sous Linux.
    #[test]
    fn fetalbet_accepts_a_device() {
        let base = ["medx", "fetalbet", "--input", "a.nii.gz", "--output", "b.nii.gz"];
        for machine in ["cpu", "wgpu", "cuda"] {
            assert!(Cli::try_parse_from(base.into_iter().chain(["--device", machine])).is_ok());
        }
        assert!(Cli::try_parse_from(base).is_ok());
    }

    /// `medx svr simulate` : les options de la ligne de commande arrivent, telles quelles, dans `ConfigSimulation` (câblage), et les défauts sont ceux d'un
    /// simulateur sans mouvement ni bruit.
    #[test]
    fn the_simulate_options_reach_the_simulation_config() {
        use medoxide_svr::simulation::Moteur;
        let analyse = |args: &[&str]| {
            let cli = Cli::try_parse_from(std::iter::once("medx").chain(args.iter().copied())).unwrap();
            match cli.command {
                Some(super::Command::Svr {
                    action:
                        super::SvrAction::Simulate {
                            motion,
                            amplitude,
                            interleaved,
                            noise_pct,
                            bias_pct,
                            slice_scale_pct,
                            seed,
                            forward_model,
                            slice_profile_factor,
                            inplane_blur_mm,
                            no_recenter,
                            ..
                        },
                }) => super::config_simulation(
                    motion,
                    amplitude,
                    interleaved,
                    noise_pct,
                    bias_pct,
                    slice_scale_pct,
                    seed,
                    forward_model,
                    slice_profile_factor,
                    inplane_blur_mm,
                    no_recenter,
                ),
                _ => panic!("pas une simulation"),
            }
        };
        let base = [
            "svr",
            "simulate",
            "--source",
            "s",
            "--template",
            "a",
            "b",
            "c",
            "--output-dir",
            "o",
        ];
        let defaut = analyse(&base);
        assert_eq!(defaut.mouvement, "aucun");
        assert!(
            !defaut.entrelace && defaut.bruit_pct == 0.0 && defaut.biais_pct == 0.0 && defaut.echelle_coupe_pct == 0.0
        );
        assert_eq!((defaut.graine, defaut.moteur), (1, Moteur::Independant));
        assert_eq!(
            (defaut.facteur_profil, defaut.flou_plan_mm, defaut.recentrer),
            (1.0, 0.0, true)
        );
        let tout: Vec<&str> = base
            .iter()
            .copied()
            .chain([
                "--motion",
                "jumps",
                "--amplitude",
                "6.5",
                "--interleaved",
                "--noise-pct",
                "5",
                "--bias-pct",
                "10",
                "--slice-scale-pct",
                "2",
                "--seed",
                "42",
                "--forward-model",
                "reconstruction",
                "--slice-profile-factor",
                "0.7",
                "--inplane-blur-mm",
                "1.4",
                "--no-recenter",
            ])
            .collect();
        let c = analyse(&tout);
        assert_eq!(c.mouvement, "sauts");
        assert_eq!(
            (c.amplitude, c.entrelace, c.bruit_pct, c.biais_pct, c.echelle_coupe_pct),
            (6.5, true, 5.0, 10.0, 2.0)
        );
        assert_eq!((c.graine, c.moteur), (42, Moteur::ModeleDirect));
        assert_eq!((c.facteur_profil, c.flou_plan_mm, c.recentrer), (0.7, 1.4, false));
        for (arg, attendu) in [
            ("none", "aucun"),
            ("independent", "independante"),
            ("smooth", "lisse"),
            ("per-stack", "stack"),
        ] {
            let a: Vec<&str> = base.iter().copied().chain(["--motion", arg]).collect();
            assert_eq!(analyse(&a).mouvement, attendu, "{arg}");
        }
        assert!(
            Cli::try_parse_from(["medx", "svr", "simulate", "--source", "s", "--output-dir", "o"]).is_err(),
            "--template requis"
        );
    }

    /// Les définitions d'arguments sont cohérentes (pas de doublon, valeurs par défaut valides) : clap le vérifie pour toutes les sous-commandes.
    #[test]
    fn the_command_line_definition_is_consistent() {
        Cli::command().debug_assert();
    }

    /// Arguments de `medx bounti` : hors BIDS `--output` est requis ; en BIDS `--participant` est requis ; `--output` et `--brain-mask` sont exclusifs de `--bids` ; `--participant`, `--session` et `--output-dir` demandent `--bids`.
    #[test]
    fn the_bounti_arguments_are_exclusive_or_required_as_documented() {
        let essai = |args: &[&str]| Cli::try_parse_from(std::iter::once("medx").chain(args.iter().copied())).is_ok();
        assert!(essai(&["bounti", "--input", "a", "--output", "b"]));
        assert!(essai(&[
            "bounti",
            "--input",
            "a",
            "--output",
            "b",
            "--brain-mask",
            "m",
            "--weights",
            "w",
            "--device",
            "cpu"
        ]));
        assert!(essai(&["bounti", "--input", "a", "--bids", "r", "--participant", "01"]));
        assert!(essai(&[
            "bounti",
            "--input",
            "a",
            "--bids",
            "r",
            "--participant",
            "01",
            "--session",
            "1",
            "--output-dir",
            "o"
        ]));
        assert!(
            essai(&["bounti", "--bids", "r", "--participant", "01"]),
            "--input par défaut en BIDS"
        );
        assert!(!essai(&["bounti", "--input", "a"]), "ni --output ni --bids");
        assert!(!essai(&["bounti", "--output", "b"]), "sans --input");
        assert!(
            !essai(&["bounti", "--input", "a", "--bids", "r"]),
            "--bids sans --participant"
        );
        assert!(
            !essai(&[
                "bounti",
                "--input",
                "a",
                "--bids",
                "r",
                "--participant",
                "01",
                "--output",
                "b"
            ]),
            "--output avec --bids"
        );
        assert!(
            !essai(&[
                "bounti",
                "--input",
                "a",
                "--bids",
                "r",
                "--participant",
                "01",
                "--brain-mask",
                "m"
            ]),
            "--brain-mask avec --bids"
        );
        assert!(
            !essai(&["bounti", "--input", "a", "--output", "b", "--participant", "01"]),
            "--participant sans --bids"
        );
        assert!(
            !essai(&["bounti", "--input", "a", "--output", "b", "--session", "1"]),
            "--session sans --bids"
        );
        assert!(
            !essai(&["bounti", "--input", "a", "--output", "b", "--output-dir", "o"]),
            "--output-dir sans --bids"
        );
    }

    /// Arguments de `medx fetalbet` : hors BIDS `--input` et `--output` sont requis ; en BIDS `--participant` est requis ; `--input` et `--output` sont exclusifs de `--bids` ; `--participant`, `--session` et `--output-dir` demandent `--bids`.
    #[test]
    fn the_fetalbet_arguments_are_exclusive_or_required_as_documented() {
        let essai = |args: &[&str]| Cli::try_parse_from(std::iter::once("medx").chain(args.iter().copied())).is_ok();
        assert!(essai(&["fetalbet", "--input", "a", "--output", "b"]));
        assert!(essai(&["fetalbet", "--bids", "r", "--participant", "01"]));
        assert!(essai(&[
            "fetalbet",
            "--bids",
            "r",
            "--participant",
            "01",
            "--session",
            "1",
            "--output-dir",
            "o"
        ]));
        assert!(!essai(&["fetalbet"]), "ni --input ni --bids");
        assert!(!essai(&["fetalbet", "--input", "a"]), "--input sans --output");
        assert!(!essai(&["fetalbet", "--bids", "r"]), "--bids sans --participant");
        assert!(
            !essai(&["fetalbet", "--bids", "r", "--participant", "01", "--input", "a"]),
            "--input avec --bids"
        );
        assert!(
            !essai(&["fetalbet", "--bids", "r", "--participant", "01", "--output", "b"]),
            "--output avec --bids"
        );
        assert!(
            !essai(&["fetalbet", "--input", "a", "--output", "b", "--participant", "01"]),
            "--participant sans --bids"
        );
        assert!(
            !essai(&["fetalbet", "--input", "a", "--output", "b", "--output-dir", "o"]),
            "--output-dir sans --bids"
        );
    }

    /// Chaque réglage de `medx svr recon` que la bibliothèque décide (`ReconstructionConfig::default`) a le même défaut sur la ligne de commande : l'évaluation finale a tourné avec un `--s2v-init header` resté codé en dur, contre le défaut `stacks-bias` décidé sur le jeu de développement.
    #[test]
    fn the_svr_recon_defaults_follow_the_library_defaults() {
        use medoxide_svr::pipeline::{ReconstructionConfig, S2vInit};

        let correspondances = Cli::command()
            .try_get_matches_from([
                "medx", "svr", "recon", "--input", "a", "b", "--mask", "m", "n", "--output", "v",
            ])
            .unwrap();
        let recon = correspondances
            .subcommand_matches("svr")
            .unwrap()
            .subcommand_matches("recon")
            .unwrap();
        let config = ReconstructionConfig::default();
        assert_eq!(
            S2vInit::from(*recon.get_one::<super::S2vInitArg>("s2v_init").unwrap()),
            config.s2v_init
        );
        assert_eq!(
            *recon.get_one::<f64>("s2v_temporal_weight").unwrap(),
            config.s2v_temporal_weight
        );
        assert_eq!(
            medoxide_svr::diff::Similarity::from(*recon.get_one::<super::S2vSimilarityArg>("s2v_similarity").unwrap()),
            config.s2v_similarity
        );
        assert_eq!(
            *recon.get_one::<usize>("slice_scale_rounds").unwrap(),
            config.slice_scale_rounds
        );
        assert_eq!(*recon.get_one::<f64>("alpha").unwrap(), config.alpha);
        assert!(
            *recon.get_one::<super::SliceTimingArg>("slice_timing").unwrap() == super::SliceTimingArg::Index,
            "l'ordre d'acquisition n'est utilisé que sur demande"
        );
        assert!(
            *recon.get_one::<super::SliceThicknessArg>("slice_thickness").unwrap() == super::SliceThicknessArg::Spacing,
            "l'épaisseur du JSON n'est utilisée que sur demande"
        );
        let avec_auto = Cli::command()
            .try_get_matches_from([
                "medx",
                "svr",
                "recon",
                "--input",
                "a",
                "b",
                "--mask",
                "m",
                "n",
                "--output",
                "v",
                "--slice-timing",
                "auto",
                "--slice-thickness",
                "auto",
            ])
            .unwrap();
        let recon = avec_auto
            .subcommand_matches("svr")
            .unwrap()
            .subcommand_matches("recon")
            .unwrap();
        assert!(*recon.get_one::<super::SliceTimingArg>("slice_timing").unwrap() == super::SliceTimingArg::Auto);
        assert!(
            *recon.get_one::<super::SliceThicknessArg>("slice_thickness").unwrap() == super::SliceThicknessArg::Auto
        );
    }

    /// Arguments de `medx svr recon` : hors BIDS `--input`, `--mask` et `--output` sont requis ; en BIDS seul `--participant` l'est, `--input` restreint la liste des piles (au moins deux) ; `--mask`, `--output`, `--poses` et `--quality` sont exclusifs de `--bids` ; `--participant`, `--session` et `--output-dir` demandent `--bids`.
    #[test]
    fn the_svr_recon_arguments_are_exclusive_or_required_as_documented() {
        let essai = |args: &[&str]| {
            Cli::try_parse_from(["medx", "svr", "recon"].into_iter().chain(args.iter().copied())).is_ok()
        };
        assert!(essai(&["--input", "a", "b", "--mask", "m", "n", "--output", "v"]));
        assert!(essai(&[
            "--input",
            "a",
            "b",
            "--mask",
            "m",
            "n",
            "--output",
            "v",
            "--poses",
            "p",
            "--quality",
            "q"
        ]));
        assert!(essai(&["--bids", "r", "--participant", "01"]));
        assert!(essai(&[
            "--bids",
            "r",
            "--participant",
            "01",
            "--session",
            "1",
            "--output-dir",
            "o",
            "--input",
            "a",
            "b"
        ]));
        assert!(!essai(&[]), "ni --input ni --bids");
        assert!(
            !essai(&["--input", "a", "b", "--mask", "m", "n"]),
            "hors BIDS sans --output"
        );
        assert!(!essai(&["--input", "a", "b", "--output", "v"]), "hors BIDS sans --mask");
        assert!(!essai(&["--bids", "r"]), "--bids sans --participant");
        assert!(
            !essai(&["--bids", "r", "--participant", "01", "--input", "a"]),
            "une seule pile"
        );
        for exclusif in [["--output", "v"], ["--poses", "p"], ["--quality", "q"], ["--mask", "m"]] {
            assert!(
                !essai(&["--bids", "r", "--participant", "01", exclusif[0], exclusif[1]]),
                "{} avec --bids",
                exclusif[0]
            );
        }
        assert!(
            !essai(&[
                "--input",
                "a",
                "b",
                "--mask",
                "m",
                "n",
                "--output",
                "v",
                "--participant",
                "01"
            ]),
            "--participant sans --bids"
        );
    }

    /// Arguments de `medx svr recon --poses-externes` : `--format` est requis avec lui et seulement avec lui ; il exclut `--bids`, `--quality` et
    /// `--motion` (aucune estimation du mouvement) ; `--poses` reste permis (poses calées écrites).
    #[test]
    fn the_external_poses_arguments_are_exclusive_or_required_as_documented() {
        let essai = |args: &[&str]| {
            Cli::try_parse_from(
                [
                    "medx", "svr", "recon", "--input", "a", "b", "--mask", "m", "n", "--output", "v",
                ]
                .into_iter()
                .chain(args.iter().copied()),
            )
            .is_ok()
        };
        assert!(essai(&["--poses-externes", "d", "--format", "svrtk"]));
        assert!(essai(&["--poses-externes", "d", "--format", "tsv", "--poses", "p"]));
        assert!(!essai(&["--poses-externes", "d"]), "sans --format");
        assert!(!essai(&["--format", "nesvor"]), "--format sans --poses-externes");
        assert!(
            !essai(&["--poses-externes", "d", "--format", "autre"]),
            "format inconnu"
        );
        assert!(!essai(&[
            "--poses-externes",
            "d",
            "--format",
            "niftymic",
            "--quality",
            "q"
        ]));
        assert!(!essai(&[
            "--poses-externes",
            "d",
            "--format",
            "niftymic",
            "--motion",
            "s2v"
        ]));
        let export = |args: &[&str]| {
            Cli::try_parse_from(
                ["medx", "svr", "export-poses", "--input", "a", "b", "--mask", "m", "n"]
                    .into_iter()
                    .chain(args.iter().copied()),
            )
            .is_ok()
        };
        assert!(export(&["--poses", "p", "--format", "nesvor", "--output-dir", "o"]));
        assert!(export(&[
            "--poses",
            "p",
            "--format",
            "svrtk",
            "--output-dir",
            "o",
            "--svrtk-reference",
            "r"
        ]));
        assert!(!export(&["--format", "nesvor", "--output-dir", "o"]), "sans --poses");
    }

    /// Arguments de `medx svr qc` : hors BIDS `--input`, `--mask` et `--output` sont requis ; en BIDS seul `--participant` l'est ; `--mask` et `--output` sont exclusifs de `--bids` ; `--participant` demande `--bids`.
    #[test]
    fn the_svr_qc_arguments_are_exclusive_or_required_as_documented() {
        let essai =
            |args: &[&str]| Cli::try_parse_from(["medx", "svr", "qc"].into_iter().chain(args.iter().copied())).is_ok();
        assert!(essai(&["--input", "a", "b", "--mask", "m", "n", "--output", "q.tsv"]));
        assert!(essai(&["--bids", "r", "--participant", "01"]));
        assert!(essai(&[
            "--bids",
            "r",
            "--participant",
            "01",
            "--session",
            "1",
            "--output-dir",
            "o"
        ]));
        assert!(!essai(&[]), "ni --input ni --bids");
        assert!(
            !essai(&["--input", "a", "b", "--mask", "m", "n"]),
            "hors BIDS sans --output"
        );
        assert!(!essai(&["--bids", "r"]), "--bids sans --participant");
        assert!(
            !essai(&["--bids", "r", "--participant", "01", "--output", "q.tsv"]),
            "--output avec --bids"
        );
        assert!(
            !essai(&[
                "--input",
                "a",
                "b",
                "--mask",
                "m",
                "n",
                "--output",
                "q.tsv",
                "--participant",
                "01"
            ]),
            "--participant sans --bids"
        );
    }

    /// `medx siam` : `--input --output` ou `--bids --participant`, jamais les deux ; nombre de réseaux de 0 à 5 ; zoom négatif
    /// lu comme une valeur ; par défaut, tissus seuls à 0,5 mm avec tous les réseaux.
    #[test]
    fn the_siam_arguments_are_exclusive_or_required_as_documented() {
        let essai =
            |args: &[&str]| Cli::try_parse_from(["medx", "siam"].into_iter().chain(args.iter().copied())).is_ok();
        let libre = ["--input", "a", "--output", "b"];
        let bids = ["--bids", "j", "--participant", "1"];
        let avec = |debut: &[&'static str], fin: &[&'static str]| essai(&[debut, fin].concat());
        assert!(avec(&libre, &[]) && avec(&bids, &[]));
        assert!(avec(
            &libre,
            &[
                "--brain-mask",
                "m",
                "--lowres",
                "--regions",
                "all",
                "--save-proba",
                "--largest-component"
            ]
        ));
        assert!(avec(
            &bids,
            &["--session", "2", "--output-dir", "d", "--zoom", "-1", "--folds", "5"]
        ));
        assert!(!essai(&[]) && !essai(&["--input", "a"]) && !essai(&["--output", "b"]) && !essai(&["--bids", "j"]));
        assert!(!avec(&libre, &bids) && !avec(&libre, &["--session", "2"]));
        assert!(!avec(&bids, &["--input", "a"]) && !avec(&bids, &["--brain-mask", "m"]));
        assert!(!avec(&libre, &["--folds", "6"]) && !avec(&libre, &["--device", "wgpu"]));
        let cli = Cli::try_parse_from(["medx", "siam"].into_iter().chain(libre)).unwrap();
        let Some(super::Command::Siam {
            lowres,
            regions,
            folds,
            zoom,
            save_proba,
            ..
        }) = cli.command
        else {
            panic!("sous-commande attendue : siam");
        };
        assert_eq!(
            (lowres, regions.as_str(), folds, zoom, save_proba),
            (false, "none", 0, 0.0, false)
        );
    }

    /// Arguments de `medx multibounti` : `--input` et `--output` sont requis ; `--weights` est facultatif (poids du cache par défaut) ; `--device` accepte `cpu`.
    #[test]
    fn the_multibounti_arguments_are_required_as_documented() {
        let essai = |args: &[&str]| Cli::try_parse_from(std::iter::once("medx").chain(args.iter().copied())).is_ok();
        assert!(essai(&[
            "multibounti",
            "--input",
            "a",
            "--output",
            "b",
            "--weights",
            "w"
        ]));
        assert!(essai(&[
            "multibounti",
            "--input",
            "a",
            "--output",
            "b",
            "--weights",
            "w",
            "--device",
            "cpu"
        ]));
        assert!(essai(&["multibounti", "--input", "a", "--output", "b"]));
        assert!(essai(&[
            "multibounti",
            "--input",
            "a",
            "--output",
            "b",
            "--device",
            "cuda"
        ]));
        assert!(!essai(&["multibounti", "--output", "b", "--weights", "w"]));
        assert!(!essai(&["multibounti", "--input", "a", "--weights", "w"]));
    }

    /// `--device cuda` n'est accepté que si medx est compilé avec la feature `cuda` ; les autres choix le sont toujours.
    #[test]
    fn cuda_is_refused_unless_compiled_in() {
        assert_eq!(DeviceArg::Cuda.verifie().is_ok(), cfg!(feature = "cuda"));
        assert!(DeviceArg::Cpu.verifie().is_ok() && DeviceArg::Wgpu.verifie().is_ok());
        assert_eq!(
            calcul_des_reseaux(Some(DeviceArg::Cuda)).is_ok(),
            cfg!(feature = "cuda")
        );
        assert_eq!(
            calcul_des_reseaux(Some(DeviceArg::Cpu)),
            Ok(medoxide_bounti::segmentation::Calcul::Cpu)
        );
        assert_eq!(
            calcul_des_reseaux(None),
            Ok(medoxide_bounti::segmentation::Calcul::par_defaut())
        );
    }
}
