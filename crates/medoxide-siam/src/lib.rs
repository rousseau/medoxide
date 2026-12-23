//! `medoxide-siam` : segmentation de la tête en huit tissus et masque du cerveau par **SIAM** v0.4 (Valabregue et al.,
//! arXiv 2605.02737), moteur externe et facultatif.
//!
//! SIAM est un nnU-Net entraîné sur des images synthétiques : il accepte tout contraste. Contrairement à `fetalbet` et
//! `bounti`, le réseau n'est pas porté en Burn : il tourne dans un environnement Python à part, créé au premier usage
//! ([`moteur`]). Rien de Python n'est nécessaire pour compiler medoxide, le tester ou lancer ses autres commandes.
//!
//! Déroulement : [`Moteur::preparer`] (environnement, poids, choix de la machine), puis [`Moteur::segmenter`] (un seul
//! lancement de SIAM pour toutes les images, puis conversion de ses sorties, [`sortie`]).

pub mod etiquettes;
pub mod moteur;
pub mod sortie;

pub use moteur::{Appareil, Moteur, Options};
pub use sortie::Fichiers;

use std::path::PathBuf;

/// Erreurs du moteur SIAM.
#[derive(Debug)]
pub enum SiamError {
    /// Lecture ou écriture d'un volume NIfTI.
    Core(medoxide_core::CoreError),
    /// Chemins ou fichiers BIDS.
    Bids(medoxide_core::bids::ErreurBids),
    /// Environnement Python : aucun Python convenable, installation en échec.
    Installation(String),
    /// Poids : téléchargement en échec, ou contenu différent de celui attendu.
    Poids(String),
    /// La machine demandée ne peut pas servir.
    Appareil(String),
    /// Option refusée avant tout calcul.
    Option(String),
    /// SIAM s'est arrêté sur une erreur, ou n'a pas écrit le fichier attendu.
    Execution(String),
    /// Le résultat de SIAM n'a pas la forme attendue (grille, valeurs d'étiquettes).
    Resultat {
        /// Image d'entrée concernée.
        chemin: PathBuf,
        /// Ce qui ne va pas.
        message: String,
    },
    /// Fichier ou dossier qui ne se lit pas, ne s'écrit pas ou ne se déplace pas.
    Fichier {
        /// Chemin concerné.
        chemin: PathBuf,
        /// Message de l'erreur.
        message: String,
    },
}

impl std::fmt::Display for SiamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SiamError::Core(e) => write!(f, "{e}"),
            SiamError::Bids(e) => write!(f, "{e}"),
            SiamError::Installation(m) => write!(f, "installation de SIAM impossible : {m}"),
            SiamError::Poids(m) => write!(f, "poids de SIAM : {m}"),
            SiamError::Appareil(m) | SiamError::Option(m) | SiamError::Execution(m) => f.write_str(m),
            SiamError::Resultat { chemin, message } => {
                write!(f, "résultat de SIAM pour {} : {message}", chemin.display())
            }
            SiamError::Fichier { chemin, message } => write!(f, "{} : {message}", chemin.display()),
        }
    }
}

impl std::error::Error for SiamError {}

impl From<medoxide_core::CoreError> for SiamError {
    fn from(e: medoxide_core::CoreError) -> Self {
        SiamError::Core(e)
    }
}

impl From<medoxide_core::bids::ErreurBids> for SiamError {
    fn from(e: medoxide_core::bids::ErreurBids) -> Self {
        SiamError::Bids(e)
    }
}

/// Convertit une erreur d'entrée-sortie en [`SiamError::Fichier`], avec le chemin en cause.
pub(crate) fn erreur_fichier(chemin: &std::path::Path) -> impl FnOnce(std::io::Error) -> SiamError + '_ {
    move |e| SiamError::Fichier {
        chemin: chemin.to_path_buf(),
        message: e.to_string(),
    }
}
