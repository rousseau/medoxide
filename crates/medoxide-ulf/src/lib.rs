//! Reconstruction IRM ultra-bas champ (48 mT), étape 1 : modèle direct d'une acquisition avec champ B0, et son adjoint
//! (la reconstruction par phase conjuguée, CPR). Portage de `fmi.reconstruction.operators.cpr` ; critères et résultats :
//! docs/ULF.md (P4). Estimation jointe B0 + image (P4 bis) : INR à grille de hachage ([`inr`]), pertes et coupure du graphe ([`pertes`]), information mutuelle locale des termes B0 avec `--cout im` ([`im`]), démarrage à chaud et boucle jointe ([`jointe`]). Entrées depuis une paire de fichiers ISMRMRD (P6) : [`entrees`].
//! Étape 2, super-résolution multi-plans (G2 à G5) : rééchantillonnage R_p ([`reechantillonnage`]), modèle direct A_{p,a} ([`operateur_sr`]), flou et
//! interpolation séparables ([`separable`]), pondération de l'attache ([`poids`]),
//! sensibilités ([`sensibilites`]), initialisation ([`initialisation`]),
//! modèle multi-plans et gradient conjugué ([`multiplan`]), DRUNet ([`drunet`]), PnP-HQS ([`hqs`]), modèle de bruit
//! ([`bruit`]), chaîne de la SR ([`sr`]), attache robuste aux résidus ([`robuste`]) ; non-linéarité des gradients appliquée au volume super-résolu (G1, [`gnl`]).
//! Reconstruction jointe T1w + T2w (J) : information mutuelle et recalage entre contrastes ([`contrastes`]),
//! champ commun aux contrastes ([`jointe_contrastes`]), chaîne jointe depuis les sorties de deux chaînes ([`chaine_jointe`]).
//! Chaîne complète d'un sujet, des fichiers ISMRMRD aux sorties écrites (S1.1, `medx ulf`) : [`chaine`].
//! Super-résolution de plusieurs séances d'un sujet (MS) : [`seances`].

pub mod bruit;
pub mod chaine;
pub mod chaine_jointe;
pub mod contrastes;
pub mod cpr;
pub mod drunet;
pub mod entrees;
pub mod etape1;
pub mod gnl;
pub mod gnl_rp;
pub mod hqs;
pub mod im;
pub mod initialisation;
pub mod inr;
pub mod jointe;
pub mod jointe_contrastes;
pub mod methode_b;
pub mod multiplan;
pub mod operateur;
pub mod operateur_sr;
pub mod pertes;
pub mod poids;
pub mod produit;
pub mod recalage;
pub mod reechantillonnage;
pub mod robuste;
pub mod seances;
pub mod sensibilites;
pub mod separable;
pub mod sr;

pub use cpr::{ModeleCpr, Reel};
