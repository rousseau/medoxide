//! Reconstruction IRM ultra-bas champ (48 mT), étape 1 : modèle direct d'une acquisition avec champ B0, et son adjoint
//! (la reconstruction par phase conjuguée, CPR). Portage de `fmi.reconstruction.operators.cpr` ; critères et résultats :
//! docs/ULF.md (P4). Estimation jointe B0 + image (P4 bis) : INR à grille de hachage ([`inr`]), pertes et coupure du graphe ([`pertes`]), démarrage à chaud et boucle jointe ([`jointe`]). Entrées depuis une paire de fichiers ISMRMRD (P6) : [`entrees`].
//! Étape 2, super-résolution multi-plans (G2 à G5) : rééchantillonnage R_p ([`reechantillonnage`]), modèle direct A_{p,a} ([`operateur_sr`]).

pub mod cpr;
pub mod entrees;
pub mod inr;
pub mod jointe;
pub mod methode_b;
pub mod operateur;
pub mod operateur_sr;
pub mod pertes;
pub mod reechantillonnage;

pub use cpr::{ModeleCpr, Reel};
