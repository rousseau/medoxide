//! **Chaîne à briques déclarée** (docs/ROADMAP.md, F5.1.1, étape E104) : un fichier TOML nomme la variante de chaque brique, de B0 (masque) à B9 (boucle).
//!
//! Ce module ne calcule rien : il traduit le fichier ([`Plan`]) vers les réglages existants ([`Chaine`] : une [`ReconstructionConfig`], plus les choix qui vivent hors
//! d'elle : épaisseur de coupe, ordre d'acquisition, poses externes). Un plan vide donne donc `ReconstructionConfig::default()`, et les mêmes octets. Une combinaison
//! sans effet ou impossible est refusée, avec le nom des briques en cause, au lieu d'être ignorée en silence.

use std::path::{Path, PathBuf};

use medoxide_core::json::Json;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::consensus::S2sConsensus;
use crate::diff::Similarity;
use crate::pipeline::{Motion, ReconstructionConfig, S2vInit};
use crate::poses_externes::FormatPoses;
use crate::s2s::S2sUpdate;

/// Version du format du fichier de plan.
pub const VERSION: u32 = 1;

/// Fichier de plan refusé : le texte dit quelle brique, quelle clé et pourquoi.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErreurPlan(pub String);

impl std::fmt::Display for ErreurPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "plan de briques refusé : {}", self.0)
    }
}

impl std::error::Error for ErreurPlan {}

fn refus<T>(raison: impl Into<String>) -> Result<T, ErreurPlan> {
    Err(ErreurPlan(raison.into()))
}

/// Variantes annoncées par la taxonomie F5.1 mais pas encore écrites : (brique, clé, variante, étape). Refusées avec un message qui le dit.
const RESERVEES: [(&str, &str, &str, &str); 14] = [
    ("masque", "variante", "fetalbet2", "E111"),
    ("masque", "variante", "raffine-3d", "E64"),
    ("intensite", "biais", "n4", "R2"),
    (
        "depart",
        "variante",
        "poses-initiales",
        "branche f5/2-depart-poses-externes",
    ),
    ("mouvement", "variante", "multicanal", "E53"),
    ("rejet", "variante", "porte-ncc", "E51"),
    ("rejet", "variante", "em", "R2"),
    ("rejet", "variante", "variance-coupe", "R2"),
    ("modele", "variante", "profil-estime", "R2"),
    ("representation", "variante", "alpha-densite", "E50"),
    ("representation", "variante", "tv", "R2"),
    ("grille", "variante", "atlas", "E63"),
    ("post_traitement", "variante", "super-resolution", "R2"),
    ("boucle", "variante", "entrelacee", "R2"),
];

/// Plan par défaut, commenté : chaque réglage est écrit, avec les autres variantes possibles (`medx svr briques` l'affiche).
pub const PLAN_PAR_DEFAUT: &str = include_str!("plan_par_defaut.toml");

/// Plan de briques, tel qu'écrit dans le fichier : une brique ou une clé absente prend le défaut de [`ReconstructionConfig`].
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    /// Version du format ([`VERSION`]).
    pub version: u32,
    /// B0 : masque cérébral.
    pub masque: Option<Masque>,
    /// B1 : corrections d'intensité.
    pub intensite: Option<Intensite>,
    /// B2 : alignement initial.
    pub depart: Option<Depart>,
    /// B3 : estimation du mouvement.
    pub mouvement: Option<Mouvement>,
    /// B4 : rejet et pondération.
    pub rejet: Option<Rejet>,
    /// B5 : modèle direct.
    pub modele: Option<Modele>,
    /// B6 : représentation et régularisation.
    pub representation: Option<Representation>,
    /// B7 : grille de sortie.
    pub grille: Option<Grille>,
    /// B8 : post-traitement.
    pub post_traitement: Option<PostTraitement>,
    /// B9 : boucle.
    pub boucle: Option<Boucle>,
}

/// B0.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "variante", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Masque {
    /// Masques donnés à `medx svr recon`, plus grande composante connexe.
    Fourni {},
}

/// B1 : deux choix indépendants.
#[derive(Debug, Clone, PartialEq, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Intensite {
    /// Champ de biais de chaque pile.
    pub biais: Option<Biais>,
    /// Tours « estimer le champ, corriger, recaler » (coupe-coupe).
    pub tours: Option<usize>,
    /// Réduction relative minimale de l'incohérence pour appliquer la correction.
    pub reduction_min: Option<f64>,
    /// Échelle d'intensité par coupe.
    pub echelle: Option<Echelle>,
    /// Tours d'estimation de l'échelle par coupe.
    pub tours_echelle: Option<usize>,
}

/// B1, champ de biais.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Biais {
    ChampParPile,
    Aucun,
}

/// B1, échelle d'intensité.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Echelle {
    ParCoupe,
    Aucune,
}

/// B2.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "variante", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Depart {
    /// Chaque pile alignée en entier.
    PileEntiere {
        balayages: Option<usize>,
        recherche_mm: Option<f64>,
    },
    /// Pile entière, puis 2, 4… blocs de coupes consécutives.
    Blocs {
        niveaux: usize,
        balayages: Option<usize>,
        recherche_mm: Option<f64>,
    },
    /// Grandes rotations entre piles mesurées pile contre pile (NCC, toutes orientations), puis alignement comme `pile-entiere` ou `blocs`.
    NccPile {
        niveaux: Option<usize>,
        balayages: Option<usize>,
        recherche_mm: Option<f64>,
    },
    /// Poses de l'en-tête.
    EnTete {},
}

/// B3.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "variante", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Mouvement {
    /// Coupe-coupe, concordance aux intersections.
    S2s {
        mise_a_jour: Option<MiseAJour>,
        balayages: Option<usize>,
        passe_haut_mm: Option<f64>,
        temporel: Option<f64>,
        temporel_robuste_mm: Option<f64>,
        temporel_robuste_depart_mm: Option<f64>,
        temporel_information: Option<f64>,
        ordre: Option<Ordre>,
    },
    /// Coupe-coupe, plusieurs graines fusionnées.
    S2sConsensus {
        fusion: Fusion,
        lancements: Option<usize>,
        balayages: Option<usize>,
        passe_haut_mm: Option<f64>,
        temporel: Option<f64>,
        temporel_robuste_mm: Option<f64>,
        temporel_robuste_depart_mm: Option<f64>,
        temporel_information: Option<f64>,
        ordre: Option<Ordre>,
    },
    /// Coupe-volume.
    S2v {
        similarite: Option<Similarite>,
        cycles: Option<usize>,
        temporel: Option<f64>,
        ordre: Option<Ordre>,
    },
    /// Poses figées d'un autre outil. Sans `fichier`, il est donné au lancement (`--poses-externes`), pour qu'un même plan serve à plusieurs sujets.
    PosesExternes {
        fichier: Option<PathBuf>,
        format: FormatDePoses,
    },
}

/// B3, ordre des mises à jour du coupe-coupe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum MiseAJour {
    GaussSeidel,
    Jacobi,
}

/// B3, fusion du consensus de graines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Fusion {
    Mediane,
    Centrale,
}

/// B3, similarité du coupe-volume.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Similarite {
    Ncc,
    Lncc,
}

/// B3, voisines temporelles d'une coupe : par indice, ou d'après `SliceTiming` du JSON voisin de chaque pile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Ordre {
    Indice,
    Json,
}

/// B3, format des poses externes (voir [`FormatPoses`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum FormatDePoses {
    Svrtk,
    Niftymic,
    Nesvor,
    Tsv,
}

/// B4.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "variante", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Rejet {
    Aucun {},
    /// Coupes de plus faible concordance écartées de la reconstruction.
    CoupesFaibles {
        fraction: f64,
    },
    /// Pixels et coupes incohérents avec le volume écartés, puis reconstruction refaite.
    Residus {
        tours: Option<usize>,
        seuil: Option<f64>,
    },
}

/// B5.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "variante", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Modele {
    PsfGaussienne { epaisseur: Option<Epaisseur> },
}

/// B5, épaisseur de coupe de la PSF : l'espacement, ou `SliceThickness` du JSON voisin de chaque pile.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Epaisseur {
    Espacement,
    Json,
}

/// B6.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "variante", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Representation {
    Tikhonov {
        alpha: Option<f64>,
    },
    Huber {
        alpha: Option<f64>,
        kappa: f64,
        tours: Option<usize>,
    },
}

/// B7.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "variante", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Grille {
    /// Boîte des masques de toutes les piles, plus une marge.
    Piles {
        resolution_mm: Option<f64>,
        marge_mm: Option<f64>,
        piles_min: Option<usize>,
    },
}

/// B8.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "variante", rename_all = "kebab-case", deny_unknown_fields)]
pub enum PostTraitement {
    Aucun {},
}

/// B9.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(tag = "variante", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Boucle {
    /// Premiers balayages sur des coupes floutées.
    GrosVersFin {
        sigma_pixels: Option<f64>,
        niveaux: Option<usize>,
        balayages: Option<usize>,
    },
    /// Pas de passe grossière.
    Directe {},
    /// Gros vers fin, puis cycles coupe-volume à partir des poses du coupe-coupe.
    RaffinementS2v {
        cycles: usize,
        resolution_mm: Option<f64>,
        sigma_pixels: Option<f64>,
        niveaux: Option<usize>,
        balayages: Option<usize>,
    },
}

/// Un plan traduit : tout ce qu'il faut pour lancer la chaîne existante.
#[derive(Debug, Clone)]
pub struct Chaine {
    /// Réglages de la reconstruction.
    pub config: ReconstructionConfig,
    /// Épaisseur de coupe de la PSF (B5).
    pub epaisseur: Epaisseur,
    /// Ordre d'acquisition des coupes (B3).
    pub ordre: Ordre,
    /// Poses figées d'un autre outil (B3) : fichier ou dossier, et format.
    pub poses_externes: Option<(PathBuf, FormatPoses)>,
}

/// `valeur`, ou `defaut` si elle est absente ; refusée si elle ne vérifie pas `ok`.
fn reel(
    cle: &str,
    valeur: Option<f64>,
    defaut: f64,
    ok: impl Fn(f64) -> bool,
    attendu: &str,
) -> Result<f64, ErreurPlan> {
    let v = valeur.unwrap_or(defaut);
    if v.is_finite() && ok(v) {
        Ok(v)
    } else {
        refus(format!("{cle} = {v} : {attendu} attendu"))
    }
}

/// Comme [`reel`], pour un nombre entier d'au moins `min`.
fn entier(cle: &str, valeur: Option<usize>, defaut: usize, min: usize) -> Result<usize, ErreurPlan> {
    let v = valeur.unwrap_or(defaut);
    if v >= min {
        Ok(v)
    } else {
        refus(format!("{cle} = {v} : au moins {min} attendu"))
    }
}

const POSITIF: &str = "nombre > 0";
const POSITIF_OU_NUL: &str = "nombre >= 0";

impl Plan {
    /// Plan vide : tous les défauts.
    pub fn vide() -> Plan {
        Plan {
            version: VERSION,
            masque: None,
            intensite: None,
            depart: None,
            mouvement: None,
            rejet: None,
            modele: None,
            representation: None,
            grille: None,
            post_traitement: None,
            boucle: None,
        }
    }

    /// Lit un plan TOML. Clé inconnue, variante inconnue ou réservée, autre version : refus.
    ///
    /// # Erreurs
    /// [`ErreurPlan`], avec la position dans le fichier quand la syntaxe ou une clé est en cause.
    pub fn lire(texte: &str) -> Result<Plan, ErreurPlan> {
        let brut: toml::Table = toml::from_str(texte).map_err(|e| ErreurPlan(e.to_string()))?;
        for (brique, cle, variante, etape) in RESERVEES {
            if brut.get(brique).and_then(|b| b.get(cle)).and_then(|v| v.as_str()) == Some(variante) {
                return refus(format!(
                    "[{brique}] {variante} : variante prévue, pas encore écrite ({etape})"
                ));
            }
        }
        let plan: Plan = toml::from_str(texte).map_err(|e| ErreurPlan(e.to_string()))?;
        plan.verifie_version()
    }

    /// Lit le plan complet d'un volume déjà reconstruit, dans l'objet `Bricks` de son fichier voisin (voir [`trace`]) : le relancer refait la même chaîne.
    ///
    /// # Erreurs
    /// [`ErreurPlan`] : JSON illisible, sans `Bricks.Plan`, ou d'une autre version.
    pub fn lire_trace(json: &str) -> Result<Plan, ErreurPlan> {
        let lu: serde_json::Value = serde_json::from_str(json).map_err(|e| ErreurPlan(e.to_string()))?;
        let Some(plan) = lu.pointer("/Bricks/Plan") else {
            return refus("pas d'objet Bricks.Plan dans ce fichier JSON : volume écrit sans --briques");
        };
        let plan: Plan = serde_json::from_value(plan.clone()).map_err(|e| ErreurPlan(e.to_string()))?;
        plan.verifie_version()
    }

    fn verifie_version(self) -> Result<Plan, ErreurPlan> {
        if self.version == VERSION {
            Ok(self)
        } else {
            refus(format!(
                "version = {} : seule la version {VERSION} est connue",
                self.version
            ))
        }
    }

    /// Traduit le plan vers les réglages de la chaîne. `poses` : fichier ou dossier de poses externes donné au lancement, quand le plan ne le nomme pas.
    ///
    /// # Erreurs
    /// [`ErreurPlan`] : valeur hors de son domaine, briques incompatibles, ou fichier de poses absent ou donné deux fois.
    pub fn resoudre(&self, poses: Option<&Path>) -> Result<Chaine, ErreurPlan> {
        let mut c = ReconstructionConfig::default();
        let mut chaine_ordre = Ordre::Indice;
        let mut poses_externes = None;

        // B3 d'abord : le mode de mouvement dit quelles autres briques ont un effet
        match &self.mouvement {
            None => {}
            Some(Mouvement::S2s {
                mise_a_jour,
                balayages,
                passe_haut_mm,
                temporel,
                temporel_robuste_mm,
                temporel_robuste_depart_mm,
                temporel_information,
                ordre,
            }) => {
                if *mise_a_jour == Some(MiseAJour::Jacobi) {
                    c.s2s_update = S2sUpdate::Jacobi;
                }
                coupe_coupe(
                    &mut c,
                    *balayages,
                    *passe_haut_mm,
                    [
                        *temporel,
                        *temporel_robuste_mm,
                        *temporel_robuste_depart_mm,
                        *temporel_information,
                    ],
                )?;
                chaine_ordre = ordre.unwrap_or(Ordre::Indice);
            }
            Some(Mouvement::S2sConsensus {
                fusion,
                lancements,
                balayages,
                passe_haut_mm,
                temporel,
                temporel_robuste_mm,
                temporel_robuste_depart_mm,
                temporel_information,
                ordre,
            }) => {
                c.s2s_consensus = match fusion {
                    Fusion::Mediane => S2sConsensus::Median,
                    Fusion::Centrale => S2sConsensus::Best,
                };
                c.s2s_consensus_runs = lancements.unwrap_or(c.s2s_consensus_runs);
                coupe_coupe(
                    &mut c,
                    *balayages,
                    *passe_haut_mm,
                    [
                        *temporel,
                        *temporel_robuste_mm,
                        *temporel_robuste_depart_mm,
                        *temporel_information,
                    ],
                )?;
                chaine_ordre = ordre.unwrap_or(Ordre::Indice);
            }
            Some(Mouvement::S2v {
                similarite,
                cycles,
                temporel,
                ordre,
            }) => {
                c.motion = Motion::SliceToVolume;
                if *similarite == Some(Similarite::Lncc) {
                    c.s2v_similarity = Similarity::Lncc;
                }
                c.s2v_cycles = entier("[mouvement] cycles", *cycles, c.s2v_cycles, 1)?;
                c.s2v_temporal_weight = reel(
                    "[mouvement] temporel",
                    *temporel,
                    c.s2v_temporal_weight,
                    |v| v >= 0.0,
                    POSITIF_OU_NUL,
                )?;
                chaine_ordre = ordre.unwrap_or(Ordre::Indice);
            }
            Some(Mouvement::PosesExternes { fichier, format }) => {
                let format = match format {
                    FormatDePoses::Svrtk => FormatPoses::Svrtk,
                    FormatDePoses::Niftymic => FormatPoses::Niftymic,
                    FormatDePoses::Nesvor => FormatPoses::Nesvor,
                    FormatDePoses::Tsv => FormatPoses::Tsv,
                };
                let chemin = match (fichier.as_deref(), poses) {
                    (Some(p), None) | (None, Some(p)) => p.to_path_buf(),
                    (Some(_), Some(_)) => return refus("[mouvement] fichier : déjà donné par --poses-externes"),
                    (None, None) => {
                        return refus("[mouvement] poses-externes : ni fichier dans le plan, ni --poses-externes")
                    }
                };
                poses_externes = Some((chemin, format));
            }
        }
        let externes = poses_externes.is_some();
        if poses.is_some() && !externes {
            return refus("--poses-externes demande [mouvement] variante = \"poses-externes\" dans le plan");
        }
        let s2v = c.motion == Motion::SliceToVolume;
        crate::pipeline::check_consensus(&c).map_err(|e| ErreurPlan(format!("[mouvement] {e}")))?;

        // B1
        let intensite = self.intensite.clone().unwrap_or_default();
        let biais = intensite.biais.unwrap_or(Biais::ChampParPile);
        if intensite.tours.is_some() && (s2v || externes) {
            return refus("[intensite] tours : sans effet avec [mouvement] s2v ou poses-externes");
        }
        if biais == Biais::Aucun && (intensite.tours.is_some() || intensite.reduction_min.is_some()) {
            return refus("[intensite] tours, reduction_min : sans effet avec biais = \"aucun\"");
        }
        c.s2s_bias_min_reduction = reel(
            "[intensite] reduction_min",
            intensite.reduction_min,
            c.s2s_bias_min_reduction,
            |v| v >= 0.0,
            POSITIF_OU_NUL,
        )?;
        if !s2v {
            c.s2s_bias_rounds = match biais {
                Biais::Aucun => 0,
                Biais::ChampParPile => entier("[intensite] tours", intensite.tours, c.s2s_bias_rounds, 1)?,
            };
        }
        c.slice_scale_rounds = match intensite.echelle.unwrap_or(Echelle::ParCoupe) {
            Echelle::ParCoupe => entier(
                "[intensite] tours_echelle",
                intensite.tours_echelle,
                c.slice_scale_rounds,
                1,
            )?,
            Echelle::Aucune if intensite.tours_echelle.is_some() => {
                return refus("[intensite] tours_echelle : sans effet avec echelle = \"aucune\"")
            }
            Echelle::Aucune => 0,
        };

        // B2
        if externes && self.depart.is_some() {
            return refus("[depart] : sans effet avec [mouvement] poses-externes, qui fige les poses");
        }
        let mut en_tete = false;
        match &self.depart {
            None => {}
            Some(Depart::PileEntiere {
                balayages,
                recherche_mm,
            }) => {
                c.s2s_block_levels = 1;
                alignement(&mut c, *balayages, *recherche_mm)?;
            }
            Some(Depart::Blocs {
                niveaux,
                balayages,
                recherche_mm,
            }) => {
                c.s2s_block_levels = entier("[depart] niveaux", Some(*niveaux), 0, 2)?;
                alignement(&mut c, *balayages, *recherche_mm)?;
            }
            Some(Depart::NccPile {
                niveaux,
                balayages,
                recherche_mm,
            }) => {
                c.stack_rotation_search = true;
                c.s2s_block_levels = entier("[depart] niveaux", *niveaux, 1, 1)?;
                alignement(&mut c, *balayages, *recherche_mm)?;
            }
            Some(Depart::EnTete {}) => {
                en_tete = true;
                if !s2v {
                    c.s2s_block_levels = 0;
                }
            }
        }
        if s2v {
            c.s2v_init = match (en_tete, biais) {
                (true, Biais::Aucun) => S2vInit::Header,
                (true, Biais::ChampParPile) => {
                    return refus(
                        "[depart] en-tete et [intensite] champ-par-pile : avec s2v, un départ depuis l'en-tête ne corrige pas le biais ; écrire biais = \"aucun\"",
                    )
                }
                (false, Biais::Aucun) => S2vInit::Stacks,
                (false, Biais::ChampParPile) => S2vInit::StacksBias,
            };
        }

        // B4
        match &self.rejet {
            None | Some(Rejet::Aucun {}) => {}
            Some(Rejet::CoupesFaibles { .. }) if s2v || externes => return refus(
                "[rejet] coupes-faibles : demande le coupe-coupe, sans effet avec [mouvement] s2v ou poses-externes",
            ),
            Some(Rejet::CoupesFaibles { fraction }) => {
                c.s2s_exclude_fraction = reel(
                    "[rejet] fraction",
                    Some(*fraction),
                    0.0,
                    |v| v > 0.0 && v < 1.0,
                    "nombre entre 0 et 1, exclus,",
                )?;
            }
            Some(Rejet::Residus { tours, seuil }) => {
                c.robust_rounds = entier("[rejet] tours", *tours, 1, 1)?;
                c.robust_threshold = reel("[rejet] seuil", *seuil, c.robust_threshold, |v| v > 0.0, POSITIF)?;
            }
        }

        // B5
        let Modele::PsfGaussienne { epaisseur } =
            self.modele.clone().unwrap_or(Modele::PsfGaussienne { epaisseur: None });

        // B6
        match &self.representation {
            None => {}
            Some(Representation::Tikhonov { alpha }) => {
                c.alpha = reel("[representation] alpha", *alpha, c.alpha, |v| v >= 0.0, POSITIF_OU_NUL)?;
            }
            Some(Representation::Huber { alpha, kappa, tours }) => {
                c.alpha = reel("[representation] alpha", *alpha, c.alpha, |v| v > 0.0, POSITIF)?;
                c.edge_kappa = reel("[representation] kappa", Some(*kappa), 0.0, |v| v > 0.0, POSITIF)?;
                c.edge_outer = entier("[representation] tours", *tours, c.edge_outer, 1)?;
            }
        }

        // B7
        if let Some(Grille::Piles {
            resolution_mm,
            marge_mm,
            piles_min,
        }) = &self.grille
        {
            c.resolution_mm = reel(
                "[grille] resolution_mm",
                *resolution_mm,
                c.resolution_mm,
                |v| v > 0.0,
                POSITIF,
            )?;
            c.margin_mm = reel(
                "[grille] marge_mm",
                *marge_mm,
                c.margin_mm,
                |v| v >= 0.0,
                POSITIF_OU_NUL,
            )?;
            c.min_stack_coverage = entier("[grille] piles_min", *piles_min, c.min_stack_coverage, 1)?;
        }

        // B9
        if self.boucle.is_some() && (s2v || externes) {
            return refus(
                "[boucle] : sans effet avec [mouvement] s2v (sa boucle se règle par cycles) ou poses-externes",
            );
        }
        match &self.boucle {
            None => {}
            Some(Boucle::Directe {}) => c.s2s_coarse_sigma_pixels = 0.0,
            Some(Boucle::GrosVersFin {
                sigma_pixels,
                niveaux,
                balayages,
            }) => gros_vers_fin(&mut c, *sigma_pixels, *niveaux, *balayages)?,
            Some(Boucle::RaffinementS2v {
                cycles,
                resolution_mm,
                sigma_pixels,
                niveaux,
                balayages,
            }) => {
                gros_vers_fin(&mut c, *sigma_pixels, *niveaux, *balayages)?;
                c.s2v_refine_cycles = entier("[boucle] cycles", Some(*cycles), 0, 1)?;
                c.s2v_refine_resolution_mm = reel(
                    "[boucle] resolution_mm",
                    *resolution_mm,
                    c.s2v_refine_resolution_mm,
                    |v| v > 0.0,
                    POSITIF,
                )?;
            }
        }
        Ok(Chaine {
            config: c,
            epaisseur: epaisseur.unwrap_or(Epaisseur::Espacement),
            ordre: chaine_ordre,
            poses_externes,
        })
    }
}

impl Chaine {
    /// Plan **complet** qui redonne cette chaîne : chaque brique et chaque réglage qui a un effet y est écrit, défauts compris. Pour une chaîne issue de [`Plan::resoudre`] (la ligne de commande sait
    /// aussi écrire des réglages sans effet, qu'un plan refuse et que cette description omet).
    pub fn plan_complet(&self) -> Plan {
        // décomposition sans `..` : un champ ajouté à la configuration sans sa brique ne compile pas
        let ReconstructionConfig {
            motion,
            resolution_mm,
            margin_mm,
            alpha,
            min_stack_coverage,
            edge_kappa,
            edge_outer,
            s2s_sweeps,
            s2s_update,
            s2s_consensus,
            s2s_consensus_runs,
            s2s_coarse_sigma_pixels,
            s2s_coarse_sweeps,
            s2s_coarse_levels,
            s2s_highpass_mm,
            s2s_block_levels,
            stack_rotation_search,
            s2s_block_sweeps,
            s2s_block_search_mm,
            s2s_bias_rounds,
            s2s_bias_min_reduction,
            s2s_temporal_weight,
            s2s_temporal_robust_mm,
            s2s_temporal_robust_start_mm,
            s2s_temporal_info_exponent,
            s2s_exclude_fraction,
            s2v_refine_cycles,
            s2v_refine_resolution_mm,
            s2v_cycles,
            s2v_init,
            s2v_temporal_weight,
            s2v_similarity,
            robust_rounds,
            robust_threshold,
            slice_scale_rounds,
            // hors des briques : répétition, mesure, exécution, arrêt numérique, réglages fins du coupe-volume (F5.1.1)
            s2s_seed: _,
            s2s_anchor_stack: _,
            s2s_block_parallel_gradient: _,
            s2v_batched: _,
            s2v_skip_unused_reconstructions: _,
            cg_max_iterations: _,
            cg_tolerance: _,
            s2v_extra_starts: _,
            s2v_start_amplitude_mm: _,
            s2v_suspect_ncc: _,
            s2v_leave_slice_out: _,
        } = &self.config;
        let externes = self.poses_externes.is_some();
        let s2v = !externes && *motion == Motion::SliceToVolume;
        let s2s = !externes && !s2v;
        let biais = if s2v {
            *s2v_init == S2vInit::StacksBias
        } else {
            *s2s_bias_rounds > 0
        };
        // `temporel_*` : sans effet, donc absents, avec un poids nul
        let temporel_actif = |v: &f64| (*s2s_temporal_weight > 0.0).then_some(*v);
        let mouvement = match (&self.poses_externes, motion, s2s_consensus) {
            (Some((fichier, format)), _, _) => Mouvement::PosesExternes {
                fichier: Some(fichier.clone()),
                format: match format {
                    FormatPoses::Svrtk => FormatDePoses::Svrtk,
                    FormatPoses::Niftymic => FormatDePoses::Niftymic,
                    FormatPoses::Nesvor => FormatDePoses::Nesvor,
                    FormatPoses::Tsv => FormatDePoses::Tsv,
                },
            },
            (None, Motion::SliceToVolume, _) => Mouvement::S2v {
                similarite: Some(match s2v_similarity {
                    Similarity::Ncc => Similarite::Ncc,
                    Similarity::Lncc => Similarite::Lncc,
                }),
                cycles: Some(*s2v_cycles),
                temporel: Some(*s2v_temporal_weight),
                ordre: Some(self.ordre),
            },
            (None, Motion::SliceToSlice, S2sConsensus::None) => Mouvement::S2s {
                mise_a_jour: Some(match s2s_update {
                    S2sUpdate::GaussSeidel => MiseAJour::GaussSeidel,
                    S2sUpdate::Jacobi => MiseAJour::Jacobi,
                }),
                balayages: Some(*s2s_sweeps),
                passe_haut_mm: Some(*s2s_highpass_mm),
                temporel: Some(*s2s_temporal_weight),
                temporel_robuste_mm: temporel_actif(s2s_temporal_robust_mm),
                temporel_robuste_depart_mm: temporel_actif(s2s_temporal_robust_start_mm),
                temporel_information: temporel_actif(s2s_temporal_info_exponent),
                ordre: Some(self.ordre),
            },
            (None, Motion::SliceToSlice, S2sConsensus::Median | S2sConsensus::Best) => Mouvement::S2sConsensus {
                fusion: if *s2s_consensus == S2sConsensus::Median {
                    Fusion::Mediane
                } else {
                    Fusion::Centrale
                },
                lancements: Some(*s2s_consensus_runs),
                balayages: Some(*s2s_sweeps),
                passe_haut_mm: Some(*s2s_highpass_mm),
                temporel: Some(*s2s_temporal_weight),
                temporel_robuste_mm: temporel_actif(s2s_temporal_robust_mm),
                temporel_robuste_depart_mm: temporel_actif(s2s_temporal_robust_start_mm),
                temporel_information: temporel_actif(s2s_temporal_info_exponent),
                ordre: Some(self.ordre),
            },
        };
        let (balayages, recherche_mm) = (Some(*s2s_block_sweeps), Some(*s2s_block_search_mm));
        let depart = if s2v && *s2v_init == S2vInit::Header || !s2v && *s2s_block_levels == 0 {
            Depart::EnTete {}
        } else if *stack_rotation_search {
            Depart::NccPile {
                niveaux: Some(*s2s_block_levels),
                balayages,
                recherche_mm,
            }
        } else if *s2s_block_levels <= 1 {
            Depart::PileEntiere {
                balayages,
                recherche_mm,
            }
        } else {
            Depart::Blocs {
                niveaux: *s2s_block_levels,
                balayages,
                recherche_mm,
            }
        };
        let (sigma_pixels, niveaux, balayages) = (
            Some(*s2s_coarse_sigma_pixels),
            Some(*s2s_coarse_levels),
            Some(*s2s_coarse_sweeps),
        );
        let boucle = if *s2v_refine_cycles > 0 {
            Boucle::RaffinementS2v {
                cycles: *s2v_refine_cycles,
                resolution_mm: Some(*s2v_refine_resolution_mm),
                sigma_pixels,
                niveaux,
                balayages,
            }
        } else if *s2s_coarse_sigma_pixels > 0.0 {
            Boucle::GrosVersFin {
                sigma_pixels,
                niveaux,
                balayages,
            }
        } else {
            Boucle::Directe {}
        };
        Plan {
            version: VERSION,
            masque: Some(Masque::Fourni {}),
            intensite: Some(Intensite {
                biais: Some(if biais { Biais::ChampParPile } else { Biais::Aucun }),
                tours: (s2s && biais).then_some(*s2s_bias_rounds),
                reduction_min: biais.then_some(*s2s_bias_min_reduction),
                echelle: Some(if *slice_scale_rounds > 0 {
                    Echelle::ParCoupe
                } else {
                    Echelle::Aucune
                }),
                tours_echelle: (*slice_scale_rounds > 0).then_some(*slice_scale_rounds),
            }),
            depart: (!externes).then_some(depart),
            mouvement: Some(mouvement),
            rejet: Some(match (*robust_rounds, *s2s_exclude_fraction) {
                (0, 0.0) => Rejet::Aucun {},
                (0, fraction) => Rejet::CoupesFaibles { fraction },
                (tours, _) => Rejet::Residus {
                    tours: Some(tours),
                    seuil: Some(*robust_threshold),
                },
            }),
            modele: Some(Modele::PsfGaussienne {
                epaisseur: Some(self.epaisseur),
            }),
            representation: Some(if *edge_kappa > 0.0 {
                Representation::Huber {
                    alpha: Some(*alpha),
                    kappa: *edge_kappa,
                    tours: Some(*edge_outer),
                }
            } else {
                Representation::Tikhonov { alpha: Some(*alpha) }
            }),
            grille: Some(Grille::Piles {
                resolution_mm: Some(*resolution_mm),
                marge_mm: Some(*margin_mm),
                piles_min: Some(*min_stack_coverage),
            }),
            post_traitement: Some(PostTraitement::Aucun {}),
            boucle: s2s.then_some(boucle),
        }
    }
}

/// Empreinte SHA-256 d'un fichier de plan, en hexadécimal minuscule.
pub fn empreinte(octets: &[u8]) -> String {
    Sha256::digest(octets).iter().map(|o| format!("{o:02x}")).collect()
}

/// Objet `Bricks` du fichier voisin du volume : empreinte du fichier donné à `--briques`, et plan complet ([`Chaine::plan_complet`]), défauts compris, dans l'ordre des briques. [`Plan::lire_trace`] le relit.
pub fn trace(chaine: &Chaine, empreinte: &str) -> Json {
    let plan =
        serde_json::to_value(chaine.plan_complet()).expect("un plan n'a que des clés textuelles et des nombres finis");
    Json::objet([("PlanSha256", Json::texte(empreinte)), ("Plan", en_json(&plan))])
}

/// Ordre d'écriture des clés : version, briques de B0 à B9, et `variante` en tête de chaque brique ; les autres clés suivent, par ordre alphabétique.
const ORDRE: [&str; 12] = [
    "version",
    "masque",
    "intensite",
    "depart",
    "mouvement",
    "rejet",
    "modele",
    "representation",
    "grille",
    "post_traitement",
    "boucle",
    "variante",
];

/// Valeur de `serde_json` vers [`Json`] ; les clés absentes du plan (`null`) sont omises.
fn en_json(v: &serde_json::Value) -> Json {
    use serde_json::Value;
    match v {
        Value::Null => Json::Null,
        Value::Bool(b) => Json::Bool(*b),
        Value::Number(n) => n
            .as_i64()
            .map_or_else(|| Json::Nombre(n.as_f64().unwrap_or(f64::NAN)), Json::Entier),
        Value::String(t) => Json::texte(t),
        Value::Array(l) => Json::Liste(l.iter().map(en_json).collect()),
        Value::Object(o) => {
            let mut paires: Vec<(&String, &Value)> = o.iter().filter(|(_, v)| !v.is_null()).collect();
            paires.sort_by_key(|(cle, _)| (ORDRE.iter().position(|o| o == cle).unwrap_or(ORDRE.len()), cle.as_str()));
            Json::Objet(paires.into_iter().map(|(cle, v)| (cle.clone(), en_json(v))).collect())
        }
    }
}

/// Réglages communs aux deux variantes coupe-coupe ; `temporel` : poids, échelle robuste, échelle robuste de départ, exposant d'information.
fn coupe_coupe(
    c: &mut ReconstructionConfig,
    balayages: Option<usize>,
    passe_haut_mm: Option<f64>,
    temporel: [Option<f64>; 4],
) -> Result<(), ErreurPlan> {
    let nul = |v: f64| v >= 0.0;
    c.s2s_sweeps = entier("[mouvement] balayages", balayages, c.s2s_sweeps, 1)?;
    c.s2s_highpass_mm = reel(
        "[mouvement] passe_haut_mm",
        passe_haut_mm,
        c.s2s_highpass_mm,
        nul,
        POSITIF_OU_NUL,
    )?;
    let [poids, robuste, depart, information] = temporel;
    c.s2s_temporal_weight = reel(
        "[mouvement] temporel",
        poids,
        c.s2s_temporal_weight,
        nul,
        POSITIF_OU_NUL,
    )?;
    if c.s2s_temporal_weight == 0.0 && (robuste.is_some() || depart.is_some() || information.is_some()) {
        return refus("[mouvement] temporel_* : sans effet avec temporel = 0");
    }
    c.s2s_temporal_robust_mm = reel(
        "[mouvement] temporel_robuste_mm",
        robuste,
        c.s2s_temporal_robust_mm,
        nul,
        POSITIF_OU_NUL,
    )?;
    c.s2s_temporal_robust_start_mm = reel(
        "[mouvement] temporel_robuste_depart_mm",
        depart,
        c.s2s_temporal_robust_start_mm,
        nul,
        POSITIF_OU_NUL,
    )?;
    c.s2s_temporal_info_exponent = reel(
        "[mouvement] temporel_information",
        information,
        c.s2s_temporal_info_exponent,
        nul,
        POSITIF_OU_NUL,
    )?;
    Ok(())
}

/// Réglages de l'alignement par blocs (B2).
fn alignement(
    c: &mut ReconstructionConfig,
    balayages: Option<usize>,
    recherche_mm: Option<f64>,
) -> Result<(), ErreurPlan> {
    c.s2s_block_sweeps = entier("[depart] balayages", balayages, c.s2s_block_sweeps, 1)?;
    c.s2s_block_search_mm = reel(
        "[depart] recherche_mm",
        recherche_mm,
        c.s2s_block_search_mm,
        |v| v >= 0.0,
        POSITIF_OU_NUL,
    )?;
    Ok(())
}

/// Réglages de la passe grossière du coupe-coupe (B9).
fn gros_vers_fin(
    c: &mut ReconstructionConfig,
    sigma_pixels: Option<f64>,
    niveaux: Option<usize>,
    balayages: Option<usize>,
) -> Result<(), ErreurPlan> {
    c.s2s_coarse_sigma_pixels = reel(
        "[boucle] sigma_pixels",
        sigma_pixels,
        c.s2s_coarse_sigma_pixels,
        |v| v > 0.0,
        POSITIF,
    )?;
    c.s2s_coarse_levels = entier("[boucle] niveaux", niveaux, c.s2s_coarse_levels, 1)?;
    c.s2s_coarse_sweeps = entier("[boucle] balayages", balayages, c.s2s_coarse_sweeps, 1)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chaine(corps: &str) -> Result<Chaine, ErreurPlan> {
        Plan::lire(&format!("version = 1\n{corps}"))?.resoudre(None)
    }

    /// Un entier TOML et le réel de même valeur sont le même réglage.
    fn nombre(v: &toml::Value) -> toml::Value {
        v.as_integer().map_or(v.clone(), |n| toml::Value::Float(n as f64))
    }

    /// Égalité champ par champ : `Debug` écrit tous les champs, et un `f64` avec tous ses chiffres.
    fn texte(c: &Chaine) -> String {
        format!("{c:?}")
    }

    /// Un plan vide et le plan par défaut complet donnent `ReconstructionConfig::default()`, l'espacement, l'ordre des indices et aucune pose externe ; le plan affiché par `medx svr briques` écrit
    /// chaque réglage qui a un effet, à sa valeur par défaut.
    #[test]
    fn the_empty_plan_and_the_default_plan_are_the_default_configuration() {
        let vide = chaine("").unwrap();
        assert_eq!(
            format!("{:?}", vide.config),
            format!("{:?}", ReconstructionConfig::default())
        );
        assert_eq!((vide.epaisseur, vide.ordre), (Epaisseur::Espacement, Ordre::Indice));
        assert!(vide.poses_externes.is_none());
        let defaut = Plan::lire(PLAN_PAR_DEFAUT).unwrap();
        assert_eq!(texte(&defaut.resoudre(None).unwrap()), texte(&vide));
        assert_eq!(defaut, vide.plan_complet());
    }

    /// Le plan complet d'une chaîne, écrit en TOML et relu, redonne la même chaîne, pour chaque variante et avec des réglages différents des défauts.
    #[test]
    fn the_complete_plan_gives_the_same_chain_back() {
        let temporel = "temporel = 0.02\ntemporel_robuste_mm = 2\ntemporel_robuste_depart_mm = 5\ntemporel_information = 0.5\nordre = \"json\"";
        let plans = [
            String::new(),
            "[intensite]\nbiais = \"aucun\"\nechelle = \"aucune\"".into(),
            "[intensite]\ntours = 2\nreduction_min = 0\ntours_echelle = 3".into(),
            "[depart]\nvariante = \"pile-entiere\"\nbalayages = 4\nrecherche_mm = 0".into(),
            "[depart]\nvariante = \"blocs\"\nniveaux = 3\nbalayages = 1\nrecherche_mm = 6".into(),
            "[depart]\nvariante = \"en-tete\"".into(),
            format!("[mouvement]\nvariante = \"s2s\"\nmise_a_jour = \"jacobi\"\nbalayages = 5\npasse_haut_mm = 0\n{temporel}"),
            "[mouvement]\nvariante = \"s2s\"\ntemporel = 0".into(),
            format!("[mouvement]\nvariante = \"s2s-consensus\"\nfusion = \"mediane\"\nlancements = 5\nbalayages = 2\npasse_haut_mm = 10\n{temporel}"),
            "[mouvement]\nvariante = \"s2s-consensus\"\nfusion = \"centrale\"\nlancements = 2".into(),
            "[mouvement]\nvariante = \"s2v\"".into(),
            "[mouvement]\nvariante = \"s2v\"\nsimilarite = \"lncc\"\ncycles = 2\ntemporel = 0\nordre = \"json\"\n[intensite]\nbiais = \"aucun\"\n[depart]\nvariante = \"blocs\"\nniveaux = 2".into(),
            "[mouvement]\nvariante = \"s2v\"\n[intensite]\nbiais = \"aucun\"\n[depart]\nvariante = \"en-tete\"".into(),
            "[mouvement]\nvariante = \"poses-externes\"\nformat = \"svrtk\"\nfichier = \"dossier\"".into(),
            "[mouvement]\nvariante = \"poses-externes\"\nformat = \"niftymic\"\nfichier = \"a\"\n[intensite]\nbiais = \"aucun\"".into(),
            "[mouvement]\nvariante = \"poses-externes\"\nformat = \"nesvor\"\nfichier = \"a\"\n[intensite]\nreduction_min = 0.3".into(),
            "[mouvement]\nvariante = \"poses-externes\"\nformat = \"tsv\"\nfichier = \"a\"".into(),
            "[rejet]\nvariante = \"aucun\"".into(),
            "[rejet]\nvariante = \"coupes-faibles\"\nfraction = 0.1".into(),
            "[rejet]\nvariante = \"residus\"\ntours = 2\nseuil = 4".into(),
            "[modele]\nvariante = \"psf-gaussienne\"\nepaisseur = \"json\"".into(),
            "[representation]\nvariante = \"tikhonov\"\nalpha = 0.1".into(),
            "[representation]\nvariante = \"huber\"\nalpha = 0.03\nkappa = 1.5\ntours = 2".into(),
            "[grille]\nvariante = \"piles\"\nresolution_mm = 0.5\nmarge_mm = 0\npiles_min = 1".into(),
            "[boucle]\nvariante = \"gros-vers-fin\"\nsigma_pixels = 2\nniveaux = 1\nbalayages = 1".into(),
            "[boucle]\nvariante = \"directe\"".into(),
            "[boucle]\nvariante = \"raffinement-s2v\"\ncycles = 2\nresolution_mm = 1.5\nsigma_pixels = 0.5\nniveaux = 3\nbalayages = 2".into(),
        ];
        let mut vues = std::collections::HashSet::new();
        for p in &plans {
            let c = chaine(p).unwrap_or_else(|e| panic!("{p}\n{e}"));
            vues.insert(texte(&c));
            let ecrit = toml::to_string(&c.plan_complet()).unwrap();
            // chaque réglage du plan de départ se retrouve, à la même valeur, dans le plan complet : aucun n'est perdu en route
            let complet: toml::Table = toml::from_str(&ecrit).unwrap();
            for (brique, reglages) in &toml::from_str::<toml::Table>(p).unwrap() {
                for (cle, v) in reglages.as_table().unwrap() {
                    assert_eq!(nombre(&complet[brique][cle]), nombre(v), "[{brique}] {cle}");
                }
            }
            let relu = Plan::lire(&ecrit).unwrap_or_else(|e| panic!("{ecrit}\n{e}"));
            assert_eq!(texte(&relu.resoudre(None).unwrap()), texte(&c), "{p}");
            let json = Json::objet([("Bricks", trace(&c, "00"))]).en_texte();
            let relu = Plan::lire_trace(&json).unwrap_or_else(|e| panic!("{json}\n{e}"));
            assert_eq!(texte(&relu.resoudre(None).unwrap()), texte(&c), "{json}");
        }
        // le plan vide et `rejet aucun` sont la même chaîne ; toutes les autres sont différentes
        assert_eq!(vues.len(), plans.len() - 1);
    }

    /// Chaque refus nomme la brique ou la clé en cause.
    #[test]
    fn the_plan_refuses_unknown_keys_and_combinations_without_effect() {
        let s2v = "[mouvement]\nvariante = \"s2v\"\n";
        let externes = "[mouvement]\nvariante = \"poses-externes\"\nformat = \"tsv\"\nfichier = \"a\"\n";
        let s2s = "[mouvement]\nvariante = \"s2s\"\n";
        let faibles = "[rejet]\nvariante = \"coupes-faibles\"\nfraction = 0.1\n";
        let raffinement = "[boucle]\nvariante = \"raffinement-s2v\"\ncycles = 1\n";
        let en_tete = "[depart]\nvariante = \"en-tete\"\n";
        let cas: Vec<(String, &str)> = vec![
            // fichier
            ("autre = 1".into(), "autre"),
            ("[brique]\nx = 1".into(), "brique"),
            ("[grille]\nvariante = \"piles\"\nresolution = 1".into(), "resolution"),
            ("[masque]\nvariante = \"fourni\"\nx = 1".into(), "x"),
            ("[intensite]\nbias = \"aucun\"".into(), "bias"),
            ("[mouvement]\nvariante = \"svort\"".into(), "svort"),
            ("[mouvement]\nbalayages = 3".into(), "variante"),
            (
                "[mouvement]\nvariante = \"s2s-consensus\"\nfusion = \"mediane\"\nmise_a_jour = \"jacobi\"".into(),
                "mise_a_jour",
            ),
            // une clé d'une autre variante
            (format!("{s2v}balayages = 2"), "balayages"),
            (format!("{externes}temporel = 0.1"), "temporel"),
            // valeurs
            (format!("{s2s}balayages = 0"), "[mouvement] balayages"),
            (format!("{s2s}temporel = -1"), "[mouvement] temporel"),
            (format!("{s2s}temporel = nan"), "[mouvement] temporel"),
            (format!("{s2s}passe_haut_mm = -1"), "[mouvement] passe_haut_mm"),
            (format!("{s2v}cycles = 0"), "[mouvement] cycles"),
            ("[intensite]\ntours = 0".into(), "[intensite] tours"),
            ("[intensite]\ntours_echelle = 0".into(), "[intensite] tours_echelle"),
            ("[intensite]\nreduction_min = -0.1".into(), "[intensite] reduction_min"),
            ("[depart]\nvariante = \"blocs\"\nniveaux = 1".into(), "[depart] niveaux"),
            (
                "[depart]\nvariante = \"pile-entiere\"\nbalayages = 0".into(),
                "[depart] balayages",
            ),
            (
                "[rejet]\nvariante = \"coupes-faibles\"\nfraction = 0".into(),
                "[rejet] fraction",
            ),
            (
                "[rejet]\nvariante = \"coupes-faibles\"\nfraction = 1".into(),
                "[rejet] fraction",
            ),
            ("[rejet]\nvariante = \"residus\"\ntours = 0".into(), "[rejet] tours"),
            ("[rejet]\nvariante = \"residus\"\nseuil = 0".into(), "[rejet] seuil"),
            (
                "[representation]\nvariante = \"tikhonov\"\nalpha = -1".into(),
                "[representation] alpha",
            ),
            (
                "[representation]\nvariante = \"huber\"\nkappa = 0".into(),
                "[representation] kappa",
            ),
            (
                "[grille]\nvariante = \"piles\"\nresolution_mm = 0".into(),
                "[grille] resolution_mm",
            ),
            (
                "[grille]\nvariante = \"piles\"\npiles_min = 0".into(),
                "[grille] piles_min",
            ),
            (
                "[boucle]\nvariante = \"gros-vers-fin\"\nsigma_pixels = 0".into(),
                "[boucle] sigma_pixels",
            ),
            (
                "[boucle]\nvariante = \"raffinement-s2v\"\ncycles = 0".into(),
                "[boucle] cycles",
            ),
            // combinaisons
            (
                "[mouvement]\nvariante = \"s2s-consensus\"\nfusion = \"mediane\"\nlancements = 2".into(),
                "[mouvement]",
            ),
            (
                "[mouvement]\nvariante = \"s2s-consensus\"\nfusion = \"centrale\"\nlancements = 1".into(),
                "[mouvement]",
            ),
            (format!("{s2s}temporel = 0\ntemporel_robuste_mm = 1"), "temporel_*"),
            ("[intensite]\nbiais = \"aucun\"\ntours = 1".into(), "[intensite] tours"),
            (
                "[intensite]\nbiais = \"aucun\"\nreduction_min = 0.1".into(),
                "[intensite] tours, reduction_min",
            ),
            (
                "[intensite]\nechelle = \"aucune\"\ntours_echelle = 1".into(),
                "[intensite] tours_echelle",
            ),
            (format!("{s2v}[intensite]\ntours = 1"), "[intensite] tours"),
            (format!("{externes}[intensite]\ntours = 1"), "[intensite] tours"),
            (
                format!("{s2v}{en_tete}"),
                "[depart] en-tete et [intensite] champ-par-pile",
            ),
            (format!("{externes}{en_tete}"), "[depart]"),
            (format!("{s2v}{faibles}"), "[rejet] coupes-faibles"),
            (format!("{externes}{faibles}"), "[rejet] coupes-faibles"),
            (format!("{s2v}{raffinement}"), "[boucle]"),
            (format!("{externes}{raffinement}"), "[boucle]"),
            (format!("{externes}[boucle]\nvariante = \"directe\""), "[boucle]"),
        ];
        for (corps, attendu) in &cas {
            match chaine(corps) {
                Err(e) => assert!(e.0.contains(attendu), "{corps}\n→ {e}\nattendu : {attendu}"),
                Ok(_) => panic!("accepté : {corps}"),
            }
        }
        assert!(Plan::lire("").is_err(), "version absente");
        assert!(Plan::lire("version = 2").unwrap_err().0.contains("version = 2"));
        // chaque variante réservée est refusée avec son étape, et non comme une faute de frappe
        for (brique, cle, variante, etape) in RESERVEES {
            let e = chaine(&format!("[{brique}]\n{cle} = \"{variante}\"")).unwrap_err().0;
            assert!(e.contains("pas encore écrite") && e.contains(etape), "{e}");
        }
    }

    /// `Bricks` : empreinte, puis briques dans l'ordre B0 à B9 et `variante` en tête, sans clé vide ; un JSON sans `Bricks` ou d'une autre version est refusé.
    #[test]
    fn the_trace_lists_the_bricks_in_order() {
        assert_eq!(
            empreinte(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let json = trace(&chaine("[mouvement]\nvariante = \"s2v\"").unwrap(), "00ff").en_texte();
        assert!(!json.contains("null") && !json.contains("\"boucle\""), "{json}");
        let place = |cle: &str| {
            json.find(&format!("\"{cle}\""))
                .unwrap_or_else(|| panic!("{cle} absent de {json}"))
        };
        let ordre: Vec<usize> = [
            "PlanSha256",
            "Plan",
            "version",
            "masque",
            "intensite",
            "depart",
            "mouvement",
            "rejet",
        ]
        .iter()
        .chain(&["modele", "representation", "grille", "post_traitement"])
        .map(|c| place(c))
        .collect();
        assert!(ordre.is_sorted(), "{json}");
        assert!(json.contains("\"mouvement\": {\n      \"variante\": \"s2v\""), "{json}");
        assert!(Plan::lire_trace("{}").unwrap_err().0.contains("Bricks"));
        assert!(Plan::lire_trace("{\"Bricks\": {\"Plan\": {\"version\": 2}}}")
            .unwrap_err()
            .0
            .contains("version = 2"));
    }

    /// Le fichier de poses vient du plan ou du lancement, jamais des deux, et seulement avec la variante qui le lit.
    #[test]
    fn the_external_poses_come_from_the_plan_or_from_the_call() {
        let lire = |corps: &str| Plan::lire(&format!("version = 1\n{corps}")).unwrap();
        let sans = "[mouvement]\nvariante = \"poses-externes\"\nformat = \"tsv\"";
        let avec = format!("{sans}\nfichier = \"plan.tsv\"");
        let appel = Some(Path::new("appel.tsv"));
        let attendu = |p: &str| Some((PathBuf::from(p), FormatPoses::Tsv));
        assert_eq!(lire(sans).resoudre(appel).unwrap().poses_externes, attendu("appel.tsv"));
        assert_eq!(lire(&avec).resoudre(None).unwrap().poses_externes, attendu("plan.tsv"));
        assert!(lire(&avec).resoudre(appel).is_err());
        assert!(lire(sans).resoudre(None).is_err());
        assert!(lire("").resoudre(appel).is_err());
    }
}
