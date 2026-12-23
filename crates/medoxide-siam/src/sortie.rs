//! Sorties de `medx siam` : chemins (BIDS ou libres) et conversion d'un résultat de SIAM vers le contrat de données
//! d'oxide (`docs/donnees.md` de guioxide).
//!
//! En BIDS, pour chaque `*_T2w.nii.gz` de la session, dans `<étude>/derivatives/medx-siam/sub-X[/ses-Y]/anat/` :
//! `<entités>_desc-siam_dseg.nii.gz` (étiquettes), `…_dseg.tsv` (leur table), `…_dseg.json` (réglages),
//! `<entités>_desc-siam_mask.nii.gz` (masque du cerveau) et, sur demande, `…_probseg.nii.gz` (probabilités) et une image
//! `<entités>_desc-siam<Région>_dseg.nii.gz` par région.

use crate::etiquettes::{dseg_tsv, est_du_cerveau, ETIQUETTES};
use crate::{erreur_fichier, SiamError};
use medoxide_core::bids::{self, dossier_derive, entites_de_pile, nom_de_pile, piles_bids};
use medoxide_core::masque::plus_grande_composante;
use medoxide_core::{affine_nifti, contrat, read_volume, volume_info, CoreError};
use ndarray::Array3;
use std::path::{Path, PathBuf};

/// Écart toléré entre l'affine de l'image et celle que SIAM réécrit (passage par `f32`), en mm.
const TOLERANCE_AFFINE: f64 = 1e-2;

/// Fichiers à écrire pour une image.
#[derive(Debug, Clone, PartialEq)]
pub struct Fichiers {
    /// Étiquettes des tissus (`uint8`, grille de l'image). Table et réglages vont à côté, en `.tsv` et `.json`.
    pub etiquettes: PathBuf,
    /// Masque du cerveau (`uint8`, 0 ou 1), s'il est demandé.
    pub masque: Option<PathBuf>,
    /// Probabilités par classe (NIfTI vectoriel à 5 axes, comme SIAM les écrit), écrites seulement avec [`crate::Options::probabilites`].
    pub probabilites: PathBuf,
    /// Chemin des fichiers d'une région, sans son nom : dossier et début, puis fin avant l'extension.
    region: (PathBuf, String, &'static str),
}

impl Fichiers {
    /// Fichiers hors BIDS : tout est à côté du fichier d'étiquettes donné (`<nom>.tsv`, `<nom>.json`,
    /// `<nom>_probseg.nii.gz`, `<nom>_<Région>.nii.gz`) ; le masque seulement s'il a un chemin.
    pub fn libres(etiquettes: &Path, masque: Option<&Path>) -> Fichiers {
        let base = nom_de_pile(etiquettes);
        let dossier = etiquettes.parent().unwrap_or(Path::new("")).to_path_buf();
        Fichiers {
            etiquettes: etiquettes.to_path_buf(),
            masque: masque.map(Path::to_path_buf),
            probabilites: dossier.join(format!("{base}_probseg.nii.gz")),
            region: (dossier, format!("{base}_"), ""),
        }
    }

    /// Fichiers BIDS d'une image dans le dossier `anat` des dérivées.
    fn bids(anat: &Path, image: &Path) -> Fichiers {
        let base = format!("{}{}", entites_de_pile(image), contrat::SUFFIXE_SIAM);
        Fichiers {
            etiquettes: anat.join(format!("{base}_dseg.nii.gz")),
            masque: Some(anat.join(format!("{base}_mask.nii.gz"))),
            probabilites: anat.join(format!("{base}_probseg.nii.gz")),
            region: (anat.to_path_buf(), base, "_dseg"),
        }
    }

    /// Fichier voisin des étiquettes, d'extension `extension` (`tsv`, `json`).
    pub fn voisin(&self, extension: &str) -> PathBuf {
        self.etiquettes
            .with_file_name(format!("{}.{extension}", nom_de_pile(&self.etiquettes)))
    }

    /// Fichier d'une région (`reg_GM_Allen` dans SIAM : `GMAllen`), d'extension `extension`.
    pub fn region(&self, region: &str, extension: &str) -> PathBuf {
        let (dossier, debut, fin) = &self.region;
        let nom: String = region.chars().filter(char::is_ascii_alphanumeric).collect();
        dossier.join(format!("{debut}{nom}{fin}.{extension}"))
    }
}

/// Une image à segmenter et où écrire ses résultats.
#[derive(Debug, Clone, PartialEq)]
pub struct Tache {
    /// Image 3D (NIfTI), de contraste quelconque.
    pub image: PathBuf,
    /// Ses résultats.
    pub fichiers: Fichiers,
}

/// Images à segmenter pour un participant (et une session) : toutes les `*_T2w.nii.gz` de `anat/`, triées par nom. Rend
/// aussi la racine du pipeline (`<étude>/derivatives/medx-siam`), où va `dataset_description.json`.
///
/// # Erreurs
/// [`SiamError::Bids`] : identifiant invalide, dossier illisible, aucune image.
pub fn taches_bids(
    racine_bids: &Path,
    sortie: Option<&Path>,
    participant: &str,
    session: Option<&str>,
) -> Result<(PathBuf, Vec<Tache>), SiamError> {
    let derive = dossier_derive(racine_bids, sortie, bids::PIPELINE_SIAM, participant, session)?;
    let taches = piles_bids(racine_bids, participant, session)?
        .into_iter()
        .map(|image| Tache {
            fichiers: Fichiers::bids(&derive.anat, &image),
            image,
        })
        .collect();
    Ok((derive.pipeline, taches))
}

/// Écrit un volume d'octets sur la grille de `reference`, dont l'en-tête (affine, pas) est repris.
fn ecrire(chemin: &Path, volume: &Array3<u8>, reference: &Path) -> Result<(), SiamError> {
    bids::creer_dossier_parent(chemin)?;
    nifti::writer::WriterOptions::new(chemin)
        .reference_file(&reference)
        .write_nifti(volume)
        .map_err(CoreError::from)?;
    Ok(())
}

/// Convertit les étiquettes de SIAM (`resultat`) vers le contrat : vérifie qu'elles sont sur la grille de l'image et dans la
/// table, puis écrit les étiquettes, leur table et le masque du cerveau.
///
/// Avec `composante_seule`, les voxels de tissu cérébral hors de la plus grande composante connexe du masque (voisinage de 26
/// voxels) passent au fond, dans les étiquettes comme dans le masque ; les autres étiquettes ne changent pas.
///
/// # Erreurs
/// [`SiamError::Resultat`] si la grille diffère de celle de l'image, si une valeur n'est pas une étiquette connue, ou si aucun
/// voxel n'est du cerveau ; [`SiamError::Core`] ou [`SiamError::Bids`] pour une lecture ou une écriture.
pub(crate) fn convertir(resultat: &Path, tache: &Tache, composante_seule: bool) -> Result<(), SiamError> {
    let refus = |message: String| SiamError::Resultat {
        chemin: tache.image.clone(),
        message,
    };
    let (dim, attendue) = (volume_info(resultat)?.dim, volume_info(&tache.image)?.dim);
    if dim != attendue {
        return Err(refus(format!("dimensions {dim:?} au lieu de {attendue:?}")));
    }
    let (a, b) = (affine_nifti(resultat)?.matrice, affine_nifti(&tache.image)?.matrice);
    let ecart = a
        .iter()
        .flatten()
        .zip(b.iter().flatten())
        .fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
    if ecart.is_nan() || ecart > TOLERANCE_AFFINE {
        return Err(refus(format!(
            "affine différente de celle de l'image (écart {ecart:.3})"
        )));
    }
    let lu = read_volume(resultat)?;
    if let Some(v) = lu
        .iter()
        .find(|&&v| v.fract() != 0.0 || v < 0.0 || v >= ETIQUETTES.len() as f32)
    {
        return Err(refus(format!("étiquette inconnue : {v}")));
    }
    let mut etiquettes = lu.mapv(|v| v as u8);
    if composante_seule {
        let garde = plus_grande_composante(&etiquettes.mapv(est_du_cerveau));
        etiquettes.zip_mut_with(&garde, |e, &g| {
            if est_du_cerveau(*e) && !g {
                *e = 0;
            }
        });
    }
    let masque = etiquettes.mapv(|v| u8::from(est_du_cerveau(v)));
    if masque.iter().all(|&v| v == 0) {
        return Err(refus("aucun voxel du cerveau".to_string()));
    }
    ecrire(&tache.fichiers.etiquettes, &etiquettes, &tache.image)?;
    bids::ecrire_texte(&tache.fichiers.voisin("tsv"), &dseg_tsv())?;
    if let Some(chemin) = &tache.fichiers.masque {
        ecrire(chemin, &masque, &tache.image)?;
    }
    Ok(())
}

/// Déplace un fichier de SIAM vers sa place, dossiers créés au besoin ; copie si les deux ne sont pas sur le même disque.
pub(crate) fn deplacer(de: &Path, vers: &Path) -> Result<(), SiamError> {
    bids::creer_dossier_parent(vers)?;
    if std::fs::rename(de, vers).is_err() {
        std::fs::copy(de, vers).map_err(erreur_fichier(vers))?;
        std::fs::remove_file(de).map_err(erreur_fichier(de))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Noms BIDS : ceux du contrat (étiquettes, table, masque), et les fichiers facultatifs ; une tâche par image T2w.
    #[test]
    fn the_bids_names_follow_the_contract() {
        let racine = std::env::temp_dir().join(format!("medoxide_siam_bids_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&racine);
        let anat = racine.join("sourcedata/sub-X/ses-Y/anat");
        std::fs::create_dir_all(&anat).unwrap();
        for nom in [
            "sub-X_ses-Y_run-1_T2w.nii.gz",
            "sub-X_ses-Y_run-2_T2w.nii.gz",
            "sub-X_ses-Y_T1w.nii.gz",
        ] {
            std::fs::write(anat.join(nom), b"").unwrap();
        }
        let (pipeline, taches) = taches_bids(&racine.join("sourcedata"), None, "X", Some("Y")).unwrap();
        let _ = std::fs::remove_dir_all(&racine);
        assert_eq!(pipeline, racine.join("derivatives/medx-siam"));
        assert_eq!(taches.len(), 2);
        let f = &taches[0].fichiers;
        let debut = pipeline.join("sub-X/ses-Y/anat/sub-X_ses-Y_run-1_desc-siam");
        let attendu = |fin: &str| PathBuf::from(format!("{}{fin}", debut.display()));
        assert_eq!(f.etiquettes, attendu("_dseg.nii.gz"));
        assert_eq!(f.voisin("tsv"), attendu("_dseg.tsv"));
        assert_eq!(f.masque, Some(attendu("_mask.nii.gz")));
        assert_eq!(f.probabilites, attendu("_probseg.nii.gz"));
        assert_eq!(f.region("GM_Allen", "nii.gz"), attendu("GMAllen_dseg.nii.gz"));
        assert_eq!(f.region("GM_Allen", "json"), attendu("GMAllen_dseg.json"));
    }

    /// Hors BIDS : les fichiers annexes sont à côté des étiquettes, que leur extension soit `.nii` ou `.nii.gz`.
    #[test]
    fn the_free_names_sit_next_to_the_labels() {
        for nom in ["o/seg.nii.gz", "o/seg.nii"] {
            let f = Fichiers::libres(Path::new(nom), None);
            assert_eq!(f.voisin("tsv"), Path::new("o/seg.tsv"));
            assert_eq!(f.probabilites, Path::new("o/seg_probseg.nii.gz"));
            assert_eq!(f.region("CSF", "nii.gz"), Path::new("o/seg_CSF.nii.gz"));
            assert_eq!(f.masque, None);
        }
    }
}
