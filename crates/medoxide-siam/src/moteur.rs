//! Le moteur externe : environnement Python de SIAM, poids, choix de la machine et lancement.
//!
//! Tout est dans le cache de medoxide (`~/.cache/medoxide/siam/`) :
//! - `env-<commit>/` : environnement virtuel Python avec SIAM au commit de l'étiquette v0.4 ; SIAM fixe lui-même le commit de
//!   nnU-Net. Créé au premier usage par `uv` s'il est installé (il fournit aussi Python), sinon par `python3.x -m venv` et pip ;
//! - `poids/` : poids téléchargés par SIAM depuis Hugging Face, seulement ceux que demandent les options. La variable
//!   `SIAM_MODEL_DIR` désigne un autre dossier, partagé avec une installation existante de SIAM. Les poids n'ont pas de
//!   licence déclarée : medoxide ne les redistribue pas.

use crate::sortie::{convertir, deplacer, Tache};
use crate::{erreur_fichier, SiamError};
use medoxide_core::bids::{creer_dossier_parent, ecrire_texte};
use medoxide_core::cache::{cache_dir_from, empreinte_fichier};
use medoxide_core::json::Json;
use medoxide_core::{volume_info, CoreError};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Version de SIAM.
pub const VERSION: &str = "0.4";
/// Commit de l'étiquette `v0.4` de SIAM : une étiquette peut être déplacée, pas un commit.
pub const COMMIT: &str = "44c72643424f19cadc41885b7871830929d6bec9";
/// Dépôt Hugging Face des poids.
pub const DEPOT_DES_POIDS: &str = "RomainValabregue/siam-model-v04";

/// Premier étage (1 mm) du modèle de tissus, dans le dépôt des poids.
const ETAGE_1MM: &str = "Dataset782_Ano4DS_vAllen_nolesP2/nnUNetTrainerNoDA__nnUNetResEncUNetLPlans__3d_lowres";
/// Second étage (0,5 mm).
const ETAGE_05MM: &str =
    "Dataset782_Ano4DS_vAllen_nolesP2/nnUNetTrainerNoDA__nnUNetResEncUNetLPlans__3d_cascade_fullres";
/// SHA-256 des poids de tissus, par étage et par réseau (`fold_0` à `fold_4`), à la révision
/// `e8f482dbae230d2b7276cfd1f9ec5942cb6ab781` du dépôt. SIAM télécharge toujours la dernière révision : l'empreinte dit si les
/// poids ont changé, pour que les résultats restent comparables.
const EMPREINTES: [(&str, [&str; 5]); 2] = [
    (
        ETAGE_1MM,
        [
            "84f174c9bc610fbf264e6a6d0bd0b13ef7ab8bfe737a55c7281040f075a61080",
            "5351c9b8813fbeaa5288fdc4a575c8d507f5e0cb96ce1268943da3f23ebac5ab",
            "d5ffd82438328d95744e65f6c64363fb4316fdc2697a701a48676991e690030f",
            "652fcd27cd3f446e3abb5e1b8ad78b63f3b8fa217e81b10df67b277480698dfb",
            "b93665a9ae57dad5af3b12aff36a46467d25e153f72b4be70cc634776d277c53",
        ],
    ),
    (
        ETAGE_05MM,
        [
            "6d74f64e3ce03790d643ff25cccd7ca6d234792c543cc98964e5176e559dd545",
            "83e0b9e17c05c03c9b9bc846e9868ce0a1c9e70c55ff2761317918396840e09d",
            "d724ab9f77f1bdbee5505ef09729ccf174d7261c792e3406cb8911a6f95cb3e2",
            "1a5bb01bd8995d01ae8b60b3041afdde294edf9c387173e19406676e36b01b39",
            "73783c1ed6941272493786b070e5a1e4d92c2f6eff61d8309a5f91063c82c38d",
        ],
    ),
];

/// Versions des paquets Python : SIAM ne fixe que celle de nnU-Net (voir l'en-tête du fichier).
const CONTRAINTES: &str = include_str!("contraintes.txt");

/// Pythons essayés quand `uv` n'est pas installé (les versions de [`CONTRAINTES`] demandent au moins 3.12).
const PYTHONS: [&str; 2] = ["python3.12", "python3.13"];

/// Télécharge les poids manquants. Arguments : régions, nombre de réseaux, `1` pour l'étage à 1 mm seul.
const SCRIPT_POIDS: &str = "import sys
from SIAMpred.paths import get_model_path_and_fold, parse_region_list
get_model_path_and_fold(4, parse_region_list(sys.argv[1]), int(sys.argv[2]), lowres=sys.argv[3] == '1')";

/// Dit la machine à utiliser. Argument : `auto` ou la machine demandée. Le seuil de 12 Go de mémoire GPU libre est celui de
/// SIAM, qui passe sinon sur le CPU sans s'arrêter.
const SCRIPT_APPAREIL: &str = "import sys, torch
cuda = torch.cuda.is_available() and torch.cuda.mem_get_info()[0] >= 12 * 1024**3
ok = {'cuda': cuda, 'mps': torch.backends.mps.is_available(), 'cpu': True}
voulu = sys.argv[1]
print(next(d for d in ok if ok[d]) if voulu == 'auto' else voulu if ok[voulu] else 'indisponible')";

/// Machine de calcul demandée.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Appareil {
    /// CUDA si un GPU NVIDIA a au moins 12 Go libres, sinon Metal (`mps`), sinon le CPU.
    Auto,
    /// GPU NVIDIA.
    Cuda,
    /// GPU Apple (Metal).
    Mps,
    /// CPU (long).
    Cpu,
}

impl Appareil {
    fn nom(self) -> &'static str {
        match self {
            Appareil::Auto => "auto",
            Appareil::Cuda => "cuda",
            Appareil::Mps => "mps",
            Appareil::Cpu => "cpu",
        }
    }
}

/// Réglages d'une segmentation.
#[derive(Debug, Clone, PartialEq)]
pub struct Options {
    /// Étage à 1 mm seul (rapide), au lieu de la cascade 1 mm puis 0,5 mm.
    pub basse_resolution: bool,
    /// Régions à segmenter en plus des tissus : `none`, `all`, ou des noms séparés par des virgules.
    pub regions: String,
    /// Nombre de réseaux moyennés par modèle (1 à 5) ; 0 : tous.
    pub reseaux: usize,
    /// Facteur appliqué à la taille des voxels déclarée au réseau (0 : aucun ; −1 : ramène les voxels à la résolution du modèle).
    pub zoom: f64,
    /// Écrit aussi les probabilités par classe.
    pub probabilites: bool,
    /// Ne garde du cerveau que sa plus grande composante connexe (étiquettes et masque ; les probabilités ne changent pas).
    pub composante_seule: bool,
    /// Machine demandée.
    pub appareil: Appareil,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            basse_resolution: false,
            regions: "none".to_string(),
            reseaux: 0,
            zoom: 0.0,
            probabilites: false,
            composante_seule: false,
            appareil: Appareil::Auto,
        }
    }
}

impl Options {
    /// Refuse ce que SIAM ne refuserait qu'après l'installation et le téléchargement.
    ///
    /// # Erreurs
    /// [`SiamError::Option`].
    pub fn verifier(&self) -> Result<(), SiamError> {
        if !(self.zoom.is_finite() && (self.zoom >= 0.0 || self.zoom == -1.0)) {
            return Err(SiamError::Option(format!(
                "zoom {} invalide : 0 (aucun), un facteur positif, ou -1 (automatique)",
                self.zoom
            )));
        }
        let permis = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == ',';
        if self.regions.is_empty() || !self.regions.chars().all(permis) {
            return Err(SiamError::Option(format!(
                "régions « {} » invalides : none, all, ou des noms séparés par des virgules",
                self.regions
            )));
        }
        Ok(())
    }

    /// Arguments de `siam-pred`, sur la machine `appareil`.
    fn arguments(&self, entrees: &Path, sorties: &Path, appareil: &str, images: usize) -> Vec<String> {
        let mut a = vec![
            "-i".into(),
            entrees.display().to_string(),
            "-o".into(),
            sorties.display().to_string(),
            "-device".into(),
            appareil.into(),
            "-r".into(),
            self.regions.clone(),
            "-n".into(),
            self.reseaux.to_string(),
            // `=` : une valeur négative ne doit pas passer pour une option
            format!("--zoom={}", self.zoom),
            "-nbworker".into(),
            images.clamp(1, 4).to_string(),
        ];
        if self.basse_resolution {
            a.push("--lowres".into());
        }
        if self.probabilites {
            a.push("--save_proba".into());
        }
        a
    }
}

/// SIAM prêt à servir.
#[derive(Debug)]
pub struct Moteur {
    python: PathBuf,
    programme: PathBuf,
    poids: PathBuf,
    appareil: String,
}

/// Dossier supprimé quand la valeur sort de portée, erreur comprise.
struct DossierTemporaire(PathBuf);

impl Drop for DossierTemporaire {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Moteur {
    /// Prépare SIAM pour ces options : crée l'environnement Python s'il manque, choisit la machine, télécharge les poids qui
    /// manquent et vérifie ceux des tissus. Rien n'est refait aux appels suivants.
    ///
    /// # Erreurs
    /// [`SiamError::Option`], [`SiamError::Installation`], [`SiamError::Appareil`], [`SiamError::Poids`].
    pub fn preparer(options: &Options) -> Result<Moteur, SiamError> {
        options.verifier()?;
        let cache = cache_dir_from(std::env::var_os("XDG_CACHE_HOME"), std::env::var_os("HOME"))
            .ok_or_else(|| SiamError::Installation("aucun dossier de cache (ni XDG_CACHE_HOME ni HOME)".into()))?
            .join("siam");
        let env = installer(&cache)?;
        let poids = match std::env::var_os("SIAM_MODEL_DIR").filter(|v| !v.is_empty()) {
            // absolu : SIAM ne tourne pas dans le dossier courant
            Some(d) => std::path::absolute(&d).map_err(erreur_fichier(Path::new(&d)))?,
            None => cache.join("poids"),
        };
        std::fs::create_dir_all(&poids).map_err(erreur_fichier(&poids))?;
        let mut moteur = Moteur {
            python: env.join("bin/python"),
            programme: env.join("bin/siam-pred"),
            poids,
            appareil: String::new(),
        };
        moteur.appareil = moteur.choisir_appareil(options.appareil)?;
        moteur.telecharger(options)?;
        moteur.verifier_poids(options)?;
        Ok(moteur)
    }

    /// Machine sur laquelle SIAM tournera : `cuda`, `mps` ou `cpu`.
    pub fn appareil(&self) -> &str {
        &self.appareil
    }

    /// Commande Python de l'environnement, coupée des paquets Python de l'utilisateur.
    fn commande(&self) -> Command {
        let mut c = Command::new(&self.python);
        c.env_remove("PYTHONPATH")
            .env_remove("PYTHONHOME")
            .env("PYTHONNOUSERSITE", "1")
            .env("SIAM_MODEL_DIR", &self.poids);
        c
    }

    fn choisir_appareil(&self, voulu: Appareil) -> Result<String, SiamError> {
        let sortie = self
            .commande()
            .args(["-c", SCRIPT_APPAREIL, voulu.nom()])
            .stderr(Stdio::inherit())
            .output()
            .map_err(erreur_fichier(&self.python))?;
        let reponse = String::from_utf8_lossy(&sortie.stdout).trim().to_string();
        match reponse.as_str() {
            "cuda" | "mps" | "cpu" if sortie.status.success() => Ok(reponse),
            "indisponible" => Err(SiamError::Appareil(format!(
                "machine {} indisponible (cuda : GPU NVIDIA avec 12 Go libres au moins ; mps : GPU Apple)",
                voulu.nom()
            ))),
            _ => Err(SiamError::Appareil(format!(
                "PyTorch ne répond pas ({})",
                sortie.status
            ))),
        }
    }

    fn telecharger(&self, options: &Options) -> Result<(), SiamError> {
        let mut c = self.commande();
        c.args(["-c", SCRIPT_POIDS, &options.regions, &options.reseaux.to_string()])
            .arg(if options.basse_resolution { "1" } else { "0" });
        executer(&mut c).map_err(|e| SiamError::Poids(format!("téléchargement en échec ({e}), voir plus haut")))
    }

    /// Vérifie le SHA-256 des poids de tissus utilisés. Une empreinte vérifiée est gardée (dossier `.medoxide`, que SIAM ignore) :
    /// le fichier n'est relu que s'il change de taille ou de date.
    fn verifier_poids(&self, options: &Options) -> Result<(), SiamError> {
        let racine = self.poids.join("siam_model_v04");
        let etages = if options.basse_resolution { 1 } else { 2 };
        for (etage, empreintes) in &EMPREINTES[..etages] {
            let n = if options.reseaux == 0 {
                empreintes.len()
            } else {
                options.reseaux
            };
            for (k, attendue) in empreintes.iter().enumerate().take(n) {
                let poids = racine.join(format!("{etage}/fold_{k}/checkpoint_final.safetensors"));
                verifier_fichier(&poids, &racine.join(".medoxide").join(attendue), attendue)?;
            }
        }
        Ok(())
    }

    /// Segmente des images en un seul lancement de SIAM et écrit leurs résultats (étiquettes, table, réglages, masque ; probabilités
    /// et régions si elles sont demandées).
    ///
    /// Les images sont vérifiées avant tout calcul. SIAM travaille dans un dossier temporaire voisin des résultats, supprimé à la fin.
    ///
    /// # Erreurs
    /// [`SiamError::Core`] si une image ne se lit pas ou n'a pas trois axes ; [`SiamError::Execution`] si SIAM échoue ;
    /// [`SiamError::Resultat`] si ce qu'il écrit n'est pas sur la grille de l'image.
    pub fn segmenter(&self, taches: &[Tache], options: &Options) -> Result<(), SiamError> {
        let Some(premiere) = taches.first() else {
            return Ok(());
        };
        for t in taches {
            let dim = volume_info(&t.image)?.dim;
            if dim.len() != 3 {
                let dim = dim.iter().map(|&d| usize::from(d)).collect();
                return Err(CoreError::NotVolume3D(dim).into());
            }
        }
        creer_dossier_parent(&premiere.fichiers.etiquettes)?;
        let voisin = premiere
            .fichiers
            .etiquettes
            .with_file_name(format!(".siam-{}", std::process::id()));
        let voisin = std::path::absolute(&voisin).map_err(erreur_fichier(&voisin))?;
        let travail = DossierTemporaire(voisin);
        let (entrees, sorties) = (travail.0.join("entrees"), travail.0.join("sorties"));
        for d in [&entrees, &sorties] {
            std::fs::create_dir_all(d).map_err(erreur_fichier(d))?;
        }
        // Des liens numérotés : SIAM lit un dossier entier, et nomme ses sorties d'après ses entrées.
        for (i, t) in taches.iter().enumerate() {
            let compresse = t.image.extension().is_some_and(|e| e == "gz");
            let lien = entrees.join(format!("{}{}", cas(i), if compresse { ".nii.gz" } else { ".nii" }));
            let image = std::fs::canonicalize(&t.image).map_err(erreur_fichier(&t.image))?;
            std::os::unix::fs::symlink(&image, &lien).map_err(erreur_fichier(&lien))?;
        }

        let debut = std::time::Instant::now();
        let mut c = self.commande();
        c.arg(&self.programme)
            .args(options.arguments(&entrees, &sorties, &self.appareil, taches.len()))
            .current_dir(&travail.0)
            // les poids sont là et vérifiés : aucune requête pendant le calcul
            .env("HF_HUB_OFFLINE", "1");
        executer(&mut c).map_err(|e| SiamError::Execution(format!("SIAM a échoué ({e}), voir plus haut")))?;
        let duree = debut.elapsed().as_secs_f64();

        for (i, t) in taches.iter().enumerate() {
            let resultat = sortie_du_cas(&sorties, "siamV04", i)
                .ok_or_else(|| SiamError::Execution(format!("SIAM n'a rien écrit pour {}", t.image.display())))?;
            convertir(&resultat, t, options.composante_seule)?;
            if options.probabilites {
                let p = sortie_du_cas(&sorties, "proba_", i).ok_or_else(|| {
                    SiamError::Execution(format!("SIAM n'a pas écrit les probabilités de {}", t.image.display()))
                })?;
                deplacer(&p, &t.fichiers.probabilites)?;
            }
            self.ranger_regions(&sorties, i, t)?;
            let reglages = self.reglages(t, options, taches.len(), duree);
            ecrire_texte(&t.fichiers.voisin("json"), &reglages.en_texte())?;
        }
        Ok(())
    }

    /// Range les régions du cas `i` : un dossier `reg_<Région>` par modèle, avec la liste de ses étiquettes (`dataset.json`).
    /// Leur image est recadrée autour de la région. Leurs probabilités ne sont pas gardées.
    fn ranger_regions(&self, sorties: &Path, i: usize, tache: &Tache) -> Result<(), SiamError> {
        for d in std::fs::read_dir(sorties).map_err(erreur_fichier(sorties))?.flatten() {
            let nom = d.file_name().to_string_lossy().into_owned();
            let Some(region) = nom.strip_prefix("reg_") else {
                continue;
            };
            if let Some(image) = sortie_du_cas(&d.path(), "siamV04", i) {
                deplacer(&image, &tache.fichiers.region(region, "nii.gz"))?;
                let (liste, vers) = (d.path().join("dataset.json"), tache.fichiers.region(region, "json"));
                std::fs::copy(&liste, &vers).map_err(erreur_fichier(&liste))?;
            }
        }
        Ok(())
    }

    /// Réglages écrits à côté des étiquettes.
    fn reglages(&self, tache: &Tache, options: &Options, images: usize, duree: f64) -> Json {
        Json::objet([
            (
                "Sources",
                Json::Liste(vec![Json::texte(tache.image.display().to_string())]),
            ),
            ("Engine", Json::texte("SIAM")),
            ("EngineVersion", Json::texte(VERSION)),
            ("EngineCommit", Json::texte(COMMIT)),
            (
                "Weights",
                Json::texte(format!("https://huggingface.co/{DEPOT_DES_POIDS}")),
            ),
            (
                "Resolution",
                Json::Nombre(if options.basse_resolution { 1.0 } else { 0.5 }),
            ),
            ("Regions", Json::texte(&options.regions)),
            (
                "Folds",
                Json::Entier(if options.reseaux == 0 {
                    5
                } else {
                    options.reseaux as i64
                }),
            ),
            ("Zoom", Json::Nombre(options.zoom)),
            ("LargestComponent", Json::Bool(options.composante_seule)),
            ("Device", Json::texte(&self.appareil)),
            ("ImagesInRun", Json::Entier(images as i64)),
            ("RunSeconds", Json::Nombre(duree.round())),
        ])
    }
}

/// Nom de l'image `i` pour SIAM.
fn cas(i: usize) -> String {
    format!("cas{i:04}")
}

/// Fichier de SIAM pour l'image `i` dans `dossier` : `<prefixe>…<cas>.nii.gz` (le milieu du nom dépend des options).
fn sortie_du_cas(dossier: &Path, prefixe: &str, i: usize) -> Option<PathBuf> {
    let fin = format!("{}.nii.gz", cas(i));
    std::fs::read_dir(dossier).ok()?.flatten().map(|e| e.path()).find(|p| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with(prefixe) && n.ends_with(&fin))
    })
}

/// Lance une commande en envoyant tous ses messages sur la sortie d'erreur ; l'erreur dit pourquoi elle a échoué.
fn executer(commande: &mut Command) -> Result<(), String> {
    let statut = commande
        .stdin(Stdio::null())
        .stdout(std::io::stderr())
        .status()
        .map_err(|e| format!("{} : {e}", commande.get_program().to_string_lossy()))?;
    if statut.success() {
        Ok(())
    } else {
        Err(statut.to_string())
    }
}

/// Vérifie qu'un fichier a l'empreinte `attendue` ; `marque` retient la taille et la date du fichier déjà vérifié.
fn verifier_fichier(fichier: &Path, marque: &Path, attendue: &str) -> Result<(), SiamError> {
    let infos = std::fs::metadata(fichier).map_err(erreur_fichier(fichier))?;
    let date = infos
        .modified()
        .ok()
        .and_then(|d| d.duration_since(std::time::UNIX_EPOCH).ok());
    let etat = format!("{} {:?}", infos.len(), date);
    if std::fs::read_to_string(marque).is_ok_and(|m| m == etat) {
        return Ok(());
    }
    let obtenue = empreinte_fichier(fichier).map_err(erreur_fichier(fichier))?;
    if obtenue != attendue {
        return Err(SiamError::Poids(format!(
            "{} : SHA-256 inattendu ({obtenue} au lieu de {attendue}). Fichier abîmé (l'effacer, il sera retéléchargé), ou poids \
             modifiés par leur auteur depuis la version vérifiée par medoxide",
            fichier.display()
        )));
    }
    // simple gain de temps : sans cette marque, le fichier sera relu
    let _ = ecrire_texte(marque, &etat);
    Ok(())
}

/// Ce que pip installe : l'archive de SIAM au commit figé. SIAM fixe à son tour le commit de nnU-Net.
fn paquet() -> String {
    format!("siam-pred @ https://github.com/romainVala/SIAM/archive/{COMMIT}.tar.gz")
}

/// Environnement Python de SIAM, créé s'il manque. La marque `medoxide-installe`, écrite en dernier, dit ce qui est installé :
/// une installation interrompue, ou faite avec d'autres versions, est reprise de zéro. Un verrou de fichier fait attendre un second `medx siam` lancé pendant l'installation.
fn installer(cache: &Path) -> Result<PathBuf, SiamError> {
    let env = cache.join(format!("env-{}", &COMMIT[..12]));
    let marque = env.join("medoxide-installe");
    let contenu = format!("{}\n{CONTRAINTES}", paquet());
    let a_jour = || std::fs::read_to_string(&marque).is_ok_and(|m| m == contenu);
    if a_jour() {
        return Ok(env);
    }
    std::fs::create_dir_all(cache).map_err(erreur_fichier(cache))?;
    let chemin_verrou = cache.join("installation.verrou");
    let verrou = std::fs::File::create(&chemin_verrou).map_err(erreur_fichier(&chemin_verrou))?;
    verrou.lock().map_err(erreur_fichier(&chemin_verrou))?;
    if a_jour() {
        return Ok(env); // installé par un autre pendant l'attente
    }
    if env.exists() {
        std::fs::remove_dir_all(&env).map_err(erreur_fichier(&env))?;
    }
    eprintln!(
        "Installation de SIAM v{VERSION} dans {} (premier usage, environ 6 Go avec PyTorch).",
        env.display()
    );
    let contraintes = cache.join("contraintes.txt");
    ecrire_texte(&contraintes, CONTRAINTES)?;
    let lancer = |c: &mut Command| executer(c).map_err(|e| SiamError::Installation(format!("{e}, voir plus haut")));
    // création de l'environnement, puis début de la commande d'installation : la suite est la même pour uv et pour pip
    let python = env.join("bin/python");
    let mut pip;
    if repond("uv") {
        lancer(
            Command::new("uv")
                .args(["venv", "--no-project", "--python", "3.12"])
                .arg(&env),
        )?;
        pip = Command::new("uv");
        pip.args(["pip", "install", "--python"]).arg(&python);
    } else {
        let base = PYTHONS.into_iter().find(|p| repond(p)).ok_or_else(|| {
            SiamError::Installation(format!(
                "ni uv (https://docs.astral.sh/uv/) ni {} sur cette machine",
                PYTHONS.join(", ")
            ))
        })?;
        lancer(Command::new(base).args(["-m", "venv"]).arg(&env))?;
        pip = Command::new(&python);
        pip.args(["-m", "pip", "install"]);
    }
    lancer(pip.arg("-c").arg(&contraintes).arg(paquet()))?;
    std::fs::write(&marque, &contenu).map_err(erreur_fichier(&marque))?;
    Ok(env)
}

/// Vrai si le programme existe et répond à `--version`.
fn repond(programme: &str) -> bool {
    Command::new(programme)
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Fichiers;
    use medoxide_core::{affine_nifti, read_volume};
    use ndarray::Array3;

    fn dossier(nom: &str) -> DossierTemporaire {
        let d = std::env::temp_dir().join(format!("medoxide_siam_{nom}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        DossierTemporaire(d)
    }

    /// Moteur factice : `tests/faux_python.sh` tient lieu de Python et de SIAM (il rend chaque image comme si c'était sa
    /// segmentation).
    fn factice(poids: &Path) -> Moteur {
        Moteur {
            python: Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/faux_python.sh"),
            programme: "siam-pred".into(),
            poids: poids.to_path_buf(),
            appareil: "cpu".into(),
        }
    }

    /// Image dont les voxels valent `valeur(i)`, à affine oblique à gauche.
    fn image(chemin: &Path, valeur: impl Fn(usize) -> f32) {
        let mut h = nifti::NiftiHeader::default();
        medoxide_core::definir_affine(
            &mut h,
            [
                [-0.5, 0.0, 0.0, 70.0],
                [0.0, 0.48, -0.14, -50.0],
                [0.0, 0.14, 0.48, -30.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        );
        let mut n = 0;
        let v = Array3::<f32>::from_shape_simple_fn((6, 5, 4), || {
            n += 1;
            valeur(n - 1)
        });
        nifti::writer::WriterOptions::new(chemin)
            .reference_header(&h)
            .write_nifti(&v)
            .unwrap();
    }

    /// Les options arrivent à `siam-pred`, y compris un zoom négatif ; les valeurs par défaut demandent les tissus seuls.
    #[test]
    fn the_options_reach_siam() {
        let (e, s) = (Path::new("/e"), Path::new("/s"));
        assert_eq!(
            Options::default().arguments(e, s, "cuda", 1).join(" "),
            "-i /e -o /s -device cuda -r none -n 0 --zoom=0 -nbworker 1"
        );
        let o = Options {
            basse_resolution: true,
            regions: "CSF,GM_allen".into(),
            reseaux: 1,
            zoom: -1.0,
            probabilites: true,
            composante_seule: false,
            appareil: Appareil::Cpu,
        };
        assert_eq!(
            o.arguments(e, s, "cpu", 9).join(" "),
            "-i /e -o /s -device cpu -r CSF,GM_allen -n 1 --zoom=-1 -nbworker 4 --lowres --save_proba"
        );
    }

    /// Zoom ou régions invalides : refus avant toute installation.
    #[test]
    fn invalid_options_are_refused_first() {
        let avec = |zoom: f64, regions: &str| Options {
            zoom,
            regions: regions.into(),
            ..Options::default()
        };
        assert!(avec(1.4, "all").verifier().is_ok() && avec(-1.0, "CSF,WM").verifier().is_ok());
        for o in [
            avec(-0.5, "none"),
            avec(f64::NAN, "none"),
            avec(0.0, ""),
            avec(0.0, "-h"),
            avec(0.0, "a b"),
        ] {
            assert!(matches!(Moteur::preparer(&o), Err(SiamError::Option(_))), "{o:?}");
        }
    }

    /// Bout en bout avec le moteur factice : deux images, étiquettes et masque sur leur grille, table et réglages à côté,
    /// probabilités et régions rangées, dossier de travail supprimé.
    #[test]
    fn a_run_writes_the_contract_files() {
        let d = dossier("complet");
        let options = Options {
            regions: "GM_allen".into(),
            probabilites: true,
            ..Options::default()
        };
        let taches: Vec<Tache> = (0..2)
            .map(|k| {
                let entree = d.0.join(format!("image{k}.nii.gz"));
                image(&entree, |i| ((i + k) % 9) as f32);
                Tache {
                    image: entree,
                    fichiers: Fichiers::libres(
                        &d.0.join(format!("o/seg{k}.nii.gz")),
                        Some(&d.0.join(format!("o/masque{k}.nii.gz"))),
                    ),
                }
            })
            .collect();
        factice(&d.0).segmenter(&taches, &options).unwrap();
        for t in &taches {
            let entree = read_volume(&t.image).unwrap();
            assert_eq!(read_volume(&t.fichiers.etiquettes).unwrap(), entree);
            let masque = t.fichiers.masque.as_ref().unwrap();
            let attendu = entree.mapv(|v| f32::from(u8::from((1.0..=5.0).contains(&v))));
            assert_eq!(read_volume(masque).unwrap(), attendu);
            assert_eq!(affine_nifti(masque).unwrap(), affine_nifti(&t.image).unwrap());
            assert_eq!(
                std::fs::read_to_string(t.fichiers.voisin("tsv")).unwrap(),
                crate::etiquettes::dseg_tsv()
            );
            let reglages = std::fs::read_to_string(t.fichiers.voisin("json")).unwrap();
            assert!(
                reglages.contains(COMMIT) && reglages.contains("\"Device\": \"cpu\""),
                "{reglages}"
            );
            for f in [
                t.fichiers.probabilites.clone(),
                t.fichiers.region("GM_Allen", "nii.gz"),
                t.fichiers.region("GM_Allen", "json"),
            ] {
                assert!(f.is_file(), "{}", f.display());
            }
        }
        // 7 fichiers par image, et plus de dossier de travail
        assert_eq!(std::fs::read_dir(d.0.join("o")).unwrap().count(), 14);
    }

    /// Plus grande composante : l'îlot de cerveau passe au fond dans les étiquettes et le masque, le crâne isolé reste ; sans
    /// l'option, rien n'est retiré.
    #[test]
    fn the_largest_component_removes_isolated_brain_only() {
        let d = dossier("composante");
        let entree = d.0.join("image.nii.gz");
        // dans l'ordre d'écriture (6 × 5 × 4) : une plaque de substance blanche, un voxel isolé de substance grise, un de crâne
        let valeur = |i: usize| match i {
            0..20 => 4.0,
            60 => 1.0,
            119 => 7.0,
            _ => 0.0,
        };
        image(&entree, valeur);
        let essai = |composante_seule: bool| {
            let t = Tache {
                image: entree.clone(),
                fichiers: Fichiers::libres(&d.0.join("seg.nii.gz"), Some(&d.0.join("masque.nii.gz"))),
            };
            let options = Options {
                composante_seule,
                ..Options::default()
            };
            factice(&d.0).segmenter(std::slice::from_ref(&t), &options).unwrap();
            let compte = |p: &Path, x: f32| read_volume(p).unwrap().iter().filter(|&&v| v == x).count();
            let (e, m) = (&t.fichiers.etiquettes, t.fichiers.masque.as_ref().unwrap());
            [compte(e, 4.0), compte(e, 1.0), compte(e, 7.0), compte(m, 1.0)]
        };
        assert_eq!(essai(false), [20, 1, 1, 21]);
        assert_eq!(essai(true), [20, 0, 1, 20]);
    }

    /// Une étiquette hors table, un cerveau vide, un échec de SIAM, une image 4D : une erreur, aucun résultat, et le dossier de
    /// travail est supprimé.
    #[test]
    fn a_wrong_result_is_an_error_and_leaves_nothing() {
        let d = dossier("erreurs");
        let entree = d.0.join("image.nii.gz");
        let t = [Tache {
            image: entree.clone(),
            fichiers: Fichiers::libres(&d.0.join("o/seg.nii.gz"), None),
        }];
        let essai = |options: &Options| factice(&d.0).segmenter(&t, options);
        let o = Options::default();
        image(&entree, |i| i as f32);
        assert!(matches!(essai(&o), Err(SiamError::Resultat { .. })));
        image(&entree, |_| 6.0);
        assert!(matches!(essai(&o), Err(SiamError::Resultat { .. })));
        let echec = Options {
            regions: "ECHEC".into(),
            ..Options::default()
        };
        assert!(matches!(essai(&echec), Err(SiamError::Execution(_))));
        assert_eq!(std::fs::read_dir(d.0.join("o")).unwrap().count(), 0);
        nifti::writer::WriterOptions::new(&entree)
            .write_nifti(&ndarray::Array4::<f32>::ones((3, 3, 3, 2)))
            .unwrap();
        assert!(matches!(essai(&o), Err(SiamError::Core(CoreError::NotVolume3D(_)))));
    }

    /// La machine choisie est celle que répond PyTorch ; une machine absente est refusée.
    #[test]
    fn the_device_comes_from_pytorch() {
        let m = factice(Path::new("/"));
        assert_eq!(m.choisir_appareil(Appareil::Auto).unwrap(), "cpu");
        assert_eq!(m.choisir_appareil(Appareil::Cpu).unwrap(), "cpu");
        assert!(matches!(
            m.choisir_appareil(Appareil::Cuda),
            Err(SiamError::Appareil(_))
        ));
    }

    /// Un fichier juste est retenu ; modifié, il est relu et refusé.
    #[test]
    fn a_changed_weight_file_is_refused() {
        let d = dossier("poids");
        let (f, marque) = (d.0.join("poids"), d.0.join("m/marque"));
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        std::fs::write(&f, "abc").unwrap();
        verifier_fichier(&f, &marque, abc).unwrap();
        assert!(marque.is_file());
        verifier_fichier(&f, &marque, abc).unwrap();
        std::fs::write(&f, "abcd").unwrap();
        assert!(matches!(verifier_fichier(&f, &marque, abc), Err(SiamError::Poids(_))));
    }
}
