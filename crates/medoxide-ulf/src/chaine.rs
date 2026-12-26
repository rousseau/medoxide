//! Chaîne complète d'un sujet (S1.1, docs/ULF.md) : depuis un dossier de fichiers ISMRMRD, étape 1 de chaque plan,
//! recalage des plans ([`crate::recalage::recaler`]), super-résolution ([`crate::sr::reconstruire`]), puis écriture
//! de toutes les sorties et de la provenance dans un dossier. Appelée par `medx ulf` et par l'exemple `ulf_sr`.
//!
//! L'étape 1 et le recalage peuvent être donnés (pour reprendre une exécution) ; ils sont alors recopiés dans le
//! dossier de sortie, qui se suffit ainsi pour une reprise. Les noms des fichiers écrits viennent de
//! `medoxide_core::contrat` (`ULF_*`), d'où `medx --describe` tire aussi les siens.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::DType;
use medoxide_core::contrat;
use medoxide_core::json::Json;

use crate::drunet::{sha256, Drunet, SHA256_A_PRIORI};
use crate::entrees::depuis_fichiers;
use crate::etape1::etape1_cout;
use crate::im::Cout;
use crate::inr::ConfigGrille;
use crate::recalage::{recaler, ReglagesChaine};
use crate::reechantillonnage::Recalage;
use crate::sr::{
    ecrire_recalage, lire_recalage, paires_du_dossier, plans_depuis_dossiers, reconstruire, ErreurSr, PlanEntree,
    ReglagesSr, ResultatSr, PLANS,
};

/// Options de la chaîne ; `Default` : réglages de la référence (graine 0, déformation de lecture, tout calculé).
#[derive(Clone, Debug)]
pub struct OptionsChaine {
    /// Graine des tirages de l'étape 1 (fixée une fois, avant le premier plan).
    pub graine: u64,
    /// Réglages de la SR finale (itérations PnP-HQS, grille…) ; les SR intermédiaires du recalage en dérivent.
    pub sr: ReglagesSr,
    /// Déformation de lecture (G6.4) ; sans elle, le recalage s'arrête au recalage fin.
    pub deformation: bool,
    /// Dossier des sorties de l'étape 1 (`<plan>.h5`) à reprendre, au lieu de les calculer.
    pub etape1: Option<PathBuf>,
    /// Fichier de recalage à reprendre, au lieu de le calculer ; les plans traités sont alors les siens.
    pub recalage: Option<PathBuf>,
    /// GNL (G1) : dans R_p de toutes les SR de la chaîne, et contrôle « two-step » par plan ; exclut la déformation de
    /// lecture.
    pub gnl: Option<OptionsGnl>,
    /// Correction de la GNL appliquée au volume super-résolu (G1 de `main`, `gnl::corriger_volume`) : écrit en plus
    /// `sr_a<α>_gnl.nii.gz`.
    pub gnl_volume: Option<GnlVolume>,
    /// Sens du sujet le long des axes 0, 1, 2 de la grille de référence (lettres R, L, A, P, S, I : vers où l'indice
    /// croît) ; `None` : affine identité (repère de la machine sans orientation du sujet).
    pub orientation: Option<[char; 3]>,
    /// Coût des termes B0 de l'étape 1 (méthode B et jointe) : LNCC (défaut) ou IM locale (docs/ULF.md, « Information
    /// mutuelle dans medoxide »).
    pub cout: Cout,
}

/// GNL de la chaîne : fichier du modèle (privé : seule son empreinte va dans la provenance), plus petit degré appliqué,
/// coupure facultative (x_max, raccord) en mm.
#[derive(Clone, Debug)]
pub struct OptionsGnl {
    pub fichier: PathBuf,
    pub l_min: usize,
    pub x_max: Option<(f64, f64)>,
}

/// GNL appliquée au volume super-résolu : modèle lu (son empreinte va dans la provenance et la table), géométrie de la
/// référence dans la machine, et si les termes l = 1 ont été retirés.
#[derive(Clone, Debug)]
pub struct GnlVolume {
    pub modele: crate::gnl::ModeleGnl,
    pub geometrie: crate::gnl::GeometrieReference,
    pub sans_lineaire: bool,
}

impl Default for OptionsChaine {
    fn default() -> Self {
        Self {
            graine: 0,
            sr: ReglagesSr::default(),
            deformation: true,
            etape1: None,
            recalage: None,
            gnl: None,
            gnl_volume: None,
            orientation: None,
            cout: Cout::Lncc,
        }
    }
}

/// A priori DRUNet chargé, avec le chemin et l'empreinte de ses poids (pour la provenance).
pub struct APriori {
    pub modele: Drunet,
    pub chemin: PathBuf,
    pub sha256: String,
}

impl APriori {
    /// Charge les poids affinés de `chemin`, refusés si leur SHA-256 n'est pas [`SHA256_A_PRIORI`].
    pub fn charger(chemin: &Path, device: &Device) -> Result<Self, ErreurSr> {
        let modele = Drunet::charger(chemin, Some(SHA256_A_PRIORI), device).map_err(ErreurSr)?;
        Ok(Self {
            modele,
            chemin: chemin.to_path_buf(),
            sha256: SHA256_A_PRIORI.to_string(),
        })
    }
}

/// Qui lance la chaîne, pour la provenance.
#[derive(Clone, Debug, Default)]
pub struct Lancement {
    /// `medx ulf`, `ulf_sr`…
    pub outil: String,
    /// Version et commit de medoxide (commit : `None` hors d'un dépôt git).
    pub version: String,
    pub commit: Option<String>,
    /// Arguments tels que reçus.
    pub ligne_de_commande: Vec<String>,
    /// `cpu`, `wgpu` ou `cuda`.
    pub dispositif: String,
}

/// Bilan d'une exécution : résultat de la SR et durées (s) des étapes.
pub struct Bilan {
    pub sr: ResultatSr,
    /// (plan, secondes) de l'étape 1 ; vide si elle est reprise.
    pub secondes_etape1: Vec<(String, f64)>,
    /// `None` si le recalage est repris.
    pub secondes_recalage: Option<f64>,
    /// Contrôle « two-step » de la GNL (`None` sans GNL).
    pub secondes_two_step: Option<f64>,
    pub secondes_totales: f64,
}

pub(crate) fn erreur_e(chemin: &Path) -> impl Fn(std::io::Error) -> ErreurSr + '_ {
    move |e| ErreurSr(format!("{} : {e}", chemin.display()))
}

fn erreur_h5(chemin: &Path) -> impl Fn(hdf5::Error) -> ErreurSr + '_ {
    move |e| ErreurSr(format!("{} : {e}", chemin.display()))
}

/// Copie `source` vers `cible`, sauf si c'est le même fichier.
fn recopier(source: &Path, cible: &Path) -> Result<(), ErreurSr> {
    let meme = match (source.canonicalize(), cible.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    };
    if !meme {
        std::fs::copy(source, cible).map_err(erreur_e(source))?;
    }
    Ok(())
}

/// Plans traités : ceux du recalage repris, sinon tous ceux du dossier, dans l'ordre de [`PLANS`].
///
/// # Erreurs
/// Recalage illisible, ou dont un plan manque dans le dossier (`paires`).
fn noms_des_plans(
    options: &OptionsChaine,
    paires: &BTreeMap<String, (PathBuf, PathBuf)>,
) -> Result<Vec<String>, ErreurSr> {
    match &options.recalage {
        Some(r) => {
            let noms: Vec<String> = lire_recalage(r)?.into_keys().collect();
            match noms.iter().find(|n| !paires.contains_key(*n)) {
                Some(absent) => Err(ErreurSr(format!(
                    "{} : le plan {absent} n'a pas d'acquisitions dans le dossier d'entrée",
                    r.display()
                ))),
                None => Ok(noms),
            }
        }
        None => Ok(PLANS
            .iter()
            .filter(|p| paires.contains_key(**p))
            .map(|p| p.to_string())
            .collect()),
    }
}

/// Étape 1 de chaque plan de `noms`, écrite dans `dossier` (`<plan>.h5` : `b0_hz`, `u`, attribut `graine`) ;
/// rend la durée de chaque plan. Graine fixée une fois avant le premier plan (ordre des tirages de `ulf_paire`).
fn calculer_etape1(
    paires: &BTreeMap<String, (PathBuf, PathBuf)>,
    noms: &[String],
    graine: u64,
    cout: Cout,
    dossier: &Path,
    device: &Device,
    journal: &mut impl FnMut(String),
) -> Result<Vec<(String, f64)>, ErreurSr> {
    std::fs::create_dir_all(dossier).map_err(erreur_e(dossier))?;
    let device = device.clone().autodiff();
    device.seed(graine);
    let mut durees = Vec::new();
    for nom in noms {
        let (reg, inv) = &paires[nom];
        let e = depuis_fichiers(reg, inv).map_err(|err| ErreurSr(format!("plan {nom} : {err}")))?;
        let t = Instant::now();
        let r = etape1_cout::<f32>(&e, ConfigGrille::champ_p1(), cout, &device, DType::F32, |l| {
            journal(format!("  {nom} : {l}"))
        });
        let secondes = t.elapsed().as_secs_f64();
        journal(format!("étape 1, plan {nom} : {secondes:.1} s"));
        let chemin = dossier.join(format!("{nom}.h5"));
        let ctx = erreur_h5(&chemin);
        let s = hdf5::File::create(&chemin).map_err(&ctx)?;
        s.new_dataset_builder()
            .with_data(&r.b0_hz)
            .create("b0_hz")
            .map_err(&ctx)?;
        s.new_dataset_builder().with_data(&r.u).create("u").map_err(&ctx)?;
        s.new_attr::<f64>()
            .create("graine")
            .and_then(|a| a.write_scalar(&(graine as f64)))
            .map_err(&ctx)?;
        durees.push((nom.clone(), secondes));
    }
    Ok(durees)
}

/// Volume à 1 mm, affine diagonale (repère de la grille de référence, comme fmi).
pub(crate) fn ecrire_nifti(chemin: &Path, v: &ndarray::Array3<f32>, affine: &[[f64; 4]; 4]) -> Result<(), ErreurSr> {
    let mut en_tete = nifti::NiftiHeader::default();
    medoxide_core::definir_affine(&mut en_tete, *affine);
    nifti::writer::WriterOptions::new(chemin)
        .reference_header(&en_tete)
        .write_nifti(v)
        .map_err(|e| ErreurSr(format!("{} : {e}", chemin.display())))
}

/// Volume de pas `pas` (mm), affine diagonale.
pub(crate) fn ecrire_nifti_pas(chemin: &Path, v: &ndarray::Array3<f32>, pas: [f64; 3]) -> Result<(), ErreurSr> {
    let affine = std::array::from_fn(|l| {
        std::array::from_fn(|c| {
            if l == c && l < 3 {
                pas[l]
            } else {
                f64::from(u8::from(l == c))
            }
        })
    });
    ecrire_nifti(chemin, v, &affine)
}

/// Affine (RAS+, mm) de la grille de référence de la SR (pas de 1 mm, axes (y, z, x) de la machine).
///
/// `orientation` : vers où croît chaque indice (lettres R, L, A, P, S, I) ; le voxel (N₀/2, N₁/2, N₂/2) est placé à
/// `centre_mm` (axes x, y, z de la machine), comme dans [`crate::gnl::corriger_volume`]. Sans orientation : identité.
///
/// # Errors
/// Lettres inconnues, ou deux indices le long du même axe du sujet.
pub fn affine_reference(
    dims: [usize; 3],
    centre_mm: [f64; 3],
    orientation: Option<[char; 3]>,
) -> Result<[[f64; 4]; 4], ErreurSr> {
    let mut a = [[0.0; 4]; 4];
    for (k, l) in a.iter_mut().enumerate() {
        l[k] = 1.0;
    }
    let Some(o) = orientation else { return Ok(a) };
    let mut a = [[0.0; 4]; 4];
    a[3][3] = 1.0;
    let mut vus = [false; 3];
    // position de la machine le long des axes de la grille : (y, z, x)
    let m = [centre_mm[1], centre_mm[2], centre_mm[0]];
    for k in 0..3 {
        let (ligne, signe) = match o[k].to_ascii_uppercase() {
            'R' => (0, 1.0),
            'L' => (0, -1.0),
            'A' => (1, 1.0),
            'P' => (1, -1.0),
            'S' => (2, 1.0),
            'I' => (2, -1.0),
            c => {
                return Err(ErreurSr(format!(
                    "orientation : lettre {c} (attendu R, L, A, P, S ou I)"
                )))
            }
        };
        if vus[ligne] {
            return Err(ErreurSr(format!(
                "orientation {o:?} : deux indices le long du même axe"
            )));
        }
        vus[ligne] = true;
        let c = (dims[k] / 2) as f64;
        a[ligne][k] = signe;
        a[ligne][3] += signe * (m[k] - c);
    }
    Ok(a)
}

/// Lettres d'orientation d'un texte (`PLI`).
///
/// # Errors
/// Pas trois lettres.
pub fn lire_orientation(texte: &str) -> Result<[char; 3], ErreurSr> {
    let c: Vec<char> = texte.chars().collect();
    let o: [char; 3] = c
        .try_into()
        .map_err(|_| ErreurSr(format!("orientation {texte} : trois lettres")))?;
    affine_reference([2; 3], [0.0; 3], Some(o))?;
    Ok(o)
}

/// Fichier des facteurs de l'attache robuste (un groupe par plan, jeux `reg` et `inv`, grille mesurée).
pub const FACTEURS_ROBUSTES: &str = "facteurs_robustes.h5";

/// Écrit les facteurs de l'attache robuste ([`FACTEURS_ROBUSTES`]).
pub(crate) fn ecrire_facteurs_robustes(
    chemin: &Path,
    facteurs: &[(String, [ndarray::Array3<f32>; 2])],
) -> Result<(), ErreurSr> {
    let ctx = |e: hdf5::Error| ErreurSr(format!("{} : {e}", chemin.display()));
    let f = hdf5::File::create(chemin).map_err(ctx)?;
    for (plan, [reg, inv]) in facteurs {
        let g = f.create_group(plan).map_err(ctx)?;
        g.new_dataset_builder().with_data(reg).create("reg").map_err(ctx)?;
        g.new_dataset_builder().with_data(inv).create("inv").map_err(ctx)?;
    }
    Ok(())
}

/// Écrit `sr.tsv` : écarts aux données (par plan et par α), σ, w et gain de chaque plan, ρ, σ_HR, σ_y, durées.
pub(crate) fn ecrire_table(
    chemin: &Path,
    r: &ResultatSr,
    gnl: Option<&GnlVolume>,
    bilans_gnl: &[(f64, crate::gnl::BilanGnl)],
    secondes_totales: f64,
) -> Result<(), ErreurSr> {
    let mut t = String::from("grandeur\tplan\talpha\tvaleur\n");
    if let Some(g) = gnl {
        t += &format!(
            "gnl_sha256\t\t\t{}\ngnl_sans_lineaire\t\t\t{}\n",
            g.modele.sha256, g.sans_lineaire as u8
        );
    }
    for (alpha, b) in bilans_gnl {
        t += &format!(
            "gnl_deplacement_max_mm\t\t{alpha}\t{}\ngnl_deplacement_rms_mm\t\t{alpha}\t{}\n\
             gnl_jacobien_min\t\t{alpha}\t{}\ngnl_voxels_au_dela\t\t{alpha}\t{}\n",
            b.deplacement_max_mm, b.deplacement_rms_mm, b.jacobien_min, b.voxels_au_dela
        );
    }
    for (alpha, plan, e) in &r.ecarts {
        t += &format!("ecart_aux_donnees\t{plan}\t{alpha}\t{e}\n");
    }
    for ((plan, s, w), g) in r.poids.iter().zip(&r.gains) {
        t += &format!("sigma\t{plan}\t\t{s}\nw\t{plan}\t\t{w}\ngain\t{plan}\t\t{g}\n");
    }
    for (n, v) in [
        ("rho", r.rapport_hr),
        ("sigma_hr", r.sigma_hr),
        ("sigma_y", r.sigma_y),
        ("secondes_assemblage", r.secondes_assemblage),
        ("secondes_hqs", r.secondes_hqs),
        ("secondes_totales", secondes_totales),
    ] {
        t += &format!("{n}\t\t\t{v}\n");
    }
    std::fs::File::create(chemin)
        .and_then(|mut f| f.write_all(t.as_bytes()))
        .map_err(erreur_e(chemin))
}

/// Document `provenance.json`.
#[allow(clippy::too_many_arguments)]
fn provenance(
    lancement: &Lancement,
    options: &OptionsChaine,
    entrees: &[(PathBuf, String)],
    a_priori: Option<&APriori>,
    sha_gnl: Option<&str>,
    noms: &[String],
    bilan: &Bilan,
) -> Json {
    let chemin = |p: &Path| Json::texte(p.display().to_string());
    let fichiers = |v: &[(PathBuf, String)]| {
        Json::Liste(
            v.iter()
                .map(|(p, h)| Json::objet([("path", chemin(p)), ("sha256", Json::texte(h))]))
                .collect(),
        )
    };
    let r = &bilan.sr;
    Json::objet([
        ("tool", Json::texte(&lancement.outil)),
        (
            "medoxide",
            Json::objet([
                ("version", Json::texte(&lancement.version)),
                ("commit", lancement.commit.as_deref().map_or(Json::Null, Json::texte)),
            ]),
        ),
        (
            "command_line",
            Json::Liste(lancement.ligne_de_commande.iter().map(Json::texte).collect()),
        ),
        (
            "options",
            Json::objet([
                ("seed", Json::Entier(options.graine as i64)),
                (
                    "b0_cost",
                    match options.cout {
                        Cout::Lncc => Json::objet([("similarity", Json::texte("lncc"))]),
                        Cout::Im(im) => Json::objet([
                            ("similarity", Json::texte("mi")),
                            ("mi_sigma_mm", Json::Nombre(im.sigma_mm)),
                            ("mi_bins", Json::Entier(im.classes as i64)),
                            ("mi_min_mass", Json::Nombre(im.masse_min)),
                        ]),
                    },
                ),
                ("iterations", Json::Entier(options.sr.hqs.n_iter as i64)),
                ("grid_extension", Json::Entier(options.sr.extension as i64)),
                (
                    "weight_floor",
                    options.sr.plancher_poids.map_or(Json::Null, Json::Nombre),
                ),
                (
                    "alphas",
                    Json::Liste(options.sr.alphas.iter().map(|a| Json::Nombre(*a)).collect()),
                ),
                (
                    "robust",
                    options.sr.hqs.robuste.as_ref().map_or(Json::Null, |r| {
                        Json::objet([
                            ("cauchy_c", Json::Nombre(r.c)),
                            ("from_iteration", Json::Entier(r.debut as i64)),
                            ("smoothing_voxels", Json::Nombre(r.lissage_vox)),
                        ])
                    }),
                ),
                (
                    "excluded_acquisitions",
                    Json::Liste(
                        options
                            .sr
                            .exclues
                            .iter()
                            .map(|(p, a)| Json::Texte(format!("{p}:{}", if *a == 0 { "reg" } else { "inv" })))
                            .collect(),
                    ),
                ),
                ("pair_readout_profile", Json::Bool(options.sr.profil_paire)),
                ("deformation", Json::Bool(options.deformation)),
                ("stage1", options.etape1.as_deref().map_or(Json::Null, chemin)),
                ("registration", options.recalage.as_deref().map_or(Json::Null, chemin)),
                ("prior", Json::Bool(a_priori.is_some())),
                ("gnl", Json::Bool(options.gnl.is_some())),
            ]),
        ),
        ("device", Json::texte(&lancement.dispositif)),
        ("planes", Json::Liste(noms.iter().map(Json::texte).collect())),
        ("inputs", fichiers(entrees)),
        (
            "prior",
            a_priori.map_or(Json::Null, |a| {
                Json::objet([("path", chemin(&a.chemin)), ("sha256", Json::texte(&a.sha256))])
            }),
        ),
        (
            "gnl",
            match (&options.gnl, sha_gnl) {
                (Some(g), Some(h)) => Json::objet([
                    ("path", chemin(&g.fichier)),
                    ("sha256", Json::texte(h)),
                    ("l_min", Json::Entier(g.l_min as i64)),
                    ("x_max_mm", g.x_max.map_or(Json::Null, |(x, _)| Json::Nombre(x))),
                    ("taper_mm", g.x_max.map_or(Json::Null, |(_, t)| Json::Nombre(t))),
                ]),
                _ => Json::Null,
            },
        ),
        (
            "gnl_volume",
            options.gnl_volume.as_ref().map_or(Json::Null, |g| {
                Json::objet([
                    ("sha256", Json::texte(&g.modele.sha256)),
                    (
                        "signs",
                        Json::Liste(g.modele.signes.iter().map(|s| Json::Nombre(*s)).collect()),
                    ),
                    (
                        "fov_centre_mm",
                        Json::Liste(g.geometrie.centre_mm.iter().map(|c| Json::Nombre(*c)).collect()),
                    ),
                    ("x_limit_mm", g.geometrie.limite_x_mm.map_or(Json::Null, Json::Nombre)),
                    ("without_linear", Json::Bool(g.sans_lineaire)),
                ])
            }),
        ),
        (
            "durations_s",
            Json::objet([
                (
                    "stage1",
                    Json::objet(
                        bilan
                            .secondes_etape1
                            .iter()
                            .map(|(p, s)| (p.as_str(), Json::Nombre(*s))),
                    ),
                ),
                ("registration", bilan.secondes_recalage.map_or(Json::Null, Json::Nombre)),
                ("assembly", Json::Nombre(r.secondes_assemblage)),
                ("pnp_hqs", Json::Nombre(r.secondes_hqs)),
                ("gnl_two_step", bilan.secondes_two_step.map_or(Json::Null, Json::Nombre)),
                ("total", Json::Nombre(bilan.secondes_totales)),
            ]),
        ),
    ])
}

/// Chaîne complète : `ismrmrd` (une acquisition normale et une inversée par plan, plan et polarité lus dans les
/// fichiers) → `sortie` (`sr_a1.nii.gz`, `sr_a0.5.nii.gz`, `sr.tsv`, `recalage.h5`, `etape1/<plan>.h5`,
/// `provenance.json`). `a_priori` : débruiteur identité si `None`. `device` : celui de la SR et du recalage ; l'étape
/// 1 tourne sur sa version avec autodiff.
pub fn executer(
    ismrmrd: &Path,
    sortie: &Path,
    options: &OptionsChaine,
    a_priori: Option<&APriori>,
    device: &Device,
    lancement: &Lancement,
    mut journal: impl FnMut(String),
) -> Result<Bilan, ErreurSr> {
    let t0 = Instant::now();
    std::fs::create_dir_all(sortie).map_err(erreur_e(sortie))?;
    let paires = paires_du_dossier(ismrmrd)?;
    let noms = noms_des_plans(options, &paires)?;
    let dossier_sortie_etape1 = sortie.join(contrat::ulf_etape1("x")).parent().unwrap().to_path_buf();

    // étape 1 : calculée, ou reprise et recopiée
    let (dossier_etape1, secondes_etape1) = match &options.etape1 {
        Some(d) => {
            std::fs::create_dir_all(&dossier_sortie_etape1).map_err(erreur_e(&dossier_sortie_etape1))?;
            for nom in &noms {
                recopier(&d.join(format!("{nom}.h5")), &sortie.join(contrat::ulf_etape1(nom)))?;
            }
            (d.clone(), Vec::new())
        }
        None => {
            let durees = calculer_etape1(
                &paires,
                &noms,
                options.graine,
                options.cout,
                &dossier_sortie_etape1,
                device,
                &mut journal,
            )?;
            (dossier_sortie_etape1.clone(), durees)
        }
    };

    let mut reglages_gnl = options.sr.clone();
    let mut sha_gnl = None;
    if let Some(g) = &options.gnl {
        if options.deformation && options.recalage.is_none() {
            return Err(ErreurSr(
                "GNL et déformation de lecture : l'une ou l'autre (avec --gnl, ajouter --no-deformation)".into(),
            ));
        }
        let modele = crate::gnl::ModeleGnl::lire(&g.fichier, [1.0; 3], None)
            .map_err(|e| ErreurSr(e.to_string()))
            .and_then(|m| crate::gnl_rp::modele_l_min(m, g.l_min).map_err(ErreurSr))?;
        sha_gnl = Some(sha256(&g.fichier).map_err(erreur_e(&g.fichier))?);
        reglages_gnl.gnl = Some(crate::sr::ReglagesGnl { modele, x_max: g.x_max });
    }
    let reglages = &reglages_gnl;
    let modele = a_priori.map(|a| &a.modele);
    let chemin_recalage = sortie.join(contrat::ULF_RECALAGE);

    // recalage : calculé depuis l'étape 1, ou repris et recopié
    let (plans, secondes_recalage): (Vec<PlanEntree>, Option<f64>) = match &options.recalage {
        Some(r) => {
            let plans = plans_depuis_dossiers(ismrmrd, lire_recalage(r)?, &dossier_etape1)?;
            recopier(r, &chemin_recalage)?;
            (plans, None)
        }
        None => {
            let provisoire: BTreeMap<String, Recalage> = noms
                .iter()
                .map(|n| {
                    (
                        n.clone(),
                        Recalage {
                            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                            t: [0.0; 3],
                            deformation: Vec::new(),
                        },
                    )
                })
                .collect();
            let plans = plans_depuis_dossiers(ismrmrd, provisoire, &dossier_etape1)?;
            let t = Instant::now();
            let chaine = ReglagesChaine {
                sr: reglages.clone(),
                deformation: options.deformation,
                ..ReglagesChaine::default()
            };
            let recalages = recaler(&plans, modele, &chaine, device, |l| journal(format!("recalage : {l}")))?;
            let secondes = t.elapsed().as_secs_f64();
            journal(format!("recalage : {secondes:.0} s"));
            ecrire_recalage(&chemin_recalage, &recalages)?;
            let plans = plans
                .into_iter()
                .map(|mut p| {
                    p.recalage = recalages[&p.nom].clone();
                    p
                })
                .collect();
            (plans, Some(secondes))
        }
    };

    // super-résolution
    let t_sr = Instant::now();
    for (p, a) in &reglages.exclues {
        journal(format!(
            "acquisition écartée de l'attache : {p} {}",
            if *a == 0 { "reg" } else { "inv" }
        ));
    }
    if reglages.profil_paire {
        journal("profil de lecture commun à reg et inv".into());
    }
    if let Some(rr) = &reglages.hqs.robuste {
        journal(format!(
            "attache robuste : Cauchy c = {}, dès l'itération {}, lissage {} voxel(s)",
            rr.c, rr.debut, rr.lissage_vox
        ));
    }
    let r = reconstruire(&plans, modele, reglages, device, |it| {
        let robuste = if it.attenues.is_empty() {
            String::new()
        } else {
            format!(
                ", part < 1/2 (reg, inv) {:?}",
                it.attenues
                    .iter()
                    .map(|[a, b]| [(a * 1e4).round() / 1e4, (b * 1e4).round() / 1e4])
                    .collect::<Vec<_>>()
            )
        };
        journal(format!(
            "itération {:2} : σ_k {:.3}, gains {:?}{robuste} ({:.0} s)",
            it.k,
            it.sigma_k,
            it.gains.iter().map(|g| (g * 1e3).round() / 1e3).collect::<Vec<_>>(),
            t_sr.elapsed().as_secs_f64()
        ))
    })?;
    if !r.facteurs_robustes.is_empty() {
        ecrire_facteurs_robustes(&sortie.join(FACTEURS_ROBUSTES), &r.facteurs_robustes)?;
    }
    let affine = {
        let (n0, n1, n2) = r.volumes[0].1.dim();
        let centre = options.gnl_volume.as_ref().map_or([0.0; 3], |g| g.geometrie.centre_mm);
        affine_reference([n0, n1, n2], centre, options.orientation)?
    };
    for (alpha, v) in &r.volumes {
        let Some((_, nom)) = contrat::ULF_VOLUMES.iter().find(|(a, _)| a == alpha) else {
            return Err(ErreurSr(format!("α = {alpha} : pas de nom de volume dans le contrat")));
        };
        ecrire_nifti(&sortie.join(nom), v, &affine)?;
    }
    // GNL appliquée au volume super-résolu (G1 de `main`)
    let mut bilans_gnl = Vec::new();
    if let Some(g) = &options.gnl_volume {
        for (alpha, v) in &r.volumes {
            let Some((_, nom)) = contrat::ULF_VOLUMES_GNL.iter().find(|(a, _)| a == alpha) else {
                return Err(ErreurSr(format!(
                    "α = {alpha} : pas de nom de volume corrigé dans le contrat"
                )));
            };
            let (c, b) = crate::gnl::corriger_volume(v, &g.modele, &g.geometrie);
            journal(format!(
                "GNL, α = {alpha} : |d| max {:.2} mm, rms {:.2} mm, det min {:.3}, {} voxels au-delà de la limite",
                b.deplacement_max_mm, b.deplacement_rms_mm, b.jacobien_min, b.voxels_au_dela
            ));
            ecrire_nifti(&sortie.join(nom), &c, &affine)?;
            bilans_gnl.push((*alpha, b));
        }
    }
    for (alpha, plan, e) in &r.ecarts {
        journal(format!("écart aux données {plan}, α = {alpha} : {e:.4}"));
    }
    // contrôle « two-step » par plan : u de l'étape 1 ramenée par la GNL, dans l'ordre (x, y, z) du repère des gradients
    let mut secondes_two_step = None;
    if let Some(g) = &reglages.gnl {
        let t = Instant::now();
        for p in &plans {
            let (u, pas) =
                crate::gnl_rp::natif_vers_scanner(&p.u, p.entrees.espacement_mm, &p.nom).map_err(ErreurSr)?;
            let (corrige, _) = crate::gnl_rp::corriger_two_step(&u, pas, &g.modele);
            let chemin = sortie.join(contrat::ulf_gnl(&p.nom));
            std::fs::create_dir_all(chemin.parent().unwrap()).map_err(erreur_e(&chemin))?;
            ecrire_nifti_pas(&chemin, &corrige.mapv(|z| z.norm() as f32), pas)?;
        }
        secondes_two_step = Some(t.elapsed().as_secs_f64());
    }
    let secondes_totales = t0.elapsed().as_secs_f64();
    ecrire_table(
        &sortie.join(contrat::ULF_TABLE),
        &r,
        options.gnl_volume.as_ref(),
        &bilans_gnl,
        secondes_totales,
    )?;
    journal(format!(
        "ρ {:.6}, σ_HR {:.5}, σ_y {:.5} ; assemblage {:.0} s, PnP-HQS {:.0} s, total {:.0} s",
        r.rapport_hr, r.sigma_hr, r.sigma_y, r.secondes_assemblage, r.secondes_hqs, secondes_totales
    ));

    // provenance : empreintes des fichiers lus
    let mut entrees = Vec::new();
    for nom in &noms {
        let (reg, inv) = &paires[nom];
        for f in [reg, inv] {
            entrees.push((f.clone(), sha256(f).map_err(erreur_e(f))?));
        }
        if options.etape1.is_some() {
            let f = dossier_etape1.join(format!("{nom}.h5"));
            let h = sha256(&f).map_err(erreur_e(&f))?;
            entrees.push((f, h));
        }
    }
    if let Some(f) = &options.recalage {
        entrees.push((f.clone(), sha256(f).map_err(erreur_e(f))?));
    }
    let bilan = Bilan {
        sr: r,
        secondes_etape1,
        secondes_recalage,
        secondes_two_step,
        secondes_totales,
    };
    let chemin = sortie.join(contrat::ULF_PROVENANCE);
    std::fs::write(
        &chemin,
        provenance(
            lancement,
            options,
            &entrees,
            a_priori,
            sha_gnl.as_deref(),
            &noms,
            &bilan,
        )
        .en_texte(),
    )
    .map_err(erreur_e(&chemin))?;
    Ok(bilan)
}
