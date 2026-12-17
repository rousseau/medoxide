//! Super-résolution de plusieurs séances d'un même sujet (MS, docs/ULF.md) : les paires de chaque plan de chaque séance
//! entrent dans une seule SR, sur la grille de référence de la première séance.
//!
//! Chaque séance apporte les sorties de sa propre chaîne (fichiers ISMRMRD, étape 1, recalage intra-séance) et une pose
//! de séance (A_s, b_s), affine qui porte la position de la tête et l'échelle par axe de la séance vers la première :
//! x_ref = A_s x_s + b_s (mm, repère de la grille de référence, origine au centre). Le recalage de chaque acquisition
//! devient la composition des deux ([`Pose::composer`]) ; les acquisitions sont nommées `<séance>/<plan>`
//! ([`crate::sr::plan_du_nom`]). Le reste de la SR ne change pas.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use medoxide_core::contrat;
use medoxide_core::json::Json;

use crate::chaine::{affine_reference, erreur_e, APriori, GnlVolume, Lancement};
use crate::drunet::sha256;
use crate::reechantillonnage::Recalage;
use crate::sr::{lire_recalage, plans_depuis_dossiers, reconstruire, ErreurSr, PlanEntree, ReglagesSr, ResultatSr};

/// Pose de séance : x_ref = A x + b (mm), dans le repère de la grille de référence (axes 0, 1, 2 de la grille).
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub a: [[f64; 3]; 3],
    pub b: [f64; 3],
}

impl Pose {
    pub fn identite() -> Self {
        Self {
            a: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            b: [0.0; 3],
        }
    }

    /// Lit une pose : trois lignes de quatre nombres (ligne i : A_i0 A_i1 A_i2 b_i) ; lignes vides et `#` ignorées.
    pub fn lire(chemin: &Path) -> Result<Self, ErreurSr> {
        let texte = std::fs::read_to_string(chemin).map_err(erreur_e(chemin))?;
        Self::depuis_texte(&texte).map_err(|e| ErreurSr(format!("{} : {}", chemin.display(), e.0)))
    }

    /// Comme [`Pose::lire`], depuis le texte.
    pub fn depuis_texte(texte: &str) -> Result<Self, ErreurSr> {
        let lignes: Vec<Vec<f64>> = texte
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .map(|l| {
                l.split_whitespace()
                    .map(|v| v.parse::<f64>())
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<_, _>>()
            .map_err(|e| ErreurSr(format!("pose illisible : {e}")))?;
        if lignes.len() != 3 || lignes.iter().any(|l| l.len() != 4) {
            return Err(ErreurSr("pose : trois lignes de quatre nombres attendues".into()));
        }
        let pose = Self {
            a: std::array::from_fn(|i| std::array::from_fn(|j| lignes[i][j])),
            b: std::array::from_fn(|i| lignes[i][3]),
        };
        if !pose.a.iter().flatten().chain(&pose.b).all(|v| v.is_finite()) || pose.determinant().abs() < 1e-6 {
            return Err(ErreurSr("pose : valeurs non finies ou matrice singulière".into()));
        }
        Ok(pose)
    }

    pub fn determinant(&self) -> f64 {
        let a = &self.a;
        a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
    }

    pub fn appliquer(&self, x: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| (0..3).map(|j| self.a[i][j] * x[j]).sum::<f64>() + self.b[i])
    }

    /// Recalage composé : point natif → séance (`r`) → référence (la pose). La déformation de lecture, dans le repère
    /// natif, est gardée telle quelle.
    pub fn composer(&self, r: &Recalage) -> Recalage {
        Recalage {
            m: std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| self.a[i][k] * r.m[k][j]).sum())),
            t: self.appliquer(r.t),
            deformation: r.deformation.clone(),
        }
    }
}

/// Une séance : nom (préfixe des acquisitions, sans barre), sorties de sa chaîne, pose (`None` : identité, pour la
/// séance de référence).
#[derive(Clone, Debug)]
pub struct Seance {
    pub nom: String,
    pub ismrmrd: PathBuf,
    pub recalage: PathBuf,
    pub etape1: PathBuf,
    pub pose: Option<PathBuf>,
}

impl Seance {
    /// Lit `nom=ismrmrd,recalage.h5,etape1[,pose.txt]`.
    pub fn depuis_argument(texte: &str) -> Result<Self, ErreurSr> {
        let (nom, reste) = texte.split_once('=').ok_or_else(|| {
            ErreurSr(format!(
                "séance « {texte} » : nom=ismrmrd,recalage,etape1[,pose] attendu"
            ))
        })?;
        let champs: Vec<&str> = reste.split(',').collect();
        if nom.is_empty() || nom.contains('/') || !(3..=4).contains(&champs.len()) {
            return Err(ErreurSr(format!(
                "séance « {texte} » : nom (sans barre)=ismrmrd,recalage,etape1[,pose] attendu"
            )));
        }
        Ok(Self {
            nom: nom.into(),
            ismrmrd: champs[0].into(),
            recalage: champs[1].into(),
            etape1: champs[2].into(),
            pose: champs.get(3).map(PathBuf::from),
        })
    }
}

/// Plans de toutes les séances, dans l'ordre des séances, nommés `<séance>/<plan>`, recalages composés avec les poses.
/// Rend aussi la pose de chaque séance.
pub fn plans_des_seances(seances: &[Seance]) -> Result<(Vec<PlanEntree>, Vec<Pose>), ErreurSr> {
    let mut noms: Vec<&str> = seances.iter().map(|s| s.nom.as_str()).collect();
    noms.sort_unstable();
    if seances.is_empty() || noms.windows(2).any(|w| w[0] == w[1]) {
        return Err(ErreurSr("au moins une séance, chacune nommée une fois".into()));
    }
    let mut plans = Vec::new();
    let mut poses = Vec::new();
    for s in seances {
        let pose = match &s.pose {
            Some(p) => Pose::lire(p)?,
            None => Pose::identite(),
        };
        let recalages: BTreeMap<String, Recalage> = lire_recalage(&s.recalage)?;
        for mut p in plans_depuis_dossiers(&s.ismrmrd, recalages, &s.etape1)
            .map_err(|e| ErreurSr(format!("séance {} : {}", s.nom, e.0)))?
        {
            p.recalage = pose.composer(&p.recalage);
            p.nom = format!("{}/{}", s.nom, p.nom);
            plans.push(p);
        }
        poses.push(pose);
    }
    Ok((plans, poses))
}

/// Options de la SR de plusieurs séances.
#[derive(Clone, Debug, Default)]
pub struct OptionsSeances {
    pub sr: ReglagesSr,
    /// GNL appliquée au volume final, avec la géométrie de la séance de référence.
    pub gnl_volume: Option<GnlVolume>,
    pub orientation: Option<[char; 3]>,
}

/// SR de plusieurs séances : volumes (`sr_a<α>.nii.gz`, avec GNL `sr_a<α>_gnl.nii.gz`), `sr.tsv` (acquisitions
/// nommées `<séance>/<plan>`), `poses.tsv`, `provenance.json` dans `sortie`.
pub fn executer(
    seances: &[Seance],
    sortie: &Path,
    options: &OptionsSeances,
    a_priori: Option<&APriori>,
    device: &Device,
    lancement: &Lancement,
    mut journal: impl FnMut(String),
) -> Result<ResultatSr, ErreurSr> {
    let t0 = Instant::now();
    std::fs::create_dir_all(sortie).map_err(erreur_e(sortie))?;
    let (plans, poses) = plans_des_seances(seances)?;
    for (s, p) in seances.iter().zip(&poses) {
        journal(format!(
            "séance {} : pose A {:?}, b {:?} mm, det {:.4}",
            s.nom,
            p.a,
            p.b,
            p.determinant()
        ));
    }
    journal(format!(
        "{} acquisitions (paires) : {:?}",
        plans.len(),
        plans.iter().map(|p| &p.nom).collect::<Vec<_>>()
    ));
    let t_sr = Instant::now();
    let r = reconstruire(&plans, a_priori.map(|a| &a.modele), &options.sr, device, |it| {
        journal(format!(
            "itération {:2} : σ_k {:.3}, gains {:?} ({:.0} s)",
            it.k,
            it.sigma_k,
            it.gains.iter().map(|g| (g * 1e3).round() / 1e3).collect::<Vec<_>>(),
            t_sr.elapsed().as_secs_f64()
        ))
    })?;
    let affine = {
        let (n0, n1, n2) = r.volumes[0].1.dim();
        let centre = options.gnl_volume.as_ref().map_or([0.0; 3], |g| g.geometrie.centre_mm);
        affine_reference([n0, n1, n2], centre, options.orientation)?
    };
    for (alpha, v) in &r.volumes {
        let Some((_, nom)) = contrat::ULF_VOLUMES.iter().find(|(a, _)| a == alpha) else {
            return Err(ErreurSr(format!("α = {alpha} : pas de nom de volume dans le contrat")));
        };
        crate::chaine::ecrire_nifti(&sortie.join(nom), v, &affine)?;
    }
    let mut bilans_gnl = Vec::new();
    if let Some(g) = &options.gnl_volume {
        for (alpha, v) in &r.volumes {
            let Some((_, nom)) = contrat::ULF_VOLUMES_GNL.iter().find(|(a, _)| a == alpha) else {
                return Err(ErreurSr(format!(
                    "α = {alpha} : pas de nom de volume corrigé dans le contrat"
                )));
            };
            let (c, b) = crate::gnl::corriger_volume(v, &g.modele, &g.geometrie);
            crate::chaine::ecrire_nifti(&sortie.join(nom), &c, &affine)?;
            bilans_gnl.push((*alpha, b));
        }
    }
    for (alpha, plan, e) in &r.ecarts {
        journal(format!("écart aux données {plan}, α = {alpha} : {e:.4}"));
    }
    let secondes = t0.elapsed().as_secs_f64();
    crate::chaine::ecrire_table(
        &sortie.join(contrat::ULF_TABLE),
        &r,
        options.gnl_volume.as_ref(),
        &bilans_gnl,
        secondes,
    )?;
    let chemin = sortie.join("poses.tsv");
    let mut t = String::from("seance\ta00\ta01\ta02\tb0\ta10\ta11\ta12\tb1\ta20\ta21\ta22\tb2\tdet\n");
    for (s, p) in seances.iter().zip(&poses) {
        t += &s.nom;
        for i in 0..3 {
            for v in p.a[i].iter().chain(std::iter::once(&p.b[i])) {
                t += &format!("\t{v}");
            }
        }
        t += &format!("\t{}\n", p.determinant());
    }
    std::fs::File::create(&chemin)
        .and_then(|mut f| f.write_all(t.as_bytes()))
        .map_err(erreur_e(&chemin))?;
    // provenance : empreintes des fichiers de chaque séance
    let mut fichiers = Vec::new();
    for s in seances {
        let mut liste: Vec<PathBuf> = vec![s.recalage.clone()];
        liste.extend(s.pose.clone());
        for d in [&s.ismrmrd, &s.etape1] {
            let mut f: Vec<PathBuf> = std::fs::read_dir(d)
                .map_err(erreur_e(d))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|e| e == "h5"))
                .collect();
            f.sort();
            liste.extend(f);
        }
        for f in liste {
            let h = sha256(&f).map_err(erreur_e(&f))?;
            fichiers.push(Json::objet([
                ("session", Json::texte(&s.nom)),
                ("path", Json::texte(f.display().to_string())),
                ("sha256", Json::texte(h)),
            ]));
        }
    }
    let prov = Json::objet([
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
        ("device", Json::texte(&lancement.dispositif)),
        ("prior_sha256", a_priori.map_or(Json::Null, |a| Json::texte(&a.sha256))),
        ("iterations", Json::Entier(options.sr.hqs.n_iter as i64)),
        (
            "sessions",
            Json::Liste(seances.iter().map(|s| Json::texte(&s.nom)).collect()),
        ),
        ("inputs", Json::Liste(fichiers)),
        ("seconds", Json::Nombre(secondes)),
    ]);
    let chemin = sortie.join(contrat::ULF_PROVENANCE);
    std::fs::write(&chemin, prov.en_texte()).map_err(erreur_e(&chemin))?;
    journal(format!(
        "σ_HR {:.5}, σ_y {:.5} ; assemblage {:.0} s, PnP-HQS {:.0} s, total {secondes:.0} s",
        r.sigma_hr, r.sigma_y, r.secondes_assemblage, r.secondes_hqs
    ));
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Critère 2 : la composition place le point natif comme les deux transformations appliquées l'une après l'autre.
    #[test]
    fn composition_egale_application_successive() {
        let (c, s) = (0.3f64.cos(), 0.3f64.sin());
        let pose = Pose {
            a: [[1.08 * c, -s, 0.01], [s, 1.05 * c, 0.0], [0.0, 0.02, 0.998]],
            b: [3.0, -7.5, 12.25],
        };
        let r = Recalage {
            m: [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [1.02, 0.0, 0.0]],
            t: [1.5, -2.0, 4.0],
            deformation: vec![0.0; crate::reechantillonnage::exposants_deformation().len()]
                .into_iter()
                .enumerate()
                .map(|(i, _)| 0.1 * (i as f64 + 1.0).sin())
                .collect(),
        };
        let rc = pose.composer(&r);
        for g in [[0.0, 0.0, 0.0], [10.0, -20.0, 5.0], [-100.0, 80.0, -30.0]] {
            let attendu = pose.appliquer(r.vers_reference(g));
            let obtenu = rc.vers_reference(g);
            for i in 0..3 {
                assert!((attendu[i] - obtenu[i]).abs() < 1e-9, "{attendu:?} {obtenu:?}");
            }
        }
    }

    #[test]
    fn lecture_pose_et_seance() {
        let p = Pose::depuis_texte("# pose\n1 0 0 1.5\n0 1 0 -2\n0 0 1 0.25\n").unwrap();
        assert_eq!(p.b, [1.5, -2.0, 0.25]);
        assert!(Pose::depuis_texte("1 0 0 0\n0 1 0 0\n").is_err());
        assert!(Pose::depuis_texte("0 0 0 0\n0 0 0 0\n0 0 0 0\n").is_err());
        let s = Seance::depuis_argument("1208=a,b.h5,c,d.txt").unwrap();
        assert_eq!((s.nom.as_str(), s.pose), ("1208", Some(PathBuf::from("d.txt"))));
        assert!(Seance::depuis_argument("12/08=a,b,c").is_err());
        assert!(Seance::depuis_argument("1208=a,b").is_err());
    }
}
