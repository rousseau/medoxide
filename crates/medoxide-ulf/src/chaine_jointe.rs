//! Chaîne de la reconstruction jointe T1w + T2w (docs/ULF.md, section J), J1.4 : depuis les sorties de la chaîne d'un
//! contraste (J0 : [`crate::chaine::executer`], une par contraste), recalage du deuxième contraste sur le premier
//! ([`crate::contrastes`], J1.2), champ commun ([`crate::jointe_contrastes`], J1.3), puis SR de chaque contraste avec
//! ces champs, GNL du volume comprise.
//!
//! Entrées par contraste : le dossier ISMRMRD et le dossier de sortie de J0 (`recalage.h5`, `etape1/<plan>.h5`,
//! `sr_a1.nii.gz`). Le premier contraste donné est la référence (en pratique la T1w, au meilleur RSB).
//!
//! Sorties dans `sortie` : `j1.json` (transformation entre contrastes, attaches de chaque plan avec les champs de l'étape
//! 1, au départ et à la fin de J1, historique de la perte, coefficients), `champ_j1.nii.gz` (champ commun, grille
//! grossière, Hz), et pour chaque contraste `<contraste>/sr_a<α>.nii.gz`, `<contraste>/sr_a<α>_gnl.nii.gz` (avec la
//! GNL), `<contraste>/sr.tsv`, comme la chaîne d'un contraste.

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use medoxide_core::contrat;
use medoxide_core::json::Json;
use ndarray::Array3;

use crate::chaine::{affine_reference, ecrire_nifti, ecrire_nifti_pas, ecrire_table, erreur_e, GnlVolume};
use crate::contrastes::{recaler_contrastes, RecalageContrastes, ReglagesContrastes};
use crate::drunet::Drunet;
use crate::jointe_contrastes::{estimer_suivi, Contraste, ReglagesJ1, ResultatJ1};
use crate::recalage::flou_f32;
use crate::sr::{
    assembler, lire_recalage, plans_depuis_dossiers, reconstruire_assemble, ErreurSr, ReglagesSr, ResultatSr,
};

/// Un contraste : nom (`t1w`, `t2w`…), dossier ISMRMRD, dossier de sortie de sa chaîne (J0).
#[derive(Clone, Debug)]
pub struct TourJ0 {
    pub nom: String,
    pub ismrmrd: PathBuf,
    pub j0: PathBuf,
}

/// Options de la chaîne jointe.
#[derive(Clone, Debug, Default)]
pub struct OptionsJointe {
    pub sr: ReglagesSr,
    pub j1: ReglagesJ1,
    pub contrastes: ReglagesContrastes,
    pub gnl_volume: Option<GnlVolume>,
    /// Voir [`crate::chaine::OptionsChaine::orientation`].
    pub orientation: Option<[char; 3]>,
}

/// Bilan de la chaîne jointe.
pub struct BilanJointe {
    /// Transformation de chaque contraste vers le premier (le premier : `None`).
    pub recalages: Vec<(String, Option<RecalageContrastes>)>,
    pub j1: ResultatJ1,
    pub sr: Vec<(String, ResultatSr)>,
    pub secondes_recalage: f64,
    pub secondes_j1: f64,
    pub secondes_totales: f64,
}

/// Volume à 1 mm → grille isotrope de 2 mm de même centre (voxel n/2 ↔ voxel N/2), après un flou de 1 voxel.
pub fn vers_2mm(v: &Array3<f32>) -> Array3<f32> {
    let f = flou_f32(v, 1.0);
    let (n0, n1, n2) = v.dim();
    let n = [n0, n1, n2];
    let m = n.map(|x| x / 2);
    Array3::from_shape_fn((m[0], m[1], m[2]), |(i, j, k)| {
        let src: Vec<i64> = [i, j, k]
            .iter()
            .enumerate()
            .map(|(a, &q)| 2 * q as i64 - 2 * (m[a] / 2) as i64 + (n[a] / 2) as i64)
            .collect();
        if src.iter().zip(n).all(|(&s, nn)| s >= 0 && (s as usize) < nn) {
            f[(src[0] as usize, src[1] as usize, src[2] as usize)]
        } else {
            0.0
        }
    })
}

fn vers_dispositif(a: &Array3<f32>, device: &Device) -> Tensor<3> {
    let (n0, n1, n2) = a.dim();
    Tensor::from_data(
        TensorData::new(a.iter().copied().collect::<Vec<_>>(), [n0, n1, n2]),
        (device, DType::F32),
    )
}

fn lire_volume(chemin: &Path) -> Result<Array3<f32>, ErreurSr> {
    medoxide_core::read_volume(chemin).map_err(|e| ErreurSr(format!("{} : {e}", chemin.display())))
}

fn json_recalage(r: &RecalageContrastes) -> Json {
    let l3 = |v: &[f64; 3]| Json::Liste(v.iter().map(|x| Json::Nombre(*x)).collect());
    Json::objet([
        ("m", Json::Liste(r.m.iter().map(l3).collect())),
        ("t_mm", l3(&r.t)),
        ("angles_deg", l3(&r.angles_deg)),
        ("scales", l3(&r.echelles)),
        ("mi_start", Json::Nombre(r.im_depart)),
        ("mi", Json::Nombre(r.im)),
        ("mi_identity", Json::Nombre(r.im_identite)),
        ("identity_kept", Json::Bool(r.identite_gardee)),
    ])
}

/// Chaîne jointe (voir l'en-tête du module). `a_priori` : débruiteur identité si `None`.
pub fn executer_jointe(
    tours: &[TourJ0],
    sortie: &Path,
    options: &OptionsJointe,
    a_priori: Option<&Drunet>,
    device: &Device,
    mut journal: impl FnMut(String),
) -> Result<BilanJointe, ErreurSr> {
    let t0 = Instant::now();
    if tours.len() < 2 {
        return Err(ErreurSr("au moins deux contrastes".into()));
    }
    std::fs::create_dir_all(sortie).map_err(erreur_e(sortie))?;

    // volumes de J0 (le dossier J0 : sortie de `ulf_sr` avec `etape1/` dedans, ou dossier d'un calcul de
    // `scripts/ulf_tour.sh`, `sr/` et `etape1/` côte à côte)
    let dossiers_sr: Vec<PathBuf> = tours
        .iter()
        .map(|tour| {
            if tour.j0.join("sr").join(contrat::ULF_RECALAGE).is_file() {
                tour.j0.join("sr")
            } else {
                tour.j0.clone()
            }
        })
        .collect();
    let mut volumes = Vec::new();
    for d in &dossiers_sr {
        volumes.push(lire_volume(&d.join(contrat::ULF_VOLUMES[0].1))?);
    }

    // J1.2 : chaque contraste recalé sur le premier (IM, grilles de 2 mm), avant d'assembler les problèmes : ses
    // tenseurs (voxels × classes) prennent quelques Go, rendus au dispositif avant la suite
    let t = Instant::now();
    let reference = vers_2mm(&volumes[0].mapv(f32::abs));
    let mut recalages_c = vec![(tours[0].nom.clone(), None)];
    for (tour, v) in tours.iter().zip(&volumes).skip(1) {
        let r = recaler_contrastes(&reference, &vers_2mm(&v.mapv(f32::abs)), &options.contrastes, device);
        journal(format!(
            "recalage {} → {} : IM {:.4} → {:.4} (identité {:.4}{}), angles {:?}°, échelles {:?}, t {:?} mm",
            tour.nom,
            tours[0].nom,
            r.im_depart,
            r.im,
            r.im_identite,
            if r.identite_gardee { ", gardée" } else { "" },
            r.angles_deg,
            r.echelles,
            r.t
        ));
        recalages_c.push((tour.nom.clone(), Some(r)));
    }
    liberer(device);

    // entrées de chaque contraste
    let mut problemes = Vec::new();
    for ((tour, sr_j0), u) in tours.iter().zip(&dossiers_sr).zip(&volumes) {
        let recalages = lire_recalage(&sr_j0.join(contrat::ULF_RECALAGE))?;
        let etape1 = tour.j0.join(contrat::ulf_etape1("x")).parent().unwrap().to_path_buf();
        let plans = plans_depuis_dossiers(&tour.ismrmrd, recalages.clone(), &etape1)?;
        let pb = assembler(&plans, &options.sr, device)?;
        if pb.init.dims() != [u.dim().0, u.dim().1, u.dim().2] {
            return Err(ErreurSr(format!(
                "{} : volume de J0 {:?}, grille de référence {:?}",
                tour.nom,
                u.dim(),
                pb.init.dims()
            )));
        }
        let recs = pb.noms.iter().map(|n| recalages[n].clone()).collect::<Vec<_>>();
        journal(format!("{} : plans {:?}", tour.nom, pb.noms));
        problemes.push((pb, recs));
    }
    let secondes_recalage = t.elapsed().as_secs_f64();

    // J1.3 : champ commun
    let t = Instant::now();
    let mut contrastes: Vec<Contraste> = problemes
        .iter_mut()
        .zip(tours)
        .zip(&volumes)
        .zip(&recalages_c)
        .map(|(((pb_rec, tour), u), (_, rc))| {
            let (pb, recs) = pb_rec;
            Contraste {
                nom: tour.nom.clone(),
                noms_plans: pb.noms.clone(),
                plans: std::mem::take(&mut pb.plans),
                u: vers_dispositif(u, device),
                vers_premier: match rc {
                    Some(r) => (r.m, r.t),
                    None => ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], [0.0; 3]),
                },
                recalages: recs.clone(),
                sigma_ref: pb.sigma_ref,
            }
        })
        .collect();
    let t_j1 = Instant::now();
    let j1 = estimer_suivi(&mut contrastes, &options.j1, device, |pas, total| {
        if pas % 10 == 0 {
            journal(format!(
                "J1, pas {pas} : attache {total:.4} ({:.0} s)",
                t_j1.elapsed().as_secs_f64()
            ));
        }
    });
    let secondes_j1 = t.elapsed().as_secs_f64();
    liberer(device);
    let mut q = 0;
    for c in &contrastes {
        for p in &c.noms_plans {
            journal(format!(
                "J1 {} {p} : attache étape 1 {:.4}, départ {:.4}, fin {:.4}",
                c.nom, j1.attache_etape1[q], j1.attache_depart[q], j1.attache_fin[q]
            ));
            q += 1;
        }
    }
    journal(format!(
        "J1 : {:.0} s, départ {:?}, meilleur point au pas {}",
        secondes_j1, options.j1.depart, j1.meilleur_pas
    ));
    ecrire_nifti_pas(
        &sortie.join("champ_j1.nii.gz"),
        &j1.champ.mapv(|v| v as f32),
        [j1.pas_mm; 3],
    )?;

    // affine de chaque contraste depuis sa propre grille de référence (champs de vue propres à chaque tour)
    let centre = options.gnl_volume.as_ref().map_or([0.0; 3], |g| g.geometrie.centre_mm);
    let affines = volumes
        .iter()
        .map(|v| {
            let (n0, n1, n2) = v.dim();
            affine_reference([n0, n1, n2], centre, options.orientation)
        })
        .collect::<Result<Vec<_>, _>>()?;

    // J1.4 : SR de chaque contraste avec les champs de J1
    let mut srs = Vec::new();
    for (((pb, _), c), affine) in problemes.iter_mut().zip(contrastes).zip(&affines) {
        pb.plans = c.plans;
        let dossier = sortie.join(&c.nom);
        std::fs::create_dir_all(&dossier).map_err(erreur_e(&dossier))?;
        let t_sr = Instant::now();
        let nom = c.nom.clone();
        let r = reconstruire_assemble(pb, a_priori, &options.sr, |it| {
            journal(format!(
                "SR {nom}, itération {:2} : σ_k {:.3} ({:.0} s)",
                it.k,
                it.sigma_k,
                t_sr.elapsed().as_secs_f64()
            ))
        });
        for (alpha, v) in &r.volumes {
            if let Some((_, n)) = contrat::ULF_VOLUMES.iter().find(|(a, _)| a == alpha) {
                ecrire_nifti(&dossier.join(n), v, affine)?;
            }
        }
        let mut bilans_gnl = Vec::new();
        if let Some(g) = &options.gnl_volume {
            for (alpha, v) in &r.volumes {
                if let Some((_, n)) = contrat::ULF_VOLUMES_GNL.iter().find(|(a, _)| a == alpha) {
                    let (corrige, b) = crate::gnl::corriger_volume(v, &g.modele, &g.geometrie);
                    ecrire_nifti(&dossier.join(n), &corrige, affine)?;
                    bilans_gnl.push((*alpha, b));
                }
            }
        }
        for (alpha, plan, e) in &r.ecarts {
            journal(format!("écart aux données {} {plan}, α = {alpha} : {e:.4}", c.nom));
        }
        ecrire_table(
            &dossier.join(contrat::ULF_TABLE),
            &r,
            options.gnl_volume.as_ref(),
            &bilans_gnl,
            t_sr.elapsed().as_secs_f64(),
        )?;
        srs.push((c.nom, r));
        liberer(device);
    }

    let secondes_totales = t0.elapsed().as_secs_f64();
    let nombres = |v: &[f64]| Json::Liste(v.iter().map(|x| Json::Nombre(*x)).collect());
    let doc = Json::objet([
        (
            "contrasts",
            Json::Liste(
                tours
                    .iter()
                    .map(|t| {
                        Json::objet([
                            ("name", Json::texte(&t.nom)),
                            ("ismrmrd", Json::texte(t.ismrmrd.display().to_string())),
                            ("j0", Json::texte(t.j0.display().to_string())),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "to_first",
            Json::objet(
                recalages_c
                    .iter()
                    .map(|(n, r)| (n.as_str(), r.as_ref().map_or(Json::Null, json_recalage))),
            ),
        ),
        (
            "planes",
            Json::Liste(
                j1.coefficients
                    .iter()
                    .enumerate()
                    .map(|(i, (c, p, k))| {
                        Json::objet([
                            ("contrast", Json::texte(c)),
                            ("plane", Json::texte(p)),
                            ("fidelity_stage1", Json::Nombre(j1.attache_etape1[i])),
                            ("fidelity_start", Json::Nombre(j1.attache_depart[i])),
                            ("fidelity_end", Json::Nombre(j1.attache_fin[i])),
                            ("coefficients_reg", nombres(&k[0])),
                            ("coefficients_inv", nombres(&k[1])),
                        ])
                    })
                    .collect(),
            ),
        ),
        ("loss", nombres(&j1.historique)),
        ("best_step", Json::Nombre(j1.meilleur_pas as f64)),
        (
            "start",
            Json::texte(match options.j1.depart {
                crate::jointe_contrastes::DepartJ1::Etape1 => "stage1",
                crate::jointe_contrastes::DepartJ1::Projete => "projected",
            }),
        ),
        ("field_step_mm", Json::Nombre(j1.pas_mm)),
        (
            "durations_s",
            Json::objet([
                ("registration", Json::Nombre(secondes_recalage)),
                ("j1", Json::Nombre(secondes_j1)),
                ("total", Json::Nombre(secondes_totales)),
            ]),
        ),
    ]);
    let chemin = sortie.join("j1.json");
    std::fs::write(&chemin, doc.en_texte()).map_err(erreur_e(&chemin))?;
    Ok(BilanJointe {
        recalages: recalages_c,
        j1,
        sr: srs,
        secondes_recalage,
        secondes_j1,
        secondes_totales,
    })
}

/// Rend au dispositif la mémoire que sa réserve garde après les calculs terminés (GPU de 11 Go).
fn liberer(device: &Device) {
    let _ = device.sync();
    device.memory_cleanup();
}
