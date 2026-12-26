//! Super-résolution multi-plans de bout en bout (étape 2, docs/ULF.md, G5) : API appelable sans fichiers de test.
//! Portage de l'assemblage de `mo_sr1mm.main` (fmi @ 904827d, options de P1).
//!
//! Entrées par plan (`yz`, `xy`, `zx`) : [`Entrees`] (P6, modèle de bruit compris), la sortie de l'étape 1 (b0 en Hz et
//! image complexe u, grille BR) et le recalage vers la référence. [`assembler`] construit le problème (R_p, A_{p,a} et
//! sensibilités initiales, profil de lecture, K_p, w_p, initialisation, support, σ_HR, σ_y) ; [`reconstruire`] lance
//! PnP-HQS et rend les volumes à 1 mm (grille de référence 230 × 230 × `extension`, repère du plan yz) et les écarts
//! aux données par plan. Aucune lecture de fichier dans ces deux fonctions ; [`lire_recalage`] lit le fichier de recalage.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::{DType, TensorData};
use ndarray::{Array3, Ix1, Ix2};
use rustfft::num_complex::Complex64;

use crate::bruit::{rapport_sigma_hr, ModeleBruit};
use crate::drunet::{debruiter_volume, Drunet};
use crate::entrees::Entrees;
use crate::hqs::{ecart_aux_donnees, melange, pnp_hqs, Iteration, ReglagesHqs};
use crate::initialisation::{support, vers_reference_replis, zero_remplissage};
use crate::multiplan::PlanSr;
use crate::operateur::Complexe;
use crate::operateur_sr::OperateurSr;
use crate::poids::{poids_zone, PonderationK, AXE_X_REF};
use crate::reechantillonnage::{Recalage, Reechantillonneur};
use crate::sensibilites::{profils_lecture, profils_paire, sensibilites_initiales};
use crate::separable::interpoler;

/// Ordre des plans (`mo_sr1mm` trie les plans ainsi ; σ_ref et σ_y viennent du premier). Un plan est nommé par les
/// axes de la machine de sa lecture puis de sa phase 1 ; la phase 2 est l'axe restant. Les trois premiers sont ceux de
/// fmi ; `yx` (lecture y, phase 1 x, phase 2 z) est l'orientation o3 du tour de référence de Spinloop, dont o1 et o2
/// sont `yz` et `zx` ; les deux derniers complètent les six permutations. Le plan `yz` est la référence.
pub const PLANS: [&str; 6] = ["yz", "xy", "zx", "yx", "zy", "xz"];

/// Axes de la machine (lecture, phase 1, phase 2) d'un plan connu : ses deux lettres, puis l'axe restant.
pub fn axes_du_plan(plan: &str) -> Option<[char; 3]> {
    if !PLANS.contains(&plan) {
        return None;
    }
    let mut c = plan.chars();
    let (a, b) = (c.next()?, c.next()?);
    let reste = ['x', 'y', 'z'].into_iter().find(|v| *v != a && *v != b)?;
    Some([a, b, reste])
}
/// Axes du débruitage 2,5D (`PRIOR_AXES`).
pub const AXES_A_PRIORI: [usize; 3] = [0, 1, 2];

/// Axe natif qui encode x en phase (`FOLD_AXIS`) : replié quand la grille est étendue. Aucun quand x est la lecture
/// (plans `xy` et `xz`).
pub fn axe_repli(plan: &str) -> Option<usize> {
    let axes = axes_du_plan(plan)?;
    axes.iter().position(|a| *a == 'x').filter(|&i| i > 0)
}

/// Grille fine (1 mm) d'un plan, par axe natif : son champ de vue (pas × matrice) arrondi au millimètre.
pub fn dims_fines(e: &Entrees) -> [usize; 3] {
    let d: [usize; 3] = e.k_reg.dim().into();
    std::array::from_fn(|a| (e.espacement_mm[a] * d[a] as f64).round() as usize)
}

/// Axes de la référence, rangée comme le plan yz : (y, z, x).
const AXES_REF: [char; 3] = ['y', 'z', 'x'];

/// Grille de référence (1 mm, repère du plan yz) des plans `noms` de grilles fines `fines` : le long de chaque axe, le
/// plus grand champ de vue des plans ; selon x, au moins `extension` (étendue au-delà du champ de vue, côté inférieur
/// par le support). Rend aussi le plus grand champ de vue selon x (le support en dépend). Avec des plans de même champ
/// de vue, c'est la grille d'avant les champs par plan : (champ, champ, `extension`).
pub fn grille_reference(noms: &[&str], fines: &[[usize; 3]], extension: usize) -> ([usize; 3], usize) {
    let mut dims = [0usize; 3];
    for (nom, f) in noms.iter().zip(fines) {
        let axes = axes_du_plan(nom).expect("plan connu");
        for (i, l) in AXES_REF.iter().enumerate() {
            let a = axes.iter().position(|b| b == l).expect("trois axes");
            dims[i] = dims[i].max(f[a]);
        }
    }
    let n_fov = dims[AXE_X_REF];
    dims[AXE_X_REF] = n_fov.max(extension);
    (dims, n_fov)
}

/// Axes repliés d'un plan de grille fine `dims_hr` dans la référence `dims_ref` : chaque axe de phase (natif 1 ou 2)
/// dont le champ de vue est plus court que la référence le long du même axe de la machine, étendu à celle-ci. La
/// lecture n'est jamais repliée (le filtre de réception coupe ce qui la dépasse). Avec des plans de même champ de vue,
/// seul l'axe qui encode x en phase l'est, depuis `extension` ([`axe_repli`]).
pub fn replis_du_plan(nom: &str, dims_hr: [usize; 3], dims_ref: [usize; 3]) -> Vec<(usize, usize)> {
    let axes = axes_du_plan(nom).expect("plan connu");
    (1..3)
        .filter_map(|a| {
            let i = AXES_REF.iter().position(|l| *l == axes[a]).expect("trois axes");
            (dims_ref[i] > dims_hr[a]).then_some((a, dims_ref[i]))
        })
        .collect()
}

/// Erreur de la chaîne.
#[derive(Debug)]
pub struct ErreurSr(pub String);

impl std::fmt::Display for ErreurSr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ErreurSr {}

fn erreur<T>(m: impl Into<String>) -> Result<T, ErreurSr> {
    Err(ErreurSr(m.into()))
}

/// Plan d'un nom d'acquisition : la partie après la dernière barre (`1216/yz` → `yz`, `yz` → `yz`). Une SR de
/// plusieurs séances (docs/ULF.md, MS) nomme ses plans `<séance>/<plan>`.
pub fn plan_du_nom(nom: &str) -> &str {
    nom.rsplit('/').next().unwrap_or(nom)
}

/// Un plan : entrées de P6, sortie de l'étape 1, recalage.
#[derive(Clone, Debug)]
pub struct PlanEntree {
    /// Un des [`PLANS`], précédé de `<séance>/` dans une SR de plusieurs séances ([`plan_du_nom`]).
    pub nom: String,
    pub entrees: Entrees,
    /// B0 (Hz), grille BR.
    pub b0_hz: Array3<f64>,
    /// Image de l'étape 1 (complexe, à l'échelle des données), grille BR.
    pub u: Array3<Complex64>,
    pub recalage: Recalage,
}

impl PlanEntree {
    /// Le plan ([`PLANS`]) de cette acquisition, sans la séance.
    pub fn plan(&self) -> &str {
        plan_du_nom(&self.nom)
    }
}

/// Réglages de la chaîne ; `Default` : ceux de P1.
#[derive(Clone, Debug)]
pub struct ReglagesSr {
    pub hqs: ReglagesHqs,
    /// Taille de la grille de référence selon x (axe 2), étendue du côté inférieur au-delà du champ de vue.
    pub extension: usize,
    /// Plancher des poids de zone W ; `None` : attache non pondérée (pas de K_p, comme `mo_sr1mm` sans
    /// `--weight-floor`, utilisé par la première SR intermédiaire du recalage, G6).
    pub plancher_poids: Option<f64>,
    /// Volumes rendus : u + α (z − u).
    pub alphas: Vec<f64>,
    /// GNL dans R_p (G1, variante A de G0) ; `None` : sans GNL. Exclut la déformation de lecture du recalage.
    pub gnl: Option<ReglagesGnl>,
    /// Acquisitions écartées de l'attache : (plan, 0 pour reg ou 1 pour inv). Elles servent encore aux sensibilités.
    pub exclues: Vec<(String, usize)>,
    /// Profil de lecture commun à reg et inv ([`profils_paire`]) quand le rapport d'intensité reg / inv est déjà estimé
    /// sur les données (`hqs.gain`) ; `false` (défaut, fmi) : un profil par acquisition, multiplié par ce gain.
    pub profil_paire: bool,
}

/// GNL de la SR : modèle (avec son `l_min`) et coupure facultative (x_max, raccord en mm, `--gnl-xmax` de G0).
#[derive(Clone, Debug)]
pub struct ReglagesGnl {
    pub modele: crate::gnl::ModeleGnl,
    pub x_max: Option<(f64, f64)>,
}

impl Default for ReglagesSr {
    fn default() -> Self {
        Self {
            hqs: ReglagesHqs::default(),
            extension: 320,
            plancher_poids: Some(0.1),
            alphas: vec![1.0, 0.5],
            gnl: None,
            exclues: Vec::new(),
            profil_paire: false,
        }
    }
}

/// Problème assemblé, prêt pour PnP-HQS.
pub struct Probleme {
    pub noms: Vec<String>,
    pub plans: Vec<PlanSr>,
    /// Initialisation (grille de référence) et support de u.
    pub init: Tensor<3>,
    pub masque: Tensor<3>,
    pub sigma_ref: f64,
    /// σ_p de chaque plan.
    pub sigmas: Vec<f64>,
    /// ρ, σ_HR, σ_y.
    pub rapport_hr: f64,
    pub sigma_hr: f64,
    pub sigma_y: f64,
    /// Profil du bruit (BR) et acq (masque × fenêtre, sur le dispositif) de chaque plan, pour l'écart aux données.
    pub profils_bruit: Vec<Vec<f64>>,
    pub acqs: Vec<Tensor<3>>,
}

/// Résultat de la chaîne.
#[derive(Clone, Debug)]
pub struct ResultatSr {
    /// (α, volume) ; grille de référence, pas de 1 mm.
    pub volumes: Vec<(f64, Array3<f32>)>,
    /// (α, plan, écart aux données).
    pub ecarts: Vec<(f64, String, f64)>,
    /// Gains globaux des plans à la dernière itération.
    pub gains: Vec<f64>,
    /// (plan, σ_p, w_p).
    pub poids: Vec<(String, f64, f64)>,
    /// Attache robuste : facteurs (reg, inv) de chaque plan sur la grille mesurée, recalculés sur le z final ; vide sans
    /// attache robuste.
    pub facteurs_robustes: Vec<(String, [Array3<f32>; 2])>,
    pub rapport_hr: f64,
    pub sigma_hr: f64,
    pub sigma_y: f64,
    /// Durées (s) : assemblage, PnP-HQS.
    pub secondes_assemblage: f64,
    pub secondes_hqs: f64,
}

fn reel_vers(a: &Array3<f64>, device: &Device, dtype: DType) -> Tensor<3> {
    let (n0, n1, n2) = a.dim();
    Tensor::from_data(
        TensorData::new(a.iter().copied().collect::<Vec<_>>(), [n0, n1, n2]),
        (device, dtype),
    )
}

fn complexe_vers(a: &Array3<Complex64>, device: &Device, dtype: DType) -> Complexe<3> {
    Complexe::new(
        reel_vers(&a.mapv(|z| z.re), device, dtype),
        reel_vers(&a.mapv(|z| z.im), device, dtype),
    )
}

/// Tenseur → tableau `f32` de l'hôte.
pub fn vers_hote(t: Tensor<3>) -> Array3<f32> {
    let [n0, n1, n2] = t.dims();
    let v = t
        .try_into_data_dtype(DType::F32)
        .expect("conversion f32")
        .try_to_vec::<f32>()
        .expect("lecture f32");
    Array3::from_shape_vec((n0, n1, n2), v).expect("forme")
}

/// Assemble le problème (`mo_sr1mm.main` jusqu'à `pnp_multi`), en `f32` sur `device` ; la partie BR des sensibilités
/// initiales est calculée en `f64` sur le CPU, comme dans les tests de G3.
pub fn assembler(plans: &[PlanEntree], reglages: &ReglagesSr, device: &Device) -> Result<Probleme, ErreurSr> {
    let dtype = DType::F32;
    let cpu = Device::flex();
    let mut tries: Vec<&PlanEntree> = plans.iter().collect();
    for (nom, a) in &reglages.exclues {
        if *a > 1 || !tries.iter().any(|p| &p.nom == nom) {
            return erreur(format!("acquisition écartée inconnue : {nom}:{a}"));
        }
    }
    for p in &tries {
        if !PLANS.contains(&p.plan()) {
            return erreur(format!("plan inconnu : {} (attendus : {})", p.nom, PLANS.join(", ")));
        }
    }
    // tri stable : par plan, et dans un même plan dans l'ordre reçu (séance de référence d'abord)
    tries.sort_by_key(|p| PLANS.iter().position(|n| *n == p.plan()).unwrap());
    let mut vus: Vec<&str> = tries.iter().map(|p| p.nom.as_str()).collect();
    vus.sort_unstable();
    if vus.windows(2).any(|w| w[0] == w[1]) || tries.is_empty() {
        return erreur("chaque acquisition (séance et plan) au plus une fois, au moins un plan");
    }
    for p in &tries {
        if p.b0_hz.dim() != p.entrees.k_reg.dim() || p.u.dim() != p.entrees.k_reg.dim() {
            return erreur(format!("plan {} : grilles BR incohérentes", p.nom));
        }
    }
    // chaque plan garde sa matrice et son champ de vue ; la référence couvre le plus grand champ le long de chaque axe
    let fines: Vec<[usize; 3]> = tries.iter().map(|p| dims_fines(&p.entrees)).collect();
    let noms: Vec<&str> = tries.iter().map(|p| p.plan()).collect();
    let (dims_ref, n_fov) = grille_reference(&noms, &fines, reglages.extension);

    let bruits: Vec<ModeleBruit> = tries
        .iter()
        .map(|p| ModeleBruit::depuis_entrees(&p.entrees).map_err(|e| ErreurSr(format!("plan {} : {e}", p.nom))))
        .collect::<Result<_, _>>()?;
    let sigmas: Vec<f64> = bruits.iter().map(|b| b.sigma).collect();
    let sigma_ref = if tries[0].plan() == "yz" {
        sigmas[0]
    } else {
        sigmas.iter().copied().fold(f64::INFINITY, f64::min)
    };
    let b0 = &bruits[0];
    let rapport_hr = rapport_sigma_hr(&b0.profil, &b0.fenetre, fines[0][0]);
    // deux acquisitions par plan (et par séance)
    let sigma_hr = sigma_ref / 2f64.sqrt() * rapport_hr / (tries.len() as f64).sqrt();
    let acq0 = b0.acq();
    let sigma_y = sigma_ref / (acq0.iter().map(|v| v * v).sum::<f64>() / acq0.len() as f64).sqrt();

    let mut out = Vec::with_capacity(tries.len());
    let mut init: Option<Tensor<3>> = None;
    let (mut profils_bruit, mut acqs) = (Vec::new(), Vec::new());
    for (((p, sigma), bruit), &dims_hr) in tries.iter().zip(&sigmas).zip(&bruits).zip(&fines) {
        let e = &p.entrees;
        let (dims_br, pas_br): ([usize; 3], [f64; 3]) = (e.k_reg.dim().into(), e.espacement_mm);
        let replis = replis_du_plan(p.plan(), dims_hr, dims_ref);
        let k64 = [
            complexe_vers(&e.k_reg, &cpu, DType::F64),
            complexe_vers(&e.k_inv, &cpu, DType::F64),
        ];
        let b0_br = reel_vers(&p.b0_hz, &cpu, DType::F64);
        let c0 = sensibilites_initiales(&k64, &e.temps, &b0_br, pas_br, dims_hr, device, dtype);
        let b0_hr = interpoler(b0_br, dims_hr).cast(dtype).to_device(device);
        let acq = reel_vers(&bruit.acq(), device, dtype);
        let op = OperateurSr::new(dims_hr, &e.temps, b0_hr, acq.clone(), device, dtype)
            .avec_sensibilites(c0[0].clone(), c0[1].clone());
        let mut k = reglages.plancher_poids.map(|plancher| {
            PonderationK::new(
                &poids_zone(&p.recalage, dims_br, pas_br, plancher),
                dims_br,
                device,
                dtype,
            )
        });
        let fixes: [f64; 2] = std::array::from_fn(|a| {
            if reglages.exclues.contains(&(p.nom.clone(), a)) {
                0.0
            } else {
                1.0
            }
        });
        if fixes != [1.0; 2] {
            let base = k.unwrap_or_else(|| PonderationK::uniforme(dims_br, device, dtype));
            k = Some(base.avec_fixes(fixes));
        }
        let gnl = match &reglages.gnl {
            Some(g) => {
                if !p.recalage.deformation.is_empty() {
                    return erreur(format!(
                        "plan {} : GNL et déformation de lecture, l'une ou l'autre",
                        p.nom
                    ));
                }
                let dims_nat = crate::reechantillonnage::dims_etendues(dims_hr, &replis);
                Some(
                    crate::gnl_rp::GnlNative::pour_grille(&g.modele, p.plan(), dims_nat, [1.0; 3], g.x_max)
                        .map_err(ErreurSr)?,
                )
            }
            None => None,
        };
        let r =
            Reechantillonneur::avec_replis_gnl(&p.recalage, dims_ref, dims_hr, &replis, gnl.as_ref(), device, dtype);
        // initialisation : zéro-remplissage de |u| (calculé en f64 comme `m0_zero_fill_1mm`), ramené dans la référence
        let zf = zero_remplissage(&reel_vers(&p.u.mapv(|z| z.norm()), &cpu, DType::F64), dims_hr)
            .cast(dtype)
            .to_device(device);
        let ri = vers_reference_replis(&zf, &p.recalage, dims_ref, &replis, dtype);
        init = Some(match init {
            Some(s) => s + ri,
            None => ri,
        });
        let profils = profils_lecture(&bruit.profil, dims_hr[0]);
        out.push(PlanSr {
            r,
            op,
            k,
            poids: sigma_ref / sigma,
            y: [
                complexe_vers(&e.k_reg, device, dtype),
                complexe_vers(&e.k_inv, device, dtype),
            ],
            profil: Some(if reglages.profil_paire && reglages.hqs.gain {
                profils_paire(&profils)
            } else {
                profils
            }),
        });
        profils_bruit.push(bruit.profil.clone());
        acqs.push(acq);
    }
    let init = init.unwrap() / tries.len() as f64;
    Ok(Probleme {
        noms: tries.iter().map(|p| p.nom.clone()).collect(),
        plans: out,
        masque: support(dims_ref, n_fov, device, dtype),
        init,
        sigma_ref,
        sigmas,
        rapport_hr,
        sigma_hr,
        sigma_y,
        profils_bruit,
        acqs,
    })
}

/// Chaîne complète : assemblage, PnP-HQS (débruiteur : DRUNet 2,5D de max(u, 0), ou identité sans a priori), volumes
/// et écarts aux données. `suivi` est appelé après chaque itération.
pub fn reconstruire<S: FnMut(&Iteration)>(
    plans: &[PlanEntree],
    a_priori: Option<&Drunet>,
    reglages: &ReglagesSr,
    device: &Device,
    suivi: S,
) -> Result<ResultatSr, ErreurSr> {
    let t0 = Instant::now();
    let mut pb = assembler(plans, reglages, device)?;
    let secondes_assemblage = t0.elapsed().as_secs_f64();
    let mut r = reconstruire_assemble(&mut pb, a_priori, reglages, suivi);
    r.secondes_assemblage = secondes_assemblage;
    Ok(r)
}

/// PnP-HQS, volumes et écarts aux données d'un problème déjà assemblé ([`assembler`]), dont les opérateurs ont pu être
/// modifiés (champs de la reconstruction jointe J1, `jointe_contrastes`). `secondes_assemblage` vaut 0.
pub fn reconstruire_assemble<S: FnMut(&Iteration)>(
    pb: &mut Probleme,
    a_priori: Option<&Drunet>,
    reglages: &ReglagesSr,
    mut suivi: S,
) -> ResultatSr {
    let secondes_assemblage = 0.0;
    let t1 = Instant::now();
    let mut gains = vec![1.0; pb.plans.len()];
    let (z, u) = pnp_hqs(
        &mut pb.plans,
        &pb.init,
        &pb.masque,
        pb.sigma_hr,
        pb.sigma_y,
        &reglages.hqs,
        |u, s| match a_priori {
            Some(m) => debruiter_volume(m, &u.clone().clamp_min(0.0), s, &AXES_A_PRIORI),
            None => u.clone(),
        },
        |it| {
            gains = it.gains.clone();
            suivi(it)
        },
    );
    let secondes_hqs = t1.elapsed().as_secs_f64();
    let facteurs_robustes = match &reglages.hqs.robuste {
        Some(rr) => pb
            .noms
            .iter()
            .zip(&pb.plans)
            .map(|(n, p)| {
                let [f0, f1] = crate::robuste::facteurs_plan(&p.op, &p.r.direct(&z), &p.y, rr);
                (n.clone(), [vers_hote(f0), vers_hote(f1)])
            })
            .collect(),
        None => Vec::new(),
    };
    let mut volumes = Vec::new();
    let mut ecarts = Vec::new();
    for &alpha in &reglages.alphas {
        let v = melange(&z, &u, alpha);
        for (i, p) in pb.plans.iter().enumerate() {
            let e = ecart_aux_donnees(&p.op, &p.r.direct(&v), &p.y, &pb.profils_bruit[i], &pb.acqs[i]);
            ecarts.push((alpha, pb.noms[i].clone(), e));
        }
        volumes.push((alpha, vers_hote(v)));
    }
    ResultatSr {
        volumes,
        ecarts,
        gains,
        poids: pb
            .noms
            .iter()
            .zip(&pb.sigmas)
            .map(|(n, s)| (n.clone(), *s, pb.sigma_ref / s))
            .collect(),
        facteurs_robustes,
        rapport_hr: pb.rapport_hr,
        sigma_hr: pb.sigma_hr,
        sigma_y: pb.sigma_y,
        secondes_assemblage,
        secondes_hqs,
    }
}

/// Lit un fichier de recalage HDF5 : un groupe par plan avec `m` (3 × 3), `t` (3, mm) et, s'il y a une déformation de
/// lecture, `deformation` (coefficients dans l'ordre de [`crate::reechantillonnage::exposants_deformation`]).
pub fn lire_recalage(chemin: &Path) -> Result<BTreeMap<String, Recalage>, ErreurSr> {
    let ctx = |e: hdf5::Error| ErreurSr(format!("{} : {e}", chemin.display()));
    let f = hdf5::File::open(chemin).map_err(ctx)?;
    let mut out = BTreeMap::new();
    for nom in f.member_names().map_err(ctx)? {
        if !PLANS.contains(&nom.as_str()) {
            continue;
        }
        let g = f.group(&nom).map_err(ctx)?;
        let m = g.dataset("m").and_then(|d| d.read::<f64, Ix2>()).map_err(ctx)?;
        let t = g.dataset("t").and_then(|d| d.read::<f64, Ix1>()).map_err(ctx)?;
        if m.dim() != (3, 3) || t.len() != 3 {
            return erreur(format!(
                "{} : plan {nom}, m doit être 3 × 3 et t de taille 3",
                chemin.display()
            ));
        }
        let deformation = if g.link_exists("deformation") {
            g.dataset("deformation")
                .and_then(|d| d.read::<f64, Ix1>())
                .map_err(ctx)?
                .to_vec()
        } else {
            Vec::new()
        };
        let n_def = crate::reechantillonnage::exposants_deformation().len();
        if !deformation.is_empty() && deformation.len() != n_def {
            return erreur(format!(
                "plan {nom} : {} coefficients de déformation, {n_def} attendus",
                deformation.len()
            ));
        }
        out.insert(
            nom,
            Recalage {
                m: std::array::from_fn(|i| std::array::from_fn(|j| m[[i, j]])),
                t: std::array::from_fn(|i| t[i]),
                deformation,
            },
        );
    }
    if out.is_empty() {
        return erreur(format!("{} : aucun plan ({})", chemin.display(), PLANS.join(", ")));
    }
    Ok(out)
}

/// Écrit un fichier de recalage (format de [`lire_recalage`]).
pub fn ecrire_recalage(chemin: &Path, recalages: &BTreeMap<String, Recalage>) -> Result<(), ErreurSr> {
    let ctx = |e: hdf5::Error| ErreurSr(format!("{} : {e}", chemin.display()));
    let f = hdf5::File::create(chemin).map_err(ctx)?;
    for (nom, r) in recalages {
        let g = f.create_group(nom).map_err(ctx)?;
        let m = ndarray::Array2::from_shape_fn((3, 3), |(i, j)| r.m[i][j]);
        g.new_dataset_builder().with_data(&m).create("m").map_err(ctx)?;
        g.new_dataset_builder()
            .with_data(&ndarray::arr1(&r.t))
            .create("t")
            .map_err(ctx)?;
        if !r.deformation.is_empty() {
            g.new_dataset_builder()
                .with_data(&ndarray::Array1::from(r.deformation.clone()))
                .create("deformation")
                .map_err(ctx)?;
        }
    }
    Ok(())
}

/// Paires (reg, inv) de chaque plan parmi les fichiers ISMRMRD d'un dossier ([`fichiers_ismrmrd`] : un dossier à plat,
/// ou une séance Spinloop importée). Fichiers au contrat multiplane-1
/// (ADR 0029 de Spinloop) : appariés par `pair` ; sinon par le plan et la polarité de lecture lus dans les fichiers
/// (séances antérieures au contrat). Voir [`apparier`] pour les refus.
pub fn paires_du_dossier(
    dossier: &Path,
) -> Result<BTreeMap<String, (std::path::PathBuf, std::path::PathBuf)>, ErreurSr> {
    let fichiers = fichiers_ismrmrd(dossier)?;
    let mut lus = Vec::new();
    for f in fichiers {
        let a = medoxide_ismrmrd::lire(&f).map_err(|e| ErreurSr(format!("{} : {e:?}", f.display())))?;
        lus.push(FichierLu {
            plan: crate::entrees::plan_de(&a),
            polarite: a.polarite_lecture,
            multiplans: a.multiplans,
            chemin: f,
        });
    }
    apparier(lus)
}

/// Fichier qui signe un dossier de séance Spinloop importée (`spinloop-data`, `MANIFEST_FILE`).
pub const MANIFESTE_SPINLOOP: &str = "manifest.json";

/// Les fichiers ISMRMRD à lire dans `dossier`, triés par nom.
///
/// - Dossier de séance Spinloop importée (`manifest.json`, une acquisition par sous-dossier `acq-NN_<slug>/raw.h5`) :
///   les `raw.h5` qui annoncent un contrat (`acquisition_contract`), les autres (bruit, référence, profils…) laissés de
///   côté ; refus s'il n'y en a aucun.
/// - Sinon : les `.h5` du dossier lui-même, tous lus.
pub fn fichiers_ismrmrd(dossier: &Path) -> Result<Vec<std::path::PathBuf>, ErreurSr> {
    let lister = |d: &Path| -> Result<Vec<std::path::PathBuf>, ErreurSr> {
        let mut v: Vec<_> = std::fs::read_dir(d)
            .map_err(|e| ErreurSr(format!("{} : {e}", d.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        v.sort();
        Ok(v)
    };
    if !dossier.join(MANIFESTE_SPINLOOP).is_file() {
        return Ok(lister(dossier)?
            .into_iter()
            .filter(|p| p.extension().is_some_and(|e| e == "h5"))
            .collect());
    }
    let mut retenus = Vec::new();
    for sous in lister(dossier)? {
        let nom = sous.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let brut = sous.join("raw.h5");
        if !nom.starts_with("acq-") || !brut.is_file() {
            continue;
        }
        let annonce =
            medoxide_ismrmrd::contrat_annonce(&brut).map_err(|e| ErreurSr(format!("{} : {e}", brut.display())))?;
        if annonce.is_some() {
            retenus.push(brut);
        }
    }
    if retenus.is_empty() {
        return Err(ErreurSr(format!(
            "{} : séance Spinloop sans acquisition au contrat {} (rôle multiplane)",
            dossier.display(),
            medoxide_ismrmrd::CONTRAT_MULTIPLANS
        )));
    }
    Ok(retenus)
}

/// Ce que [`apparier`] retient d'un fichier ISMRMRD.
#[derive(Debug, Clone)]
pub struct FichierLu {
    /// Chemin du fichier.
    pub chemin: std::path::PathBuf,
    /// Plan (contrat, `plane` de fmi, ou deux premiers axes de `axes`).
    pub plan: Option<String>,
    /// Polarité de la lecture.
    pub polarite: Option<medoxide_ismrmrd::Polarite>,
    /// Champs du contrat multiplane-1, s'il est porté.
    pub multiplans: Option<medoxide_ismrmrd::Multiplans>,
}

/// Apparie des fichiers lus en (reg, inv) par plan. Avec le contrat multiplane-1 : une paire = exactement une `reg` et
/// une `inv` de même `pair` et même plan. Sans contrat : une acquisition de chaque polarité par plan. Refuse un mélange
/// de fichiers avec et sans contrat, et deux paires du même plan.
pub fn apparier(
    fichiers: Vec<FichierLu>,
) -> Result<BTreeMap<String, (std::path::PathBuf, std::path::PathBuf)>, ErreurSr> {
    use medoxide_ismrmrd::Polarite;
    let avec_contrat = fichiers.iter().filter(|f| f.multiplans.is_some()).count();
    if avec_contrat != 0 && avec_contrat != fichiers.len() {
        return erreur(format!(
            "{avec_contrat} fichier(s) au contrat {} et {} sans : mélange refusé",
            medoxide_ismrmrd::CONTRAT_MULTIPLANS,
            fichiers.len() - avec_contrat
        ));
    }
    let indice = |p: Polarite| if p == Polarite::Normale { 0 } else { 1 };
    let mut out = BTreeMap::new();
    if avec_contrat > 0 {
        // clé : identifiant de paire ; valeur : plan, fichiers [reg, inv]
        let mut paires: BTreeMap<String, (String, [Vec<std::path::PathBuf>; 2])> = BTreeMap::new();
        for f in fichiers {
            let m = f.multiplans.expect("compté plus haut");
            let e = paires
                .entry(m.paire.clone())
                .or_insert_with(|| (m.plan.clone(), Default::default()));
            if e.0 != m.plan {
                return erreur(format!("paire {} : plans {} et {}", m.paire, e.0, m.plan));
            }
            e.1[indice(m.polarite)].push(f.chemin);
        }
        for (paire, (plan, [reg, inv])) in paires {
            if reg.len() != 1 || inv.len() != 1 {
                return erreur(format!(
                    "paire {paire} : {} reg et {} inv, une de chaque attendue",
                    reg.len(),
                    inv.len()
                ));
            }
            if out.contains_key(&plan) {
                return erreur(format!("plan {plan} : plus d'une paire (dont {paire})"));
            }
            out.insert(plan, (reg[0].clone(), inv[0].clone()));
        }
        return Ok(out);
    }
    let mut vus: BTreeMap<String, [Vec<std::path::PathBuf>; 2]> = BTreeMap::new();
    for f in fichiers {
        let (Some(plan), Some(pol)) = (f.plan, f.polarite) else {
            return erreur(format!("{} : plan ou polarité de lecture absents", f.chemin.display()));
        };
        vus.entry(plan).or_default()[indice(pol)].push(f.chemin);
    }
    for (plan, [reg, inv]) in vus {
        if reg.len() != 1 || inv.len() != 1 {
            return erreur(format!(
                "plan {plan} : {} acquisition(s) normale(s) et {} inversée(s), une de chaque attendue",
                reg.len(),
                inv.len()
            ));
        }
        out.insert(plan, (reg[0].clone(), inv[0].clone()));
    }
    Ok(out)
}

/// Sortie de l'étape 1 d'un plan (fichier de `ulf_paire`, ou `scripts/etape1_h5.py`) : (`b0_hz`, `u`).
pub fn lire_etape1(chemin: &Path) -> Result<(Array3<f64>, Array3<Complex64>), ErreurSr> {
    use ndarray::Ix3;
    let ctx = |e: hdf5::Error| ErreurSr(format!("{} : {e}", chemin.display()));
    let f = hdf5::File::open(chemin).map_err(ctx)?;
    let b0 = f.dataset("b0_hz").and_then(|d| d.read::<f64, Ix3>()).map_err(ctx)?;
    let d = f.dataset("u").map_err(ctx)?;
    let u = match d.read::<Complex64, Ix3>() {
        Ok(u) => u,
        Err(_) => d
            .read::<rustfft::num_complex::Complex32, Ix3>()
            .map_err(ctx)?
            .mapv(|z| Complex64::new(z.re as f64, z.im as f64)),
    };
    Ok((b0, u))
}

/// Plans d'un sujet depuis des fichiers : dossier des fichiers ISMRMRD, fichier de recalage, et dossier des sorties de
/// l'étape 1 (`<plan>.h5`). Les plans retenus sont ceux du recalage.
pub fn plans_depuis_fichiers(ismrmrd: &Path, recalage: &Path, etape1: &Path) -> Result<Vec<PlanEntree>, ErreurSr> {
    plans_depuis_dossiers(ismrmrd, lire_recalage(recalage)?, etape1)
}

/// Comme [`plans_depuis_fichiers`], avec les recalages donnés (par exemple provisoires, avant [`crate::recalage::recaler`]).
pub fn plans_depuis_dossiers(
    ismrmrd: &Path,
    recalages: BTreeMap<String, Recalage>,
    etape1: &Path,
) -> Result<Vec<PlanEntree>, ErreurSr> {
    let paires = paires_du_dossier(ismrmrd)?;
    let mut plans = Vec::new();
    for (nom, rec) in recalages {
        let Some((reg, inv)) = paires.get(&nom) else {
            return erreur(format!("plan {nom} du recalage absent de {}", ismrmrd.display()));
        };
        let entrees = crate::entrees::depuis_fichiers(reg, inv).map_err(|e| ErreurSr(format!("plan {nom} : {e}")))?;
        let (b0_hz, u) = lire_etape1(&etape1.join(format!("{nom}.h5")))?;
        plans.push(PlanEntree {
            nom,
            entrees,
            b0_hz,
            u,
            recalage: rec,
        });
    }
    Ok(plans)
}

#[cfg(test)]
mod tests_apparier {
    //! Critère 3 de S1.2 (docs/ULF.md) : appariement par `pair` avec le contrat multiplane-1.
    use super::{apparier, FichierLu};
    use medoxide_ismrmrd::{Multiplans, Polarite};

    fn f(nom: &str, plan: &str, pol: Polarite, paire: Option<&str>) -> FichierLu {
        FichierLu {
            chemin: nom.into(),
            plan: Some(plan.into()),
            polarite: Some(pol),
            multiplans: paire.map(|p| Multiplans {
                plan: plan.into(),
                polarite: pol,
                paire: p.into(),
                serie: "mp1".into(),
            }),
        }
    }
    use Polarite::{Inversee as I, Normale as N};

    #[test]
    fn par_paire() {
        let out = apparier(vec![
            f("a", "yz", I, Some("p-yz")),
            f("b", "xy", N, Some("p-xy")),
            f("c", "yz", N, Some("p-yz")),
            f("d", "xy", I, Some("p-xy")),
        ])
        .unwrap();
        assert_eq!(out["yz"], ("c".into(), "a".into()));
        assert_eq!(out["xy"], ("b".into(), "d".into()));
    }

    #[test]
    fn sans_contrat_comme_avant() {
        let out = apparier(vec![f("a", "yz", N, None), f("b", "yz", I, None)]).unwrap();
        assert_eq!(out["yz"], ("a".into(), "b".into()));
    }

    fn refus(v: Vec<FichierLu>, mot: &str) {
        let e = apparier(v).unwrap_err().to_string();
        assert!(e.contains(mot), "« {mot} » absent de : {e}");
    }

    #[test]
    fn refus_contrat() {
        refus(vec![f("a", "yz", N, Some("p")), f("b", "yz", I, None)], "mélange");
        refus(vec![f("a", "yz", N, Some("p")), f("b", "xy", I, Some("p"))], "plans");
        refus(vec![f("a", "yz", N, Some("p")), f("b", "yz", N, Some("p"))], "2 reg");
        refus(vec![f("a", "yz", N, Some("p"))], "0 inv");
        refus(
            vec![
                f("a", "yz", N, Some("p")),
                f("b", "yz", I, Some("p")),
                f("c", "yz", N, Some("q")),
                f("d", "yz", I, Some("q")),
            ],
            "plus d'une paire",
        );
    }
}

#[cfg(test)]
mod tests_seance {
    //! Critère 1 de S1.3 (docs/ULF.md) : lecture d'une séance Spinloop importée.
    use super::{fichiers_ismrmrd, MANIFESTE_SPINLOOP};
    use hdf5::types::VarLenUnicode;
    use std::path::{Path, PathBuf};

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../medoxide-ismrmrd/tests/donnees/spinloop.h5")
    }

    fn dossier(nom: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("medoxide-seance-{nom}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Copie de la fixture Spinloop à `vers`, avec `acquisition_contract` dans l'en-tête si `contrat`.
    fn copie(vers: &Path, contrat: bool) {
        std::fs::create_dir_all(vers.parent().unwrap()).unwrap();
        std::fs::copy(fixture(), vers).unwrap();
        if !contrat {
            return;
        }
        let xml = medoxide_ismrmrd::lire(vers).unwrap().xml;
        let ligne =
            "<userParameterString><name>acquisition_contract</name><value>multiplane-1</value></userParameterString>";
        let xml = xml.replacen("<userParameters>", &format!("<userParameters>{ligne}"), 1);
        let f = hdf5::File::open_rw(vers).unwrap();
        f.unlink("dataset/xml").unwrap();
        let v: VarLenUnicode = xml.parse().unwrap();
        f.new_dataset_builder()
            .with_data(&ndarray::arr1(&[v]))
            .create("dataset/xml")
            .unwrap();
    }

    #[test]
    fn dossier_a_plat_comme_avant() {
        let d = dossier("plat");
        copie(&d.join("b.h5"), false);
        copie(&d.join("a.h5"), true);
        std::fs::write(d.join("notes.txt"), "x").unwrap();
        assert_eq!(fichiers_ismrmrd(&d).unwrap(), [d.join("a.h5"), d.join("b.h5")]);
        assert_eq!(
            medoxide_ismrmrd::contrat_annonce(&d.join("a.h5")).unwrap().as_deref(),
            Some("multiplane-1")
        );
        assert_eq!(medoxide_ismrmrd::contrat_annonce(&d.join("b.h5")).unwrap(), None);
    }

    #[test]
    fn seance_garde_les_acquisitions_au_contrat() {
        let d = dossier("seance");
        std::fs::write(d.join(MANIFESTE_SPINLOOP), "{}").unwrap();
        copie(&d.join("acq-01_n-noise-t1w/raw.h5"), false);
        copie(&d.join("acq-03_mp1-yz-inv/raw.h5"), true);
        copie(&d.join("acq-02_mp1-yz-reg/raw.h5"), true);
        copie(&d.join("autre/raw.h5"), true);
        std::fs::create_dir_all(d.join("acq-04_vide")).unwrap();
        assert_eq!(
            fichiers_ismrmrd(&d).unwrap(),
            [d.join("acq-02_mp1-yz-reg/raw.h5"), d.join("acq-03_mp1-yz-inv/raw.h5")]
        );
    }

    #[test]
    fn seance_sans_contrat_refusee() {
        let d = dossier("sans");
        std::fs::write(d.join(MANIFESTE_SPINLOOP), "{}").unwrap();
        copie(&d.join("acq-01_ref/raw.h5"), false);
        let e = fichiers_ismrmrd(&d).unwrap_err().0;
        assert!(e.contains("multiplane-1"), "{e}");
    }
}
