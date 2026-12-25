//! **Poses externes** (`docs/ROADMAP.md`, F5.2.1) : poses par coupe calculées par SVRTK, NiftyMIC ou NeSVoR, ou déjà
//! écrites au format de medoxide, lues vers [`SlicePoses`] pour être reconstruites par medoxide (matrice croisée
//! « estimation du mouvement × reconstruction »), et l'inverse : nos poses écrites dans le format d'entrée de ces outils.
//!
//! Convention commune : la pose `M` d'une coupe est un mouvement rigide du repère monde (RAS, mm), composé **après**
//! l'affine d'en-tête (la coupe `k` du stack d'affine `A` est placée par `M · A · T(0, 0, k)`, voir
//! [`crate::Slice::with_motion`]) et dirigé de la coupe vers le volume. Chaque lecteur ramène le fichier de l'outil à
//! cette convention ; elle a été établie par mesure dans les lecteurs Python (`scripts/read_svrtk_poses.py`,
//! `read_niftymic_poses.py`, `run_nesvor.py`) et elle est vérifiée par les tests de ce module.
//!
//! - **SVRTK** (`mirtk reconstruct … -debug`) : `transformationN.dof` (MIRTK binaire, gros-boutiste, rigide à 6
//!   paramètres) et `sliceN.nii.gz` (coupe recadrée sur le masque, avec sa propre affine) ; la coupe `N` est rattachée
//!   à (stack, coupe) par l'origine de son pixel (0, 0), qui tombe sur des indices entiers d'un seul stack.
//! - **NiftyMIC** (`--write-motion-correction`) : `.tfm` ITK texte en LPS, un par stack (`<nom>.tfm`) et un par coupe
//!   (`<nom>_slice<k>.tfm`) ; la pose est la transformation de la coupe seule, convertie en RAS (le fichier de la
//!   coupe contient déjà le recalage du stack).
//! - **NeSVoR** (`--output-slices`) : une coupe NIfTI par coupe à masque non vide, `0.nii.gz`, `1.nii.gz`… dans l'ordre
//!   des stacks puis des coupes, dont l'affine porte la pose ; l'axe x de NeSVoR est inversé (données comprises).
//! - **TSV** : le format de `medx svr recon --poses` (`stack`, `coupe`, 16 valeurs en ordre colonne), la pile désignée
//!   par son nom ou par son indice dans la liste des stacks.
//!
//! Les repères de sortie des trois outils diffèrent de celui de medoxide d'un déplacement rigide global : avant de
//! reconstruire, [`PosesExternes::calees_sur_en_tete`] les recale rigidement (Kabsch) sur l'en-tête, pour que la grille
//! de medoxide (boîte des masques à l'en-tête, plus une marge) contienne le cerveau. Une coupe absente du fichier n'est
//! pas placée à l'identité : elle est exclue de la reconstruction (voir [`PosesExternes::absentes`]).

use std::path::{Path, PathBuf};

use nalgebra::{Matrix3, Matrix4, Rotation3, Vector3, Vector4};
use ndarray::{Array3, Axis};
use nifti::{writer::WriterOptions, NiftiHeader};

use crate::recon::SlicePoses;
use crate::{Stack, SvrError};

/// Nombre magique d'un fichier de transformation binaire de MIRTK (`.dof`), en tête du fichier.
pub const DOF_MAGIC: u32 = 815_007;
/// Type « rigide » (6 paramètres) d'un `.dof` de MIRTK.
const DOF_RIGIDE: u32 = 2;
/// Changement de repère LPS (ITK) ↔ RAS (NIfTI) : signe des axes x et y.
const LPS_RAS: [f64; 4] = [-1.0, -1.0, 1.0, 1.0];
/// Écart toléré à une rotation (`‖RᵀR − I‖`, déterminant) pour qu'une pose lue soit acceptée comme rigide : les matrices
/// de SVRTK converties en texte n'ont que 6 décimales.
const TOLERANCE_RIGIDE: f64 = 1e-3;

/// Format d'un fichier (ou dossier) de poses externes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FormatPoses {
    /// Dossier de sortie de `mirtk reconstruct … -debug` (SVRTK).
    Svrtk,
    /// Dossier `motion_correction` de NiftyMIC.
    Niftymic,
    /// Dossier des coupes de sortie de NeSVoR (`--output-slices`).
    Nesvor,
    /// Fichier au format de `medx svr recon --poses`.
    Tsv,
}

/// Couverture d'un jeu de poses externes : combien de coupes à masque ont une pose, dans combien de stacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Couverture {
    /// Coupes dont le masque cérébral a au moins un pixel.
    pub coupes_a_masque: usize,
    /// Parmi elles, celles qui ont une pose.
    pub coupes_presentes: usize,
    /// Stacks dont au moins une coupe à masque a une pose.
    pub piles: usize,
}

impl Couverture {
    /// Critère de la matrice croisée (F5.2.1, point (c), validé) : une case n'est évaluée que si les poses couvrent au
    /// moins 50 % des coupes à masque du sujet et au moins 2 stacks ; sinon elle est « non évaluable ».
    pub fn evaluable(&self) -> bool {
        self.piles >= 2 && 2 * self.coupes_presentes >= self.coupes_a_masque
    }
}

/// Poses lues d'un autre outil : une pose par coupe présente dans le fichier ; les autres coupes sont **absentes**
/// (leur pose vaut l'identité dans [`PosesExternes::poses`], mais elles doivent être exclues de la reconstruction).
#[derive(Debug, Clone)]
pub struct PosesExternes {
    poses: SlicePoses,
    presentes: Vec<Vec<bool>>,
}

impl PosesExternes {
    /// Aucune coupe présente, pour les `stacks` donnés.
    pub fn vides(stacks: &[Stack]) -> PosesExternes {
        PosesExternes {
            poses: SlicePoses::identity(stacks),
            presentes: stacks.iter().map(|s| vec![false; s.dim().2]).collect(),
        }
    }

    /// Toutes les coupes présentes, avec les poses données (par exemple celles d'une reconstruction de medoxide).
    pub fn completes(poses: SlicePoses, stacks: &[Stack]) -> Result<PosesExternes, SvrError> {
        if !poses.matches(stacks) {
            return Err(SvrError::PoseMismatch);
        }
        Ok(PosesExternes {
            poses,
            presentes: stacks.iter().map(|s| vec![true; s.dim().2]).collect(),
        })
    }

    /// Fixe la pose de la coupe `k` du stack `s` et la marque présente.
    ///
    /// # Panics
    /// Si `s` ou `k` est hors du jeu de poses.
    pub fn set(&mut self, s: usize, k: usize, pose: Matrix4<f64>) {
        self.poses.set(s, k, pose);
        self.presentes[s][k] = true;
    }

    /// Les poses, une par coupe (l'identité pour une coupe absente).
    pub fn poses(&self) -> &SlicePoses {
        &self.poses
    }

    /// `true` si la coupe `k` du stack `s` a une pose dans le fichier lu.
    ///
    /// # Panics
    /// Si `s` ou `k` est hors du jeu de poses.
    pub fn presente(&self, s: usize, k: usize) -> bool {
        self.presentes[s][k]
    }

    /// Nombre de coupes présentes.
    pub fn nombre(&self) -> usize {
        self.presentes.iter().flatten().filter(|&&p| p).count()
    }

    /// Indices des coupes absentes du stack `s`, croissants.
    ///
    /// # Panics
    /// Si `s` est hors du jeu de poses.
    pub fn absentes(&self, s: usize) -> Vec<usize> {
        (0..self.presentes[s].len())
            .filter(|&k| !self.presentes[s][k])
            .collect()
    }

    /// Couverture des coupes à masque de `stacks` par ces poses.
    ///
    /// # Erreurs
    /// [`SvrError::NoMask`] si un stack n'a pas de masque ; [`SvrError::PoseMismatch`] si les poses n'ont pas la forme
    /// des stacks.
    pub fn couverture(&self, stacks: &[Stack]) -> Result<Couverture, SvrError> {
        self.verifier_forme(stacks)?;
        let mut c = Couverture {
            coupes_a_masque: 0,
            coupes_presentes: 0,
            piles: 0,
        };
        for (s, stack) in stacks.iter().enumerate() {
            let a_masque = coupes_a_masque(stack)?;
            let presentes = a_masque.iter().filter(|&&k| self.presentes[s][k]).count();
            c.coupes_a_masque += a_masque.len();
            c.coupes_presentes += presentes;
            c.piles += usize::from(presentes > 0);
        }
        Ok(c)
    }

    /// **Calage rigide sur l'en-tête** (Kabsch) : la transformation rigide `G` qui rapproche au mieux, au sens des
    /// moindres carrés, les centres des pixels de masque des coupes présentes placés par leur pose (`M · A · (i, j, k)`)
    /// de leur place à l'en-tête (`A · (i, j, k)`). Tous les pixels de masque pèsent autant.
    ///
    /// `G` ne change que le repère global : ni la concordance aux intersections, ni la netteté, ni la segmentation dans
    /// le repère de l'atlas.
    ///
    /// Méthode (Kabsch 1976) : centres de gravité `p̄` (en-tête) et `q̄` (posés), matrice de covariance croisée
    /// `H = Σ (q − q̄)(p − p̄)ᵀ`, décomposition en valeurs singulières `H = U Σ Vᵀ`, rotation `R = V diag(1, 1, d) Uᵀ`
    /// avec `d = signe(det(V Uᵀ))` (exclut une réflexion), translation `p̄ − R q̄`.
    ///
    /// # Erreurs
    /// [`SvrError::NoMask`] ; [`SvrError::PoseMismatch`] ; [`SvrError::ExternalPoses`] si aucune coupe présente n'a de
    /// pixel de masque.
    pub fn calage_sur_en_tete(&self, stacks: &[Stack]) -> Result<Matrix4<f64>, SvrError> {
        self.verifier_forme(stacks)?;
        // deux passes : les centres de gravité, puis la covariance centrée (plus stable qu'une seule passe à grands nombres)
        let (mut somme_p, mut somme_q, mut n) = (Vector3::zeros(), Vector3::zeros(), 0usize);
        self.pour_chaque_pixel(stacks, |p, q| {
            somme_p += p;
            somme_q += q;
            n += 1;
        })?;
        if n < 3 {
            return Err(SvrError::ExternalPoses {
                path: stacks.first().map(|s| s.path().to_path_buf()).unwrap_or_default(),
                detail: "aucune coupe présente n'a de pixel de masque : calage impossible".to_string(),
            });
        }
        let (p_bar, q_bar) = (somme_p / n as f64, somme_q / n as f64);
        let mut h = Matrix3::zeros();
        self.pour_chaque_pixel(stacks, |p, q| h += (q - q_bar) * (p - p_bar).transpose())?;
        let svd = h.svd(true, true);
        let (u, v_t) = (svd.u.expect("U demandée"), svd.v_t.expect("Vᵀ demandée"));
        let v = v_t.transpose();
        let d = (v * u.transpose()).determinant().signum();
        let r = v * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, d)) * u.transpose();
        let mut g = Matrix4::identity();
        g.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        g.fixed_view_mut::<3, 1>(0, 3).copy_from(&(p_bar - r * q_bar));
        Ok(g)
    }

    /// Les mêmes poses, composées à gauche par le calage `G` de [`PosesExternes::calage_sur_en_tete`] : `G · M` pour
    /// chaque coupe présente. Rend aussi `G`.
    ///
    /// # Erreurs
    /// Celles de [`PosesExternes::calage_sur_en_tete`].
    pub fn calees_sur_en_tete(&self, stacks: &[Stack]) -> Result<(PosesExternes, Matrix4<f64>), SvrError> {
        let g = self.calage_sur_en_tete(stacks)?;
        let mut calees = self.clone();
        for (s, stack) in stacks.iter().enumerate() {
            for k in 0..stack.dim().2 {
                if self.presentes[s][k] {
                    calees.poses.set(s, k, g * self.poses.get(s, k));
                }
            }
        }
        Ok((calees, g))
    }

    /// **Poses de départ** d'une estimation du mouvement ([`crate::pipeline::reconstruct_from`]) : les poses calées sur
    /// l'en-tête, une par coupe. Une coupe absente du fichier est recalée ensuite comme les autres : elle part de la pose
    /// calée de la coupe présente la plus proche de son stack (la plus basse à égale distance), ou de l'en-tête
    /// (l'identité) si son stack n'a aucune coupe présente.
    ///
    /// # Erreurs
    /// Celles de [`PosesExternes::calage_sur_en_tete`].
    pub fn poses_de_depart(&self, stacks: &[Stack]) -> Result<SlicePoses, SvrError> {
        let (calees, _) = self.calees_sur_en_tete(stacks)?;
        let mut departs = calees.poses.clone();
        for (s, presentes) in self.presentes.iter().enumerate() {
            for k in self.absentes(s) {
                let voisine = (0..presentes.len())
                    .filter(|&j| presentes[j])
                    .min_by_key(|&j| (j.abs_diff(k), j));
                departs.set(
                    s,
                    k,
                    voisine.map_or_else(Matrix4::identity, |j| *calees.poses.get(s, j)),
                );
            }
        }
        Ok(departs)
    }

    /// Les `stacks` dont les coupes absentes sont retirées du masque (elles ne contribuent pas à la reconstruction).
    ///
    /// # Erreurs
    /// [`SvrError::PoseMismatch`] si les poses n'ont pas la forme des stacks.
    pub fn sans_les_absentes(&self, stacks: &[Stack]) -> Result<Vec<Stack>, SvrError> {
        if !self.poses.matches(stacks) {
            return Err(SvrError::PoseMismatch);
        }
        Ok(stacks
            .iter()
            .enumerate()
            .map(|(s, stack)| stack.without_slices(&self.absentes(s)))
            .collect())
    }

    /// Écrit les poses des coupes présentes au format de `medx svr recon --poses` (en-tête `stack slice m00 m10 … m33`,
    /// pile désignée par son nom, 16 valeurs en ordre colonne, une ligne par coupe présente).
    ///
    /// # Erreurs
    /// [`SvrError::PoseMismatch`] ; [`SvrError::DuplicateStackName`] ; [`SvrError::Write`].
    pub fn write_tsv(&self, stacks: &[Stack], chemin: &Path) -> Result<(), SvrError> {
        if !self.poses.matches(stacks) {
            return Err(SvrError::PoseMismatch);
        }
        let noms = crate::pipeline::stack_names(stacks)?;
        let colonnes: Vec<String> = (0..4).flat_map(|c| (0..4).map(move |l| format!("m{l}{c}"))).collect();
        let mut lignes = vec![format!("stack\tslice\t{}", colonnes.join("\t"))];
        for (s, stack) in stacks.iter().enumerate() {
            for k in (0..stack.dim().2).filter(|&k| self.presentes[s][k]) {
                let valeurs: Vec<String> = self.poses.get(s, k).iter().map(|v| format!("{v:?}")).collect();
                lignes.push(format!("{}\t{k}\t{}", noms[s], valeurs.join("\t")));
            }
        }
        std::fs::write(chemin, lignes.join("\n") + "\n").map_err(|e| SvrError::Write {
            path: chemin.to_path_buf(),
            message: e.to_string(),
        })
    }

    fn verifier_forme(&self, stacks: &[Stack]) -> Result<(), SvrError> {
        if self.poses.matches(stacks) {
            Ok(())
        } else {
            Err(SvrError::PoseMismatch)
        }
    }

    /// Appelle `f(p, q)` pour chaque pixel de masque des coupes présentes : `p` sa place à l'en-tête, `q` sa place posée.
    fn pour_chaque_pixel(
        &self,
        stacks: &[Stack],
        mut f: impl FnMut(Vector3<f64>, Vector3<f64>),
    ) -> Result<(), SvrError> {
        for (s, stack) in stacks.iter().enumerate() {
            let masque = stack
                .brain_mask()
                .ok_or_else(|| SvrError::NoMask(stack.path().to_path_buf()))?;
            let a = stack.affine();
            for k in (0..stack.dim().2).filter(|&k| self.presentes[s][k]) {
                let ma = self.poses.get(s, k) * a;
                for ((i, j), &dedans) in masque.voxels().index_axis(Axis(2), k).indexed_iter() {
                    if dedans {
                        let x = Vector4::new(i as f64, j as f64, k as f64, 1.0);
                        f((a * x).xyz(), (ma * x).xyz());
                    }
                }
            }
        }
        Ok(())
    }
}

/// Indices des coupes de `stack` dont le masque cérébral a au moins un pixel.
fn coupes_a_masque(stack: &Stack) -> Result<Vec<usize>, SvrError> {
    let masque = stack
        .brain_mask()
        .ok_or_else(|| SvrError::NoMask(stack.path().to_path_buf()))?;
    Ok((0..stack.dim().2)
        .filter(|&k| masque.voxels().index_axis(Axis(2), k).iter().any(|&v| v))
        .collect())
}

fn erreur(chemin: &Path, detail: impl Into<String>) -> SvrError {
    SvrError::ExternalPoses {
        path: chemin.to_path_buf(),
        detail: detail.into(),
    }
}

/// Affine (voxel → monde) et dimensions d'un fichier NIfTI, par la règle de nibabel ([`medoxide_core::affine_nifti`]).
fn affine_et_dimensions(chemin: &Path) -> Result<(Matrix4<f64>, Vec<u16>), SvrError> {
    let lecture = |source| SvrError::Read {
        path: chemin.to_path_buf(),
        source,
    };
    let m = medoxide_core::affine_nifti(chemin).map_err(lecture)?.matrice;
    let dim = medoxide_core::volume_info(chemin).map_err(lecture)?.dim;
    Ok((Matrix4::from_fn(|l, c| m[l][c]), dim))
}

/// `Ok` si `m` est un déplacement rigide (rotation propre à [`TOLERANCE_RIGIDE`] près, dernière ligne `0 0 0 1`).
fn verifier_rigide(m: &Matrix4<f64>, chemin: &Path) -> Result<(), SvrError> {
    let r: Matrix3<f64> = m.fixed_view::<3, 3>(0, 0).into_owned();
    let ecart = (r.transpose() * r - Matrix3::identity()).abs().max();
    let derniere = (m.row(3) - nalgebra::RowVector4::new(0.0, 0.0, 0.0, 1.0)).abs().max();
    if !m.iter().all(|v| v.is_finite())
        || ecart > TOLERANCE_RIGIDE
        || (r.determinant() - 1.0).abs() > TOLERANCE_RIGIDE
        || derniere > 1e-9
    {
        return Err(erreur(
            chemin,
            format!(
                "pose non rigide (écart à une rotation {ecart:.1e}, déterminant {:.4})",
                r.determinant()
            ),
        ));
    }
    Ok(())
}

/// Lit des poses externes au `format` donné, pour les `stacks` (avec leur masque) dans l'ordre où l'outil les a reçus ;
/// `masques` : les fichiers de masque tels que l'outil les a reçus (seul NeSVoR s'en sert, voir [`lire_nesvor`]).
///
/// # Erreurs
/// Celles du lecteur du format : [`lire_svrtk`], [`lire_niftymic`], [`lire_nesvor`], [`lire_tsv`].
pub fn lire(
    format: FormatPoses,
    chemin: &Path,
    stacks: &[Stack],
    masques: &[PathBuf],
) -> Result<PosesExternes, SvrError> {
    match format {
        FormatPoses::Svrtk => lire_svrtk(chemin, stacks),
        FormatPoses::Niftymic => lire_niftymic(chemin, stacks),
        FormatPoses::Nesvor => lire_nesvor(chemin, stacks, masques),
        FormatPoses::Tsv => lire_tsv(chemin, stacks),
    }
}

/// Indices des coupes non vides d'un masque NIfTI **brut** (tout voxel non nul), tel qu'un outil externe le lit : sans
/// la plus grande composante connexe que garde [`crate::BrainMask`].
fn coupes_non_vides(chemin: &Path) -> Result<Vec<usize>, SvrError> {
    let masque = medoxide_core::read_volume(chemin).map_err(|source| SvrError::Read {
        path: chemin.to_path_buf(),
        source,
    })?;
    Ok((0..masque.dim().2)
        .filter(|&k| masque.index_axis(Axis(2), k).iter().any(|&v| v != 0.0))
        .collect())
}

// ------------------------------------------------------------------------------------------------------------ SVRTK

/// Rotation de MIRTK d'angle `degres` autour de l'axe `axe` : la rotation usuelle d'angle **opposé** (MIRTK écrit ses
/// matrices élémentaires avec le sinus de l'autre signe).
fn rotation_mirtk(axe: Vector3<f64>, degres: f64) -> Matrix3<f64> {
    Rotation3::from_axis_angle(&nalgebra::Unit::new_normalize(axe), -degres.to_radians()).into_inner()
}

/// Matrice monde d'une transformation rigide de MIRTK : `[Rx · Ry · Rz | t]`, angles en degrés (rotations de
/// [`rotation_mirtk`]), translation en mm, sans centre de rotation.
fn matrice_mirtk(p: &[f64; 6]) -> Matrix4<f64> {
    let r =
        rotation_mirtk(Vector3::x(), p[3]) * rotation_mirtk(Vector3::y(), p[4]) * rotation_mirtk(Vector3::z(), p[5]);
    let mut m = Matrix4::identity();
    m.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
    m.fixed_view_mut::<3, 1>(0, 3)
        .copy_from(&Vector3::new(p[0], p[1], p[2]));
    m
}

/// **Décode un `.dof` rigide de MIRTK** (format binaire) : trois entiers de 32 bits gros-boutistes (nombre magique
/// [`DOF_MAGIC`], type 2 « rigide », nombre de paramètres 6), puis les 6 paramètres en `f64` gros-boutistes :
/// translations `tx, ty, tz` (mm) et angles `rx, ry, rz` (degrés). Rend la matrice monde `M = [Rx · Ry · Rz | t]` (voir
/// [`matrice_mirtk`]) : celle qu'écrit `mirtk convert-dof -output-format aladin`, de la coupe vers le volume de SVRTK.
///
/// # Erreurs
/// Le motif, en texte : fichier trop court, nombre magique, type ou nombre de paramètres inattendu.
pub fn decode_dof(octets: &[u8]) -> Result<Matrix4<f64>, String> {
    let mot = |i: usize| -> Option<u32> { Some(u32::from_be_bytes(octets.get(4 * i..4 * i + 4)?.try_into().ok()?)) };
    let (Some(magique), Some(genre), Some(n)) = (mot(0), mot(1), mot(2)) else {
        return Err(format!("fichier trop court ({} octets)", octets.len()));
    };
    if magique != DOF_MAGIC {
        return Err(format!(
            "nombre magique {magique} (attendu {DOF_MAGIC}) : pas un .dof binaire de MIRTK"
        ));
    }
    if genre != DOF_RIGIDE || n != 6 {
        return Err(format!(
            "transformation de type {genre} à {n} paramètres : seule la rigide (type 2, 6 paramètres) est lue"
        ));
    }
    let mut p = [0.0; 6];
    for (i, v) in p.iter_mut().enumerate() {
        let debut = 12 + 8 * i;
        let octets: [u8; 8] = octets
            .get(debut..debut + 8)
            .and_then(|o| o.try_into().ok())
            .ok_or_else(|| format!("fichier trop court ({} octets) pour 6 paramètres", octets.len()))?;
        *v = f64::from_be_bytes(octets);
    }
    Ok(matrice_mirtk(&p))
}

/// **Encode** une pose rigide en `.dof` binaire de MIRTK (l'inverse de [`decode_dof`]) : angles tirés de `R = Rx · Ry ·
/// Rz` (décomposition d'Euler dans cet ordre), translation de la dernière colonne.
pub fn encode_dof(m: &Matrix4<f64>) -> Vec<u8> {
    // Avec les rotations usuelles d'angles a = −rx, b = −ry, c = −rz : R = Rx(a) Ry(b) Rz(c) donne
    // R₀₂ = sin b, R₁₂ = −sin a cos b, R₂₂ = cos a cos b, R₀₁ = −cos b sin c, R₀₀ = cos b cos c.
    let b = m[(0, 2)].clamp(-1.0, 1.0).asin();
    let a = (-m[(1, 2)]).atan2(m[(2, 2)]);
    let c = (-m[(0, 1)]).atan2(m[(0, 0)]);
    let p = [
        m[(0, 3)],
        m[(1, 3)],
        m[(2, 3)],
        -a.to_degrees(),
        -b.to_degrees(),
        -c.to_degrees(),
    ];
    let mut octets = Vec::with_capacity(60);
    for mot in [DOF_MAGIC, DOF_RIGIDE, 6] {
        octets.extend_from_slice(&mot.to_be_bytes());
    }
    for v in p {
        octets.extend_from_slice(&v.to_be_bytes());
    }
    octets
}

/// Nombre de fichiers `transformationN.dof` (N entier) du dossier.
fn nombre_de_dofs(dossier: &Path) -> Result<usize, SvrError> {
    let entrees = std::fs::read_dir(dossier).map_err(|e| erreur(dossier, format!("dossier illisible : {e}")))?;
    Ok(entrees
        .filter_map(|e| e.ok())
        .filter(|e| {
            let nom = e.file_name().to_string_lossy().into_owned();
            nom.strip_prefix("transformation")
                .and_then(|r| r.strip_suffix(".dof"))
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|o| o.is_ascii_digit()))
        })
        .count())
}

/// Rattache une coupe recadrée par SVRTK (affine `a`) à (stack, coupe) : l'origine de son pixel (0, 0) doit tomber sur
/// des indices entiers (à 0,01 près) d'un seul stack, de même orientation et de même pas (`A⁻¹ · a` = identité à 1e-3
/// près sur la partie linéaire). `None` si aucun stack ou plusieurs conviennent.
fn rattacher(a: &Matrix4<f64>, stacks: &[Stack]) -> Option<(usize, usize)> {
    let origine = a * Vector4::new(0.0, 0.0, 0.0, 1.0);
    let lineaire: Matrix3<f64> = a.fixed_view::<3, 3>(0, 0).into_owned();
    let trouves: Vec<(usize, usize)> = stacks
        .iter()
        .enumerate()
        .filter_map(|(s, stack)| {
            let inverse = stack.affine().try_inverse()?;
            let idx = inverse * origine;
            let entiers = (0..3).all(|c| (idx[c] - idx[c].round()).abs() < 1e-2);
            let k = idx[2].round();
            let meme = (inverse.fixed_view::<3, 3>(0, 0) * lineaire - Matrix3::identity())
                .abs()
                .max()
                < 1e-3;
            (entiers && meme && k >= 0.0 && (k as usize) < stack.dim().2).then_some((s, k as usize))
        })
        .collect();
    (trouves.len() == 1).then(|| trouves[0])
}

/// Correspondance « coupe N de SVRTK → (stack, coupe) » d'un dossier `-debug` : une entrée par `sliceN.nii.gz`, pour N
/// de 0 au nombre de `transformationN.dof`.
fn numerotation_svrtk(dossier: &Path, stacks: &[Stack]) -> Result<Vec<(usize, usize)>, SvrError> {
    let n = nombre_de_dofs(dossier)?;
    if n == 0 {
        return Err(erreur(
            dossier,
            "aucun transformationN.dof : SVRTK a-t-il été lancé avec -debug ?",
        ));
    }
    (0..n)
        .map(|i| {
            let coupe = dossier.join(format!("slice{i}.nii.gz"));
            let (a, _) = affine_et_dimensions(&coupe)?;
            rattacher(&a, stacks).ok_or_else(|| {
                erreur(
                    &coupe,
                    "coupe rattachée à aucune coupe des stacks, ou à plusieurs (stacks différents de ceux de SVRTK ?)",
                )
            })
        })
        .collect()
}

/// **Lecteur SVRTK** : poses d'un dossier de sortie de `mirtk reconstruct … -debug` (`transformationN.dof` décodés par
/// [`decode_dof`], sans MIRTK ni Docker ; coupe N rattachée à (stack, coupe) par `sliceN.nii.gz`).
///
/// # Erreurs
/// [`SvrError::ExternalPoses`] (dossier illisible, aucun `.dof`, `.dof` invalide, coupe non rattachée, deux coupes de
/// SVRTK sur la même coupe, pose non rigide) ; [`SvrError::Read`] (coupe NIfTI illisible).
pub fn lire_svrtk(dossier: &Path, stacks: &[Stack]) -> Result<PosesExternes, SvrError> {
    let numeros = numerotation_svrtk(dossier, stacks)?;
    let mut externes = PosesExternes::vides(stacks);
    for (i, &(s, k)) in numeros.iter().enumerate() {
        let chemin = dossier.join(format!("transformation{i}.dof"));
        let octets = std::fs::read(&chemin).map_err(|e| erreur(&chemin, format!("illisible : {e}")))?;
        let m = decode_dof(&octets).map_err(|d| erreur(&chemin, d))?;
        verifier_rigide(&m, &chemin)?;
        if externes.presente(s, k) {
            return Err(erreur(
                &chemin,
                format!("deux coupes de SVRTK sur la coupe {k} du stack {s}"),
            ));
        }
        externes.set(s, k, m);
    }
    Ok(externes)
}

/// **Écrivain SVRTK** : nos poses en `transformationN.dof` (entrée `-transformations` de SVRTK), numérotées comme les
/// coupes d'un passage `-debug` de référence sur les mêmes stacks et le même masque (`reference`, qui fixe la liste
/// interne des coupes de SVRTK). Toutes les coupes de la référence doivent avoir une pose.
///
/// # Erreurs
/// Celles de la numérotation (voir [`lire_svrtk`]) ; [`SvrError::ExternalPoses`] si une coupe de la référence n'a pas
/// de pose ; [`SvrError::Write`].
pub fn write_svrtk(reference: &Path, dossier: &Path, stacks: &[Stack], poses: &PosesExternes) -> Result<(), SvrError> {
    poses.verifier_forme(stacks)?;
    let numeros = numerotation_svrtk(reference, stacks)?;
    creer_dossier(dossier)?;
    for (i, &(s, k)) in numeros.iter().enumerate() {
        if !poses.presente(s, k) {
            return Err(erreur(
                dossier,
                format!("coupe {k} du stack {s} (coupe {i} de SVRTK) sans pose"),
            ));
        }
        ecrire_octets(
            &dossier.join(format!("transformation{i}.dof")),
            &encode_dof(poses.poses.get(s, k)),
        )?;
    }
    Ok(())
}

fn creer_dossier(dossier: &Path) -> Result<(), SvrError> {
    std::fs::create_dir_all(dossier).map_err(|e| SvrError::Write {
        path: dossier.to_path_buf(),
        message: e.to_string(),
    })
}

fn ecrire_octets(chemin: &Path, octets: &[u8]) -> Result<(), SvrError> {
    std::fs::write(chemin, octets).map_err(|e| SvrError::Write {
        path: chemin.to_path_buf(),
        message: e.to_string(),
    })
}

// --------------------------------------------------------------------------------------------------------- NiftyMIC

/// Conjugaison LPS ↔ RAS : la même transformation exprimée dans l'autre repère (`D · M · D`, `D = diag(−1, −1, 1, 1)`,
/// son propre inverse).
fn lps_ras(m: &Matrix4<f64>) -> Matrix4<f64> {
    let d = Matrix4::from_diagonal(&Vector4::from(LPS_RAS));
    d * m * d
}

/// **Lit un `.tfm` d'ITK** (texte, `AffineTransform_double_3_3`) : 9 coefficients de matrice (ligne par ligne) puis 3
/// de translation (`Parameters:`), centre de rotation `FixedParameters:` nul. Rend la matrice 4 × 4 **en LPS**.
///
/// # Erreurs
/// Le motif, en texte : type de transformation autre, paramètres manquants ou illisibles, centre non nul.
pub fn parse_tfm(texte: &str) -> Result<Matrix4<f64>, String> {
    let nombres = |reste: &str| -> Result<Vec<f64>, String> {
        reste
            .split_whitespace()
            .map(|v| v.parse::<f64>().map_err(|e| format!("valeur « {v} » illisible : {e}")))
            .collect()
    };
    let (mut genre, mut parametres, mut centre) = (None, None, None);
    for ligne in texte.lines() {
        if let Some(r) = ligne.strip_prefix("Transform:") {
            genre = Some(r.trim().to_string());
        } else if let Some(r) = ligne.strip_prefix("Parameters:") {
            parametres = Some(nombres(r)?);
        } else if let Some(r) = ligne.strip_prefix("FixedParameters:") {
            centre = Some(nombres(r)?);
        }
    }
    match genre.as_deref() {
        Some("AffineTransform_double_3_3") => {}
        autre => {
            return Err(format!(
                "transformation {autre:?} : seule AffineTransform_double_3_3 est lue"
            ))
        }
    }
    let p = parametres.ok_or("ligne Parameters: absente")?;
    if p.len() != 12 {
        return Err(format!("{} paramètres (12 attendus)", p.len()));
    }
    if centre.is_some_and(|c| c.iter().any(|v| v.abs() > 1e-9)) {
        return Err("centre de rotation non nul : non géré".to_string());
    }
    let mut m = Matrix4::identity();
    for l in 0..3 {
        for c in 0..3 {
            m[(l, c)] = p[3 * l + c];
        }
        m[(l, 3)] = p[9 + l];
    }
    Ok(m)
}

/// Texte d'un `.tfm` d'ITK (`AffineTransform_double_3_3`, centre nul) pour une matrice **en LPS** ; nombres écrits avec
/// leur représentation la plus courte qui se relit exactement.
pub fn format_tfm(m: &Matrix4<f64>) -> String {
    let mut p: Vec<String> = Vec::with_capacity(12);
    for l in 0..3 {
        for c in 0..3 {
            p.push(format!("{:?}", m[(l, c)]));
        }
    }
    for l in 0..3 {
        p.push(format!("{:?}", m[(l, 3)]));
    }
    format!(
        "#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\nParameters: {}\nFixedParameters: 0 0 0\n",
        p.join(" ")
    )
}

/// Préfixes des fichiers de NiftyMIC pour chaque stack : son nom de fichier sans extension si au moins un
/// `<nom>.tfm` existe, sinon `stack0`, `stack1`… (stacks copiés sous ces noms avant NiftyMIC).
fn prefixes_niftymic(dossier: &Path, stacks: &[Stack]) -> Vec<String> {
    let noms: Vec<String> = stacks
        .iter()
        .map(|s| medoxide_core::bids::nom_de_pile(s.path()))
        .collect();
    if noms.iter().any(|n| dossier.join(format!("{n}.tfm")).exists()) {
        noms
    } else {
        (0..stacks.len()).map(|s| format!("stack{s}")).collect()
    }
}

/// **Lecteur NiftyMIC** : poses d'un dossier `motion_correction` de NiftyMIC. Pour la coupe `k` d'un stack de préfixe
/// `<nom>` (nom de fichier du stack, ou `stack<i>` selon son rang, voir plus bas), la pose est le `.tfm` de la coupe,
/// `<nom>_slice<k>.tfm`, converti de LPS en RAS ; une coupe sans fichier (rejetée par NiftyMIC, ou hors masque) est
/// absente, un stack sans `<nom>.tfm` n'a aucune coupe. Le préfixe est le nom du stack si au moins un `<nom>.tfm`
/// existe, sinon `stack0`, `stack1`… dans l'ordre des stacks (copies faites par `scripts/run_niftymic.py`).
///
/// Composition établie par les poses Python : sur les 7 sujets de réplication, la transformation de la coupe seule
/// redonne le fichier de `read_niftymic_poses.py` (qui avait choisi parmi 8 compositions par la NCC) à 1e-9 près.
///
/// # Erreurs
/// [`SvrError::ExternalPoses`] : aucun `.tfm` de stack, `.tfm` illisible ou non rigide.
pub fn lire_niftymic(dossier: &Path, stacks: &[Stack]) -> Result<PosesExternes, SvrError> {
    let prefixes = prefixes_niftymic(dossier, stacks);
    if !prefixes.iter().any(|p| dossier.join(format!("{p}.tfm")).exists()) {
        return Err(erreur(
            dossier,
            format!(
                "aucun fichier de stack (<nom>.tfm, ni {}.tfm) : est-ce le dossier motion_correction de NiftyMIC ?",
                prefixes[0]
            ),
        ));
    }
    let mut externes = PosesExternes::vides(stacks);
    for (s, (stack, prefixe)) in stacks.iter().zip(&prefixes).enumerate() {
        if !dossier.join(format!("{prefixe}.tfm")).exists() {
            continue;
        }
        for k in 0..stack.dim().2 {
            let chemin = dossier.join(format!("{prefixe}_slice{k}.tfm"));
            if !chemin.exists() {
                continue;
            }
            let texte = std::fs::read_to_string(&chemin).map_err(|e| erreur(&chemin, format!("illisible : {e}")))?;
            let m = lps_ras(&parse_tfm(&texte).map_err(|d| erreur(&chemin, d))?);
            verifier_rigide(&m, &chemin)?;
            externes.set(s, k, m);
        }
    }
    Ok(externes)
}

/// **Écrivain NiftyMIC** : nos poses en `.tfm` (entrée `--dir-input-mc` de `niftymic_reconstruct_volume_from_slices`) :
/// `<nom>.tfm` identité pour chaque stack qui a une coupe présente, et `<nom>_slice<k>.tfm` (pose en LPS) pour chaque
/// coupe présente, `<nom>` étant le nom de fichier du stack. L'inverse exact de [`lire_niftymic`].
///
/// # Erreurs
/// [`SvrError::PoseMismatch`] ; [`SvrError::Write`].
pub fn write_niftymic(dossier: &Path, stacks: &[Stack], poses: &PosesExternes) -> Result<(), SvrError> {
    poses.verifier_forme(stacks)?;
    creer_dossier(dossier)?;
    for (s, stack) in stacks.iter().enumerate() {
        let presentes: Vec<usize> = (0..stack.dim().2).filter(|&k| poses.presente(s, k)).collect();
        if presentes.is_empty() {
            continue;
        }
        let nom = medoxide_core::bids::nom_de_pile(stack.path());
        ecrire_octets(
            &dossier.join(format!("{nom}.tfm")),
            format_tfm(&Matrix4::identity()).as_bytes(),
        )?;
        for k in presentes {
            ecrire_octets(
                &dossier.join(format!("{nom}_slice{k}.tfm")),
                format_tfm(&lps_ras(poses.poses.get(s, k))).as_bytes(),
            )?;
        }
    }
    Ok(())
}

// ----------------------------------------------------------------------------------------------------------- NeSVoR

/// Symétrie de l'axe x de NeSVoR par rapport à l'en-tête.
fn symetrie_x() -> Matrix3<f64> {
    Matrix3::from_diagonal(&Vector3::new(-1.0, 1.0, 1.0))
}

/// Centre monde de la coupe `k` (grille `nx × ny`) d'une affine, et sa rotation (colonnes normalisées).
fn centre_et_rotation(a: &Matrix4<f64>, nx: usize, ny: usize, k: usize) -> (Vector3<f64>, Matrix3<f64>) {
    let centre = (a * Vector4::new((nx as f64 - 1.0) / 2.0, (ny as f64 - 1.0) / 2.0, k as f64, 1.0)).xyz();
    let mut r: Matrix3<f64> = a.fixed_view::<3, 3>(0, 0).into_owned();
    for mut c in r.column_iter_mut() {
        let n = c.norm();
        c /= n;
    }
    (centre, r)
}

/// **Lecteur NeSVoR** : poses d'un dossier de coupes de sortie de NeSVoR (`--output-slices`). NeSVoR écrit une coupe
/// par coupe à masque non vide, `0.nii.gz`, `1.nii.gz`… dans l'ordre des stacks puis des coupes (et `mask_N.nii.gz`).
/// Pour chaque coupe, centre `c` et rotation normalisée `R` de la coupe de sortie (`n`) et de l'en-tête (`h`) :
/// `M = [R_n · diag(−1, 1, 1) · R_h⁻¹ | c_n − R · c_h]` (l'axe x de NeSVoR est inversé ; NeSVoR peut élargir la grille
/// de la coupe, symétriquement, ce qui garde son centre).
///
/// La numérotation suit les coupes non vides des fichiers de masque **bruts** que NeSVoR a reçus (`masques`, un par
/// stack ; tout voxel non nul compte, NeSVoR ne garde pas la plus grande composante connexe comme [`crate::BrainMask`]) :
/// le nombre de coupes écrites doit être celui de ces coupes.
///
/// # Erreurs
/// [`SvrError::ExternalPoses`] : nombre de masques différent de celui des stacks, coupe attendue absente, nombre de
/// coupes différent, pose non rigide ; [`SvrError::Read`].
pub fn lire_nesvor(dossier: &Path, stacks: &[Stack], masques: &[PathBuf]) -> Result<PosesExternes, SvrError> {
    if masques.len() != stacks.len() {
        return Err(erreur(
            dossier,
            format!(
                "{} masque(s) pour {} stack(s) : NeSVoR numérote ses coupes d'après les masques",
                masques.len(),
                stacks.len()
            ),
        ));
    }
    let mut externes = PosesExternes::vides(stacks);
    let mut n = 0usize;
    for (s, (stack, masque)) in stacks.iter().zip(masques).enumerate() {
        let (nx, ny, _) = stack.dim();
        for k in coupes_non_vides(masque)? {
            let chemin = dossier.join(format!("{n}.nii.gz"));
            if !chemin.exists() {
                return Err(erreur(
                    &chemin,
                    "coupe absente : NeSVoR a écarté des coupes que les masques ne laissent pas prévoir (autres masques ?)",
                ));
            }
            let (a_n, dim) = affine_et_dimensions(&chemin)?;
            let (ch, rh) = centre_et_rotation(stack.affine(), nx, ny, k);
            let (cn, rn) = centre_et_rotation(&a_n, usize::from(dim[0]), usize::from(dim[1]), 0);
            let rh_inv = rh
                .try_inverse()
                .ok_or_else(|| erreur(stack.path(), "affine d'en-tête singulière"))?;
            let r = rn * symetrie_x() * rh_inv;
            let mut m = Matrix4::identity();
            m.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
            m.fixed_view_mut::<3, 1>(0, 3).copy_from(&(cn - r * ch));
            verifier_rigide(&m, &chemin)?;
            externes.set(s, k, m);
            n += 1;
        }
    }
    let ecrites = std::fs::read_dir(dossier)
        .map_err(|e| erreur(dossier, format!("dossier illisible : {e}")))?
        .filter_map(|e| e.ok())
        .filter(|e| {
            let nom = e.file_name().to_string_lossy().into_owned();
            nom.ends_with(".nii.gz") && !nom.starts_with("mask_")
        })
        .count();
    if ecrites != n {
        return Err(erreur(
            dossier,
            format!("{ecrites} coupes écrites par NeSVoR, {n} attendues d'après les masques"),
        ));
    }
    Ok(externes)
}

/// **Écrivain NeSVoR** : nos poses en coupes NIfTI (entrée `--input-slices` de `nesvor reconstruct`), au format de
/// sortie de NeSVoR : pour chaque coupe à masque non vide, dans l'ordre des stacks puis des coupes, `N.nii.gz` (la coupe,
/// axe x inversé, données comprises) et `mask_N.nii.gz`, d'affine `M · A · T(0, 0, k)` dont la première colonne est
/// changée de signe et l'origine déplacée en conséquence. L'inverse de [`lire_nesvor`], à la précision `f32` près des
/// affines NIfTI.
///
/// # Erreurs
/// [`SvrError::NoMask`] ; [`SvrError::ExternalPoses`] si une coupe à masque n'a pas de pose ; [`SvrError::Write`].
pub fn write_nesvor(dossier: &Path, stacks: &[Stack], poses: &PosesExternes) -> Result<(), SvrError> {
    poses.verifier_forme(stacks)?;
    creer_dossier(dossier)?;
    let mut n = 0usize;
    for (s, stack) in stacks.iter().enumerate() {
        let masque = stack
            .brain_mask()
            .ok_or_else(|| SvrError::NoMask(stack.path().to_path_buf()))?;
        let nx = stack.dim().0;
        for k in coupes_a_masque(stack)? {
            if !poses.presente(s, k) {
                return Err(erreur(
                    stack.path(),
                    format!("coupe {k} à masque sans pose : NeSVoR la demande"),
                ));
            }
            // coupe k placée par sa pose, puis axe x inversé : colonne 0 changée de signe, origine au dernier pixel en x
            let mut a = poses.poses.get(s, k) * stack.affine();
            let origine = a * Vector4::new((nx - 1) as f64, 0.0, k as f64, 1.0);
            a.set_column(3, &origine);
            let c0 = -a.column(0);
            a.set_column(0, &c0);
            // données : l'ordre des pixels suit l'axe inversé (tableaux contigus : l'écrivain NIfTI l'exige)
            let ny = stack.dim().1;
            let image = Array3::from_shape_fn((nx, ny, 1), |(i, j, _)| stack.data()[[nx - 1 - i, j, k]]);
            let m = Array3::from_shape_fn((nx, ny, 1), |(i, j, _)| {
                f32::from(u8::from(masque.voxels()[[nx - 1 - i, j, k]]))
            });
            let mut h = NiftiHeader::default();
            medoxide_core::definir_affine(&mut h, std::array::from_fn(|l| std::array::from_fn(|c| a[(l, c)])));
            ecrire_coupe(&dossier.join(format!("{n}.nii.gz")), &h, &image)?;
            ecrire_coupe(&dossier.join(format!("mask_{n}.nii.gz")), &h, &m)?;
            n += 1;
        }
    }
    Ok(())
}

/// Écrit une coupe (ou son masque, en 0/1) en NIfTI `float32`, avec l'en-tête `h`.
fn ecrire_coupe(chemin: &Path, h: &NiftiHeader, donnees: &Array3<f32>) -> Result<(), SvrError> {
    WriterOptions::new(chemin)
        .reference_header(h)
        .write_nifti(donnees)
        .map_err(|e| SvrError::Write {
            path: chemin.to_path_buf(),
            message: e.to_string(),
        })
}

// -------------------------------------------------------------------------------------------------------------- TSV

/// **Lecteur TSV** : le format de `medx svr recon --poses` (`stack`, `coupe`, 16 valeurs en ordre colonne), avec ou
/// sans ligne d'en-tête. La pile est désignée par son nom de fichier sans extension ou, dans les anciens fichiers des
/// lecteurs Python, par son indice : les `stacks` doivent alors être donnés dans l'ordre de ces indices (vérifié
/// seulement par les bornes). Les coupes absentes du fichier sont absentes.
///
/// # Erreurs
/// [`SvrError::ExternalPoses`] : fichier illisible, ligne mal formée, pile inconnue, indice hors bornes, coupe en
/// double, pose non rigide.
pub fn lire_tsv(chemin: &Path, stacks: &[Stack]) -> Result<PosesExternes, SvrError> {
    let texte = std::fs::read_to_string(chemin).map_err(|e| erreur(chemin, format!("illisible : {e}")))?;
    let noms: Vec<String> = stacks
        .iter()
        .map(|s| medoxide_core::bids::nom_de_pile(s.path()))
        .collect();
    let mut externes = PosesExternes::vides(stacks);
    for (numero, ligne) in texte.lines().enumerate() {
        let champs: Vec<&str> = ligne.trim_end_matches('\r').split('\t').collect();
        if ligne.trim().is_empty() || champs[0] == "stack" {
            continue;
        }
        let ligne_n = numero + 1;
        if champs.len() != 18 {
            return Err(erreur(
                chemin,
                format!("ligne {ligne_n} : {} champs (18 attendus)", champs.len()),
            ));
        }
        let s = match noms.iter().position(|n| n == champs[0]) {
            Some(s) => s,
            None => champs[0]
                .parse::<usize>()
                .ok()
                .filter(|&s| s < stacks.len())
                .ok_or_else(|| erreur(chemin, format!("ligne {ligne_n} : pile « {} » inconnue", champs[0])))?,
        };
        let k = champs[1]
            .parse::<usize>()
            .ok()
            .filter(|&k| k < stacks[s].dim().2)
            .ok_or_else(|| {
                erreur(
                    chemin,
                    format!("ligne {ligne_n} : coupe « {} » hors du stack {s}", champs[1]),
                )
            })?;
        let valeurs = champs[2..]
            .iter()
            .map(|v| v.parse::<f64>())
            .collect::<Result<Vec<f64>, _>>()
            .map_err(|e| erreur(chemin, format!("ligne {ligne_n} : valeur illisible ({e})")))?;
        let m = Matrix4::from_column_slice(&valeurs);
        verifier_rigide(&m, chemin)?;
        if externes.presente(s, k) {
            return Err(erreur(
                chemin,
                format!("ligne {ligne_n} : coupe {k} du stack {s} en double"),
            ));
        }
        externes.set(s, k, m);
    }
    Ok(externes)
}

/// Ce que `format` désigne, pour les messages.
pub fn description(format: FormatPoses) -> &'static str {
    match format {
        FormatPoses::Svrtk => "SVRTK (dossier -debug : transformationN.dof et sliceN.nii.gz)",
        FormatPoses::Niftymic => "NiftyMIC (dossier motion_correction : .tfm)",
        FormatPoses::Nesvor => "NeSVoR (dossier des coupes de sortie)",
        FormatPoses::Tsv => "TSV de medoxide",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mouvement::{poses_aleatoires, Alea};
    use crate::simulation::ecrire_pile;
    use std::path::PathBuf;

    /// Dossier temporaire effacé à la fin du test.
    struct Temp(PathBuf);
    impl Temp {
        fn new(nom: &str) -> Temp {
            let d = std::env::temp_dir().join(format!("medoxide_poses_externes_{nom}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            Temp(d)
        }
        fn chemin(&self, nom: &str) -> PathBuf {
            self.0.join(nom)
        }
    }
    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn rotation(rx: f64, ry: f64, rz: f64) -> Matrix3<f64> {
        Rotation3::from_euler_angles(rx, ry, rz).into_inner()
    }

    fn rigide(r: Matrix3<f64>, t: Vector3<f64>) -> Matrix4<f64> {
        let mut m = Matrix4::identity();
        m.fixed_view_mut::<3, 3>(0, 0).copy_from(&r);
        m.fixed_view_mut::<3, 1>(0, 3).copy_from(&t);
        m
    }

    /// Trois stacks de 12 × 10 × 5 (pas 1,1 × 0,9 × 3 mm) d'orientations obliques différentes (dont une à déterminant
    /// négatif), images aléatoires, masque vide sur la première coupe de chaque stack et sur deux bandes de pixels.
    fn trois_stacks(t: &Temp) -> Vec<Stack> {
        let mut alea = Alea(0x9E37_79B9_7F4A_7C15);
        let orientations = [
            (rotation(0.1, -0.2, 0.3), 1.0),
            (rotation(1.5, 0.2, -0.1), 1.0),
            (rotation(0.3, 1.4, 0.2), -1.0),
        ];
        orientations
            .iter()
            .enumerate()
            .map(|(s, (r, signe))| {
                let pas = [1.1, 0.9, 3.0];
                let mut a = Matrix4::identity();
                for c in 0..3 {
                    let colonne = r.column(c) * pas[c] * if c == 0 { *signe } else { 1.0 };
                    a.fixed_view_mut::<3, 1>(0, c).copy_from(&colonne);
                }
                a.fixed_view_mut::<3, 1>(0, 3).copy_from(&Vector3::new(
                    -6.0 + s as f64,
                    4.0 - 2.0 * s as f64,
                    -7.5 + 0.5 * s as f64,
                ));
                let data = Array3::from_shape_fn((12, 10, 5), |_| (100.0 * alea.suivant()) as f32);
                let masque = Array3::from_shape_fn((12, 10, 5), |(i, j, k)| u8::from(k > 0 && i > 1 && j < 8));
                ecrire_pile(
                    &t.chemin(&format!("pile{s}_T2w.nii.gz")),
                    &t.chemin(&format!("pile{s}_mask.nii.gz")),
                    &data,
                    &masque,
                    &a,
                    pas,
                )
                .unwrap()
            })
            .collect()
    }

    /// Les fichiers de masque des stacks de [`trois_stacks`].
    fn masques(t: &Temp) -> Vec<PathBuf> {
        (0..3).map(|s| t.chemin(&format!("pile{s}_mask.nii.gz"))).collect()
    }

    /// Poses non symétriques connues (rotations ±6°, translations ±4 mm, tirées par coupe) ; les coupes `absentes`
    /// (stack, coupe) n'ont pas de pose.
    fn poses_connues(stacks: &[Stack], absentes: &[(usize, usize)]) -> PosesExternes {
        let vraies = poses_aleatoires(stacks, 6.0, 4.0, 11);
        let mut externes = PosesExternes::vides(stacks);
        for (s, stack) in stacks.iter().enumerate() {
            for k in 0..stack.dim().2 {
                if !absentes.contains(&(s, k)) {
                    externes.set(s, k, *vraies.get(s, k));
                }
            }
        }
        externes
    }

    fn ecart_max(a: &PosesExternes, b: &PosesExternes, stacks: &[Stack]) -> f64 {
        let mut ecart: f64 = 0.0;
        for (s, stack) in stacks.iter().enumerate() {
            for k in 0..stack.dim().2 {
                assert_eq!(
                    a.presente(s, k),
                    b.presente(s, k),
                    "présence de la coupe {k} du stack {s}"
                );
                if a.presente(s, k) {
                    ecart = ecart.max((a.poses().get(s, k) - b.poses().get(s, k)).abs().max());
                }
            }
        }
        ecart
    }

    /// Cas connu, réel : `transformation1.dof` d'un passage de SVRTK (60 octets, recopiés) et la matrice que
    /// `mirtk convert-dof -output-format aladin` en a tirée (6 décimales) : le décodage la redonne à 1e-6 près.
    #[test]
    fn decode_dof_matches_mirtk_convert_dof() {
        let hexa = "000c6f9f00000002000000063fecb22742a00fe8400854cb0f1fb7483fee654259aaca28\
                    bfddab9579a89306bfe4b17c33400b873fdbdfee4da3f28e";
        let octets: Vec<u8> = (0..hexa.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hexa[i..i + 2], 16).unwrap())
            .collect();
        let aladin = Matrix4::new(
            0.999907, 0.007601, 0.011286, 0.896747, //
            -0.007510, 0.999939, -0.008091, 3.041403, //
            -0.011347, 0.008005, 0.999904, 0.949861, //
            0.0, 0.0, 0.0, 1.0,
        );
        let m = decode_dof(&octets).unwrap();
        assert!((m - aladin).abs().max() < 1e-6, "{m} contre {aladin}");
        // les contre-épreuves : l'inverse et la transposée de la rotation sont loin
        assert!((m.try_inverse().unwrap() - aladin).abs().max() > 1e-2);
    }

    #[test]
    fn decode_dof_refuses_other_files() {
        assert!(decode_dof(&[0u8; 8]).unwrap_err().contains("trop court"));
        let mut faux = encode_dof(&Matrix4::identity());
        faux[3] ^= 1;
        assert!(decode_dof(&faux).unwrap_err().contains("magique"));
        let mut affine = encode_dof(&Matrix4::identity());
        affine[7] = 4;
        assert!(decode_dof(&affine).unwrap_err().contains("rigide"));
        assert!(decode_dof(&encode_dof(&Matrix4::identity())[..40]).is_err());
    }

    /// Test 5 (partie écrivain, SVRTK) : encoder puis décoder redonne la pose à 1e-9 près, y compris près de ±90°.
    #[test]
    fn encode_dof_inverts_decode_dof() {
        let mut alea = Alea(7);
        for i in 0..200 {
            let mut angle = || (alea.suivant() - 0.5) * 3.0;
            let (a, b, c) = (angle(), if i == 0 { 1.5 } else { angle() }, angle());
            let m = rigide(rotation(a, b, c), Vector3::new(1.0, -2.0, 3.5));
            let relu = decode_dof(&encode_dof(&m)).unwrap();
            assert!((relu - m).abs().max() < 1e-9, "{m} contre {relu}");
        }
    }

    /// Un `.tfm` d'ITK écrit à la main : translation de +1 mm selon x en LPS, soit −1 mm selon x en RAS ; rotation de 90°
    /// autour de z inchangée par la conjugaison (elle commute avec `diag(−1, −1, 1)`).
    #[test]
    fn tfm_is_read_in_lps_and_converted_to_ras() {
        let texte = "#Insight Transform File V1.0\n#Transform 0\nTransform: AffineTransform_double_3_3\n\
                     Parameters: 0 -1 0 1 0 0 0 0 1 1 2 3\nFixedParameters: 0 0 0\n";
        let lps = parse_tfm(texte).unwrap();
        assert_eq!(lps.column(3).xyz(), Vector3::new(1.0, 2.0, 3.0));
        assert_eq!(lps[(0, 1)], -1.0);
        let ras = lps_ras(&lps);
        assert_eq!(ras.column(3).xyz(), Vector3::new(-1.0, -2.0, 3.0));
        assert_eq!(ras.fixed_view::<3, 3>(0, 0), lps.fixed_view::<3, 3>(0, 0));
        assert!(
            parse_tfm(&texte.replace("FixedParameters: 0 0 0", "FixedParameters: 1 0 0"))
                .unwrap_err()
                .contains("centre")
        );
        assert!(parse_tfm(&texte.replace("AffineTransform", "Euler3DTransform")).is_err());
        assert!(parse_tfm(&texte.replace(" 1 2 3\n", " 1 2\n")).is_err());
        let m = rigide(rotation(0.3, -0.2, 0.1), Vector3::new(0.1, 1e-7, -3.0));
        assert_eq!(parse_tfm(&format_tfm(&m)).unwrap(), m);
    }

    /// Test 2 sans l'outil : poses non symétriques connues, écrites par l'écrivain de chaque format puis relues ;
    /// coupes absentes comprises (NiftyMIC, TSV, SVRTK). NeSVoR : à la précision `f32` des affines NIfTI.
    #[test]
    fn writers_and_readers_round_trip_known_poses() {
        let t = Temp::new("aller_retour");
        let stacks = trois_stacks(&t);
        let absentes = [(0, 2), (2, 4), (1, 1)];
        let connues = poses_connues(&stacks, &absentes);

        // TSV
        connues.write_tsv(&stacks, &t.chemin("poses.tsv")).unwrap();
        let tsv = lire_tsv(&t.chemin("poses.tsv"), &stacks).unwrap();
        assert_eq!(ecart_max(&tsv, &connues, &stacks), 0.0);

        // NiftyMIC
        write_niftymic(&t.chemin("mc"), &stacks, &connues).unwrap();
        let niftymic = lire_niftymic(&t.chemin("mc"), &stacks).unwrap();
        assert!(ecart_max(&niftymic, &connues, &stacks) < 1e-12);

        // SVRTK : coupes recadrées d'un passage -debug de référence (une par coupe présente, ordre mélangé)
        let reference = t.chemin("svrtk");
        std::fs::create_dir_all(&reference).unwrap();
        let mut n = 0;
        for (s, stack) in stacks.iter().enumerate().rev() {
            for k in (0..stack.dim().2).rev().filter(|&k| connues.presente(s, k)) {
                let decoupe = Matrix4::new_translation(&Vector3::new(2.0, 1.0, k as f64));
                ecrire_vide(
                    &reference.join(format!("slice{n}.nii.gz")),
                    &(stack.affine() * decoupe),
                    (8, 7),
                );
                n += 1;
            }
        }
        // sans transformationN.dof, le dossier n'est pas un passage -debug
        assert!(lire_svrtk(&reference, &stacks).is_err());
        let mut sans_trou = connues.clone();
        for &(s, k) in &absentes {
            sans_trou.set(s, k, Matrix4::identity());
        }
        // la numérotation vient des sliceN : il faut un premier .dof pour la compter
        ecrire_octets(
            &reference.join("transformation0.dof"),
            &encode_dof(&Matrix4::identity()),
        )
        .unwrap();
        for i in 1..n {
            ecrire_octets(
                &reference.join(format!("transformation{i}.dof")),
                &encode_dof(&Matrix4::identity()),
            )
            .unwrap();
        }
        write_svrtk(&reference, &reference, &stacks, &sans_trou).unwrap();
        let svrtk = lire_svrtk(&reference, &stacks).unwrap();
        assert!(ecart_max(&svrtk, &connues, &stacks) < 1e-9);

        // NeSVoR : toutes les coupes à masque doivent avoir une pose
        let mut toutes = PosesExternes::vides(&stacks);
        for (s, stack) in stacks.iter().enumerate() {
            for k in 0..stack.dim().2 {
                toutes.set(s, k, *sans_trou.poses().get(s, k));
            }
        }
        assert!(write_nesvor(&t.chemin("refus"), &stacks, &connues).is_err());
        write_nesvor(&t.chemin("nesvor"), &stacks, &toutes).unwrap();
        let nesvor = lire_nesvor(&t.chemin("nesvor"), &stacks, &masques(&t)).unwrap();
        let mut attendues = toutes.clone();
        for (s, stack) in stacks.iter().enumerate() {
            let vides = (0..stack.dim().2).filter(|k| !coupes_a_masque(stack).unwrap().contains(k));
            attendues.presentes[s]
                .iter_mut()
                .enumerate()
                .for_each(|(k, p)| *p &= !vides.clone().any(|v| v == k));
        }
        assert!(ecart_max(&nesvor, &attendues, &stacks) < 2e-4);
        // une coupe de trop (masques différents de ceux de NeSVoR) est refusée
        std::fs::copy(t.chemin("nesvor/0.nii.gz"), t.chemin("nesvor/999.nii.gz")).unwrap();
        assert!(lire_nesvor(&t.chemin("nesvor"), &stacks, &masques(&t))
            .unwrap_err()
            .to_string()
            .contains("attendues"));
    }

    /// Coupe NIfTI vide (`nx × ny × 1`) d'affine donnée.
    fn ecrire_vide(chemin: &Path, a: &Matrix4<f64>, (nx, ny): (usize, usize)) {
        let mut h = NiftiHeader::default();
        medoxide_core::definir_affine(&mut h, std::array::from_fn(|l| std::array::from_fn(|c| a[(l, c)])));
        ecrire_coupe(chemin, &h, &Array3::zeros((nx, ny, 1))).unwrap();
    }

    /// Test 1 sans l'outil, NeSVoR : une coupe écrite comme NeSVoR l'écrit SANS recalage (axe x inversé, grille élargie
    /// symétriquement de 3 pixels de chaque côté), construite ici à la main, sans l'écrivain, se lit comme l'identité.
    #[test]
    fn nesvor_slices_written_without_registration_read_as_identity() {
        let t = Temp::new("nesvor_identite");
        let stacks = trois_stacks(&t);
        let dossier = t.chemin("coupes");
        std::fs::create_dir_all(&dossier).unwrap();
        let mut n = 0;
        for stack in &stacks {
            let (nx, ny, _) = stack.dim();
            for k in coupes_a_masque(stack).unwrap() {
                let a = stack.affine();
                // pixel i' de la coupe élargie = pixel nx − 1 − (i' − 3) de l'en-tête ; j' = j + 3
                let mut b = Matrix4::identity();
                b.set_column(0, &(-a.column(0)));
                b.set_column(1, &a.column(1));
                b.set_column(2, &a.column(2));
                b.set_column(3, &(a * Vector4::new((nx - 1 + 3) as f64, -3.0, k as f64, 1.0)));
                ecrire_vide(&dossier.join(format!("{n}.nii.gz")), &b, (nx + 6, ny + 6));
                ecrire_vide(&dossier.join(format!("mask_{n}.nii.gz")), &b, (nx + 6, ny + 6));
                n += 1;
            }
        }
        let lues = lire_nesvor(&dossier, &stacks, &masques(&t)).unwrap();
        for (s, stack) in stacks.iter().enumerate() {
            for k in coupes_a_masque(stack).unwrap() {
                let ecart = (lues.poses().get(s, k) - Matrix4::identity()).abs().max();
                assert!(ecart < 1e-4, "coupe {k} du stack {s} : écart {ecart:.1e} à l'identité");
            }
            assert!(!lues.presente(s, 0), "coupe hors masque absente");
        }
    }

    #[test]
    fn tsv_reader_accepts_indices_and_refuses_bad_lines() {
        let t = Temp::new("tsv");
        let stacks = trois_stacks(&t);
        let ligne = |pile: &str, k: &str| {
            let m = rigide(rotation(0.1, 0.0, 0.0), Vector3::new(1.0, 0.0, 0.0));
            let v: Vec<String> = m.iter().map(|x| format!("{x:?}")).collect();
            format!("{pile}\t{k}\t{}", v.join("\t"))
        };
        let ecrire = |texte: &str| {
            std::fs::write(t.chemin("p.tsv"), texte).unwrap();
            lire_tsv(&t.chemin("p.tsv"), &stacks)
        };
        let lues = ecrire(&format!("{}\n{}", ligne("2", "3"), ligne("pile0_T2w", "1"))).unwrap();
        assert!(lues.presente(2, 3) && lues.presente(0, 1) && lues.nombre() == 2);
        assert!((lues.poses().get(2, 3)[(0, 3)] - 1.0).abs() < 1e-15);
        assert!(ecrire(&ligne("3", "0")).is_err(), "indice de pile hors bornes");
        assert!(ecrire(&ligne("autre", "0")).is_err(), "pile inconnue");
        assert!(ecrire(&ligne("0", "5")).is_err(), "coupe hors bornes");
        assert!(
            ecrire(&format!("{}\n{}", ligne("0", "1"), ligne("0", "1"))).is_err(),
            "doublon"
        );
        assert!(
            ecrire(&ligne("0", "1").replace("\t1.0\t", "\t2.0\t")).is_err(),
            "non rigide"
        );
        assert!(ecrire("0\t1\t1.0").is_err(), "ligne courte");
    }

    /// Calage de Kabsch : des poses toutes égales à un déplacement global `G₀` (rotation de 20°, translation de 15 mm) se
    /// calent en `G₀⁻¹`, et les poses calées valent l'identité ; une réflexion n'est jamais rendue.
    #[test]
    fn kabsch_alignment_removes_a_global_rigid_motion() {
        let t = Temp::new("kabsch");
        let stacks = trois_stacks(&t);
        let g0 = rigide(rotation(0.2, -0.25, 0.15), Vector3::new(15.0, -4.0, 7.0));
        let mut externes = PosesExternes::vides(&stacks);
        for (s, stack) in stacks.iter().enumerate() {
            for k in (0..stack.dim().2).filter(|&k| (s, k) != (1, 3)) {
                externes.set(s, k, g0);
            }
        }
        let (calees, g) = externes.calees_sur_en_tete(&stacks).unwrap();
        assert!((g * g0 - Matrix4::identity()).abs().max() < 1e-9, "{}", g * g0);
        assert!(g.fixed_view::<3, 3>(0, 0).determinant() > 0.0);
        for (s, stack) in stacks.iter().enumerate() {
            for k in 0..stack.dim().2 {
                if calees.presente(s, k) {
                    assert!((calees.poses().get(s, k) - Matrix4::identity()).abs().max() < 1e-9);
                }
            }
        }
        assert!(!calees.presente(1, 3));
        assert_eq!(calees.absentes(1), vec![3]);
        // une seule coupe présente : points coplanaires, une réflexion les superposerait aussi bien ; elle est exclue
        for k in 0..5 {
            let mut une = PosesExternes::vides(&stacks);
            une.set(2, k.max(1), g0);
            let g = une.calage_sur_en_tete(&stacks).unwrap();
            assert!(g.fixed_view::<3, 3>(0, 0).determinant() > 0.0, "réflexion rendue");
            assert!((g * g0 - Matrix4::identity()).abs().max() < 1e-9);
        }
        // sans aucune coupe présente : erreur, pas de calage arbitraire
        assert!(PosesExternes::vides(&stacks).calage_sur_en_tete(&stacks).is_err());
    }

    /// Couverture : coupes à masque (4 par stack ici, la première est hors masque) et seuil de 50 % et 2 stacks.
    #[test]
    fn coverage_counts_masked_slices_and_applies_the_matrix_threshold() {
        let t = Temp::new("couverture");
        let stacks = trois_stacks(&t);
        let mut externes = PosesExternes::vides(&stacks);
        for k in 0..5 {
            externes.set(0, k, Matrix4::identity());
        }
        let c = externes.couverture(&stacks).unwrap();
        assert_eq!((c.coupes_a_masque, c.coupes_presentes, c.piles), (12, 4, 1));
        assert!(!c.evaluable(), "un seul stack");
        externes.set(1, 1, Matrix4::identity());
        assert!(!externes.couverture(&stacks).unwrap().evaluable(), "5 coupes sur 12");
        externes.set(1, 2, Matrix4::identity());
        let c = externes.couverture(&stacks).unwrap();
        assert_eq!((c.coupes_presentes, c.piles), (6, 2));
        assert!(c.evaluable(), "6 coupes sur 12, 2 stacks");
    }

    // ------------------------------------------------------------------------------- données réelles (locales, ignorés)

    /// Un cas réel : un dossier de l'outil, le fichier Python de référence, le volume de l'outil.
    struct CasReel {
        sujet: String,
        outil: &'static str,
        format: FormatPoses,
        dossier: PathBuf,
        python: PathBuf,
        volume: PathBuf,
        /// `matrices.txt` (SVRTK : `mirtk convert-dof -output-format aladin`, 6 décimales), à côté du dossier `-debug`.
        matrices: Option<PathBuf>,
    }

    /// Stacks TRUFI de la première session d'un sujet, avec leur masque de `derivatives/medx-fetalbet` : axial, coronal,
    /// sagittal du run 1 d'abord, puis les autres runs par ordre de run et de plan (l'ordre des indices des fichiers Python).
    fn stacks_trufi(racine: &Path, sujet: &str) -> (Vec<Stack>, Vec<PathBuf>) {
        let mut sessions: Vec<PathBuf> = std::fs::read_dir(racine.join(sujet))
            .unwrap()
            .map(|e| e.unwrap().path())
            .filter(|p| p.file_name().unwrap().to_string_lossy().starts_with("ses-"))
            .collect();
        sessions.sort();
        let session = sessions[0].file_name().unwrap().to_string_lossy().into_owned();
        let prefixe = format!("{sujet}_{session}_acq-");
        let mut cles: Vec<(usize, usize, String)> = Vec::new();
        for e in std::fs::read_dir(sessions[0].join("anat")).unwrap() {
            let nom = e.unwrap().file_name().to_string_lossy().into_owned();
            let Some(reste) = nom.strip_prefix(&prefixe).and_then(|r| r.strip_suffix("_T2w.nii.gz")) else {
                continue;
            };
            let Some((plan, run)) = reste.split_once("_run-") else {
                continue;
            };
            let Some(p) = ["trufiax", "truficor", "trufisag"].iter().position(|&x| x == plan) else {
                continue;
            };
            let run: usize = run.parse().unwrap();
            cles.push((usize::from(run != 1), run * 10 + p, reste.to_string()));
        }
        cles.sort();
        cles.iter()
            .map(|(_, _, reste)| {
                let masque = racine.join(format!(
                    "derivatives/medx-fetalbet/{sujet}/{session}/anat/{prefixe}{reste}_desc-brain_mask.nii.gz"
                ));
                let mut stack = Stack::read(
                    &racine
                        .join(sujet)
                        .join(&session)
                        .join("anat")
                        .join(format!("{prefixe}{reste}_T2w.nii.gz")),
                )
                .unwrap();
                stack.set_brain_mask(&masque).unwrap();
                (stack, masque)
            })
            .unzip()
    }

    /// Les cas réels présents sous `MEDOXIDE_F52_RESULTATS` (dossier `data/svr` : `results/<sujet>/` pour le développement,
    /// `eval/<sujet>/` pour la réplication), sujets lus dans les dossiers (aucun identifiant dans le code).
    fn cas_reels() -> Vec<CasReel> {
        let racine =
            PathBuf::from(std::env::var("MEDOXIDE_F52_RESULTATS").expect("MEDOXIDE_F52_RESULTATS : dossier data/svr"));
        let mut cas = Vec::new();
        for jeu in ["results", "eval"] {
            let mut sujets: Vec<PathBuf> = std::fs::read_dir(racine.join(jeu))
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.is_dir() && p.file_name().unwrap().to_string_lossy().starts_with("sub-"))
                .collect();
            sujets.sort();
            for d in sujets {
                let sujet = d.file_name().unwrap().to_string_lossy().into_owned();
                let mut ajouter = |outil, format, dossier: PathBuf, python: PathBuf, volume: PathBuf, matrices| {
                    if dossier.exists() {
                        cas.push(CasReel {
                            sujet: sujet.clone(),
                            outil,
                            format,
                            dossier,
                            python,
                            volume,
                            matrices,
                        });
                    }
                };
                if jeu == "results" {
                    ajouter(
                        "SVRTK",
                        FormatPoses::Svrtk,
                        d.join("svrtk_debug"),
                        d.join("poses_svrtk.tsv"),
                        d.join("svrtk_debug/svrtk.nii.gz"),
                        Some(d.join("matrices.txt")),
                    );
                    ajouter(
                        "NeSVoR",
                        FormatPoses::Nesvor,
                        d.join("nesvor/coupes"),
                        d.join("poses_nesvor.tsv"),
                        d.join("nesvor/nesvor.nii.gz"),
                        None,
                    );
                } else {
                    ajouter(
                        "SVRTK",
                        FormatPoses::Svrtk,
                        d.join("svrtk/full"),
                        d.join("poses/svrtk.tsv"),
                        d.join("svrtk/full/svrtk.nii.gz"),
                        Some(d.join("svrtk/matrices.txt")),
                    );
                    ajouter(
                        "NiftyMIC",
                        FormatPoses::Niftymic,
                        d.join("niftymic/motion_correction"),
                        d.join("poses/niftymic.tsv"),
                        d.join("niftymic/srr.nii.gz"),
                        None,
                    );
                    ajouter(
                        "NeSVoR",
                        FormatPoses::Nesvor,
                        d.join("nesvor/full/coupes"),
                        d.join("nesvor/full/poses_nesvor.tsv"),
                        d.join("nesvor/full/nesvor.nii.gz"),
                        None,
                    );
                }
            }
        }
        cas
    }

    fn racine_bids() -> PathBuf {
        PathBuf::from(
            std::env::var("MEDOXIDE_DONNEES_REELLES").expect("MEDOXIDE_DONNEES_REELLES : racine du jeu BIDS local"),
        )
    }

    /// Matrices de `matrices.txt` (`SLICE N` puis 4 lignes de 4 nombres).
    fn lire_matrices(chemin: &Path) -> Vec<Matrix4<f64>> {
        let mut sortie = Vec::new();
        let mut lignes: Vec<f64> = Vec::new();
        for l in std::fs::read_to_string(chemin).unwrap().lines() {
            if l.starts_with("SLICE") {
                assert_eq!(
                    l.split_whitespace().nth(1).unwrap().parse::<usize>().unwrap(),
                    sortie.len()
                );
            } else if !l.trim().is_empty() {
                lignes.extend(l.split_whitespace().map(|v| v.parse::<f64>().unwrap()));
                if lignes.len() == 16 {
                    sortie.push(Matrix4::from_row_slice(&lignes));
                    lignes.clear();
                }
            }
        }
        sortie
    }

    /// **Test 3 (non-régression sur le réel)** : pour chaque sujet × outil de l'inventaire, le lecteur Rust redonne le
    /// fichier du lecteur Python à 1e-6 près sur chacune de ses coupes (les coupes en plus du lecteur Rust sont
    /// comptées) ; pour SVRTK, chaque `.dof` décodé redonne aussi `matrices.txt` (MIRTK) à 1e-6 près.
    /// Variables : MEDOXIDE_F52_RESULTATS (dossier `data/svr`), MEDOXIDE_DONNEES_REELLES (jeu BIDS). En `--release --ignored --nocapture`.
    #[test]
    #[ignore = "données réelles locales (MEDOXIDE_F52_RESULTATS, MEDOXIDE_DONNEES_REELLES)"]
    fn readers_reproduce_the_python_poses_on_real_data() {
        let racine = racine_bids();
        let mut echecs = Vec::new();
        for cas in cas_reels() {
            let (stacks, masques) = stacks_trufi(&racine, &cas.sujet);
            let rust = match lire(cas.format, &cas.dossier, &stacks, &masques) {
                Ok(p) => p,
                Err(e) => {
                    echecs.push(format!("{} {} : {e}", cas.sujet, cas.outil));
                    continue;
                }
            };
            if let Some(m) = cas.matrices.as_ref().filter(|m| m.exists()) {
                let mirtk = lire_matrices(m);
                let ecart = mirtk
                    .iter()
                    .enumerate()
                    .map(|(i, a)| {
                        let o = std::fs::read(cas.dossier.join(format!("transformation{i}.dof"))).unwrap();
                        (decode_dof(&o).unwrap() - a).abs().max()
                    })
                    .fold(0.0, f64::max);
                println!(
                    "{} SVRTK : {} .dof contre matrices.txt, écart max {ecart:.1e}",
                    cas.sujet,
                    mirtk.len()
                );
                if ecart > 1e-6 {
                    echecs.push(format!("{} SVRTK : .dof contre matrices.txt {ecart:.1e}", cas.sujet));
                }
            }
            if !cas.python.exists() {
                println!(
                    "{} {} : {} coupes lues, pas de fichier Python",
                    cas.sujet,
                    cas.outil,
                    rust.nombre()
                );
                continue;
            }
            let python = lire_tsv(&cas.python, &stacks).unwrap();
            let (mut ecart, mut manquantes) = (0.0_f64, 0);
            for (s, stack) in stacks.iter().enumerate() {
                for k in (0..stack.dim().2).filter(|&k| python.presente(s, k)) {
                    if rust.presente(s, k) {
                        ecart = ecart.max((rust.poses().get(s, k) - python.poses().get(s, k)).abs().max());
                    } else {
                        manquantes += 1;
                    }
                }
            }
            println!(
                "{} {} : {} coupes Python, {} Rust ({} en plus, {manquantes} manquantes), écart max {ecart:.1e}",
                cas.sujet,
                cas.outil,
                python.nombre(),
                rust.nombre(),
                rust.nombre() + manquantes - python.nombre()
            );
            if ecart > 1e-6 || manquantes > 0 {
                echecs.push(format!(
                    "{} {} : écart {ecart:.1e}, {manquantes} manquantes",
                    cas.sujet, cas.outil
                ));
            }
        }
        assert!(echecs.is_empty(), "{echecs:#?}");
    }

    fn ncc(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len() as f64;
        let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
        let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
        for (x, y) in a.iter().zip(b) {
            ab += (x - ma) * (y - mb);
            aa += (x - ma) * (x - ma);
            bb += (y - mb) * (y - mb);
        }
        ab / (aa * bb + 1e-12).sqrt()
    }

    /// **Test 4 (sens par la NCC)** : sur chaque sujet × outil, la NCC entre les pixels de masque d'une coupe et le volume de
    /// l'outil échantillonné (trilinéaire) aux positions `T · A · (i, j, k)` est plus haute pour `T = M` (la convention
    /// retenue) que pour l'identité et pour `M⁻¹`, sur au moins 90 % des coupes mesurables (≥ 200 pixels de masque
    /// dans le volume, valeur non nulle). Rapporte aussi la part de coupes gagnées sur chacune des deux contre-épreuves.
    /// Variables : celles du test 3.
    #[test]
    #[ignore = "données réelles locales (MEDOXIDE_F52_RESULTATS, MEDOXIDE_DONNEES_REELLES)"]
    fn retained_convention_has_the_best_slice_to_volume_ncc_on_real_data() {
        let racine = racine_bids();
        let mut echecs = Vec::new();
        for cas in cas_reels() {
            if !cas.volume.exists() {
                println!("{} {} : pas de volume", cas.sujet, cas.outil);
                continue;
            }
            let (stacks, masques) = stacks_trufi(&racine, &cas.sujet);
            let Ok(poses) = lire(cas.format, &cas.dossier, &stacks, &masques) else {
                echecs.push(format!("{} {} : lecture impossible", cas.sujet, cas.outil));
                continue;
            };
            let volume = crate::Volume::from_stack(&Stack::read(&cas.volume).unwrap());
            // SVRTK : coupes « gardées » (seuil écrit avant le calcul, ROADMAP F5.2.1) : poids moyen du rejet robuste
            // (`weightsN`) sur les pixels non nuls de `sliceN` au moins 0,5 ; score descriptif, sans valeur de critère
            let mut gardees = std::collections::HashSet::new();
            if cas.format == FormatPoses::Svrtk {
                for (i, &(s, k)) in numerotation_svrtk(&cas.dossier, &stacks).unwrap().iter().enumerate() {
                    let coupe = medoxide_core::read_volume(&cas.dossier.join(format!("slice{i}.nii.gz"))).unwrap();
                    let poids = medoxide_core::read_volume(&cas.dossier.join(format!("weights{i}.nii.gz"))).unwrap();
                    let w: Vec<f32> = coupe
                        .iter()
                        .zip(poids.iter())
                        .filter(|(c, _)| **c != 0.0)
                        .map(|(_, p)| *p)
                        .collect();
                    if !w.is_empty() && w.iter().sum::<f32>() / w.len() as f32 >= 0.5 {
                        gardees.insert((s, k));
                    }
                }
            }
            let (mut gardees_mesurables, mut gardees_gagnees) = (0, 0);
            let (mut mesurables, mut contre_i, mut contre_inv, mut les_deux) = (0, 0, 0, 0);
            for (s, stack) in stacks.iter().enumerate() {
                let masque = stack.brain_mask().unwrap().voxels();
                for k in (0..stack.dim().2).filter(|&k| poses.presente(s, k)) {
                    let m = *poses.poses().get(s, k);
                    let score = |t: &Matrix4<f64>| -> Option<f64> {
                        let ta = t * stack.affine();
                        let (mut a, mut b) = (Vec::new(), Vec::new());
                        for ((i, j), &dedans) in masque.index_axis(Axis(2), k).indexed_iter() {
                            if !dedans {
                                continue;
                            }
                            let x = (ta * Vector4::new(i as f64, j as f64, k as f64, 1.0)).xyz();
                            if let Some(v) = volume.sample(&x).filter(|&v| v != 0.0) {
                                a.push(f64::from(stack.data()[[i, j, k]]));
                                b.push(f64::from(v));
                            }
                        }
                        (a.len() >= 200).then(|| ncc(&a, &b))
                    };
                    let (Some(sm), Some(si), Some(sinv)) =
                        (score(&m), score(&Matrix4::identity()), score(&m.try_inverse().unwrap()))
                    else {
                        continue;
                    };
                    mesurables += 1;
                    contre_i += usize::from(sm > si);
                    contre_inv += usize::from(sm > sinv);
                    les_deux += usize::from(sm > si && sm > sinv);
                    if gardees.contains(&(s, k)) {
                        gardees_mesurables += 1;
                        gardees_gagnees += usize::from(sm > si && sm > sinv);
                    }
                }
            }
            let part = |n: usize| 100.0 * n as f64 / mesurables.max(1) as f64;
            println!(
                "{} {} : {mesurables} coupes ; M meilleure que l'identité {:.0} %, que M⁻¹ {:.0} %, que les deux {:.0} %",
                cas.sujet,
                cas.outil,
                part(contre_i),
                part(contre_inv),
                part(les_deux)
            );
            if cas.format == FormatPoses::Svrtk {
                println!(
                    "{} SVRTK, coupes gardées (poids ≥ 0,5, descriptif) : {gardees_mesurables} coupes, M meilleure que les deux {:.0} %",
                    cas.sujet,
                    100.0 * gardees_gagnees as f64 / gardees_mesurables.max(1) as f64
                );
            }
            if part(les_deux) < 90.0 {
                echecs.push(format!("{} {} : {:.0} %", cas.sujet, cas.outil, part(les_deux)));
            }
        }
        assert!(echecs.is_empty(), "{echecs:#?}");
    }
}
