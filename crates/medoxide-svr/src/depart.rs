//! **Départ des piles à grande rotation** (brique B2, variante `ncc-pile`) : quand le fœtus se tourne entre deux piles (60° et plus sur le dHCP fœtal), l'alignement par
//! intersections, qui cherche à ±12 mm autour de l'en-tête, ne peut pas retrouver la pile. Ce module mesure la rotation **pile contre pile**, sans reconstruction, sur
//! toutes les rotations possibles, et ne change le départ que si la mesure est nette. Sinon il rend l'identité : le résultat est alors celui de la chaîne sans cette étape.
//!
//! Étapes, déterministes (aucun tirage) :
//! 1. chaque pile masquée est lissée à [`SIGMA_GROSSIER_MM`] et à [`SIGMA_FIN_MM`] ; son repère est centré au barycentre de son masque ;
//! 2. pour chaque paire, la NCC symétrique est évaluée sur [`N_ROTATIONS`] rotations bien réparties (spirales de super-Fibonacci, Alexa 2022), barycentres superposés ;
//!    les meilleures, assez différentes entre elles, sont affinées en 6 paramètres (recherche par axes) sur les images lisses, puis sur les images fines ;
//! 3. les piles sont réunies en **groupes rigides** : à chaque tour, les deux groupes dont la position relative est la plus nette fusionnent. Nette : sa NCC, moyenne sur toutes
//!    les paires de piles entre les deux groupes, dépasse d'au moins [`MARGE_AUTRE_NCC`] celle de toute solution à plus de [`AUTRE_SOLUTION_DEG`], en-tête compris ;
//! 4. chaque groupe garde la position de sa première pile. Ses autres piles prennent leur pose mesurée, toutes ensemble, si l'une d'elles a un mouvement hors de la portée de
//!    l'alignement par intersections ([`ROTATION_MIN_DEG`] ou [`TRANSLATION_MIN_MM`]) ; sinon aucune ne bouge ;
//! 5. un groupe resté à part de celui de la première pile garde donc la rotation de l'en-tête, et il est signalé. S'il en est à plus de [`TRANSLATION_MIN_MM`], il est ramené dessus
//!    sans tourner : à cette distance l'en-tête est faux, et aucune recherche locale ne le rattraperait. Les groupes voisins les uns des autres (même seuil, de proche en proche)
//!    sont ramenés **ensemble**, du même déplacement, celui des barycentres des masques : la translation qui maximise la NCC ne vaut rien quand la rotation est fausse.
//!
//! Une pile n'est ainsi jamais séparée de celles avec lesquelles elle s'accorde, nettement ou par l'en-tête (défauts constatés au contrôle d'E117, où une pile partait seule).

use nalgebra::{Matrix3, Matrix4, Quaternion, Rotation3, UnitQuaternion, Vector3};
use ndarray::Array3;
use rayon::prelude::*;

use crate::recon::SlicePoses;
use crate::{Stack, SvrError};

/// Lissage (écart type, mm) des images de la recherche sur toutes les rotations.
const SIGMA_GROSSIER_MM: f64 = 4.0;
/// Lissage (écart type, mm) des images de l'affinage et de la comparaison des solutions.
const SIGMA_FIN_MM: f64 = 1.5;
/// Nombre de rotations essayées par paire de piles (écart moyen d'environ 15° entre voisines).
const N_ROTATIONS: usize = 4000;
/// Rotations gardées après la recherche grossière.
const N_GROSSIER: usize = 32;
/// Affinées ensuite sur les images fines : les meilleures, puis les meilleures rotations de la grille à plus de [`AUTRE_SOLUTION_DEG`] de la solution et entre elles. Ces dernières
/// partent de la grille : sur les images lisses, tous les départs peuvent finir au même maximum, et les solutions concurrentes passent inaperçues (constaté au contrôle d'E117).
const N_FIN: usize = 8;
const N_ELOIGNEES: usize = 8;
/// Pixels de masque utilisés par direction : recherche, puis affinage.
const POINTS_GROSSIER: usize = 1000;
const POINTS_FIN: usize = 4000;
/// Solutions affinées par relation entre deux groupes : autant de meilleures, et autant d'éloignées de la meilleure.
const N_RELATION: usize = 4;
/// Rayon (mm) qui convertit une rotation en déplacement : ordre de grandeur du rayon du cerveau fœtal.
const RAYON_MM: f64 = 35.0;
/// Rotation (degrés) et translation (mm) à partir desquelles l'alignement par intersections (±12 mm, par axe) ne suffit plus. Sur les six sujets de développement, la mesure donne jusqu'à
/// 21° et 8 mm, que s2s et s2v rattrapent seuls (à 1° près l'un de l'autre) : le départ ne doit pas y changer. Sur le dHCP, s2s a laissé une pile à 68° de sa place.
pub const ROTATION_MIN_DEG: f64 = 25.0;
pub const TRANSLATION_MIN_MM: f64 = 15.0;
/// Gain de NCC exigé, pour ramener des groupes sur celui de la première pile sans les tourner, sur leur position d'origine.
pub const MARGE_NCC: f64 = 0.05;
/// Gain de NCC exigé sur toute autre solution pour réunir deux groupes.
pub const MARGE_AUTRE_NCC: f64 = 0.10;
/// Écart angulaire (degrés) à partir duquel une solution est une autre solution.
pub const AUTRE_SOLUTION_DEG: f64 = 30.0;

/// Décision prise pour une pile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// Première pile de son groupe, ou groupe sans grand mouvement : départ inchangé.
    Inchangee,
    /// Son groupe a un grand mouvement : elle part de la pose mesurée.
    Deplacee,
    /// Son groupe n'a pas pu être orienté par rapport à la première pile, mais il en était loin : il est ramené dessus en bloc, à la rotation de l'en-tête de sa première pile. À signaler.
    Recentree,
    /// Son groupe n'a pas pu être orienté par rapport à la première pile, et la mesure y voit un grand mouvement : il garde la position de sa première pile. À signaler.
    Ambigue,
}

/// Mesure d'une pile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DepartPile {
    /// Première pile du groupe (0 : celui de la première pile).
    pub groupe: usize,
    /// Rotation (degrés) de la solution, par rapport à la première pile et à l'en-tête.
    pub rotation_deg: f64,
    /// Déplacement (mm) du barycentre du masque.
    pub translation_mm: f64,
    /// NCC moyenne entre le groupe de la pile et celui auquel il a été réuni (ou celui de la première pile, s'il est resté à part) : à la solution, à l'orientation de l'en-tête
    /// (translation libre), et à la meilleure autre solution (−1 s'il n'y en a pas).
    pub ncc: f64,
    pub ncc_en_tete: f64,
    pub ncc_autre: f64,
    /// Ce qui en est fait.
    pub decision: Decision,
    /// Rotation (degrés) et déplacement (mm) du barycentre du masque réellement appliqués : nuls pour une pile inchangée. `Recentree` et `Ambigue` ne
    /// portent que sur la place du groupe : une pile d'un tel groupe peut être tournée pour s'accorder avec la première pile de celui-ci.
    pub rotation_appliquee_deg: f64,
    pub translation_appliquee_mm: f64,
}

/// Poses de départ et mesure de chaque pile.
#[derive(Debug, Clone)]
pub struct Depart {
    /// Identité pour les piles inchangées ; sinon le même mouvement monde pour toutes les coupes de la pile.
    pub poses: SlicePoses,
    pub piles: Vec<DepartPile>,
}

/// Une image lissée, prête à être interpolée en coordonnées monde.
struct Image {
    voxels: Array3<f32>,
}

/// Une pile prête pour la mesure.
struct Pile {
    centre: Vector3<f64>,
    inverse: Matrix4<f64>,
    /// Images lisses, puis fines.
    images: [Image; 2],
    /// Points de mesure relatifs au centre et leurs valeurs, pour chaque image.
    points: [Vec<(Vector3<f64>, f64)>; 2],
}

/// Pose d'une pile dans le repère commun : `y = rotation · (x − centre) + translation`, `translation` dans un repère centré sur la première pile.
#[derive(Debug, Clone, Copy)]
struct Pose {
    rotation: Rotation3<f64>,
    translation: Vector3<f64>,
}

impl Pose {
    const fn identite() -> Pose {
        Pose {
            rotation: Rotation3::from_matrix_unchecked(Matrix3::new(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)),
            translation: Vector3::new(0.0, 0.0, 0.0),
        }
    }

    /// `self` après `autre`.
    fn apres(&self, autre: &Pose) -> Pose {
        Pose {
            rotation: self.rotation * autre.rotation,
            translation: self.rotation * autre.translation + self.translation,
        }
    }

    fn inverse(&self) -> Pose {
        let r = self.rotation.inverse();
        Pose {
            rotation: r,
            translation: -(r * self.translation),
        }
    }

    fn angle_deg(&self, autre: &Pose) -> f64 {
        // trace bornée : l'arrondi peut donner un cosinus un peu au-dessus de 1, et `Rotation3::angle` rend alors NaN
        let trace = (self.rotation.inverse() * autre.rotation).matrix().trace();
        ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos().to_degrees()
    }
}

/// Lissage gaussien séparable (écart type en mm), bords à zéro.
fn lisser(image: &Array3<f32>, pas: [f64; 3], sigma_mm: f64) -> Array3<f32> {
    let mut courant = image.clone();
    for axe in 0..3 {
        let sigma = sigma_mm / pas[axe];
        let rayon = (3.0 * sigma).ceil() as isize;
        if rayon == 0 {
            continue;
        }
        let noyau: Vec<f32> = (-rayon..=rayon)
            .map(|d| (-0.5 * (d as f64 / sigma).powi(2)).exp() as f32)
            .collect();
        let somme: f32 = noyau.iter().sum();
        let mut suivant = courant.clone();
        for (entree, mut sortie) in courant
            .lanes(ndarray::Axis(axe))
            .into_iter()
            .zip(suivant.lanes_mut(ndarray::Axis(axe)))
        {
            let n = entree.len() as isize;
            for i in 0..n {
                let mut v = 0.0;
                for (d, w) in (-rayon..=rayon).zip(&noyau) {
                    if (0..n).contains(&(i + d)) {
                        v += w * entree[(i + d) as usize];
                    }
                }
                sortie[i as usize] = v / somme;
            }
        }
        courant = suivant;
    }
    courant
}

impl Image {
    /// Interpolation trilinéaire aux coordonnées voxel ; 0 hors de l'image.
    fn valeur(&self, p: &Vector3<f64>) -> f64 {
        let (nx, ny, nz) = self.voxels.dim();
        let b = p.map(f64::floor);
        if b.x < 0.0
            || b.y < 0.0
            || b.z < 0.0
            || b.x + 1.0 >= nx as f64
            || b.y + 1.0 >= ny as f64
            || b.z + 1.0 >= nz as f64
        {
            return 0.0;
        }
        let f = p - b;
        let (i, j, k) = (b.x as usize, b.y as usize, b.z as usize);
        let v = |a: usize, b: usize, c: usize| f64::from(self.voxels[[i + a, j + b, k + c]]);
        let x = |b: usize, c: usize| v(0, b, c) * (1.0 - f.x) + v(1, b, c) * f.x;
        let y = |c: usize| x(0, c) * (1.0 - f.y) + x(1, c) * f.y;
        y(0) * (1.0 - f.z) + y(1) * f.z
    }
}

impl Pile {
    fn new(stack: &Stack) -> Result<Pile, SvrError> {
        let masque = stack
            .brain_mask()
            .ok_or_else(|| SvrError::NoMask(stack.path().to_path_buf()))?
            .voxels();
        let masquee = Array3::from_shape_fn(masque.dim(), |i| if masque[i] { stack.data()[i] } else { 0.0 });
        let monde = |i: usize, j: usize, k: usize| {
            (stack.affine() * nalgebra::Vector4::new(i as f64, j as f64, k as f64, 1.0)).xyz()
        };
        let dedans: Vec<(usize, usize, usize)> = masque.indexed_iter().filter(|(_, &m)| m).map(|(i, _)| i).collect();
        if dedans.is_empty() {
            return Err(SvrError::NoMask(stack.path().to_path_buf()));
        }
        let centre = dedans.iter().map(|&(i, j, k)| monde(i, j, k)).sum::<Vector3<f64>>() / dedans.len() as f64;
        let images = [SIGMA_GROSSIER_MM, SIGMA_FIN_MM].map(|s| Image {
            voxels: lisser(&masquee, stack.spacing(), s),
        });
        let points = [(0, POINTS_GROSSIER), (1, POINTS_FIN)].map(|(niveau, n)| {
            let n = n.min(dedans.len());
            (0..n)
                .map(|p| {
                    let (i, j, k) = dedans[p * dedans.len() / n];
                    (monde(i, j, k) - centre, f64::from(images[niveau].voxels[[i, j, k]]))
                })
                .collect()
        });
        Ok(Pile {
            centre,
            inverse: stack
                .affine()
                .try_inverse()
                .expect("l'affine d'un stack est inversible"),
            images,
            points,
        })
    }
}

/// NCC des valeurs de `a` contre l'image de `b`, `a` placée dans `b` par `pose` (repères centrés).
fn ncc_dirigee(a: &Pile, b: &Pile, pose: &Pose, niveau: usize) -> f64 {
    let m = b.inverse.fixed_view::<3, 3>(0, 0) * pose.rotation.matrix();
    let o = (b.inverse * (b.centre + pose.translation).push(1.0)).xyz();
    let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (p, x) in &a.points[niveau] {
        let y = b.images[niveau].valeur(&(m * p + o));
        sx += x;
        sy += y;
        sxx += x * x;
        syy += y * y;
        sxy += x * y;
    }
    let n = a.points[niveau].len() as f64;
    let (vx, vy) = (sxx - sx * sx / n, syy - sy * sy / n);
    if !(vx > 0.0 && vy > 0.0) {
        return 0.0;
    }
    (sxy - sx * sy / n) / (vx * vy).sqrt()
}

/// NCC symétrique d'une paire : moyenne des deux sens.
fn ncc(a: &Pile, b: &Pile, pose: &Pose, niveau: usize) -> f64 {
    0.5 * (ncc_dirigee(a, b, pose, niveau) + ncc_dirigee(b, a, &pose.inverse(), niveau))
}

/// `n` rotations réparties sur toutes les orientations : spirales de super-Fibonacci (Alexa, CVPR 2022).
fn rotations(n: usize) -> Vec<Rotation3<f64>> {
    const PSI: f64 = 1.533_751_168_755_204_3;
    let tau = 2.0 * std::f64::consts::PI;
    (0..n)
        .map(|i| {
            let s = i as f64 + 0.5;
            let (r, grand_r) = ((s / n as f64).sqrt(), (1.0 - s / n as f64).sqrt());
            let (alpha, beta) = (tau * s / 2f64.sqrt(), tau * s / PSI);
            let q = Quaternion::new(
                grand_r * beta.cos(),
                r * alpha.sin(),
                r * alpha.cos(),
                grand_r * beta.sin(),
            );
            UnitQuaternion::from_quaternion(q).to_rotation_matrix()
        })
        .collect()
}

/// Montée par axes : déplace la pose le long de chacun des 6 paramètres (rotations en mm au rayon [`RAYON_MM`]) tant que `score` augmente, puis divise le pas par 2, jusqu'à `pas_final`.
fn affiner(score: &dyn Fn(&Pose) -> f64, depart: Pose, pas_initial: f64, pas_final: f64, tourner: bool) -> (f64, Pose) {
    let (mut pose, mut valeur) = (depart, score(&depart));
    let mut pas = pas_initial;
    while pas >= pas_final {
        // borne : au plus 20 tours par pas, pour qu'un plateau bruité ne boucle pas
        for _ in 0..20 {
            let avant = valeur;
            for axe in if tourner { 0..6 } else { 3..6 } {
                for signe in [1.0, -1.0] {
                    let mut essai = pose;
                    if axe < 3 {
                        let mut v = Vector3::zeros();
                        v[axe] = signe * pas / RAYON_MM;
                        essai.rotation = Rotation3::new(v) * pose.rotation;
                    } else {
                        essai.translation[axe - 3] += signe * pas;
                    }
                    let s = score(&essai);
                    if s > valeur {
                        (pose, valeur) = (essai, s);
                        break;
                    }
                }
            }
            if valeur <= avant {
                break;
            }
        }
        pas /= 2.0;
    }
    (valeur, pose)
}

/// Garde les meilleures poses, deux à deux distantes d'au moins `ecart_deg`.
fn distinctes(mut candidats: Vec<(f64, Pose)>, garde: usize, ecart_deg: f64) -> Vec<(f64, Pose)> {
    candidats.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut gardes: Vec<(f64, Pose)> = Vec::new();
    for c in candidats {
        if gardes.len() == garde {
            break;
        }
        if gardes.iter().all(|g| g.1.angle_deg(&c.1) > ecart_deg) {
            gardes.push(c);
        }
    }
    gardes
}

/// Poses candidates de `a` dans `b`, de la meilleure NCC à la moins bonne.
fn candidats(a: &Pile, b: &Pile, grille: &[Rotation3<f64>]) -> Vec<Pose> {
    let mut essais: Vec<(f64, Pose)> = grille
        .par_iter()
        .map(|&rotation| {
            let pose = Pose {
                rotation,
                translation: Vector3::zeros(),
            };
            (ncc(a, b, &pose, 0), pose)
        })
        .collect();
    let mut departs = distinctes(essais.clone(), N_GROSSIER, 10.0);
    // l'en-tête est toujours essayé : barycentres superposés, et position d'origine
    for translation in [Vector3::zeros(), a.centre - b.centre] {
        departs.push((
            0.0,
            Pose {
                translation,
                ..Pose::identite()
            },
        ));
    }
    let lisses: Vec<(f64, Pose)> = departs
        .par_iter()
        .map(|(_, p)| affiner(&|q| ncc(a, b, q, 0), *p, 8.0, 1.0, true))
        .collect();
    let fines = |departs: Vec<(f64, Pose)>| -> Vec<(f64, Pose)> {
        departs
            .par_iter()
            .map(|(_, p)| affiner(&|q| ncc(a, b, q, 1), *p, 4.0, 0.5, true))
            .collect()
    };
    let mut solutions = distinctes(fines(distinctes(lisses, N_FIN, 5.0)), N_FIN, 5.0);
    let meilleure = solutions[0].1;
    essais.retain(|c| c.1.angle_deg(&meilleure) > AUTRE_SOLUTION_DEG);
    // un départ éloigné que l'affinage ramène près de la solution reste candidat tel quel : sa NCC borne par le bas celle des solutions éloignées
    let eloignes = distinctes(essais, N_ELOIGNEES, AUTRE_SOLUTION_DEG);
    for (depart, fin) in eloignes.iter().zip(fines(eloignes.clone())) {
        if fin.1.angle_deg(&meilleure) > AUTRE_SOLUTION_DEG {
            solutions.push(fin);
        } else {
            solutions.push((ncc(a, b, &depart.1, 1), depart.1));
        }
    }
    distinctes(solutions, N_FIN + N_ELOIGNEES, 5.0)
        .into_iter()
        .map(|c| c.1)
        .collect()
}

/// Piles tenues pour solidaires. `poses[i]` place la pile `membres[i]` dans le repère centré de la première, qui a l'identité.
#[derive(Clone)]
struct Groupe {
    membres: Vec<usize>,
    poses: Vec<Pose>,
}

/// Position d'un groupe par rapport à un autre.
struct Relation {
    /// Meilleure solution et sa NCC ; NCC de la meilleure autre solution (−1 s'il n'y en a pas).
    pose: Pose,
    ncc: f64,
    ncc_autre: f64,
    /// NCC à l'orientation de l'en-tête et à la meilleure translation.
    ncc_en_tete: f64,
}

impl DepartPile {
    fn noter(&mut self, r: &Relation) {
        (self.ncc, self.ncc_en_tete, self.ncc_autre) = (r.ncc, r.ncc_en_tete, r.ncc_autre);
    }
}

impl Relation {
    fn avance(&self) -> f64 {
        self.ncc - self.ncc_autre
    }
}

/// NCC moyenne, sur toutes les paires de piles entre `a` et `b`, quand `pose` place `a` dans `b`.
fn accord(piles: &[Pile], a: &Groupe, b: &Groupe, pose: &Pose) -> f64 {
    let mut somme = 0.0;
    for (&i, p) in a.membres.iter().zip(&a.poses) {
        for (&j, q) in b.membres.iter().zip(&b.poses) {
            somme += ncc(&piles[i], &piles[j], &q.inverse().apres(pose).apres(p), 1);
        }
    }
    somme / (a.membres.len() * b.membres.len()) as f64
}

/// Position de l'en-tête de la pile `a` dans le repère centré de la pile `b`.
fn en_tete(piles: &[Pile], a: usize, b: usize) -> Pose {
    Pose {
        translation: piles[a].centre - piles[b].centre,
        ..Pose::identite()
    }
}

/// Mesure la position de `a` dans `b`, à partir des candidats de toutes les paires de piles entre eux.
fn relier(piles: &[Pile], paires: &[Vec<Vec<Pose>>], a: &Groupe, b: &Groupe) -> Relation {
    let score = |p: &Pose| accord(piles, a, b, p);
    let origine = en_tete(piles, a.membres[0], b.membres[0]);
    let (ncc_en_tete, pose_en_tete) = [Pose::identite(), origine]
        .into_iter()
        .map(|p| affiner(&score, p, 8.0, 1.0, false))
        .fold((f64::NEG_INFINITY, origine), |m, c| if c.0 > m.0 { c } else { m });

    let mut essais = vec![(ncc_en_tete, pose_en_tete)];
    for (&i, p) in a.membres.iter().zip(&a.poses) {
        for (&j, q) in b.membres.iter().zip(&b.poses) {
            essais.extend(paires[i][j].iter().map(|c| {
                let pose = q.apres(c).apres(&p.inverse());
                (score(&pose), pose)
            }));
        }
    }
    let affinees = |essais: Vec<(f64, Pose)>| -> Vec<(f64, Pose)> {
        distinctes(essais, N_RELATION, 5.0)
            .iter()
            .map(|(_, p)| affiner(&score, *p, 2.0, 0.5, true))
            .collect()
    };
    // les meilleures, puis les meilleures des solutions éloignées : sans elles, l'avance serait surestimée
    let toutes = essais.clone();
    let mut solutions = affinees(essais.clone());
    let meilleure = |s: &[(f64, Pose)]| s.iter().fold(s[0], |m, c| if c.0 > m.0 { *c } else { m });
    let premiere = meilleure(&solutions).1;
    essais.retain(|c| c.1.angle_deg(&premiere) > AUTRE_SOLUTION_DEG);
    solutions.extend(affinees(essais));
    let (ncc, pose) = meilleure(&solutions);
    // en-tête et candidats non affinés compris : l'affinage peut ramener une solution éloignée près de la meilleure, et ferait croire qu'il n'y en a pas
    let ncc_autre = solutions
        .iter()
        .chain(&toutes)
        .filter(|c| c.1.angle_deg(&pose) > AUTRE_SOLUTION_DEG)
        .map(|c| c.0)
        .fold(-1.0, f64::max);
    Relation {
        pose,
        ncc,
        ncc_autre,
        ncc_en_tete,
    }
}

/// Barycentre moyen des masques de quelques piles.
fn centre(places: &[Pose], membres: &[usize]) -> Vector3<f64> {
    membres.iter().map(|&s| places[s].translation).sum::<Vector3<f64>>() / membres.len() as f64
}

/// Groupes voisins de proche en proche : deux piles à moins de [`TRANSLATION_MIN_MM`] l'une de l'autre mettent leurs groupes dans le même bloc. Indices croissants ; le premier bloc
/// contient le groupe de la première pile.
fn blocs(groupes: &[Groupe], places: &[Pose]) -> Vec<Vec<usize>> {
    let voisins = |a: &Groupe, b: &Groupe| {
        a.membres.iter().any(|&i| {
            b.membres
                .iter()
                .any(|&j| (places[i].translation - places[j].translation).norm() <= TRANSLATION_MIN_MM)
        })
    };
    let mut blocs: Vec<Vec<usize>> = Vec::new();
    for g in 0..groupes.len() {
        let (proches, mut autres): (Vec<_>, Vec<_>) = blocs
            .into_iter()
            .partition(|b: &Vec<usize>| b.iter().any(|&h| voisins(&groupes[g], &groupes[h])));
        let mut bloc: Vec<usize> = proches.into_iter().flatten().chain([g]).collect();
        bloc.sort_unstable();
        autres.push(bloc);
        autres.sort_unstable();
        blocs = autres;
    }
    blocs
}

/// **Mesure le départ de chaque pile** (voir la description du module). La première pile donne le repère : elle garde sa position.
///
/// # Erreurs
/// [`SvrError::NoMask`] si un stack n'a pas de masque ; [`SvrError::NotEnoughStacks`] s'il y en a moins de deux.
pub fn aligner_piles(stacks: &[Stack]) -> Result<Depart, SvrError> {
    let n = stacks.len();
    if n < 2 {
        return Err(SvrError::NotEnoughStacks);
    }
    let piles = stacks.iter().map(Pile::new).collect::<Result<Vec<_>, _>>()?;
    let grille = rotations(N_ROTATIONS);
    // paires[a][b] : poses candidates de a dans b
    let mut paires = vec![vec![Vec::new(); n]; n];
    for a in 0..n {
        for b in a + 1..n {
            let c = candidats(&piles[a], &piles[b], &grille);
            paires[b][a] = c.iter().map(Pose::inverse).collect();
            paires[a][b] = c;
        }
    }

    // réunion des groupes, de la position relative la plus nette à la moins nette ; le premier groupe d'une paire a toujours la pile de plus petit indice
    let mut groupes: Vec<Groupe> = (0..n)
        .map(|s| Groupe {
            membres: vec![s],
            poses: vec![Pose::identite()],
        })
        .collect();
    let mut mesures = vec![
        DepartPile {
            groupe: 0,
            rotation_deg: 0.0,
            translation_mm: 0.0,
            ncc: f64::NAN,
            ncc_en_tete: f64::NAN,
            ncc_autre: f64::NAN,
            decision: Decision::Inchangee,
            rotation_appliquee_deg: 0.0,
            translation_appliquee_mm: 0.0,
        };
        n
    ];
    // à la sortie : position de chaque groupe resté à part par rapport à celui de la première pile
    let a_part: Vec<Relation> = loop {
        if groupes.len() == 1 {
            break Vec::new();
        }
        let couples: Vec<(usize, usize)> = (0..groupes.len())
            .flat_map(|b| (b + 1..groupes.len()).map(move |a| (a, b)))
            .collect();
        let relations: Vec<Relation> = couples
            .par_iter()
            .map(|&(a, b)| relier(&piles, &paires, &groupes[a], &groupes[b]))
            .collect();
        let (mut choix, mut avance) = (0, f64::NEG_INFINITY);
        for (k, r) in relations.iter().enumerate() {
            if r.avance() > avance {
                (choix, avance) = (k, r.avance());
            }
        }
        if avance < MARGE_AUTRE_NCC {
            break relations.into_iter().take(groupes.len() - 1).collect();
        }
        let ((a, b), r) = (couples[choix], &relations[choix]);
        let ajoute = groupes.remove(a);
        for &s in ajoute.membres.iter().chain(&groupes[b].membres) {
            if mesures[s].ncc.is_nan() {
                mesures[s].noter(r);
            }
        }
        for (s, p) in ajoute.membres.into_iter().zip(ajoute.poses) {
            groupes[b].membres.push(s);
            groupes[b].poses.push(r.pose.apres(&p));
        }
    };
    if mesures[0].ncc.is_nan() {
        mesures[0].noter(&a_part[0]);
    }

    let hors_portee = |pose: &Pose, origine: &Pose| {
        pose.angle_deg(&Pose::identite()) > ROTATION_MIN_DEG
            || (pose.translation - origine.translation).norm() > TRANSLATION_MIN_MM
    };
    // étape 4 : pose de chaque pile, translation = position du barycentre de son masque
    let mut places: Vec<Pose> = piles
        .iter()
        .map(|p| Pose {
            translation: p.centre,
            ..Pose::identite()
        })
        .collect();
    let mut bouge = vec![false; n];
    for groupe in &groupes {
        let ancre = groupe.membres[0];
        let membres = || groupe.membres.iter().zip(&groupe.poses);
        if membres().any(|(&s, p)| hors_portee(p, &en_tete(&piles, s, ancre))) {
            for (&s, p) in membres().skip(1) {
                bouge[s] = true;
                places[s] = Pose {
                    rotation: p.rotation,
                    translation: piles[ancre].centre + p.translation,
                };
            }
        }
    }
    // étape 5 : retour commun des groupes restés loin du premier
    let mut retours = vec![None; groupes.len()];
    for bloc in blocs(&groupes, &places).iter().filter(|b| b[0] != 0) {
        let membres: Vec<usize> = bloc.iter().flat_map(|&g| groupes[g].membres.clone()).collect();
        let retour = centre(&places, &groupes[0].membres) - centre(&places, &membres);
        let accord = |t: Vector3<f64>| {
            let mut somme = 0.0;
            for &a in &membres {
                for &b in &groupes[0].membres {
                    let place = Pose {
                        translation: places[a].translation + t,
                        ..places[a]
                    };
                    somme += ncc(&piles[a], &piles[b], &places[b].inverse().apres(&place), 1);
                }
            }
            somme / (membres.len() * groupes[0].membres.len()) as f64
        };
        if retour.norm() > TRANSLATION_MIN_MM && accord(retour) >= accord(Vector3::zeros()) + MARGE_NCC {
            for &g in bloc {
                retours[g] = Some(retour);
            }
        }
    }

    let mut depart = SlicePoses::identity(stacks);
    for (g, groupe) in groupes.iter().enumerate() {
        let relation = g.checked_sub(1).map(|k| &a_part[k]);
        let ancre = groupe.membres[0];
        let incertain = relation.is_some_and(|r| hors_portee(&r.pose, &en_tete(&piles, ancre, 0)));
        for (&s, p) in groupe.membres.iter().zip(&groupe.poses) {
            let mesure = &mut mesures[s];
            let pose = relation.map_or(*p, |r| r.pose.apres(p));
            if let Some(r) = relation {
                mesure.noter(r);
            }
            mesure.groupe = ancre;
            mesure.rotation_deg = pose.angle_deg(&Pose::identite());
            mesure.translation_mm = (pose.translation - en_tete(&piles, s, 0).translation).norm();
            mesure.decision = match (retours[g], incertain, bouge[s]) {
                (Some(_), _, _) => Decision::Recentree,
                (None, true, _) => Decision::Ambigue,
                (None, false, true) => Decision::Deplacee,
                (None, false, false) => Decision::Inchangee,
            };
            if !bouge[s] && retours[g].is_none() {
                continue;
            }
            // dans le repère monde : y = R (x − c_s) + place, puis le retour du bloc
            let retour = retours[g].unwrap_or_else(Vector3::zeros);
            let r = places[s].rotation.matrix();
            let mut m = Matrix4::identity();
            let mut t = retour;
            if bouge[s] {
                m.fixed_view_mut::<3, 3>(0, 0).copy_from(r);
                t += places[s].translation - r * piles[s].centre;
                mesure.rotation_appliquee_deg = places[s].angle_deg(&Pose::identite());
            }
            mesure.translation_appliquee_mm = (places[s].translation + retour - piles[s].centre).norm();
            m.fixed_view_mut::<3, 1>(0, 3).copy_from(&t);
            for k in 0..stacks[s].dim().2 {
                depart.set(s, k, m);
            }
        }
    }
    Ok(Depart {
        poses: depart,
        piles: mesures,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BrainMask;

    /// Suite pseudo-aléatoire dans [−1 ; 1] (LCG 64 bits), pour des essais reproductibles.
    struct Alea(u64);
    impl Alea {
        fn tire(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }
        fn vecteur(&mut self, a: f64) -> Vector3<f64> {
            Vector3::new(self.tire(), self.tire(), self.tire()) * a
        }
    }

    /// Demi-axes (mm) de la tête fabriquée : celle d'un fœtus d'environ 30 semaines.
    const TETE: Vector3<f64> = Vector3::new(36.0, 45.0, 32.0);

    /// Tête fabriquée : un ellipsoïde clair, moins 60 taches de 4 à 10 mm, sans symétrie. Trois piles orthogonales (pixels de 2,2 mm, coupes tous les 4 mm), la tête étant
    /// placée par `tetes[s]` pendant la pile `s`, avec un bruit gaussien d'écart type `bruit` (le signal en a un d'environ 0,15).
    fn piles_fabriquees(tetes: &[Matrix4<f64>], bruit: f64, graine: u64) -> Vec<Stack> {
        piles_au_pas(tetes, bruit, graine, (56, 56, 32), [2.2, 2.2, 4.0])
    }

    fn piles_au_pas(
        tetes: &[Matrix4<f64>],
        bruit: f64,
        graine: u64,
        (nx, ny, nz): (usize, usize, usize),
        pas: [f64; 3],
    ) -> Vec<Stack> {
        let mut alea = Alea(graine);
        let taches: Vec<(Vector3<f64>, f64, f64)> = (0..60)
            .map(|_| {
                (
                    alea.vecteur(1.0).component_mul(&TETE),
                    7.0 + 3.0 * alea.tire(),
                    0.5 * alea.tire(),
                )
            })
            .collect();
        let q = std::f64::consts::FRAC_PI_2;
        let normales = [(0.0, 0.0), (q, 0.0), (0.0, q)];
        tetes
            .iter()
            .enumerate()
            .map(|(s, tete)| {
                let r = Rotation3::from_euler_angles(normales[s % 3].0, normales[s % 3].1, 0.05 * s as f64);
                let l = r.matrix() * Matrix3::from_diagonal(&Vector3::from(pas));
                let mut affine = Matrix4::identity();
                affine.fixed_view_mut::<3, 3>(0, 0).copy_from(&l);
                let milieu = l * Vector3::new(nx as f64 - 1.0, ny as f64 - 1.0, nz as f64 - 1.0) / 2.0;
                affine
                    .fixed_view_mut::<3, 1>(0, 3)
                    .copy_from(&(Vector3::new(10.0, -20.0, 5.0) - milieu));
                let vers_tete = tete.try_inverse().unwrap() * affine;
                let mut masque = Array3::from_elem((nx, ny, nz), false);
                let data = Array3::from_shape_fn((nx, ny, nz), |(i, j, k)| {
                    let p = (vers_tete * nalgebra::Vector4::new(i as f64, j as f64, k as f64, 1.0)).xyz();
                    let dedans = p.component_div(&TETE).norm() < 1.0;
                    masque[[i, j, k]] = dedans;
                    let signal = if dedans {
                        1.0 + taches
                            .iter()
                            .map(|(c, sigma, a)| a * (-0.5 * (p - c).norm_squared() / (sigma * sigma)).exp())
                            .sum::<f64>()
                    } else {
                        0.2
                    };
                    let normal = (0..6).map(|_| alea.tire()).sum::<f64>() / 2f64.sqrt();
                    (signal + bruit * normal) as f32
                });
                Stack {
                    path: format!("pile_{s}.nii.gz").into(),
                    data,
                    affine,
                    spacing: pas,
                    mask: Some(BrainMask {
                        voxels: masque,
                        discarded: 0,
                        barycenter: Vector3::zeros(),
                    }),
                    slice_times: None,
                    slice_thickness: None,
                }
            })
            .collect()
    }

    /// Tête placée au centre des piles, tournée de `degres` autour de `axe`, décalée de `t`.
    fn tete(axe: Vector3<f64>, degres: f64, t: Vector3<f64>) -> Matrix4<f64> {
        let r = Rotation3::new(axe.normalize() * degres.to_radians());
        let mut m = r.to_homogeneous();
        m.fixed_view_mut::<3, 1>(0, 3)
            .copy_from(&(Vector3::new(10.0, -20.0, 5.0) + t));
        m
    }

    /// Écart (degrés, mm au centre de la tête) entre la pose de départ de la pile `s` et la vraie, dans le repère de la première pile.
    fn ecart(depart: &Depart, tetes: &[Matrix4<f64>], s: usize) -> (f64, f64) {
        let e = depart.poses.get(s, 0) * tetes[s] * tetes[0].try_inverse().unwrap();
        let r = Rotation3::from_matrix_unchecked(e.fixed_view::<3, 3>(0, 0).into_owned());
        let c = tetes[0].fixed_view::<3, 1>(0, 3).into_owned();
        (r.angle().to_degrees(), ((e * c.push(1.0)).xyz() - c).norm())
    }

    #[test]
    fn rotations_are_proper_and_cover_every_orientation() {
        let g = rotations(N_ROTATIONS);
        assert!(g.iter().all(|r| (r.matrix().determinant() - 1.0).abs() < 1e-9));
        let mut alea = Alea(3);
        for _ in 0..500 {
            let v = Quaternion::new(alea.tire(), alea.tire(), alea.tire(), alea.tire());
            let r = UnitQuaternion::from_quaternion(v).to_rotation_matrix();
            let proche = g
                .iter()
                .map(|x| x.angle_to(&r))
                .fold(f64::INFINITY, f64::min)
                .to_degrees();
            assert!(proche < 16.0, "orientation à {proche:.1}° de la grille");
        }
    }

    /// Les candidats d'une paire ne sont jamais tous autour du même maximum (sur ces piles, les images lisses n'en gardaient qu'un) : au moins un est à plus de 30° du meilleur.
    #[test]
    fn candidates_include_distant_solutions() {
        let tetes = [0.0, 70.0].map(|d| tete(Vector3::new(1.0, 0.5, 0.2), d, Vector3::zeros()));
        let piles: Vec<Pile> = piles_fabriquees(&tetes, 0.25, 61)
            .iter()
            .map(|s| Pile::new(s).unwrap())
            .collect();
        let c = candidats(&piles[1], &piles[0], &rotations(N_ROTATIONS));
        let loin = c.iter().filter(|p| p.angle_deg(&c[0]) > AUTRE_SOLUTION_DEG).count();
        assert!(loin >= 1, "{loin} sur {}", c.len());
    }

    /// Critères fixés avant l'essai : sur dix tirages (rotations de 40 à 180° d'axe quelconque, décalages jusqu'à ±12 mm, bruit fort), toute pile tournée est déplacée, à
    /// moins de 5° et 3 mm de la vérité.
    #[test]
    fn a_large_rotation_between_stacks_is_recovered() {
        let mut pire = (0.0_f64, 0.0_f64);
        for graine in 0..10u64 {
            let mut alea = Alea(100 + graine);
            let tetes: Vec<Matrix4<f64>> = (0..3)
                .map(|s| {
                    let degres = if s == 0 { 0.0 } else { 110.0 + 70.0 * alea.tire() };
                    tete(alea.vecteur(1.0), degres, alea.vecteur(12.0))
                })
                .collect();
            let depart = aligner_piles(&piles_fabriquees(&tetes, 0.25, graine)).unwrap();
            for s in 1..3 {
                let (deg, mm) = ecart(&depart, &tetes, s);
                assert_eq!(
                    depart.piles[s].decision,
                    Decision::Deplacee,
                    "graine {graine}, pile {s} : {:?}",
                    depart.piles[s]
                );
                assert!(
                    deg < 5.0 && mm < 3.0,
                    "graine {graine}, pile {s} : {deg:.1}°, {mm:.1} mm, {:?}",
                    depart.piles[s]
                );
                pire = (pire.0.max(deg), pire.1.max(mm));
            }
        }
        println!("pire écart : {:.2}° et {:.2} mm", pire.0, pire.1);
    }

    /// Le cas du dHCP : la PREMIÈRE pile est tournée de 65° par rapport aux deux autres, qui s'accordent. Les deux autres viennent dans son repère, avec le même mouvement.
    #[test]
    fn an_outlying_first_stack_moves_the_others() {
        let axe = Vector3::new(1.0, 0.4, -0.3);
        let tetes = [
            tete(axe, 65.0, Vector3::zeros()),
            tete(axe, 0.0, Vector3::new(6.0, 0.0, 3.0)),
            tete(axe, 4.0, Vector3::new(0.0, 5.0, 0.0)),
        ];
        let depart = aligner_piles(&piles_fabriquees(&tetes, 0.25, 7)).unwrap();
        assert_eq!(*depart.poses.get(0, 0), Matrix4::identity());
        for s in 1..3 {
            let (deg, mm) = ecart(&depart, &tetes, s);
            assert!(
                deg < 5.0 && mm < 3.0,
                "pile {s} : {deg:.1}°, {mm:.1} mm, {:?}",
                depart.piles[s]
            );
            assert!((0..32).all(|k| depart.poses.get(s, k) == depart.poses.get(s, 0)));
        }
    }

    /// Un petit mouvement reste à l'alignement par intersections : le départ est exactement l'identité, donc le résultat de la chaîne ne change pas.
    #[test]
    fn small_motions_leave_the_start_untouched() {
        let tetes = [
            tete(Vector3::x(), 0.0, Vector3::zeros()),
            tete(Vector3::new(1.0, 1.0, 0.0), 6.0, Vector3::new(4.0, 0.0, -3.0)),
            tete(Vector3::new(0.0, 1.0, 1.0), -5.0, Vector3::new(0.0, -5.0, 2.0)),
        ];
        let stacks = piles_fabriquees(&tetes, 0.25, 5);
        let depart = aligner_piles(&stacks).unwrap();
        assert!(
            depart.piles.iter().all(|p| p.decision == Decision::Inchangee),
            "{:?}",
            depart.piles
        );
        assert_eq!(depart.poses, SlicePoses::identity(&stacks));
        assert!(depart.piles[0].rotation_deg < 1e-3, "{:?}", depart.piles[0]);
        assert!(
            (depart.piles[1].rotation_deg - 6.0).abs() < 2.0,
            "{:?}",
            depart.piles[1]
        );
    }

    /// Une rotation composée un grand nombre de fois s'écarte un peu de l'orthogonalité : l'angle avec elle-même reste 0, jamais NaN.
    #[test]
    fn the_angle_is_never_nan() {
        let mut alea = Alea(8);
        for _ in 0..200 {
            let mut p = Pose::identite();
            for _ in 0..300 {
                p.rotation = Rotation3::new(alea.vecteur(0.2)) * p.rotation;
            }
            assert!(p.angle_deg(&p) < 1e-3);
        }
    }

    /// Des mouvements moyens (20°), que l'alignement par intersections rattrape, ne changent rien seuls ; à côté d'une pile tournée de 40°, ils sont corrigés avec elle.
    #[test]
    fn a_moderate_motion_is_corrected_only_with_a_large_one() {
        let seance = |a: f64, b: f64, graine| {
            let tetes = [
                tete(Vector3::x(), 0.0, Vector3::zeros()),
                tete(Vector3::new(1.0, 0.5, 0.0), a, Vector3::zeros()),
                tete(Vector3::new(0.0, 1.0, 1.0), b, Vector3::zeros()),
            ];
            let stacks = piles_fabriquees(&tetes, 0.25, graine);
            (aligner_piles(&stacks).unwrap(), stacks, tetes)
        };
        let (depart, stacks, _) = seance(20.0, -18.0, 31);
        assert_eq!(depart.poses, SlicePoses::identity(&stacks), "{:?}", depart.piles);
        let (depart, _, tetes) = seance(20.0, -40.0, 32);
        for s in 1..3 {
            assert_eq!(depart.piles[s].decision, Decision::Deplacee, "{:?}", depart.piles[s]);
            assert!(ecart(&depart, &tetes, s).0 < 5.0);
        }
    }

    /// Remplace la tête d'une pile par du bruit sans structure, dans une boule de 32 mm.
    fn brouiller(stack: &mut Stack, tete: &Matrix4<f64>, graine: u64) {
        let mut alea = Alea(graine);
        let inverse = tete.try_inverse().unwrap() * stack.affine;
        let dedans = Array3::from_shape_fn(stack.data.dim(), |(i, j, k)| {
            (inverse * nalgebra::Vector4::new(i as f64, j as f64, k as f64, 1.0))
                .xyz()
                .norm()
                < 32.0
        });
        stack.data = stack.data.mapv(|_| (1.0 + 0.3 * alea.tire()) as f32);
        stack.mask.as_mut().unwrap().voxels = dedans;
    }

    /// Des piles sans structure (bruit seul dans une boule) ne donnent jamais de déplacement : la mesure est dite ambiguë ou petite, et le départ reste l'en-tête.
    #[test]
    fn stacks_without_structure_are_never_moved() {
        let tetes = [Matrix4::identity(); 3].map(|_: Matrix4<f64>| tete(Vector3::x(), 0.0, Vector3::zeros()));
        let mut stacks = piles_fabriquees(&tetes, 0.0, 1);
        for (s, stack) in stacks.iter_mut().enumerate() {
            brouiller(stack, &tetes[s], 50 + s as u64);
        }
        let depart = aligner_piles(&stacks).unwrap();
        assert_eq!(depart.poses, SlicePoses::identity(&stacks), "{:?}", depart.piles);
    }

    /// Le défaut du contrôle d'E117 : la première pile ne permet pas d'orienter les autres, qui s'accordent entre elles. Elles ne sont jamais séparées. Loin de la première
    /// (80 mm), elles y sont ramenées du même mouvement, sans tourner ; à sa place, elles ne bougent pas.
    #[test]
    fn stacks_that_agree_are_never_separated() {
        for (ecart_mm, attendu) in [(80.0, Decision::Recentree), (0.0, Decision::Inchangee)] {
            let axe = Vector3::new(1.0, -0.5, 0.3);
            let tetes = [
                tete(axe, 0.0, Vector3::zeros()),
                tete(axe, 0.0, Vector3::zeros()),
                tete(axe, 12.0, Vector3::new(3.0, 0.0, -2.0)),
            ];
            let mut stacks = piles_fabriquees(&tetes, 0.25, 41);
            brouiller(&mut stacks[0], &tetes[0], 77);
            for stack in &mut stacks[1..] {
                stack.affine[(0, 3)] += ecart_mm;
            }
            let depart = aligner_piles(&stacks).unwrap();
            assert_eq!(depart.piles.iter().map(|p| p.groupe).collect::<Vec<_>>(), [0, 1, 1]);
            let (un, deux) = (depart.poses.get(1, 0), depart.poses.get(2, 0));
            assert_eq!(un, deux, "mouvement commun");
            if attendu == Decision::Recentree {
                assert!(
                    depart.piles[1..].iter().all(|p| p.decision == attendu),
                    "{:?}",
                    depart.piles
                );
                assert_eq!(un.fixed_view::<3, 3>(0, 0), Matrix3::identity());
                assert!((un[(0, 3)] + ecart_mm).abs() < 10.0, "{un}");
            } else {
                assert_eq!(depart.poses, SlicePoses::identity(&stacks), "{:?}", depart.piles);
            }
        }
    }

    /// Le défaut restant du contrôle d'E117 : deux piles proches l'une de l'autre, à 80 mm de la première, dont aucune relation n'est nette. Elles sont ramenées du même
    /// déplacement, sans tourner : leur position relative ne change pas.
    #[test]
    fn neighbours_without_a_clear_relation_come_back_together() {
        let tetes = [0.0, 0.0, 4.0].map(|x| tete(Vector3::x(), 0.0, Vector3::new(x, 0.0, 0.0)));
        let mut stacks = piles_fabriquees(&tetes, 0.0, 3);
        for (s, stack) in stacks.iter_mut().enumerate() {
            brouiller(stack, &tetes[s], 90 + s as u64);
        }
        for stack in &mut stacks[1..] {
            stack.affine[(0, 3)] += 80.0;
        }
        let depart = aligner_piles(&stacks).unwrap();
        let groupes: Vec<_> = depart.piles.iter().map(|p| p.groupe).collect();
        assert_eq!(groupes, [0, 1, 2], "{:?}", depart.piles);
        let (un, deux) = (depart.poses.get(1, 0), depart.poses.get(2, 0));
        assert_eq!(un, deux, "mouvement commun");
        assert_eq!(un.fixed_view::<3, 3>(0, 0), Matrix3::identity());
        assert!((un[(0, 3)] + 82.0).abs() < 3.0, "{un}");
        for p in &depart.piles[1..] {
            assert_eq!((p.decision, p.rotation_appliquee_deg), (Decision::Recentree, 0.0));
        }
    }

    /// Deux groupes : la pile 0 est du bruit, et la tête a tourné de 50° entre les piles 1 et 2. La 2 rejoint la 1, qui reste à l'en-tête.
    #[test]
    fn a_group_apart_is_still_consistent() {
        let axe = Vector3::new(0.2, 1.0, 0.3);
        let tetes = [0.0, 0.0, 50.0].map(|d| tete(axe, d, Vector3::zeros()));
        let mut stacks = piles_fabriquees(&tetes, 0.25, 43);
        brouiller(&mut stacks[0], &tetes[0], 78);
        let depart = aligner_piles(&stacks).unwrap();
        assert_eq!(*depart.poses.get(1, 0), Matrix4::identity(), "{:?}", depart.piles);
        let (deg, mm) = ecart(&depart, &tetes, 2);
        assert!(deg < 5.0 && mm < 3.0, "{deg:.1}°, {mm:.1} mm, {:?}", depart.piles);
    }

    #[test]
    fn the_result_does_not_depend_on_the_number_of_threads() {
        let tetes = [
            tete(Vector3::x(), 0.0, Vector3::zeros()),
            tete(Vector3::y(), 80.0, Vector3::zeros()),
            tete(Vector3::z(), 50.0, Vector3::zeros()),
        ];
        let stacks = piles_fabriquees(&tetes, 0.25, 9);
        let avec = |n: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap();
            pool.install(|| aligner_piles(&stacks).unwrap())
        };
        let (un, quatre) = (avec(1), avec(4));
        assert_eq!(un.poses, quatre.poses);
        assert_eq!(un.piles, quatre.piles);
    }

    /// Dans la chaîne (alignement par intersections seul, sans balayage par coupe) : une rotation de 65° n'est pas rattrapée sans la mesure, elle l'est avec ; sans grand
    /// mouvement, l'option ne change pas le départ.
    #[test]
    fn the_pipeline_recovers_a_turned_stack_and_starts_unchanged_otherwise() {
        use crate::pipeline::{reconstruct, ReconstructionConfig};
        let device = crate::pipeline::autodiff_device(crate::pipeline::DeviceKind::Cpu);
        let config = |stack_rotation_search| ReconstructionConfig {
            stack_rotation_search,
            resolution_mm: 4.0,
            s2s_sweeps: 0,
            s2s_coarse_sweeps: 0,
            s2s_block_sweeps: 1,
            ..Default::default()
        };
        let tetes = |degres: f64| {
            let axe = Vector3::new(1.0, 0.4, -0.3);
            [
                tete(axe, degres, Vector3::zeros()),
                tete(axe, 0.0, Vector3::zeros()),
                tete(axe, 3.0, Vector3::zeros()),
            ]
        };
        let tournees = tetes(65.0);
        let grossieres =
            |tetes: &[Matrix4<f64>], graine| piles_au_pas(tetes, 0.1, graine, (30, 30, 13), [4.0, 4.0, 9.0]);
        let stacks = grossieres(&tournees, 21);
        let erreur = |option| {
            let r = reconstruct(&stacks, &config(option), &device).unwrap();
            let depart = Depart {
                poses: r.poses,
                piles: Vec::new(),
            };
            (1..3).map(|s| ecart(&depart, &tournees, s).0).fold(0.0, f64::max)
        };
        let (sans, avec) = (erreur(false), erreur(true));
        assert!(
            sans > 30.0 && avec < 5.0,
            "rotation restante : {sans:.1}° sans, {avec:.1}° avec"
        );

        // sans grand mouvement, la chaîne part exactement des mêmes poses, donc rend les mêmes octets
        let calmes = grossieres(&tetes(4.0), 22);
        let depart = crate::pipeline::starting_poses(&calmes, &config(true)).unwrap();
        assert_eq!(depart, SlicePoses::identity(&calmes));
    }

    #[test]
    fn a_missing_mask_or_a_single_stack_is_refused() {
        let tetes = [tete(Vector3::x(), 0.0, Vector3::zeros()); 2];
        let mut stacks = piles_fabriquees(&tetes, 0.1, 2);
        assert!(matches!(aligner_piles(&stacks[..1]), Err(SvrError::NotEnoughStacks)));
        stacks[1].mask = None;
        assert!(matches!(aligner_piles(&stacks), Err(SvrError::NoMask(_))));
    }
}
