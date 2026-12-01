//! Débruiteur DRUNet (Zhang et al., « Plug-and-Play Image Restoration With Deep Denoiser Prior », IEEE TPAMI 2022)
//! et débruitage 2,5D d'un volume, a priori de la super-résolution (étape 2, docs/ULF.md, G4.2). Portage de
//! `deepinv.models.DRUNet` (deepinv, BSD-3) dans sa configuration par défaut, un canal, et de
//! `utils_denoise.denoise_volume` (fmi @ 904827d).
//!
//! Architecture (convolutions 3 × 3 sans biais, ReLU) :
//!
//! ```text
//! [x, σ] ─ tête (2 → 64) ─ x1
//! x1 ─ 4 blocs résiduels ─ conv 2 × 2 pas 2 (64 → 128) ─ x2
//! x2 ─ 4 blocs ─ conv pas 2 (128 → 256) ─ x3
//! x3 ─ 4 blocs ─ conv pas 2 (256 → 512) ─ x4
//! x4 ─ 4 blocs (fond) ─ +x4 ─ conv transposée 2 × 2 pas 2 (512 → 256) ─ 4 blocs ─ +x3 ─ … ─ +x1 ─ queue (64 → 1)
//! ```
//!
//! Bloc résiduel : x + conv(relu(conv(x))). Le niveau de bruit σ entre comme une carte constante, second canal.
//!
//! Poids : `state_dict` de deepinv converti en safetensors par `scripts/drunet_poids.py` (le lecteur PyTorch de
//! `burn-store` 0.22 refuse les archives des versions récentes de PyTorch), ou fichier PyTorch d'ancien format lu
//! directement ; les noms des tenseurs de deepinv sont renommés vers ceux de ce module ([`Drunet::charger`]). Les poids
//! affinés de l'a priori ne sont pas publiés : leur chemin est donné par `MEDOXIDE_ULF_A_PRIORI` et leur empreinte
//! vérifiée ([`SHA256_A_PRIORI`]).

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig, ConvTranspose2d, ConvTranspose2dConfig};
use burn::nn::PaddingConfig2d;
use burn::prelude::*;
use burn::tensor::activation::relu;
use burn::tensor::ops::PadMode;
use burn::tensor::DType;
use burn_store::{ModuleSnapshot, PytorchStore, SafetensorsStore};
use sha2::{Digest, Sha256};

/// Variable d'environnement : chemin des poids affinés de l'a priori (DRUNet « hype »).
pub const VAR_A_PRIORI: &str = "MEDOXIDE_ULF_A_PRIORI";
/// SHA-256 des poids affinés de l'a priori de P1 convertis en safetensors (source : `prior_drunet_1mm_hype.pt`,
/// SHA-256 `1d8e575a…2180`).
pub const SHA256_A_PRIORI: &str = "e9903ef3f21592eb7e8756e7518973ecba29f4712ee5b675dcdd3bacb41cf2a2";
/// SHA-256 des poids gris de deepinv convertis en safetensors (source : `drunet_deepinv_gray_finetune_26k.pth`,
/// SHA-256 `4e6aacd0…1d08`).
pub const SHA256_GRIS: &str = "8a846587594dcfe29a713695739573409b64cb36e602f42f13c693cd53270f4b";
/// Renommage des tenseurs de deepinv vers ce module (expressions rationnelles, dans l'ordre).
fn renommages() -> Vec<(String, String)> {
    let mut r: Vec<(String, String)> = [
        (r"^m_head\.", "tete."),
        (r"^m_tail\.", "queue."),
        (r"^m_down(\d)\.4\.", "bas${1}.reduction."),
        (r"^m_down(\d)\.(\d)\.res\.0\.", "bas${1}.blocs.${2}.conv1."),
        (r"^m_down(\d)\.(\d)\.res\.2\.", "bas${1}.blocs.${2}.conv2."),
        (r"^m_body\.(\d)\.res\.0\.", "fond.${1}.conv1."),
        (r"^m_body\.(\d)\.res\.2\.", "fond.${1}.conv2."),
        (r"^m_up(\d)\.0\.", "haut${1}.agrandissement."),
    ]
    .map(|(a, b)| (a.to_string(), b.to_string()))
    .into();
    // les blocs montants sont aux indices 1 à 4 de `m_up<k>`
    for i in 1..=BLOCS {
        for (k, c) in [(0, 1), (2, 2)] {
            r.push((
                format!(r"^m_up(\d)\.{i}\.res\.{k}\."),
                format!("haut${{1}}.blocs.{}.conv{c}.", i - 1),
            ));
        }
    }
    r
}
/// Canaux des quatre échelles.
const CANAUX: [usize; 4] = [64, 128, 256, 512];
/// Blocs résiduels par échelle.
const BLOCS: usize = 4;
/// Taille des coupes ramenée à un multiple de 8 (trois sous-échantillonnages par 2).
pub const MULTIPLE: usize = 8;
/// Coupes débruitées ensemble.
pub const LOT: usize = 8;

fn conv3(c_entree: usize, c_sortie: usize, device: &Device) -> Conv2d {
    Conv2dConfig::new([c_entree, c_sortie], [3, 3])
        .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
        .with_bias(false)
        .init(device)
}

/// Bloc résiduel x + conv2(relu(conv1(x))).
#[derive(Module, Debug)]
pub struct BlocResiduel {
    conv1: Conv2d,
    conv2: Conv2d,
}

impl BlocResiduel {
    fn new(c: usize, device: &Device) -> Self {
        Self {
            conv1: conv3(c, c, device),
            conv2: conv3(c, c, device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let r = conv3_im2col(&self.conv2, relu(conv3_im2col(&self.conv1, x.clone())));
        x + r
    }
}

/// Convolution 3 × 3 (complément 1, sans biais) par im2col : neuf tranches décalées de l'entrée complétée de zéros,
/// puis un produit matriciel. Même résultat que `conv.forward` (écart relatif ≤ 1,5e-6 en `f32`) ; en `f32`, burn
/// 0.22 n'a pour cette convolution qu'un noyau direct, 2,5 à 10 fois plus lent sur la RTX (docs/ULF.md, profil du
/// DRUNet). Mémoire de travail : 9 × l'entrée.
pub fn conv3_im2col(conv: &Conv2d, x: Tensor<4>) -> Tensor<4> {
    let w = conv.weight.val();
    let [b, c, h, l] = x.dims();
    let [co, _, _, _] = w.dims();
    let xp = x.pad([(1, 1), (1, 1)], PadMode::Constant(0.0));
    let mut tranches = Vec::with_capacity(9);
    for dy in 0..3 {
        for dx in 0..3 {
            tranches.push(
                xp.clone()
                    .slice([0..b, 0..c, dy..dy + h, dx..dx + l])
                    .reshape([b, c, 1, h * l]),
            );
        }
    }
    // colonne c · 9 + ky · 3 + kx, l'ordre de `w.reshape([co, c · 9])`
    let colonnes = Tensor::cat(tranches, 2).reshape([b, c * 9, h * l]);
    let wm = w.reshape([1, co, c * 9]).repeat_dim(0, b);
    wm.matmul(colonnes).reshape([b, co, h, l])
}

fn blocs(c: usize, device: &Device) -> Vec<BlocResiduel> {
    (0..BLOCS).map(|_| BlocResiduel::new(c, device)).collect()
}

fn appliquer(blocs: &[BlocResiduel], x: Tensor<4>) -> Tensor<4> {
    blocs.iter().fold(x, |x, b| b.forward(x))
}

/// Échelle descendante : blocs résiduels puis convolution 2 × 2 de pas 2.
#[derive(Module, Debug)]
pub struct Descente {
    blocs: Vec<BlocResiduel>,
    reduction: Conv2d,
}

impl Descente {
    fn new(c: usize, c_sortie: usize, device: &Device) -> Self {
        Self {
            blocs: blocs(c, device),
            reduction: Conv2dConfig::new([c, c_sortie], [2, 2])
                .with_stride([2, 2])
                .with_bias(false)
                .init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.reduction.forward(appliquer(&self.blocs, x))
    }
}

/// Échelle montante : convolution transposée 2 × 2 de pas 2 puis blocs résiduels.
#[derive(Module, Debug)]
pub struct Montee {
    agrandissement: ConvTranspose2d,
    blocs: Vec<BlocResiduel>,
}

impl Montee {
    fn new(c: usize, c_sortie: usize, device: &Device) -> Self {
        Self {
            agrandissement: ConvTranspose2dConfig::new([c, c_sortie], [2, 2])
                .with_stride([2, 2])
                .with_bias(false)
                .init(device),
            blocs: blocs(c_sortie, device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        appliquer(&self.blocs, self.agrandissement.forward(x))
    }
}

/// DRUNet à un canal (et la carte de bruit), en `f32`.
#[derive(Module, Debug)]
pub struct Drunet {
    tete: Conv2d,
    bas1: Descente,
    bas2: Descente,
    bas3: Descente,
    fond: Vec<BlocResiduel>,
    haut3: Montee,
    haut2: Montee,
    haut1: Montee,
    queue: Conv2d,
}

/// SHA-256 (hexadécimal) d'un fichier.
pub fn sha256(chemin: &Path) -> std::io::Result<String> {
    let octets = std::fs::read(chemin)?;
    Ok(Sha256::digest(&octets).iter().map(|o| format!("{o:02x}")).collect())
}

impl Drunet {
    /// Réseau aux poids non initialisés (aléatoires).
    pub fn new(device: &Device) -> Self {
        let [c0, c1, c2, c3] = CANAUX;
        Self {
            tete: conv3(2, c0, device),
            bas1: Descente::new(c0, c1, device),
            bas2: Descente::new(c1, c2, device),
            bas3: Descente::new(c2, c3, device),
            fond: blocs(c3, device),
            haut3: Montee::new(c3, c2, device),
            haut2: Montee::new(c2, c1, device),
            haut1: Montee::new(c1, c0, device),
            queue: conv3(c0, 1, device),
        }
    }

    /// Charge les poids de `deepinv.models.DRUNet(in_channels=1, out_channels=1)` (`.safetensors`, sinon fichier
    /// PyTorch), après vérification de son
    /// SHA-256 si `sha256_attendu` est donné. Tous les tenseurs du module doivent être lus.
    pub fn charger(chemin: &Path, sha256_attendu: Option<&str>, device: &Device) -> Result<Self, String> {
        if let Some(attendu) = sha256_attendu {
            let lu = sha256(chemin).map_err(|e| format!("{} : {e}", chemin.display()))?;
            if lu != attendu {
                return Err(format!("{} : SHA-256 {lu}, attendu {attendu}", chemin.display()));
            }
        }
        let mut modele = Self::new(device);
        let res = if chemin.extension().is_some_and(|e| e == "safetensors") {
            let mut store = renommages()
                .into_iter()
                .fold(SafetensorsStore::from_file(chemin), |s, (a, b)| {
                    s.with_key_remapping(a, b)
                });
            modele.load_from(&mut store).map_err(|e| e.to_string())
        } else {
            let mut store = renommages()
                .into_iter()
                .fold(PytorchStore::from_file(chemin), |s, (a, b)| s.with_key_remapping(a, b));
            modele.load_from(&mut store).map_err(|e| e.to_string())
        }
        .map_err(|e| format!("{} : {e}", chemin.display()))?;
        if !res.missing.is_empty() || !res.unused.is_empty() || !res.errors.is_empty() {
            return Err(format!(
                "{} : tenseurs manquants {:?}, inutilisés {:?}, erreurs {:?}",
                chemin.display(),
                res.missing,
                res.unused,
                res.errors
            ));
        }
        Ok(modele)
    }

    /// Poids affinés de l'a priori, chemin `MEDOXIDE_ULF_A_PRIORI`, empreinte [`SHA256_A_PRIORI`].
    pub fn a_priori(device: &Device) -> Result<Self, String> {
        let chemin = std::env::var(VAR_A_PRIORI).map_err(|_| format!("{VAR_A_PRIORI} non définie"))?;
        Self::charger(Path::new(&chemin), Some(SHA256_A_PRIORI), device)
    }

    /// Débruite un lot de coupes x (B, 1, H, W), H et W multiples de 8, au niveau de bruit `sigma`.
    pub fn forward(&self, x: Tensor<4>, sigma: f64) -> Tensor<4> {
        let carte = x.ones_like() * sigma;
        let x1 = self.tete.forward(Tensor::cat(vec![x, carte], 1));
        let x2 = self.bas1.forward(x1.clone());
        let x3 = self.bas2.forward(x2.clone());
        let x4 = self.bas3.forward(x3.clone());
        let x = appliquer(&self.fond, x4.clone());
        let x = self.haut3.forward(x + x4);
        let x = self.haut2.forward(x + x3);
        let x = self.haut1.forward(x + x2);
        self.queue.forward(x + x1)
    }
}

/// Complète des coupes (B, 1, H, W) à droite et en bas jusqu'au multiple de `multiple` : réflexion si le complément
/// est plus petit que la coupe, sinon répétition du bord (`utils_denoise._pad_to_multiple`).
pub fn completer(x: Tensor<4>, multiple: usize) -> Tensor<4> {
    let [_, _, h, w] = x.dims();
    let (ph, pw) = (
        (multiple - h % multiple) % multiple,
        (multiple - w % multiple) % multiple,
    );
    if ph == 0 && pw == 0 {
        return x;
    }
    let mode = if ph < h && pw < w {
        PadMode::Reflect
    } else {
        PadMode::Edge
    };
    x.pad([(0, ph), (0, pw)], mode)
}

/// Permutation qui amène l'axe `axe` en tête (`movedim(axe, 0)`), et son inverse.
fn permutations(axe: usize) -> ([usize; 3], [usize; 3]) {
    match axe {
        0 => ([0, 1, 2], [0, 1, 2]),
        1 => ([1, 0, 2], [1, 0, 2]),
        2 => ([2, 0, 1], [1, 2, 0]),
        _ => panic!("axe {axe} hors d'un volume 3D"),
    }
}

/// Débruitage 2,5D d'un volume réel (`utils_denoise.denoise_volume`, sans réglage d'intensité) : normalisé par
/// max |vol|, coupé le long de chaque axe de `axes`, coupes complétées au multiple de 8 et débruitées par lots de
/// [`LOT`] au niveau σ / max, puis moyenne des orientations, remise à l'échelle. Calcul en `f32` ; sortie dans la
/// précision de `vol`.
pub fn debruiter_volume(modele: &Drunet, vol: &Tensor<3>, sigma: f64, axes: &[usize]) -> Tensor<3> {
    let dtype = vol.dtype();
    let q = vol.clone().abs().max().into_scalar::<f64>();
    let x = vol.clone().cast(DType::F32) / q;
    let s = sigma / q;
    let mut somme: Option<Tensor<3>> = None;
    for &axe in axes {
        let (aller, retour) = permutations(axe);
        let coupes = x.clone().permute(aller);
        let [n, h, w] = coupes.dims();
        let coupes = completer(coupes.reshape([n, 1, h, w]), MULTIPLE);
        let debruitees: Vec<Tensor<4>> = (0..n)
            .step_by(LOT)
            .map(|i| modele.forward(coupes.clone().slice(i..(i + LOT).min(n)), s))
            .collect();
        let d = Tensor::cat(debruitees, 0)
            .slice([0..n, 0..1, 0..h, 0..w])
            .reshape([n, h, w])
            .permute(retour);
        somme = Some(match somme {
            Some(t) => t + d,
            None => d,
        });
    }
    let moyenne = somme.expect("au moins un axe") / axes.len() as f64;
    (moyenne * q).cast(dtype)
}
