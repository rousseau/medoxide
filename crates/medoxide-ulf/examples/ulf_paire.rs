//! Étape 1 de bout en bout depuis une paire de fichiers ISMRMRD (P6, docs/ULF.md) : lecture, entrées (fenêtre autour de
//! l'écho, temps, bornes, espacement, masque), méthode B (champ de départ), puis estimation jointe B0 + image.
//!
//!     cargo run --release -p medoxide-ulf --example ulf_paire [--features cuda] -- \
//!         <reg.h5> <inv.h5> <sortie.h5> [--dispositif cpu|wgpu|cuda] [--f64] [--graine n] [--champ-joint 16|32]
//!         [--ecrire-entrees] [--cout lncc|im] [--im-sigma-mm 25] [--im-classes 16]
//!
//! `--cout im` : termes B0 de la méthode B et de la jointe en information mutuelle locale (docs/ULF.md, « Information
//! mutuelle dans medoxide ») au lieu de la LNCC ; σ des fenêtres et classes de l'histogramme par `--im-sigma-mm` et
//! `--im-classes`.
//!
//! Grille du champ de l'estimation jointe : par défaut celle de fmi `estimate_b0_pair` (`B0_ENCODING`, résolution 2 → 16,
//! la même que la méthode B) ; `--champ-joint 32` reprend le réglage de recherche `finest32` de P1 (2 → 32), celui de la
//! SR de référence et de `ulf_sr`. Avec 2 → 32, le champ joint s'écartait de celui de fmi `estimate_b0_pair` de 0,1 à
//! 0,3 pixel de lecture, avec un décalage moyen (docs/ULF.md, P6).
//!
//! `reg.h5` : lecture normale ; `inv.h5` : lecture inversée (format fmi). Sortie : `b0_hz`, `u` (complexe, à l'échelle
//! des données), `b0_methode_b`, `masque` (uint8) ; attributs `secondes`, `secondes_methode_b`, `secondes_jointe`,
//! `graine`, `dispositif`, `precision`, `champ_joint`, `cout` (et `im_sigma_mm`, `im_classes`), `plan`, `echo_reg`, `echo_inv`, `demi_largeur`, `methode`. Les
//! images de la paire (complexes, sur la grille, k-space fenêtré) servent à mesurer le résidu de la paire : `reg_brut`,
//! `inv_brut` (Aᴴ(0) k), `reg_corrige` (Aᴴ(+b0) k_reg) et `inv_corrige` (Aᴴ(−b0) k_inv), calculées en `f64` sur l'hôte
//! avec le champ final. `--ecrire-entrees` ajoute les entrées de la méthode (`k_reg`, `k_inv`, `temps`, `espacement_mm`, `bornes_b0`), pour le critère 4 de P6.

use std::path::Path;
use std::time::Instant;

use burn::prelude::*;
use burn::tensor::DType;
use medoxide_ulf::entrees::depuis_fichiers;
use medoxide_ulf::etape1::etape1_cout;
use medoxide_ulf::im::{Cout, ReglagesIm};
use medoxide_ulf::inr::ConfigGrille;
use medoxide_ulf::{ModeleCpr, Reel};

struct Options {
    reg: String,
    inv: String,
    sortie: String,
    dispositif: String,
    f64: bool,
    graine: u64,
    champ_joint: u32,
    ecrire_entrees: bool,
    cout: String,
    im: ReglagesIm,
}

fn options() -> Options {
    let mut args = std::env::args().skip(1);
    let mut o = Options {
        reg: args.next().expect("reg.h5"),
        inv: args.next().expect("inv.h5"),
        sortie: args.next().expect("sortie.h5"),
        dispositif: "cpu".into(),
        f64: false,
        graine: 0,
        champ_joint: 16,
        ecrire_entrees: false,
        cout: "lncc".into(),
        im: ReglagesIm::default(),
    };
    while let Some(a) = args.next() {
        match a.as_str() {
            "--dispositif" => o.dispositif = args.next().expect("cpu, wgpu ou cuda"),
            "--f64" => o.f64 = true,
            "--graine" => o.graine = args.next().expect("graine").parse().expect("entier"),
            "--champ-joint" => {
                o.champ_joint = args.next().expect("16 ou 32").parse().expect("entier");
                assert!(matches!(o.champ_joint, 16 | 32), "--champ-joint : 16 ou 32");
            }
            "--ecrire-entrees" => o.ecrire_entrees = true,
            "--cout" => {
                o.cout = args.next().expect("lncc ou im");
                assert!(matches!(o.cout.as_str(), "lncc" | "im"), "--cout : lncc ou im");
            }
            "--im-sigma-mm" => o.im.sigma_mm = args.next().expect("σ (mm)").parse().expect("nombre"),
            "--im-classes" => o.im.classes = args.next().expect("classes").parse().expect("entier"),
            _ => panic!("option inconnue : {a}"),
        }
    }
    o
}

fn dispositif(nom: &str) -> Device {
    match nom {
        "cpu" => Device::flex().autodiff(),
        "wgpu" => Device::wgpu(burn::tensor::DeviceKind::DefaultDevice).autodiff(),
        #[cfg(feature = "cuda")]
        "cuda" => Device::cuda(0).autodiff(),
        _ => panic!("dispositif {nom} indisponible (cuda : compiler avec --features cuda)"),
    }
}

fn lancer<T: Reel>(o: &Options, dtype: DType) {
    let t0 = Instant::now();
    let e = depuis_fichiers(Path::new(&o.reg), Path::new(&o.inv)).unwrap_or_else(|err| panic!("{err}"));
    println!(
        "plan {:?} : écho reg {:.3}, inv {:.3}, demi-largeur {:.3} ; bornes {:.2} – {:.1} Hz ; espacement {:?} mm",
        e.plan, e.echo_reg, e.echo_inv, e.demi_largeur, e.bornes_b0[0], e.bornes_b0[1], e.espacement_mm
    );
    let device = dispositif(&o.dispositif);
    device.seed(o.graine);
    let cfg_champ = if o.champ_joint == 32 {
        ConfigGrille::champ_p1()
    } else {
        ConfigGrille::champ_b()
    };
    let cout = if o.cout == "im" { Cout::Im(o.im) } else { Cout::Lncc };
    let r = etape1_cout::<T>(&e, cfg_champ, cout, &device, dtype, |l| println!("{l}"));
    let (secondes_b, secondes_j) = (r.secondes_methode_b, r.secondes_jointe);
    let secondes = t0.elapsed().as_secs_f64();
    println!(
        "{} + {} : {secondes:.1} s (méthode B {secondes_b:.1} s, jointe {secondes_j:.1} s)",
        o.reg, o.inv
    );

    let s = hdf5::File::create(&o.sortie).unwrap();
    s.new_dataset_builder().with_data(&r.b0_hz).create("b0_hz").unwrap();
    s.new_dataset_builder().with_data(&r.u).create("u").unwrap();
    s.new_dataset_builder()
        .with_data(&r.b0_methode_b)
        .create("b0_methode_b")
        .unwrap();
    s.new_dataset_builder()
        .with_data(&e.masque.mapv(u8::from))
        .create("masque")
        .unwrap();
    // images de la paire, non corrigées puis corrigées par le champ final (résidu de la paire, critère 3 de l'expérience 4
    // de Spinloop) ; inv est corrigé par −b0, comme dans les pertes
    let (n0, n1, n2) = e.k_reg.dim();
    let modele = ModeleCpr::<f64>::new([n0, n1, n2], &e.temps);
    let zero = r.b0_hz.mapv(|_| 0.0);
    let moins_b0 = r.b0_hz.mapv(|v| -v);
    for (nom, k, champ) in [
        ("reg_brut", &e.k_reg, &zero),
        ("inv_brut", &e.k_inv, &zero),
        ("reg_corrige", &e.k_reg, &r.b0_hz),
        ("inv_corrige", &e.k_inv, &moins_b0),
    ] {
        s.new_dataset_builder()
            .with_data(&modele.adjoint(k, champ))
            .create(nom)
            .unwrap();
    }
    if o.ecrire_entrees {
        s.new_dataset_builder().with_data(&e.k_reg).create("k_reg").unwrap();
        s.new_dataset_builder().with_data(&e.k_inv).create("k_inv").unwrap();
        s.new_dataset_builder()
            .with_data(e.temps.as_slice())
            .create("temps")
            .unwrap();
        s.new_dataset_builder()
            .with_data(&e.espacement_mm)
            .create("espacement_mm")
            .unwrap();
        s.new_dataset_builder()
            .with_data(&e.bornes_b0)
            .create("bornes_b0")
            .unwrap();
    }
    let attr = |nom: &str, v: f64| s.new_attr::<f64>().create(nom).unwrap().write_scalar(&v).unwrap();
    attr("secondes", secondes);
    attr("secondes_methode_b", secondes_b);
    attr("secondes_jointe", secondes_j);
    attr("graine", o.graine as f64);
    attr("champ_joint", f64::from(o.champ_joint));
    attr("echo_reg", e.echo_reg);
    attr("echo_inv", e.echo_inv);
    attr("demi_largeur", e.demi_largeur);
    let texte = |nom: &str, v: &str| {
        let v: hdf5::types::VarLenUnicode = v.parse().unwrap();
        s.new_attr::<hdf5::types::VarLenUnicode>()
            .create(nom)
            .unwrap()
            .write_scalar(&v)
            .unwrap()
    };
    texte("dispositif", &o.dispositif);
    texte("methode", "medoxide");
    texte("precision", if o.f64 { "f64" } else { "f32" });
    texte("plan", e.plan.as_deref().unwrap_or(""));
    texte("cout", cout.nom());
    if let Cout::Im(im) = cout {
        attr("im_sigma_mm", im.sigma_mm);
        attr("im_classes", im.classes as f64);
    }
}

fn main() {
    let o = options();
    if o.f64 {
        lancer::<f64>(&o, DType::F64)
    } else {
        lancer::<f32>(&o, DType::F32)
    }
}
