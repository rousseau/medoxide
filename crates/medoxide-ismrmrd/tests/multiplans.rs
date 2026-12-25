//! Critères 1 et 2 de S1.2 (docs/ULF.md) : lecture du contrat multiplane-1 (ADR 0029 de Spinloop).

use std::path::PathBuf;

use medoxide_ismrmrd::{lire, lire_contrat_multiplans, Entete, Multiplans, Polarite};

fn source() -> medoxide_ismrmrd::Acquisition {
    lire(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/donnees/spinloop.h5")).unwrap()
}

/// En-tête de la fixture Spinloop avec ces paramètres utilisateur en plus.
fn entete(parametres: &[(&str, &str)]) -> Entete {
    let xml = source().xml;
    let lignes: String = parametres
        .iter()
        .map(|(n, v)| format!("<userParameterString><name>{n}</name><value>{v}</value></userParameterString>\n"))
        .collect();
    assert!(xml.contains("<userParameters>"));
    Entete::depuis_xml(&xml.replacen("<userParameters>", &format!("<userParameters>\n{lignes}"), 1)).unwrap()
}

const CONTRAT: [(&str, &str); 5] = [
    ("acquisition_contract", "multiplane-1"),
    ("plane", "yz"),
    ("polarity", "inv"),
    ("pair", "mp1-yz"),
    ("series", "mp1"),
];

fn avec(remplace: &[(&str, &str)]) -> Vec<(&'static str, String)> {
    CONTRAT
        .iter()
        .map(|&(n, v)| match remplace.iter().find(|(m, _)| *m == n) {
            Some((_, w)) => (n, w.to_string()),
            None => (n, v.to_string()),
        })
        .collect()
}

fn lit(p: &[(&'static str, String)], axes: Option<&str>, pol: Option<Polarite>) -> Result<Option<Multiplans>, String> {
    let p: Vec<(&str, &str)> = p.iter().map(|(n, v)| (*n, v.as_str())).collect();
    lire_contrat_multiplans(&entete(&p), axes, pol).map_err(|e| e.to_string())
}

/// Critère 1 : champs lus tels qu'écrits ; fichier sans contrat : `None`, et la fixture se lit comme avant.
#[test]
fn contrat_lu_tel_quel() {
    let m = lit(&avec(&[]), Some("yzx"), Some(Polarite::Inversee)).unwrap().unwrap();
    assert_eq!(
        m,
        Multiplans {
            plan: "yz".into(),
            polarite: Polarite::Inversee,
            paire: "mp1-yz".into(),
            serie: "mp1".into()
        }
    );
    assert_eq!(lit(&[], Some("yzx"), None).unwrap(), None);
    let a = source();
    assert!(a.multiplans.is_none() && a.plan.is_none());
}

fn refuse(p: &[(&'static str, String)], axes: Option<&str>, pol: Option<Polarite>, mot: &str) {
    let e = lit(p, axes, pol).unwrap_err();
    assert!(e.contains(mot), "« {mot} » absent de : {e}");
}

/// Critère 2 : chaque refus nomme le champ.
#[test]
fn contrat_refus() {
    let (yzx, inv) = (Some("yzx"), Some(Polarite::Inversee));
    // (a) autre version
    refuse(
        &avec(&[("acquisition_contract", "multiplane-2")]),
        yzx,
        inv,
        "acquisition_contract",
    );
    // (b) champ absent ou vide, valeurs hors liste
    for champ in ["plane", "polarity", "pair", "series"] {
        let sans: Vec<_> = avec(&[]).into_iter().filter(|(n, _)| *n != champ).collect();
        refuse(&sans, yzx, inv, champ);
        refuse(&avec(&[(champ, " ")]), yzx, inv, champ);
    }
    refuse(&avec(&[("plane", "yx")]), Some("yxz"), inv, "plane");
    refuse(&avec(&[("polarity", "plus")]), yzx, inv, "polarity");
    // (c) plane contre axes
    refuse(&avec(&[]), Some("xyz"), inv, "axes");
    refuse(&avec(&[]), None, inv, "axes");
    // (d) polarity contre read_sign
    refuse(&avec(&[]), yzx, Some(Polarite::Normale), "read_sign");
    refuse(&avec(&[]), yzx, None, "read_sign");
}
