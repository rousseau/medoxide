//! Les huit tissus de SIAM v0.4 (`SIAMpred/labels/models_labels/tissue.json`) et leur table `dseg.tsv` de BIDS.
//!
//! Les numéros de SIAM sont gardés tels quels : le contrat de données d'oxide ne fixe pas de numérotation commune,
//! chaque segmentation est accompagnée de la table qui nomme ses étiquettes.

/// Une étiquette : numéro dans l'image, nom, abréviation, couleur, et appartenance au masque du cerveau.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Etiquette {
    /// Valeur du voxel.
    pub index: u8,
    /// Nom complet.
    pub name: &'static str,
    /// Abréviation : le nom de SIAM.
    pub abbreviation: &'static str,
    /// Couleur `#RRGGBB` : celle de la table de SIAM (`tissue_V04_colormap1.ctbl`).
    pub color: &'static str,
    /// Tissu cérébral : compte dans le masque du cerveau.
    pub cerveau: bool,
}

const fn e(index: u8, name: &'static str, abbreviation: &'static str, color: &'static str, cerveau: bool) -> Etiquette {
    Etiquette {
        index,
        name,
        abbreviation,
        color,
        cerveau,
    }
}

/// Le fond et les huit tissus, rangés par numéro. Le tronc cérébral n'a pas d'étiquette à lui dans SIAM ; les ventricules
/// et le liquide autour du cerveau sont tous deux dans `CSF`.
pub const ETIQUETTES: [Etiquette; 9] = [
    e(0, "Background", "BG", "#000000", false),
    e(1, "Grey matter", "GM", "#CC8C8C", true),
    e(2, "Thalamus", "Thal", "#4CB266", true),
    e(3, "Deep nuclei", "deep_nuclei", "#598CE6", true),
    e(4, "White matter", "WM", "#F7EDB8", true),
    e(5, "Cerebellum", "Cereb", "#D9A659", true),
    e(6, "Cerebrospinal fluid", "CSF", "#66D9F2", false),
    e(7, "Skull", "Skull", "#DBE8C7", false),
    e(8, "Head", "Head", "#D9A88C", false),
];

/// Table des étiquettes au format `dseg.tsv` de BIDS.
pub fn dseg_tsv() -> String {
    let mut texte = String::from("index\tname\tabbreviation\tcolor\n");
    for l in ETIQUETTES {
        texte.push_str(&format!("{}\t{}\t{}\t{}\n", l.index, l.name, l.abbreviation, l.color));
    }
    texte
}

/// Vrai si l'étiquette est un tissu cérébral.
pub fn est_du_cerveau(index: u8) -> bool {
    ETIQUETTES.get(usize::from(index)).is_some_and(|l| l.cerveau)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Numéros et noms de `tissue.json` de SIAM v0.4 (recopiés ici), rang dans la table égal au numéro, et masque du cerveau
    /// fait des cinq tissus cérébraux, sans liquide, crâne ni tête.
    #[test]
    fn the_labels_are_those_of_siam() {
        let siam = ["GM", "Thal", "deep_nuclei", "WM", "Cereb", "CSF", "Skull", "Head"];
        for (i, nom) in siam.iter().enumerate() {
            assert_eq!(ETIQUETTES[i + 1].abbreviation, *nom);
        }
        for (i, l) in ETIQUETTES.iter().enumerate() {
            assert_eq!(usize::from(l.index), i);
        }
        let cerveau: Vec<u8> = (0..=255).filter(|&i| est_du_cerveau(i)).collect();
        assert_eq!(cerveau, [1, 2, 3, 4, 5]);
    }

    /// La table est lisible par le lecteur commun (`medoxide_core::sorties`), couleurs comprises.
    #[test]
    fn the_table_is_read_by_the_common_reader() {
        let chemin = std::env::temp_dir().join(format!("medoxide_siam_table_{}.tsv", std::process::id()));
        std::fs::write(&chemin, dseg_tsv()).unwrap();
        let lu = medoxide_core::sorties::lire_dseg_tsv(&chemin).unwrap();
        std::fs::remove_file(&chemin).unwrap();
        assert_eq!(lu.len(), 9);
        assert_eq!((lu[4].index, lu[4].name.as_str()), (4, "White matter"));
        assert_eq!(lu[4].color, Some([247, 237, 184]));
        assert!(lu.iter().all(|l| l.color.is_some()));
    }
}
