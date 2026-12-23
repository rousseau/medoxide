//! Opérations sur les masques binaires communes à plusieurs modules (`medoxide-bounti`, `medoxide-siam`).

use ndarray::Array3;

/// Plus grande composante connexe (voisinage de 26 voxels) d'un masque ; à taille égale, celle dont le premier voxel (ordre `x`, `y`, `z`) vient en premier. Masque vide : masque vide.
pub fn plus_grande_composante(masque: &Array3<bool>) -> Array3<bool> {
    let (nx, ny, nz) = masque.dim();
    let mut etiquette = Array3::<u32>::zeros((nx, ny, nz));
    let mut tailles: Vec<usize> = Vec::new();
    let mut pile: Vec<(usize, usize, usize)> = Vec::new();
    for x in 0..nx {
        for y in 0..ny {
            for z in 0..nz {
                if !masque[[x, y, z]] || etiquette[[x, y, z]] != 0 {
                    continue;
                }
                let numero = tailles.len() as u32 + 1;
                let mut taille = 0usize;
                etiquette[[x, y, z]] = numero;
                pile.push((x, y, z));
                while let Some((i, j, k)) = pile.pop() {
                    taille += 1;
                    for di in -1i64..=1 {
                        for dj in -1i64..=1 {
                            for dk in -1i64..=1 {
                                let (a, b, c) = (i as i64 + di, j as i64 + dj, k as i64 + dk);
                                if a < 0 || b < 0 || c < 0 || a >= nx as i64 || b >= ny as i64 || c >= nz as i64 {
                                    continue;
                                }
                                let p = [a as usize, b as usize, c as usize];
                                if masque[p] && etiquette[p] == 0 {
                                    etiquette[p] = numero;
                                    pile.push((p[0], p[1], p[2]));
                                }
                            }
                        }
                    }
                }
                tailles.push(taille);
            }
        }
    }
    // la plus grande ; à taille égale, la première trouvée
    let mut meilleur: Option<(usize, usize)> = None;
    for (i, &t) in tailles.iter().enumerate() {
        if meilleur.is_none_or(|(_, mt)| t > mt) {
            meilleur = Some((i, t));
        }
    }
    match meilleur {
        None => Array3::from_elem((nx, ny, nz), false),
        Some((i, _)) => etiquette.mapv(|e| e == i as u32 + 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vide(n: usize) -> Array3<bool> {
        Array3::from_elem((n, n, n), false)
    }

    /// Composantes : un voxel relié seulement par une diagonale (voisinage de 26) appartient à la composante ; la plus grande est gardée, l'autre disparaît ; masque vide → masque vide ; à taille égale, la première trouvée.
    #[test]
    fn the_largest_component_uses_26_connectivity() {
        let mut m = vide(12);
        // grande composante : bloc 3×3×3 plus un voxel relié par une diagonale pure (offset (1,1,1))
        for x in 2..5 {
            for y in 2..5 {
                for z in 2..5 {
                    m[[x, y, z]] = true;
                }
            }
        }
        m[[5, 5, 5]] = true;
        // petite composante isolée
        m[[9, 9, 9]] = true;
        m[[9, 9, 10]] = true;
        let c = plus_grande_composante(&m);
        assert_eq!(c.iter().filter(|&&v| v).count(), 27 + 1, "bloc et voxel diagonal");
        assert!(c[[5, 5, 5]] && !c[[9, 9, 9]] && !c[[9, 9, 10]]);
        assert_eq!(plus_grande_composante(&vide(5)).iter().filter(|&&v| v).count(), 0);
        let mut egal = vide(8);
        egal[[1, 1, 1]] = true;
        egal[[6, 6, 6]] = true;
        let c = plus_grande_composante(&egal);
        assert!(c[[1, 1, 1]] && !c[[6, 6, 6]], "à taille égale, la première");
    }
}
