"""Tests de `f52_verifications.py` sur des données fabriquées. Lancer : `python3 -B -m unittest scripts/test_f52_verifications.py -v`."""

import contextlib
import csv
import io
import json
import os
import re
import sys
import tempfile
import types
import unittest

import nibabel as nib
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import f52_campagne
import f52_verifications as v

SUJET = "sub-x"
ANAT = f"{SUJET}/ses-1/anat"


def lire(chemin):
    with open(chemin) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def contenu(chemin):
    with open(chemin, "rb") as f:
        return f.read()


def muet(fonction, *a):
    with contextlib.redirect_stdout(io.StringIO()) as sortie, contextlib.redirect_stderr(io.StringIO()):
        fonction(*a)
    return sortie.getvalue()


def ecrire_jeu(racine, ilot):
    """Trois piles orthogonales d'un même volume lisse, masque central ; `ilot` : un bloc isolé dans le masque de la pile 0."""
    rng = np.random.default_rng(0)
    volume = gaussian_filter(rng.normal(size=(60, 60, 60)), 2.5)
    axes = {"trufiax": np.eye(3), "truficor": np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0.0]]), "trufisag": np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.0]])}
    masques = f"{racine}/derivatives/medx-fetalbet/{ANAT}"
    os.makedirs(f"{racine}/{ANAT}")
    os.makedirs(masques)
    for n, (plan, r) in enumerate(axes.items()):
        affine = np.eye(4)
        affine[:3, :3] = r @ np.diag([1, 1, 4.0])
        ijk = np.stack(np.meshgrid(range(60), range(60), range(15), indexing="ij"), axis=-1)
        pile = map_coordinates(volume, np.moveaxis(ijk @ affine[:3, :3].T, -1, 0), order=1)
        masque = np.zeros((60, 60, 15), np.uint8)
        masque[15:45, 15:45, 4:11] = 1
        if ilot and n == 0:
            masque[2:6, 2:6, 13:15] = 1
        nom = f"{SUJET}_ses-1_acq-{plan}_run-1"
        nib.save(nib.Nifti1Image(pile.astype(np.float32), affine), f"{racine}/{ANAT}/{nom}_T2w.nii.gz")
        image = nib.Nifti1Image(masque, affine)
        image.set_qform(affine, code=1)
        nib.save(image, f"{masques}/{nom}_desc-brain_mask.nii.gz")


def ecrire_poses(chemin, noms, decalage_mm, graine=0):
    os.makedirs(os.path.dirname(chemin))
    rng = np.random.default_rng(graine)
    with open(chemin, "w") as f:
        for s, nom in enumerate(noms):
            for k in range(4, 11):
                m = np.eye(4)
                m[:3, 3] = rng.normal(size=3) * decalage_mm
                f.write(f"{nom}\t{k}\t" + "\t".join(repr(float(x)) for x in m.flatten(order="F")) + "\n")


class TestEpaisseur(unittest.TestCase):
    def test_classes(self):
        classe = lambda e, p: v.lire_epaisseur({"SliceThickness": e, "SpacingBetweenSlices": p})[0]
        self.assertEqual([classe(3.5, 3.5), classe(3.5, 4.55), classe(4, 3.5), classe(3.5, None), classe(0, 3.5)],
                         ["egale", "ecart", "recouvrement", "absente", "absente"])

    def test_tableau_sans_identifiant(self):
        with tempfile.TemporaryDirectory() as d:
            for n, (acq, e, p) in enumerate([("trufiax", 3.5, 3.5), ("hastecor", 3.5, 4.2), ("hastesag", 3.5, 4.2)]):
                with open(f"{d}/{SUJET}_acq-{acq}_run-{n}_T2w.json", "w") as f:
                    json.dump({"SliceThickness": e, "SpacingBetweenSlices": p, "MagneticFieldStrength": 1.5}, f)
            muet(v.epaisseur, types.SimpleNamespace(racine=d, sortie=f"{d}/s"))
            lignes = lire(f"{d}/s/epaisseur.tsv")
            self.assertEqual([(r["contraste"], r["classe"], r["piles"]) for r in lignes], [("haste", "ecart", "2"), ("trufi", "egale", "1")])
            self.assertNotIn(SUJET, contenu(f"{d}/s/epaisseur.tsv").decode())


class TestMasques(unittest.TestCase):
    def test_diagonale_connexe_ilot_retire(self):
        m = np.zeros((6, 6, 6), bool)
        m[0, 0, 0] = m[1, 1, 1] = m[2, 2, 2] = True  # 26 voisins : une seule composante
        m[5, 5, 5] = True
        net, n = v.plus_grande_composante(m)
        self.assertEqual((n, int(net.sum()), bool(net[5, 5, 5])), (2, 3, False))

    def test_jumelle(self):
        with tempfile.TemporaryDirectory() as d:
            ecrire_jeu(f"{d}/r", ilot=True)
            brut = f"{d}/r/derivatives/medx-fetalbet/{ANAT}/{SUJET}_ses-1_acq-trufiax_run-1_desc-brain_mask.nii.gz"
            avant = contenu(brut)
            sortie = muet(v.masques, types.SimpleNamespace(racine=f"{d}/r", jumelle=f"{d}/j", sujets=[SUJET]))
            self.assertEqual(sortie.strip(), SUJET)
            self.assertEqual(contenu(brut), avant)
            r = lire(f"{d}/j/masques.tsv")
            self.assertEqual([(x["ecartes"], x["coupes_perdues"]) for x in r], [("32", "2"), ("0", "0"), ("0", "0")])
            net = nib.load(brut.replace(f"{d}/r", f"{d}/j"))
            self.assertEqual(int(np.asarray(net.dataobj).sum()), 30 * 30 * 7)
            self.assertEqual((int(net.header["qform_code"]), net.get_qform().tolist()), (1, nib.load(brut).get_qform().tolist()))
            with self.assertRaises(SystemExit):
                v.masques(types.SimpleNamespace(racine=f"{d}/r", jumelle=f"{d}/r", sujets=[SUJET]))


class TestEquite(unittest.TestCase):
    def test_regle(self):
        avance = v.juger_equite([-0.1] * 6, [-0.1] * 6, 0.01)
        self.assertEqual((avance["avance_nette"], avance["a_refaire"]), (1, 0))
        reduite = v.juger_equite([-0.1] * 6, [-0.05] * 6, 0.01)  # reste nette, mais l'écart a bougé : tableau à refaire
        self.assertEqual((reduite["avance_nette"], reduite["a_refaire"]), (1, 1))
        perdue = v.juger_equite([-0.1] * 6, [0.02] * 6, 0.01)
        self.assertEqual((perdue["avance_nette"], perdue["a_refaire"]), (0, 1))
        self.assertEqual(v.juger_equite([-0.1] * 6, [-0.1, -0.1, -0.1, 0.1, 0.1, 0.1], 0.01)["avance_nette"], 0)

    def test_bout_en_bout(self):
        for ilot in (True, False):
            with tempfile.TemporaryDirectory() as d:
                ecrire_jeu(f"{d}/r", ilot)
                noms = [f"{SUJET}_ses-1_acq-{p}_run-1_T2w" for p in ("trufiax", "truficor", "trufisag")]
                for g in v.GRAINES:
                    ecrire_poses(f"{d}/res/{SUJET}/f52/medoxide_s2s_tous_g{g}/poses.tsv", noms, 0.0)
                ecrire_poses(f"{d}/res/{SUJET}/f52/nesvor_tous_g1/poses_nesvor.tsv", range(3), 4.0)
                ecrire_poses(f"{d}/net/{SUJET}/f52/nesvor_tous_g1/poses_nesvor.tsv", range(3), 0.0)
                muet(v.masques, types.SimpleNamespace(racine=f"{d}/r", jumelle=f"{d}/j", sujets=[SUJET]))
                muet(v.equite, types.SimpleNamespace(racine=f"{d}/r", resultats=f"{d}/res", jumelle=f"{d}/j", resultats_net=f"{d}/net",
                                                     sortie=f"{d}/s", sujets=[SUJET], medx="medx"))
                q = {(r["mesure"], r["ligne"]): float(r["q2"]) for r in lire(f"{d}/s/equite_q2.tsv")}
                self.assertGreater(q[("masques_bruts", "s2s_g1")], 0.95)
                self.assertLess(q[("masques_bruts", "nesvor_brut")], 0.8)
                attendu = "s2s_g1" if ilot else "nesvor_brut"  # sans îlot, les poses d'origine sont gardées
                self.assertEqual(q[("masques_bruts", "nesvor_net")], q[("masques_bruts", attendu)])


class TestVolumes(unittest.TestCase):
    def test_lecture(self):
        dix, un = [np.log(1.12)] * 6, [np.log(1.01)] * 6
        self.assertEqual(v.attribuer(dix, un, dix), "reconstruction")
        self.assertEqual(v.attribuer(dix, dix, un), "mouvement")
        self.assertEqual(v.attribuer(dix, [np.log(1.06)] * 6, [np.log(1.06)] * 6), "partagé")
        self.assertEqual(v.attribuer(un, un, un), "excès non retrouvé")

    def test_bout_en_bout(self):
        with tempfile.TemporaryDirectory() as d:
            for s in ("a", "b"):
                os.makedirs(f"{d}/{s}/atlas")
                # medoxide reconstruit 1,2 fois plus grand que l'outil, quelles que soient les poses
                for case, n in {"s2s_g1": 12, "s2s_g2": 12, "s2s_g3": 12, "nesvorXm": 12, "nesvor": 10, "s2s_nesvor": 10, "gsvrXm": 8, "gsvr": 8, "svrtk": 5, "svrtkXm": 5}.items():
                    seg = np.zeros((20, 10, 10), np.uint8)
                    seg[:n] = 3
                    nib.save(nib.Nifti1Image(seg, np.diag([0.5, 0.5, 0.5, 1])), f"{d}/{s}/atlas/seg_T{case}_h0.nii.gz")
                    with open(f"{d}/{s}/atlas/T{case}_h0.reg.txt", "w") as f:
                        f.write(f"corrélation {0.5 if case.startswith('svrtk') else 0.98}\n")
            sortie = muet(v.volumes, types.SimpleNamespace(paquet=d, sortie=f"{d}/s", sujets=["a", "b"]))
            r = lire(f"{d}/s/volumes_parts.tsv")
            self.assertEqual({x["outil"] for x in r}, {"nesvor", "gsvr"})  # SVRTK mal recalé : écarté et dit
            self.assertIn("écartée : a svrtk ", sortie)
            self.assertEqual((r[0]["exces_total_pct"], r[0]["part_mouvement_pct"], r[0]["part_reconstruction_pct"], r[0]["reconstruction_poses_s2s_pct"],
                              r[0]["lecture"]), ("20.0000", "0.0000", "20.0000", "20.0000", "reconstruction"))
            self.assertEqual((r[1]["part_mouvement_pct"], r[1]["part_reconstruction_pct"], r[1]["lecture"]), ("50.0000", "0.0000", "mouvement"))
            self.assertEqual(lire(f"{d}/s/volumes_etiquettes.tsv")[0]["cm3"], "0.1000")


class TestCampagne(unittest.TestCase):
    def test_volumes_complets_seulement(self):
        with tempfile.TemporaryDirectory() as d:
            ecrire_jeu(f"{d}/r", ilot=False)
            args = types.SimpleNamespace(racine=f"{d}/r", resultats=f"{d}/res", parties=["svrtk-det", "niftymic-det", "nesvor", "gsvr"],
                                         nesvor="n", python_nesvor="p", gsvr="g", python_gsvr="p", medx="medx")
            noms = [t[0] for t in f52_campagne.taches(args, SUJET) if re.search("(passe1|tous graine 1)$", t[0])]
            self.assertEqual(noms, ["svrtk passe1", "niftymic passe1", "nesvor tous graine 1", "gsvr passe1"])


if __name__ == "__main__":
    unittest.main()
