"""Tests de `f52_masques_nets.py` sur des fichiers fabriqués. Lancer : `python3 -B -m unittest scripts/test_f52_masques_nets.py -v`."""

import contextlib
import csv
import io
import os
import sys
import tempfile
import types
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import f52_masques_nets as m

SUJET = "sub-x"


def ecrire(chemin, texte):
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w") as f:
        f.write(texte)


def muet(fonction, **options):
    with contextlib.redirect_stdout(io.StringIO()) as sortie:
        fonction(types.SimpleNamespace(**options))
    return sortie.getvalue()


def lire(chemin):
    with open(chemin) as f:
        return list(csv.DictReader(f, delimiter="\t"))


class TestReprendre(unittest.TestCase):
    def preparer(self, d, reference="ref"):
        for nom in ("s2s.nii.gz", "ref_vers_atlas.tfm", "masque.nii.gz"):
            ecrire(f"{d}/avant/{SUJET}/atlas/{nom}", nom)
        ecrire(f"{d}/avant/{SUJET}/full.nii.gz", "ref")
        ecrire(f"{d}/apres/{SUJET}/full.nii.gz", reference)
        for case, avant, apres in (("s2v_h0", "a", "a"), ("nesvor_h0", "b", "autre"), ("Tnesvor_h0", None, "c")):
            ecrire(f"{d}/apres/{SUJET}/{case}.nii.gz", apres)
            if avant:
                ecrire(f"{d}/avant/{SUJET}/{case}.nii.gz", avant)
            for f in (f"{case}.nii.gz", f"{case}.reg.txt", f"seg_{case}.nii.gz"):
                ecrire(f"{d}/avant/{SUJET}/atlas/{f}", f"ancien {f}")

    def test_seuls_les_volumes_identiques(self):
        with tempfile.TemporaryDirectory() as d:
            self.preparer(d)
            sortie = muet(m.reprendre, avant=f"{d}/avant", apres=f"{d}/apres", sujets=[SUJET])
            self.assertIn("1 segmentations reprises, 2 volumes à segmenter", sortie)
            self.assertEqual(sorted(os.listdir(f"{d}/apres/{SUJET}/atlas")),
                             ["masque.nii.gz", "ref_vers_atlas.tfm", "s2s.nii.gz", "s2v_h0.nii.gz", "s2v_h0.reg.txt", "seg_s2v_h0.nii.gz"])

    def test_autre_reference_refusee(self):
        with tempfile.TemporaryDirectory() as d:
            self.preparer(d, reference="autre")
            with self.assertRaises(SystemExit):
                m.reprendre(types.SimpleNamespace(avant=f"{d}/avant", apres=f"{d}/apres", sujets=[SUJET]))


class TestComparer(unittest.TestCase):
    def test_lecture(self):
        entete = "part\tconcurrent\tsujets\tmediane\tetendue_graines\tmeme_signe\tnette\tdetail\n"
        part = lambda nom, x, med, nette: f"{nom}\t{x}\t6\t{med}\t0.04\t5\t{nette}\t\n"
        q4 = "sujet\tcase\ttrous_pct\tcorrelation_recalage\tevaluable\n" + "".join(f"{SUJET}\ts2s_g{g}\t0.0\t1\t1\n" for g in (1, 2, 3))
        q3 = f"sujet\tcase\treplis\treplis_evaluables\trecalages_sous_0.9\tq3_dice_replis\n{SUJET}\ts2v\t3\t3\t0\t0.9\n"
        with tempfile.TemporaryDirectory() as d:
            ecrire(f"{d}/a/q3_parts.tsv", entete + part("total", "nesvor", -0.01, 0) + part("mouvement", "nesvor", -0.05, 1)
                   + part("total", "niftymic", -0.05, 1) + part("reconstruction", "niftymic", 0.01, 0) + part("total", "svrtk", -0.05, 1))
            ecrire(f"{d}/b/q3_parts.tsv", entete + part("total", "nesvor", 0.01, 0) + part("mouvement", "nesvor", -0.06, 1)
                   + part("total", "niftymic", 0.05, 1))
            for x, nesvor, nifty in (("a", 0.25, 0.05), ("b", 0.05, 0.09)):
                ecrire(f"{d}/{x}/q4_cases.tsv", q4 + f"{SUJET}\tnesvor\t{nesvor}\t1\t1\n{SUJET}\tniftymic\t{nifty}\t1\t1\n")
                ecrire(f"{d}/{x}/q3_cases.tsv", q3 + f"{SUJET}\tnesvor\t3\t3\t0\t{'0.9000' if x == 'a' else 'nan'}\n")
            sortie = muet(m.comparer, avant=f"{d}/a", apres=f"{d}/b", sortie=f"{d}/s")
            # non nette des deux côtés : un signe qui bascule n'est pas un changement ; nette de signe opposé en est un
            self.assertEqual([(r["part"], r["concurrent"], r["change"]) for r in lire(f"{d}/s/comparaison_q3_parts.tsv")],
                             [("total", "nesvor", "0"), ("mouvement", "nesvor", "0"), ("total", "niftymic", "1"), ("reconstruction", "niftymic", "absente")])
            self.assertEqual([(r["case"], r["change"]) for r in lire(f"{d}/s/comparaison_q4.tsv")], [("nesvor", "1"), ("niftymic", "0")])
            self.assertEqual([(r["case"], r["q3_avant"], r["q3_apres"]) for r in lire(f"{d}/s/comparaison_q3_cases.tsv")], [("nesvor", "0.9000", "n/a")])
            self.assertIn(f"conclusions changées : total niftymic, trous {SUJET} nesvor", sortie)


if __name__ == "__main__":
    unittest.main()
