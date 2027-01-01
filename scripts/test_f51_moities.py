"""Tests de `f51_moities.py` sur des données fabriquées. Lancer : `python3 -B -m unittest scripts/test_f51_moities.py -v`."""

import contextlib
import csv
import io
import json
import os
import sys
import tempfile
import types
import unittest

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import f51_moities as m
from controle_anatomique import controle

AX, COR, SAG = np.eye(3)[2], np.eye(3)[1], np.eye(3)[0]


def lire(chemin):
    with open(chemin) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def muet(fonction, *a):
    with contextlib.redirect_stdout(io.StringIO()) as sortie:
        fonction(*a)
    return sortie.getvalue()


def seances(n=120):
    """n sujets, dont un sur dix avec deux séances, plus des séances à écarter (7 piles, sans âge, sans référence)."""
    r = lambda i, e, **k: {"id": f"sub-{i:03d}_ses-{e}", "sujet": f"sub-{i:03d}", "age": str(21 + 17 * i / n), "note": "4" if i % 3 else "3", "n_piles": "6", "piles": "x", "reference": "y", **k}
    s = [r(i, 1) for i in range(n)] + [r(i, 2) for i in range(0, n, 10)]
    return s + [r(900, 1, n_piles="7"), r(901, 1, age=""), r(902, 1, reference=""), r(903, 1, note="n/a")]


class Tirage(unittest.TestCase):
    def test_tirage(self):
        t = m.tirage(seances(), 4, 60)
        self.assertEqual([c for c, _, _ in t], [f"p{i:02d}" for i in range(1, 5)] + [f"e{i:02d}" for i in range(1, 61)])
        sujets = [r["sujet"] for _, _, r in t]
        self.assertEqual(len(set(sujets)), 64, "un sujet n'est tiré qu'une fois, pilote compris")
        self.assertFalse({"sub-900", "sub-901", "sub-902", "sub-903"} & set(sujets))
        self.assertEqual(len({(float(r["note"]) >= 4, float(r["age"]) > 29.4) for _, _, r in t[:4]}), 4, "le pilote couvre âge × note")
        basses = sum(float(r["note"]) < 4 for _, _, r in t[4:])
        self.assertTrue(18 <= basses <= 22, f"note basse : un tiers attendu, {basses} sur 60")
        self.assertEqual(len({s for _, s, _ in t[4:]}), 6)

    def test_ordre_des_lignes_sans_effet(self):
        a = [(c, r["id"]) for c, _, r in m.tirage(seances(), 4, 30)]
        self.assertEqual(a, [(c, r["id"]) for c, _, r in m.tirage(seances()[::-1], 4, 30)])

    def test_trop_peu(self):
        with self.assertRaises(SystemExit):
            m.tirage(seances(20), 4, 60)

    def test_cle_de_seance(self):
        self.assertEqual([m.seance_de(t) for t in ("ses-01 fetal", "2", "scan ses-2", "", None, "note")], ["1", "2", "2", None, None, None])

    def test_inventaire(self):
        with tempfile.TemporaryDirectory() as d:
            for e in (1, 2):
                a = f"{d}/image03/sub-A/ses-{e}/anat"
                os.makedirs(a)
                for i in range(6):
                    for suffixe in ("", "_rec-phase"):
                        open(f"{a}/sub-A_ses-{e}{suffixe}_run-{i:02d}_T2w.nii.gz", "w").close()
            for e, r in ((1, "SVR"), (1, "nativeSVR"), (1, "corSVR"), (2, "nativeSVR")):
                open(f"{d}/image03/sub-A/ses-{e}/anat/sub-A_ses-{e}_rec-{r}_T2w.nii.gz", "w").close()
            with open(f"{d}/fsi01.txt", "w") as f:
                f.write('"src_subject_id"\t"scan_validation"\t"fscan_ga_at_scan"\n"d"\t"d"\t"d"\n"sub-A"\t"1"\t"24.5"\n"sub-A"\t"2"\t"30"\n')
            with open(f"{d}/fiqc01.txt", "w") as f:
                f.write('"src_subject_id"\t"comments_misc"\t"t2_svr_qc"\n"d"\t"d"\t"d"\n"sub-A"\t"ses-1"\t"4"\n"sub-A"\t"ses-2"\t"3.5"\n')
            muet(m.inventaire, types.SimpleNamespace(paquet=d, sortie=f"{d}/s.tsv"))
            s = lire(f"{d}/s.tsv")
            self.assertEqual([(r["age"], r["note"], r["n_piles"], bool(r["reference"])) for r in s], [("24.5", "4", "6", True), ("30", "3.5", "6", False)])


class Decoupages(unittest.TestCase):
    def test_couverture(self):
        self.assertAlmostEqual(m.couverture([AX, AX, AX]), 0)
        self.assertAlmostEqual(m.couverture([AX, AX, SAG]), 1)
        self.assertAlmostEqual(m.couverture([AX, COR, SAG]), 2)
        self.assertAlmostEqual(m.couverture([AX, -AX, SAG]), 1, msg="le sens de la normale ne compte pas")

    def test_choix(self):
        d = m.decoupages([AX, AX, COR, COR, SAG, SAG])
        self.assertEqual([c[0] for c in d], [2, 2])
        for _, a, b in d:
            self.assertEqual(sorted(a + b), list(range(6)))
            self.assertEqual({i // 2 for i in a}, {0, 1, 2}, "un plan de chaque par moitié")
        self.assertNotEqual(d[0][1], d[1][1])

    def test_trois_axiales_trois_sagittales(self):
        for _, a, b in m.decoupages([AX, AX, AX, SAG, SAG, SAG]):
            self.assertIn(sum(i < 3 for i in a), (1, 2), "jamais trois piles parallèles ensemble")

    def test_piles_paralleles(self):
        self.assertEqual(m.decoupages([AX] * 5 + [SAG]), [], "une moitié n'aurait que des piles parallèles")

    def test_normale_oblique(self):
        a = np.eye(4)
        c, s = np.cos(0.5), np.sin(0.5)
        a[:3, :3] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ np.diag([1.1, 1.09, 1.1])
        np.testing.assert_allclose(m.normale(a), [0, -s, c], atol=1e-12)


class Statistiques(unittest.TestCase):
    def test_apd(self):
        self.assertAlmostEqual(m.apd(90, 110), 20)
        self.assertAlmostEqual(m.apd(110, 90), 20)

    def test_icc(self):
        # Shrout et Fleiss 1979, tableau 2 : ICC(2,1) = 0,29
        x = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
        self.assertAlmostEqual(m.icc21(x), 0.29, places=2)

    def test_holm(self):
        np.testing.assert_allclose(m.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_verdict(self):
        self.assertEqual([m.verdict(*i) for i in ((0.2, 0.9), (-0.9, -0.2), (-0.2, 0.9), (-0.4, 0.4), (0.1, 0.4))],
                         ["s2s plus reproductible", "s2s moins reproductible", "indécis", "équivalent", "équivalent"])

    def test_comparer(self):
        rng = np.random.default_rng(1)
        codes = [f"e{i:02d}" for i in range(40)]
        par_code = {c: {("s2s", k): 2 + 0.1 * rng.normal() for k in "12"} for c in codes}
        for i, c in enumerate(codes):
            if i:  # la première séance manque à l'outil
                par_code[c][("svrtk", "1")] = par_code[c][("s2s", "1")] + 2 + 0.1 * rng.normal()
                par_code[c][("nesvor", "1")] = par_code[c][("s2s", "1")] + 0.1 * rng.normal()
        del par_code[codes[5]][("s2s", "1")], par_code[codes[5]][("s2s", "2")]
        r = {x["outil"]: x for x in m.comparer(par_code, m.OUTILS, codes)}
        self.assertEqual(set(r), {"svrtk", "nesvor"})
        self.assertEqual((r["svrtk"]["seances"], r["svrtk"]["s2s_seul_evaluable"], r["svrtk"]["outil_seul_evaluable"]), (38, 1, 1))
        self.assertAlmostEqual(r["svrtk"]["difference_moyenne"], 2, delta=0.1)
        self.assertEqual((r["svrtk"]["verdict"], r["nesvor"]["verdict"]), ("s2s plus reproductible", "équivalent"))


class Execution(unittest.TestCase):
    def test_executer(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(m.executer(["bash", "-c", "exit 3"], f"{d}/j", 10)[0], 3)
            code, duree, _ = m.executer(["bash", "-c", "sleep 30"], f"{d}/j", 0.5)
            self.assertEqual(code, 124)
            self.assertLess(duree, 10)


class Chaine(unittest.TestCase):
    """Préparer, reconstruire (faux medx), agréger : le chemin complet sauf la segmentation, écrite à la main."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        d = self.d = self._tmp.name
        self.addCleanup(self._tmp.cleanup)
        piles = []
        for i in range(6):
            r = np.eye(3) if i < 3 else np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0.0]])
            a = np.eye(4)
            a[:3, :3] = r * [1.1, 1.09, 1.1]
            nib.save(nib.Nifti1Image(np.random.default_rng(i).random((8, 8, 6), np.float32), a), f"{d}/s{i}.nii.gz")
            piles.append(f"{d}/s{i}.nii.gz")
        nib.save(nib.Nifti1Image(np.ones((4, 4, 4), np.float32), np.eye(4)), f"{d}/ref.nii.gz")
        self.T = f"{d}/travail"
        m.ecrire(f"{self.T}/tirage.tsv", ["code", "piles", "reference"], [{"code": c, "piles": ";".join(piles), "reference": f"{d}/ref.nii.gz"} for c in ("e01", "e02", "e03")])
        # faux medx : `fetalbet` rend un masque à îlot ; `svr recon` écrit un volume, sauf en s2v où il échoue
        faux = f"{d}/medx"
        with open(faux, "w") as f:
            f.write(f"""#!{sys.executable}
import sys, numpy as np, nibabel as nib
a = sys.argv[1:]
if a[0] == "fetalbet":
    im = nib.load(a[2]); v = np.zeros(im.shape, np.uint8); v[2:6, 2:6, 1:4] = 1; v[0, 0, 5] = 1
    nib.save(nib.Nifti1Image(v, im.affine), a[4])
else:
    if "s2v" in a: sys.exit(1)
    nib.save(nib.Nifti1Image(np.random.rand(4, 4, 4).astype(np.float32), np.eye(4)), a[a.index("--output") + 1])
""")
        os.chmod(faux, 0o755)
        self.args = types.SimpleNamespace(travail=self.T, codes=["e01", "e02", "e03"], outils=["s2s", "s2v"], decoupages=2, epaisseur=2.2, medx=faux, medx_gpu=faux, memoire_docker="40g",
                                          delai_h=1, paralleles=4, reessayer=False, partiel=False, pilote=False, sortie=f"{d}/S")

    def segmenter(self, decalage):
        """Segmentations fabriquées : cortex de 1000 voxels, plus `decalage` voxels dans les moitiés b ; cervelet en bas en arrière."""
        for c in self.args.codes:
            A = f"{self.T}/{c}/{m.SEG}/atlas"
            os.makedirs(A, exist_ok=True)
            for h in range(4):
                s = np.zeros((40, 40, 40), np.int16)
                s[10:20, 15:25, 25:35] = 3
                if h % 2:
                    s[25, :decalage, 30] = 4
                s[10:20, 2:12, 2:12], s[20:30, 2:12, 2:12] = 11, 12
                s[18:22, 15:19, 2:8] = 10
                nib.save(nib.Nifti1Image(s, np.eye(4)), f"{A}/seg_s2s_h{h}.nii.gz")
                with open(f"{A}/s2s_h{h}.reg.txt", "w") as f:
                    f.write("avance sur la meilleure autre solution 0.200\ncorrélation avec la référence 0.45\n")

    def test_chaine(self):
        muet(m.preparer, self.args)
        e = f"{self.T}/e01/entrees"
        with open(f"{e}/pile_0.json") as f:
            self.assertEqual(json.load(f)["SliceThickness"], 2.2)
        self.assertEqual(int(np.asarray(nib.load(f"{e}/masque_0.nii.gz").dataobj).sum()), 48, "îlot retiré")
        self.assertEqual(len(m.moities(self.T, "e01", 2)), 4)
        self.assertEqual([h for _, h, _ in m.moities(self.T, "e01", 1)], [0, 1])
        muet(m.reconstruire, self.args)
        v = f"{self.T}/e01/recon/s2s_1a/volume.nii.gz"
        avant = os.stat(v).st_mtime_ns
        self.assertTrue(os.path.exists(f"{self.T}/e01/recon/s2v_1a/echec.txt"))
        self.assertEqual(muet(m.reconstruire, self.args), "", "rien à refaire : ni les volumes, ni les échecs")
        self.assertEqual(os.stat(v).st_mtime_ns, avant)
        with self.assertRaises(SystemExit, msg="une moitié non segmentée n'est pas un échec d'outil"):
            muet(m.agreger, self.args)
        self.segmenter(20)
        muet(m.agreger, self.args)
        r = [x for x in lire(f"{self.d}/S/resume.tsv") if x["structure"] == "cortex"]
        self.assertEqual([x["outil"] for x in r], ["s2s"])
        self.assertAlmostEqual(float(r[0]["apd_moyen"]), 200 * 20 / 2020, places=3)
        self.assertEqual({x["statut"] for x in lire(f"{self.d}/S/cas.tsv") if x["outil"] == "s2v"}, {"pas de volume"})
        self.assertEqual(len(lire(f"{self.d}/S/durees.tsv")), 24)

    def test_exclusions(self):
        muet(m.preparer, self.args)
        muet(m.reconstruire, self.args)
        self.segmenter(0)
        A = f"{self.T}/e01/{m.SEG}/atlas"
        with open(f"{A}/s2s_h0.reg.txt", "w") as f:
            f.write("avance sur la meilleure autre solution 0.049\ncorrélation avec la référence 0.95\n")
        with open(f"{A}/s2s_h2.reg.txt", "w") as f:
            f.write("volume vide ou illisible\ncorrélation avec la référence nan\n")
        os.remove(f"{A}/seg_s2s_h2.nii.gz")
        nib.save(nib.Nifti1Image(np.full((9, 9, 9), 3, np.int16), np.eye(4)), f"{A}/seg_s2s_h3.nii.gz")
        muet(m.agreger, self.args)
        st = {x["moitie"]: x["statut"] for x in lire(f"{self.d}/S/cas.tsv") if x["code"] == "e01" and x["outil"] == "s2s"}
        self.assertEqual(st, {"1a": "placement ambigu", "1b": "ok", "2a": "placement ambigu", "2b": "contrôle anatomique"})
        self.assertFalse([x for x in lire(f"{self.d}/S/apd.tsv") if x["code"] == "e01"])
        with open(f"{A}/s2s_h1.reg.txt", "w") as f:
            f.write("Traceback\nRuntimeError: 0.95\n")
        with self.assertRaises(SystemExit, msg="un placement interrompu n'est pas un échec de l'outil"):
            muet(m.agreger, self.args)

    def test_petit_cervelet(self):
        """1,9 mL de cervelet pour 97 mL (22,7 SA) : refusé à 2 mL, accepté en proportion ; sans cervelet ou renversé, refusé."""
        s = np.zeros((60, 60, 60), np.int16)
        s[10:50, 10:50, 20:50] = 3
        s[20:30, 12:22, 10:19], s[30:40, 12:22, 10:19] = 11, 12
        s[28:32, 25:29, 10:18] = 10
        f = f"{self.d}/petit.nii.gz"
        for v, attendu in ((s, (False, True)), (s[:, :, ::-1], (False, False)), (np.where((s == 11) | (s == 12), 0, s), (False, False))):
            nib.save(nib.Nifti1Image(v, np.eye(4)), f)
            self.assertEqual((controle(f)[0], controle(f, m.PART_CERVELET)[0]), attendu)

    def test_volume_incomplet(self):
        muet(m.preparer, self.args)
        muet(m.reconstruire, self.args)
        self.segmenter(0)
        v = np.zeros((4, 4, 4), np.float32)
        v[0, 0, :] = 1  # 4 mm³ contre 63 mm³ de masque
        nib.save(nib.Nifti1Image(v, np.eye(4)), f"{self.T}/e02/recon/s2s_1a/volume.nii.gz")
        os.remove(f"{self.T}/e02/{m.SEG}/atlas/seg_s2s_h0.nii.gz")
        self.assertAlmostEqual(m.part_reconstruite(self.args, "e02", "s2s", "1a"), 4 / (48 * 1.1 * 1.09 * 1.1), places=5)
        muet(m.agreger, self.args)
        st = {(x["code"], x["moitie"]): x["statut"] for x in lire(f"{self.d}/S/cas.tsv") if x["outil"] == "s2s"}
        self.assertEqual({k for k, x in st.items() if x == "volume incomplet"}, {("e02", "1a")})
        self.assertEqual(st["e02", "1b"], "ok")

    def test_pilote_sans_comparaison(self):
        muet(m.preparer, self.args)
        muet(m.reconstruire, self.args)
        self.segmenter(5)
        self.args.pilote = True
        muet(m.agreger, self.args)
        self.assertFalse(os.path.exists(f"{self.d}/S/comparaisons.tsv"))

    def test_volume_tronque(self):
        muet(m.preparer, self.args)
        f = f"{self.d}/t.nii.gz"
        nib.save(nib.Nifti1Image(np.random.rand(20, 20, 20), np.eye(4)), f)
        self.assertTrue(m.lisible(f))
        with open(f, "rb") as g:
            brut = g.read()
        with open(f, "wb") as g:
            g.write(brut[: len(brut) // 2])
        self.assertFalse(m.lisible(f))

    def test_epaisseur_transmise(self):
        a = types.SimpleNamespace(**vars(self.args), python_nesvor="p", nesvor="n", python_gsvr="p", gsvr="g")
        for o in m.OUTILS:
            c = m.commande(a, o, "d", ["a", "b", "c"], ["x", "y", "z"])
            attendu = ["--slice-thickness", "auto"] if o in ("s2s", "s2v") else ["--epaisseur", "2.2"]
            self.assertIn(attendu, [c[i : i + 2] for i in range(len(c))], o)
            self.assertEqual("--stack-rotation-search" in c, o in ("s2s", "s2v"), o)
        for o in ("svrtk", "niftymic"):
            c = m.commande(a, o, "d", ["a"], ["x"])
            self.assertEqual((c[c.index("--conteneur") + 1], c[c.index("--memoire") + 1]), (m.conteneur("d"), "40g"))
        c = m.commande(a, "niftymic", "d", ["a"], ["x"])
        self.assertEqual(c[c.index("--resolution") + 1], "0.8", "1 mm par défaut, les autres outils sont à 0,8 mm")


if __name__ == "__main__":
    unittest.main()
