"""Tests de `run_nesvor.py` avec un faux NeSVoR. Lancer : `python3 -B -m unittest scripts/test_run_nesvor.py -v`."""

import os
import subprocess
import sys
import tempfile
import unittest

import nibabel as nib
import numpy as np

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_nesvor.py")
# Même refus que NeSVoR 0.5.0 (svr/reconstruction.py), puis chaque coupe à masque non vide, sans mouvement, axe x retourné si le déterminant est négatif.
FAUX = '''
import os, sys
import nibabel as nib, numpy as np
a = sys.argv
i, j, k = a.index("--input-stacks"), a.index("--stack-masks"), a.index("--registration")
d = a[a.index("--output-slices") + 1]
temoin = a[a.index("--output-volume") + 1]
n = 0
for s, (p, q) in enumerate(zip(a[i + 1:j], a[j + 1:k])):
    im, ma = nib.load(p), nib.load(q)
    r = np.linalg.norm(im.affine[:3, :3], axis=0)
    assert abs(r[0] - r[1]) < 1e-3, "input slices should be isotropic!"
    assert np.abs(im.affine - ma.affine).max() < 1e-3
    nib.save(im, temoin.replace("nesvor.nii.gz", f"recu_{s}.nii.gz"))
    for c in range(im.shape[2]):
        if ma.get_fdata()[:, :, c].any():
            f = -1 if np.linalg.det(im.affine[:3, :3]) < 0 else 1
            A = im.affine @ np.array([[f, 0, 0, im.shape[0] - 1 if f < 0 else 0], [0, 1, 0, 0], [0, 0, 1, c], [0, 0, 0, 1.0]])
            nib.save(nib.Nifti1Image(im.get_fdata()[::f, :, c:c + 1], A), f"{d}/{n}.nii.gz")
            n += 1
nib.save(im, temoin)
'''


def rotation(axe, degres):
    a = np.radians(degres)
    i, j = [(1, 2), (2, 0), (0, 1)][axe]
    r = np.eye(3)
    r[i, i] = r[j, j] = np.cos(a)
    r[i, j], r[j, i] = -np.sin(a), np.sin(a)
    return r


class PixelsPresqueCarres(unittest.TestCase):
    def passage(self, pixels, signe=1):
        with tempfile.TemporaryDirectory() as t:
            os.makedirs(f"{t}/nesvor/cli")
            for f, texte in (("__init__.py", ""), ("cli/__init__.py", ""), ("cli/main.py", FAUX)):
                with open(f"{t}/nesvor/{f}", "w") as g:
                    g.write(texte)
            affine = np.eye(4)
            affine[:3, :3] = rotation(0, 20) @ rotation(2, 35) @ np.diag([signe * pixels[0], pixels[1], 1.1])
            affine[:3, 3] = [-30, 12, 5]
            image = np.random.default_rng(0).integers(0, 900, (31, 40, 6)).astype(np.int16)
            masque = np.zeros((31, 40, 6), np.uint8)
            masque[8:20, 10:30, 1:5] = 1
            nib.save(nib.Nifti1Image(image, affine), f"{t}/s.nii.gz")
            nib.save(nib.Nifti1Image(masque, affine), f"{t}/m.nii.gz")
            r = subprocess.run([sys.executable, "-W", "ignore", SCRIPT, "--stacks", f"{t}/s.nii.gz", "--masques", f"{t}/m.nii.gz", "--sortie", f"{t}/o", "--nesvor", t], capture_output=True, text=True)
            if r.returncode:
                return r, None, None, None, None
            recu = nib.load(f"{t}/o/recu_0.nii.gz")
            self.assertFalse(os.path.exists(f"{t}/o/entree"), "copies effacées")
            np.testing.assert_array_equal(recu.get_fdata(), image)
            poses = np.loadtxt(f"{t}/o/poses_nesvor.tsv", ndmin=2)
            return r, affine, recu.affine, recu.shape, poses

    def test_dhcp(self):
        for signe in (1, -1):  # en-têtes du dHCP, puis de Marseille
            with self.subTest(signe=signe):
                self.presque_carres(signe)

    def presque_carres(self, signe):
        r, avant, apres, forme, poses = self.passage((1.0959, 1.0933), signe)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        a, b = np.linalg.norm(avant[:3, :3], axis=0), np.linalg.norm(apres[:3, :3], axis=0)
        self.assertAlmostEqual(b[0], b[1], places=6)
        self.assertAlmostEqual(b[0] * b[1] * b[2], a[0] * a[1] * a[2], places=5, msg="volume du voxel conservé")
        for k in range(forme[2]):
            c = [(forme[0] - 1) / 2, (forme[1] - 1) / 2, k, 1]
            np.testing.assert_allclose(avant @ c, apres @ c, atol=1e-4)
        coins = np.array([[0, 0, 0, 1], [forme[0] - 1, forme[1] - 1, 0, 1]]).T
        self.assertLess(np.abs((avant - apres) @ coins).max(), 0.0013 * 40 * 1.1)
        self.assertEqual(len(poses), 4)
        np.testing.assert_allclose(poses[:, 2:].reshape(-1, 4, 4), np.tile(np.eye(4), (4, 1, 1)), atol=1e-3)

    def test_carres_inchanges(self):
        r, avant, apres, _, _ = self.passage((1.1, 1.1005))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        np.testing.assert_allclose(avant, apres, atol=1e-6)
        self.assertNotIn("comme carrés", r.stdout)

    def test_trop_loin_du_carre(self):
        r = self.passage((1.1, 1.2))[0]
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("trop loin du carré", r.stderr)


if __name__ == "__main__":
    unittest.main()
