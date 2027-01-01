"""Tests de atlas_aligne_dense.py sur une tête fabriquée. Usage : python scripts/test_atlas_aligne_dense.py"""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPTS)
import atlas_aligne_dense as a  # noqa: E402


def image(v, pas, origine=(0.0, 0.0, 0.0)):
    im = sitk.GetImageFromArray(v.astype(np.float32))
    im.SetSpacing([pas] * 3)
    im.SetOrigin(origine)
    return im


def tete(pas=1.6, n=64):
    """Ellipsoïde allongé (40 × 32 × 28 mm) à texture lisse ; zéro dehors, comme une reconstruction masquée."""
    z, y, x = (np.indices((n, n, n)) - n / 2) * pas
    dedans = (x / 32) ** 2 + (y / 40) ** 2 + (z / 28) ** 2 < 1
    t = gaussian_filter(np.random.default_rng(0).standard_normal((n, n, n)), 3)
    return image(np.where(dedans, np.clip(100 + 40 * t / t.std(), 1, None), 0), pas)


class Placement(unittest.TestCase):
    def test_orientation_quelconque(self):
        """Trois orientations tirées au hasard, décalage de 200 mm, bruit et biais : placées à moins de 1° et 0,5 mm."""
        ref = tete()
        c = np.array(ref.TransformContinuousIndexToPhysicalPoint([32.0] * 3))
        for graine in range(3):
            vrai = sitk.Euler3DTransform()  # référence → volume
            vrai.SetCenter(c.tolist())
            vrai.SetMatrix(Rotation.random(random_state=graine).as_matrix().ravel().tolist(), 1e-6)
            vrai.SetTranslation((200.0, -30.0, 12.0))
            grille = image(np.zeros((70, 70, 70)), 1.5, (c + [200, -30, 12] - 52).tolist())
            v = sitk.Resample(ref, grille, vrai.GetInverse(), sitk.sitkLinear, 0.0)
            x = sitk.GetArrayFromImage(v)
            x = np.where(x > 0, x * np.linspace(0.85, 1.15, 70) + np.random.default_rng(graine).normal(0, 8, x.shape), 0)
            im = image(x, 1.5, v.GetOrigin())
            ncc, tx, autre = a.placer(ref, im)
            self.assertLess(a.angle(a.matrice(tx), a.matrice(vrai)), 1.0)
            self.assertLess(np.linalg.norm(np.subtract(tx.TransformPoint(c.tolist()), vrai.TransformPoint(c.tolist()))), 0.5)
            self.assertGreater(ncc, 0.9)
            self.assertFalse(autre > ncc - 0.02)

    def test_reference(self):
        """La référence garde l'orientation de son en-tête ; tissus hors masque effacés ; centres superposés."""
        with tempfile.TemporaryDirectory() as d:
            atlas, x = tete(2.0, 60), sitk.GetArrayFromImage(tete())
            sitk.WriteImage(atlas, f"{d}/atlas.nii.gz")
            masque = (x > 0).astype(np.uint8)
            x[:8] = 500  # cou de la mère
            o = (-300.0, 40.0, 7.0)
            sitk.WriteImage(image(x, 1.6, o), f"{d}/ref.nii.gz")
            m = sitk.GetImageFromArray(masque)
            m.SetSpacing([1.6] * 3)
            m.SetOrigin(o)
            sitk.WriteImage(m, f"{d}/masque.nii.gz")
            subprocess.run([sys.executable, f"{SCRIPTS}/atlas_aligne_dense.py", "--reference", f"{d}/ref.nii.gz", f"{d}/masque.nii.gz", d], check=True, env={**os.environ, "MEDOXIDE_ATLAS": f"{d}/atlas.nii.gz"})
            s = sitk.ReadImage(f"{d}/s2s.nii.gz", sitk.sitkFloat32)
            self.assertEqual(s.GetSize(), atlas.GetSize())
            self.assertLess(sitk.GetArrayFromImage(s).max(), 400)
            self.assertLess(np.linalg.norm(a.centre_de_masse(s) - a.centre_de_masse(atlas)), 1.0)
            _, tx, _ = a.placer(s, image(np.where(masque, x, 0), 1.6, o))
            self.assertLess(a.angle(a.matrice(tx), np.eye(3)), 0.5)

    def test_volume_vide(self):
        with tempfile.TemporaryDirectory() as d:
            sitk.WriteImage(tete(), f"{d}/s2s.nii.gz")
            sitk.WriteImage(image(np.zeros((9, 9, 9)), 1.0), f"{d}/vide.nii.gz")
            r = subprocess.run([sys.executable, f"{SCRIPTS}/atlas_aligne_dense.py", d, f"{d}/vide.nii.gz", f"{d}/sortie.nii.gz"], capture_output=True, text=True)
            self.assertEqual((r.returncode, r.stdout.split()[-1]), (0, "nan"), r.stderr)
            self.assertFalse(os.path.exists(f"{d}/sortie.nii.gz"))


if __name__ == "__main__":
    unittest.main()
