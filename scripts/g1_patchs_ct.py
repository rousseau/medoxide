"""Critère 6 de G1, mesure par les patchs du CT (docs/ULF.md, décision du 2026-12-07, 11:15 UTC) : composantes de phase
des patchs du fantôme, avant et après la GNL (« two-step », l ≥ 2), comme l'ajustement de Lucile (fmi `main`,
`jungle/lucile/distortion_correction/gnl_clean`, `run_fit.group_features`, itération 0).

    python scripts/g1_patchs_ct.py <fmi> <modele.json> <ct.nii.gz> <dossier de paire> [<dossier de paire> …]

Diagnostic de pose (décision du 2026-12-07, 14:19 UTC) : `G1_POSE_BASE="<paire>:<paire de base>,…"` impose à une paire
l'orientation (rotation, miroir) trouvée sur la paire de base, recherche réduite à ± `G1_POSE_DEG` degrés (défaut 10)
autour de x ; les paires de base doivent être listées avant.

Dossier de paire : sorties de `ulf_gnl_plan` (`etape1.h5` : u complexe, axes natifs ; `u.nii.gz` : pas dans l'ordre
x, y, z ; `info.txt` : plan).
"""
import json
import sys
from pathlib import Path

import os

import h5py
import nibabel as nib
import numpy as np

fmi, modele, ct = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
G = fmi / "jungle/lucile/distortion_correction/gnl_clean"
sys.path.insert(0, str(G))
from gnlcal import data, features  # noqa: E402
from gnlcal.correct import correct_volume  # noqa: E402
from gnlcal.harmonics import displacement  # noqa: E402

cfg = json.loads((G / "config.json").read_text())
m, X_LIMITE = cfg["matching"], cfg["validation"]["imaging_limit_x_mm"]
template, ct_affine, feats = data.ct_template_and_features(ct, cfg["ct"], m["fine_patch_mm"])
ijk = feats[["i", "j", "k"]].to_numpy(float)
d2 = displacement(json.loads(Path(modele).read_text()), l_min=2)


def scanner(u, plan):
    ordre = plan + ({"x", "y", "z"} - set(plan)).pop()
    perm = [ordre.index(c) for c in "xyz"]
    return np.transpose(u, perm), "xyz".index(plan[0])


BASES = dict(x.split(":") for x in os.environ.get("G1_POSE_BASE", "").split(",") if x)
POSE_DEG = float(os.environ.get("G1_POSE_DEG", "10"))
POSES = {}  # (paire, image) -> (t, miroir)


def mesurer(image, voxel, ro, base=None):
    """Pose (48 orientations, ou autour de `base` = (rotation, miroir)) puis patchs ; rend (positions mesurées,
    positions du CT posé, raisons, (t, miroir))."""
    mask = np.ones(image.shape, dtype=bool)
    mag = features.apodize(image, m["apodization_sigma_vox"])
    fov = voxel * np.array(image.shape)
    shape = tuple(int(round(f / 2)) for f in fov)
    mean = features.to_grid(mag / np.percentile(mag, 99), voxel, shape, np.full(3, 2.0))
    score = features.pose_score(template, ijk, mag, voxel, mask, ro, m, cfg["pose"]["score_min_ncc"])
    if base is None:
        t, mirror, _ = features.find_pose(template, ct_affine, mean, 2.0, cfg["pose"], score, None, 180.0)
    else:
        t, mirror, _ = features.find_pose(template, ct_affine, mean, 2.0, cfg["pose"], score, base, POSE_DEG)
    work = features.mirror_flip(mirror) @ ct_affine
    p0 = nib.affines.apply_affine(t @ work, ijk)
    spec = features.fine_spectrum(
        features.warp_to_scanner(template, work, t, None, tuple(int(round(f)) for f in fov), np.full(3, features.FINE_MM)))
    tm = features.ScanTemplate(spec, image.shape, voxel, mask, m["apodization_sigma_vox"])
    level1 = features.level1_subset(p0, m["coarse_cell_mm"])
    r = features.measure_volume(mag, tm, voxel, None, p0, level1, m, ro)
    return r["pos"], p0, r["reason"], (t, mirror)


print("paire\timage\tpatchs\tRMS_phase_mm\tcorr_d\tbase")
for d in map(Path, sys.argv[4:]):
    plan = dict(l.split("\t", 1) for l in (d / "info.txt").read_text().splitlines())["plan"]
    with h5py.File(d / "etape1.h5") as f:
        u = f["u"][()]
    u, ro = scanner(u, plan)
    voxel = np.abs(np.diag(nib.load(d / "u.nii.gz").affine)[:3])
    ug, _, _ = correct_volume(u, voxel, d2)
    phase = [a for a in range(3) if a != ro]
    rms = {}
    for nom, img in (("u", u), ("u_gnl", ug)):
        base = None
        if d.name in BASES:
            t_b, mir_b = POSES[(BASES[d.name], nom)]
            base = (t_b[:3, :3], mir_b)
        pos, p0, raison, pose = mesurer(img, voxel, ro, base)
        POSES[(d.name, nom)] = pose
        ok = (raison == 0) & (p0[:, 0] <= X_LIMITE)
        res = (pos - p0)[ok][:, phase]
        rms[nom] = np.sqrt((res ** 2).mean())
        pred = d2(p0[ok])[:, phase]
        corr = np.corrcoef(res.ravel(), pred.ravel())[0, 1]
        print(f"{d.name}\t{nom}\t{ok.sum()}\t{rms[nom]:.3f}\t{corr:+.3f}\t{BASES.get(d.name, '')}", flush=True)
    tenu = rms["u_gnl"] <= 0.85 * rms["u"]
    print(f"{d.name}\tcritère\t\t{rms['u_gnl'] / rms['u']:.3f}\t{'tenu' if tenu else 'NON TENU'}", flush=True)
