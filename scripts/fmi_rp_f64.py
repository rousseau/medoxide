"""Diagnostic du critère 5 de G1 (docs/ULF.md, décision du 2026-12-07) : passe en float64 les coordonnées de R_p de fmi
(`mo_operators._grid`, `Resampler` : grille, poids de la GNL, `grid_sample` direct et adjoint ; `GnlNative._interp`
suit le type de la grille), dans une COPIE de fmi @ bea9a12 (`git archive`), jamais dans un dépôt. Sorties de R_p
ramenées en float32 comme avant ; l'initialisation (`grid_inv`) reste en float32.

    python scripts/fmi_rp_f64.py <copie>/jungle/francois/super_resolution/mo_operators.py
"""
import sys

p = sys.argv[1]
s = open(p).read()
REMPLACEMENTS = [
    ("    axes = [(torch.arange(n, device=dev, dtype=torch.float32) - n // 2) * h for n, h in zip(shape_out, so)]\n",
     "    axes = [(torch.arange(n, device=dev, dtype=torch.float64) - n // 2) * h for n, h in zip(shape_out, so)]\n"
     "    m, t = m.double(), t.double()  # diagnostic f64\n"),
    ("            axes = [(torch.arange(n, device=m.device, dtype=torch.float32) - n // 2) * h\n",
     "            axes = [(torch.arange(n, device=m.device, dtype=torch.float64) - n // 2) * h\n"),
    ("dim=-1)).float()\n", "dim=-1)).double()  # diagnostic f64\n"),
    ("        self.grid_inv = _grid(mi, -(mi @ t), self.shape_ref, self.shape_nat, spacing_ref, spacing_nat)\n",
     "        self.grid_inv = _grid(mi, -(mi @ t), self.shape_ref, self.shape_nat, spacing_ref, spacing_nat).float()\n"),
    ("        v = F.grid_sample(u.float()[None, None], self.grid, mode=\"bilinear\", padding_mode=\"zeros\",\n"
     "                          align_corners=True)[0, 0]\n"
     "        return v if self.weight is None else v * self.weight\n",
     "        v = F.grid_sample(u.double()[None, None], self.grid, mode=\"bilinear\", padding_mode=\"zeros\",\n"
     "                          align_corners=True)[0, 0]  # diagnostic f64\n"
     "        v = v if self.weight is None else v * self.weight\n"
     "        return v if u.dtype == torch.float64 else v.float()\n"),
    ("        x = torch.zeros(self.shape_ref, device=v.device, dtype=torch.float32, requires_grad=True)\n"
     "        with torch.enable_grad():\n"
     "            y = self.forward(x)\n"
     "            (g,) = torch.autograd.grad(y, x, grad_outputs=v.float())\n",
     "        x = torch.zeros(self.shape_ref, device=v.device, dtype=torch.float64, requires_grad=True)\n"
     "        with torch.enable_grad():\n"
     "            y = self.forward(x)\n"
     "            (g,) = torch.autograd.grad(y, x, grad_outputs=v.double())\n"
     "        g = g.float()  # diagnostic f64\n"),
]
for a, b in REMPLACEMENTS:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
open(p, "w").write(s)
print("mo_operators.py : R_p en float64")
