"""Tests de la règle de décision de `depart_svort.py` : python scripts/test_depart_svort.py"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from depart_svort import decision, resumer  # noqa: E402


def r(q2=0.05, etendue=0.03, juge=0.02, ok=True):
    return {"delta_q2": q2, "etendue_q2": etendue, "delta_juge": juge, "reseau_ok": ok}


calme = r(0.0, 0.001, 0.0)
assert decision([r(), r()], [calme]) == "gain"
assert decision([r(), r(q2=0.02)], [calme]) == "indécis", "ΔQ2 sous l'étendue entre graines"
assert decision([r(), r(juge=0.005)], [calme]) == "indécis", "le juge doit suivre"
assert decision([r(), r(juge=-0.02)], [calme]) == "perte"
assert decision([r(), r()], [r(-0.02, 0.001, 0.0)]) == "indécis", "un témoin dégradé interdit le gain"
assert decision([r(), r()], [r(ok=False)]) == "réseau inutilisable"
assert decision([r(), r(juge=float("nan"))], [calme]) == "incomplet"
assert decision([r()], []) == "incomplet"

m = {}
for bras, q2, juge in (("entete", (0.60, 0.62, 0.61), 0.70), ("svort", (0.70, 0.74, 0.72), 0.73), ("entete_libre", (0.64, 0.65, 0.66), 0.75), ("svort_libre", (0.80, 0.80, 0.80), 0.74)):
    m |= {f"{bras}_g{g}": {"q2": q, "juge": juge} for g, q in enumerate(q2, 1)}
m |= {"svort_fige": {"q2": 0.5}, "identite": {"q2": 0.3}}


def proche(s, q2, etendue, juge):
    return s["reseau_ok"] and max(abs(s["delta_q2"] - q2), abs(s["etendue_q2"] - etendue), abs(s["delta_juge"] - juge)) < 1e-9


assert proche(resumer(m, "svort"), 0.11, 0.04, 0.03)
assert proche(resumer(m, "svort_libre"), 0.15, 0.02, -0.01), "la meilleure des deux références compte, pour chaque mesure"
print("ok")
