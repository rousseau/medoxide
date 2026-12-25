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

m = {f"entete_g{g}": {"q2": q, "juge": 0.70} for g, q in ((1, 0.60), (2, 0.62), (3, 0.61))}
m |= {f"svort_g{g}": {"q2": q, "juge": 0.73} for g, q in ((1, 0.70), (2, 0.74), (3, 0.72))}
m |= {"svort_fige": {"q2": 0.5}, "identite": {"q2": 0.3}}
s = resumer(m)
assert abs(s["delta_q2"] - 0.11) < 1e-9 and abs(s["etendue_q2"] - 0.04) < 1e-9 and abs(s["delta_juge"] - 0.03) < 1e-9 and s["reseau_ok"]
print("ok")
