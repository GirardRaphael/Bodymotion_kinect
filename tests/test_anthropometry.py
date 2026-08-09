"""Verification des estimations morphologiques sur des corps synthetiques.

Les points « monde » de MediaPipe sont en metres, origine au bassin. On construit
donc directement des corps de dimensions connues et on verifie que les grandeurs
reconstruites tombent au bon endroit — et surtout que les incertitudes annoncees
englobent la verite.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coach.anthropometry import (Anthropometry, BodyEstimator,  # noqa: E402
                                 age_band, estimate_height, estimate_mass,
                                 measure)
from coach.landmarks import (L_ANKLE, L_EAR, L_ELBOW, L_HIP, L_KNEE,  # noqa: E402
                             L_SHOULDER, L_WRIST, NOSE, Point, R_ANKLE,
                             R_EAR, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER,
                             R_WRIST)

FAIL = []


def check(label, got, want, tol=None):
    ok = abs(got - want) <= tol if tol is not None else got == want
    print(f"  {'OK ' if ok else 'ECHEC'} {label}: {got!r}"
          + (f" (attendu {want!r} +/-{tol})" if tol is not None
             else f" (attendu {want!r})"))
    if not ok:
        FAIL.append(label)


def between(label, got, lo, hi):
    ok = lo <= got <= hi
    print(f"  {'OK ' if ok else 'ECHEC'} {label}: {got:.1f} (attendu {lo}-{hi})")
    if not ok:
        FAIL.append(label)


def world_body(*, thigh=0.45, shank=0.45, torso=0.50, neck_face=0.22,
               ear_nose=0.09, ear_w=0.14, shoulder_w=0.40, hip_w=0.32,
               upper_arm=0.30, forearm=0.26):
    """Corps debout en coordonnees monde (metres, y vers le bas, bassin a 0)."""
    pts = [Point(0.0, 0.0, 0.0, 1.0) for _ in range(33)]
    pts[L_HIP] = Point(-hip_w / 2, 0.0, 0.0, 1.0)
    pts[R_HIP] = Point(hip_w / 2, 0.0, 0.0, 1.0)
    pts[L_KNEE] = Point(-hip_w / 2, thigh, 0.0, 1.0)
    pts[R_KNEE] = Point(hip_w / 2, thigh, 0.0, 1.0)
    pts[L_ANKLE] = Point(-hip_w / 2, thigh + shank, 0.0, 1.0)
    pts[R_ANKLE] = Point(hip_w / 2, thigh + shank, 0.0, 1.0)
    pts[L_SHOULDER] = Point(-shoulder_w / 2, -torso, 0.0, 1.0)
    pts[R_SHOULDER] = Point(shoulder_w / 2, -torso, 0.0, 1.0)
    pts[NOSE] = Point(0.0, -torso - neck_face, 0.0, 1.0)
    pts[L_EAR] = Point(-ear_w / 2, -torso - neck_face + ear_nose * 0.5, 0.0, 1.0)
    pts[R_EAR] = Point(ear_w / 2, -torso - neck_face + ear_nose * 0.5, 0.0, 1.0)
    pts[L_ELBOW] = Point(-shoulder_w / 2, -torso + upper_arm, 0.0, 1.0)
    pts[R_ELBOW] = Point(shoulder_w / 2, -torso + upper_arm, 0.0, 1.0)
    pts[L_WRIST] = Point(-shoulder_w / 2, -torso + upper_arm + forearm, 0.0, 1.0)
    pts[R_WRIST] = Point(shoulder_w / 2, -torso + upper_arm + forearm, 0.0, 1.0)
    return pts


print("\n1) Longueurs segmentaires reconstruites")
adult = measure(world_body())
check("cuisse", adult.thigh, 0.45, tol=0.005)
check("jambe", adult.shank, 0.45, tol=0.005)
check("tronc", adult.torso_h, 0.50, tol=0.005)
check("largeur epaules", adult.shoulder_w, 0.40, tol=0.005)
check("largeur hanches", adult.hip_w, 0.32, tol=0.005)
check("bras", adult.upper_arm, 0.30, tol=0.005)

print("\n2) Taille")
# Verite geometrique du corps construit : sol + jambe + cuisse + tronc
# + nuque/visage + calotte cranienne.
h = estimate_height(adult)
truth_cm = (0.07 + 0.45 + 0.45 + 0.50 + 0.22 + adult.head_h * 0.55) * 100
check("taille estimee proche de la verite", h.value, truth_cm, tol=1.0)
between("taille dans une plage humaine", h.value, 150, 200)
check("l'intervalle contient la verite",
      h.low <= truth_cm <= h.high, True)

print("\n3) Masse et IMC")
m = estimate_mass(adult)
between("masse plausible pour ce gabarit", m.value, 45, 110)
check("intervalle de masse a +/-15 %", (m.high - m.low) / m.value, 0.30, tol=0.02)
imc = m.value / (h.value / 100) ** 2
between("IMC plausible", imc, 15, 35)

print("\n4) La morphologie change la masse dans le bon sens")
slim = estimate_mass(measure(world_body(shoulder_w=0.34, hip_w=0.27)))
broad = estimate_mass(measure(world_body(shoulder_w=0.48, hip_w=0.40)))
check("plus large = plus lourd", broad.value > slim.value, True)
between("ecart significatif", broad.value - slim.value, 5, 80)

print("\n5) Tranche d'age : proportions seulement")
band_a, ratio_a, _ = age_band(adult)
check("adulte reconnu", band_a, "adulte")
between("rapport tete/taille adulte", ratio_a, 7.1, 9.5)

# Enfant : meme schema corporel, tete proportionnellement bien plus grande.
child = measure(world_body(thigh=0.26, shank=0.25, torso=0.30, neck_face=0.13,
                           ear_nose=0.075, ear_w=0.115, shoulder_w=0.26,
                           hip_w=0.21, upper_arm=0.18, forearm=0.15))
band_c, ratio_c, _ = age_band(child)
print(f"     (enfant : taille {child.stature * 100:.0f} cm, rapport {ratio_c:.1f})")
check("enfant non classe adulte", band_c != "adulte", True)
check("rapport enfant < rapport adulte", ratio_c < ratio_a, True)

print("\n6) Aucun age en annees n'est produit")
_, _, note = age_band(adult)
check("la note refuse explicitement l'age en annees",
      "annees" in note or "années" in note, True)
res_keys = set()

print("\n7) Accumulation : rejette les postures inexploitables")


class FakeBody:
    def __init__(self, knee=175.0, tilt=5.0):
        self.knee_angle = knee
        self.torso_tilt3 = tilt


est = BodyEstimator(need=10)
ok, why = est.add(FakeBody(knee=100.0), world_body())
check("squat refuse", ok, False)
check("motif du refus", "debout" in why, True)
ok, why = est.add(FakeBody(tilt=60.0), world_body())
check("buste penche refuse", ok, False)
ok, why = est.add(FakeBody(), None)
check("sans points monde, refus", ok, False)

for i in range(10):
    done, why = est.add(FakeBody(), world_body())
check("mesure terminee apres 10 echantillons", done, True)
check("resultat disponible", est.result is not None, True)
res_keys = set(est.result)
check("resultat complet",
      {"taille", "masse", "imc", "tranche_age"} <= res_keys, True)

print("\n8) Garde-fou et mediane, deux filets distincts")
# a) Une echelle absurde est rejetee des l'entree, elle ne pollue pas le lot.
est_gate = BodyEstimator(need=3)
ok, why = est_gate.add(FakeBody(), world_body(thigh=1.2))
check("echelle absurde refusee a l'entree", ok, False)
check("motif de l'echelle", "echelle" in why, True)
check("aucun echantillon retenu", len(est_gate.samples), 0)

# b) Une mesure plausible mais fausse passe le garde-fou : c'est la mediane
#    qui doit l'ecarter.
est2 = BodyEstimator(need=9)
for i in range(9):
    body = world_body(thigh=0.60) if i == 4 else world_body()
    est2.add(FakeBody(), body)
check("mesure terminee", est2.result is not None, True)
check("aberration plausible ecartee par la mediane",
      abs(est2.result["taille"].value - h.value) < 2.0, True)

print("\n" + ("TOUS LES TESTS PASSENT" if not FAIL else f"ECHECS : {FAIL}"))
sys.exit(1 if FAIL else 0)
