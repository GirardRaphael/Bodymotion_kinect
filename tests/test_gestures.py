"""Verification des trois detecteurs sur des poses synthetiques.

Aucune camera, aucun modele : on construit directement des jeux de 33 points
correspondant a des postures connues, et on verifie que les mesures derivees et
les declenchements sont corrects.
"""

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from coach.gestures import GestureSet                                  # noqa: E402
from coach.landmarks import (Body, L_ANKLE, L_HIP, L_KNEE, L_SHOULDER,  # noqa: E402
                             L_WRIST, NOSE, Point, R_ANKLE, R_HIP,
                             R_KNEE, R_SHOULDER, R_WRIST)

FAIL = []


def check(label, got, want, tol=None):
    ok = abs(got - want) <= tol if tol is not None else got == want
    print(f"  {'OK ' if ok else 'ECHEC'} {label}: {got!r}"
          + (f" (attendu {want!r} +/-{tol})" if tol is not None
             else f" (attendu {want!r})"))
    if not ok:
        FAIL.append(label)


def pose(shoulder_y, hip_y, knee_y, ankle_y, *, shoulder_x=0.45, hip_x=0.45,
         knee_x=0.45, wrist_y=None, nose=None, left_ankle_y=None):
    """Construit 33 points a partir de quelques reperes cles."""
    pts = [Point(0.45, 0.5, 0.0, 1.0) for _ in range(33)]
    pts[NOSE] = Point(*(nose or (shoulder_x, shoulder_y - 0.12)), 0.0, 1.0)
    for i, dx in ((L_SHOULDER, -0.05), (R_SHOULDER, 0.05)):
        pts[i] = Point(shoulder_x + dx, shoulder_y, 0.0, 1.0)
    for i, dx in ((L_HIP, -0.04), (R_HIP, 0.04)):
        pts[i] = Point(hip_x + dx, hip_y, 0.0, 1.0)
    for i, dx in ((L_KNEE, -0.04), (R_KNEE, 0.04)):
        pts[i] = Point(knee_x + dx, knee_y, 0.0, 1.0)
    pts[L_ANKLE] = Point(0.41, left_ankle_y if left_ankle_y is not None else ankle_y,
                         0.0, 1.0)
    pts[R_ANKLE] = Point(0.49, ankle_y, 0.0, 1.0)
    wy = wrist_y if wrist_y is not None else hip_y + 0.05
    pts[L_WRIST] = Point(shoulder_x - 0.10, wy, 0.0, 1.0)
    pts[R_WRIST] = Point(shoulder_x + 0.10, wy, 0.0, 1.0)
    return pts


STANDING = pose(0.30, 0.50, 0.72, 0.92)
PARALLEL = pose(0.52, 0.72, 0.72, 0.92, knee_x=0.33)
DEEP = pose(0.62, 0.895, 0.75, 0.92, knee_x=0.30)

# Posture de reference (image fournie) : jambes tendues, buste vers l'horizontale,
# tete descendue sous la ligne des hanches, mains pendantes vers les genoux.
BENT = pose(0.48, 0.50, 0.72, 0.92, shoulder_x=0.62, wrist_y=0.70,
            nose=(0.66, 0.62))
# Penchement leger : buste incline mais tete encore au-dessus du bassin.
LEAN = pose(0.42, 0.52, 0.74, 0.92, shoulder_x=0.56, wrist_y=0.62,
            nose=(0.58, 0.34))


def front_bend():
    """Flexion avant vue DE FACE : le buste se raccourcit au lieu de basculer.

    C'est le cas qui mettait le detecteur en defaut. Vue de face, se pencher vers
    l'objectif laisse dx et dy quasi nuls — la bascule 2D retombe vers 0 alors que
    la personne est pliee en deux. Seule la profondeur (z) trahit le mouvement.
    """
    pts = [Point(0.45, 0.5, 0.0, 1.0) for _ in range(33)]
    pts[NOSE] = Point(0.45, 0.60, -0.40, 1.0)
    for i, dx in ((L_SHOULDER, -0.05), (R_SHOULDER, 0.05)):
        pts[i] = Point(0.45 + dx, 0.50, -0.35, 1.0)      # epaules avancees
    for i, dx in ((L_HIP, -0.04), (R_HIP, 0.04)):
        pts[i] = Point(0.45 + dx, 0.55, 0.0, 1.0)
    for i, dx in ((L_KNEE, -0.04), (R_KNEE, 0.04)):
        pts[i] = Point(0.45 + dx, 0.73, 0.0, 1.0)
    pts[L_ANKLE] = Point(0.41, 0.92, 0.0, 1.0)
    pts[R_ANKLE] = Point(0.49, 0.92, 0.0, 1.0)
    pts[L_WRIST] = Point(0.38, 0.72, -0.30, 1.0)
    pts[R_WRIST] = Point(0.52, 0.72, -0.30, 1.0)
    return pts


FRONT_BEND = front_bend()

def leg_pose(nose, shoulder_y, hip_y, left_leg, right_leg, wrists):
    """Pose a jambes dissymetriques : (knee_xy, ankle_xy) pour chaque cote."""
    pts = [Point(0.45, 0.5, 0.0, 1.0) for _ in range(33)]
    pts[NOSE] = Point(nose[0], nose[1], 0.0, 1.0)
    pts[L_SHOULDER] = Point(0.37, shoulder_y, 0.0, 1.0)
    pts[R_SHOULDER] = Point(0.45, shoulder_y, 0.0, 1.0)
    pts[L_HIP] = Point(0.39, hip_y, 0.0, 1.0)
    pts[R_HIP] = Point(0.45, hip_y, 0.0, 1.0)
    (lk, la), (rk, ra) = left_leg, right_leg
    pts[L_KNEE] = Point(lk[0], lk[1], 0.0, 1.0)
    pts[L_ANKLE] = Point(la[0], la[1], 0.0, 1.0)
    pts[R_KNEE] = Point(rk[0], rk[1], 0.0, 1.0)
    pts[R_ANKLE] = Point(ra[0], ra[1], 0.0, 1.0)
    pts[L_WRIST] = Point(wrists[0][0], wrists[0][1], 0.0, 1.0)
    pts[R_WRIST] = Point(wrists[1][0], wrists[1][1], 0.0, 1.0)
    return pts


# Posture de reference (2e image) : appui sur la jambe gauche tendue, genou droit
# fortement replie, pied droit remonte. Coordonnees relevees sur la photo.
INSPECT = leg_pose(nose=(0.406, 0.224), shoulder_y=0.303, hip_y=0.566,
                   left_leg=((0.40, 0.72), (0.40, 0.868)),
                   right_leg=((0.553, 0.737), (0.72, 0.645)),
                   wrists=((0.36, 0.28), (0.55, 0.50)))
# Jambe levee mais TENDUE (coup de pied) : ne doit pas compter.
KICK = leg_pose(nose=(0.42, 0.24), shoulder_y=0.31, hip_y=0.55,
                left_leg=((0.40, 0.72), (0.40, 0.90)),
                right_leg=((0.58, 0.62), (0.71, 0.69)),
                wrists=((0.36, 0.45), (0.52, 0.45)))

FOOT = pose(0.30, 0.50, 0.72, 0.92, left_ankle_y=0.60, nose=(0.45, 0.36))

with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
    CFG = json.load(f)

# ------------------------------------------------------------------ mesures
print("\n1) Mesures corporelles")
check("debout : profondeur negative", Body(STANDING).depth < -0.5, True)
check("debout : genou tendu", Body(STANDING).knee_angle, 180.0, tol=3.0)
check("parallele : profondeur ~0", Body(PARALLEL).depth, 0.0, tol=0.02)
check("fond : profondeur >= cible", Body(DEEP).depth >= 0.80, True)
check("squat : buste redresse", Body(DEEP).torso_tilt < 20.0, True)
check("penche : buste vers l'horizontale", Body(BENT).torso_tilt > 45.0, True)

# Le defaut corrige : de face, la mesure 2D s'effondre, la mesure 3D tient.
fb = Body(FRONT_BEND)
check("flexion de face : bascule 2D trompeuse (<15deg)", fb.torso_tilt < 15.0, True)
check("flexion de face : bascule 3D correcte (>45deg)", fb.torso_tilt3 > 45.0, True)
check("flexion de face : tete descendue", fb.head_drop > -0.15, True)
check("flexion de face : jambes tendues", fb.knee_angle > 130.0, True)
check("penche : jambes restees tendues", Body(BENT).knee_angle > 135.0, True)
check("penche : tete sous le bassin", Body(BENT).head_drop > 0.0, True)
check("debout : tete bien au-dessus du bassin", Body(STANDING).head_drop < -0.5, True)
check("squat profond : tete au-dessus du bassin", Body(DEEP).head_drop < 0.0, True)
check("debout : main haute", Body(STANDING).hand_height > 0.5, True)

side, lift = Body(FOOT).raised_foot()
check("pied gauche detecte leve", side, "L")

bi = Body(INSPECT)
side_i, lift_i = bi.raised_foot(0.18)
check("posture de reference : pied droit leve", side_i, "R")
check("genou leve franchement replie", bi.knee_angle_of("R") < 120.0, True)
check("jambe d'appui restee tendue", bi.knee_angle_of("L") > 150.0, True)
# La proximite tete-pied, criteree initialement, ne tient pas dans cette posture :
# la personne reste droite et se contente de baisser les yeux.
check("tete en fait LOIN du pied (>1.15 leg)", bi.head_to_foot("R") > 1.15, True)

# L'invariance d'echelle est la propriete qui rend les seuils reutilisables :
# la meme posture filmee de plus loin doit donner la meme mesure.
def shrink(pts, k=0.5, cx=0.5, cy=0.5):
    return [Point(cx + (p.x - cx) * k, cy + (p.y - cy) * k, p.z, p.visible)
            for p in pts]


check("profondeur invariante a l'echelle",
      Body(shrink(DEEP)).depth, Body(DEEP).depth, tol=0.01)
check("chute de tete invariante a l'echelle",
      Body(shrink(BENT)).head_drop, Body(BENT).head_drop, tol=0.01)

# ------------------------------------------------------------------ squat
print("\n2) Squat : la ligne part DES que la profondeur est atteinte")
g = GestureSet.from_config(CFG)
per_phase = {}
t = 0.0
for phase, n in (("stand", 5), ("parallel", 20), ("deep", 8), ("stand", 6)):
    body = {"stand": Body(STANDING), "parallel": Body(PARALLEL),
            "deep": Body(DEEP)}[phase]
    got = []
    for _ in range(n):
        t += 0.1
        got += [e for e, _ in g.update(body, t)]
    per_phase.setdefault(phase, []).extend(got)

fired = [e for evts in per_phase.values() for e in evts]
check("consigne repetee tant que trop haut",
      per_phase["parallel"].count("squat_cue") >= 1, True)
check("reussite annoncee au fond, pas a la remontee",
      per_phase["deep"].count("squat_deep"), 1)
check("rien de plus pendant le fond", len(per_phase["deep"]), 1)
check("aucune consigne une fois au fond", per_phase["deep"].count("squat_cue"), 0)
check("remontee silencieuse apres un squat complet",
      len(per_phase["stand"]), 0)
check("signale une seule fois au total", fired.count("squat_deep"), 1)
check("pas de doublon squat_rep", fired.count("squat_rep"), 0)
check("compteur de reps", g.squat.reps, 1)

print("\n3) Squat trop haut : jamais de signal de profondeur")
g2 = GestureSet.from_config(CFG)
fired2 = []
t = 0.0
for phase, n in (("stand", 5), ("parallel", 30), ("stand", 6)):
    body = {"stand": Body(STANDING), "parallel": Body(PARALLEL)}[phase]
    for _ in range(n):
        t += 0.1
        fired2 += [e for e, _ in g2.update(body, t)]
check("aucune profondeur atteinte", "squat_deep" in fired2, False)
check("consigne bien emise", fired2.count("squat_cue") >= 2, True)
check("repetition comptee malgre tout", fired2.count("squat_rep"), 1)

# ------------------------------------------------------------------ ramassage
print("\n4) Flexion avant (posture de reference)")
g3 = GestureSet.from_config(CFG)
fired3 = []
t = 0.0
for phase, n in (("stand", 5), ("bent", 12), ("stand", 15)):
    body = {"stand": Body(STANDING), "bent": Body(BENT)}[phase]
    for _ in range(n):
        t += 0.1
        fired3 += [e for e, _ in g3.update(body, t)]
check("flexion declenchee une fois", fired3.count("pickup"), 1)

# Le cas reel qui ne marchait pas : camera face a la personne.
g3b = GestureSet.from_config(CFG)
fired3b = []
t = 0.0
for phase, n in (("stand", 5), ("front", 12), ("stand", 15)):
    body = {"stand": Body(STANDING), "front": Body(FRONT_BEND)}[phase]
    for _ in range(n):
        t += 0.1
        fired3b += [e for e, _ in g3b.update(body, t)]
check("flexion VUE DE FACE declenchee", fired3b.count("pickup"), 1)

# Trois confusions a eviter, chacune neutralisee par une condition differente.
for label, posture, reason in (
        ("squat profond", DEEP, "genoux plies, tete au-dessus du bassin"),
        ("penchement leger", LEAN, "tete encore au-dessus du bassin"),
        ("station debout", STANDING, "buste vertical")):
    gx = GestureSet.from_config(CFG)
    hits = []
    tt = 0.0
    for _ in range(30):
        tt += 0.1
        hits += [e for e, _ in gx.update(Body(posture), tt)]
    check(f"{label} != flexion ({reason})", "pickup" in hits, False)

# ------------------------------------------------------------------ semelle
print("\n5) Inspection de semelle (posture de reference)")
g5 = GestureSet.from_config(CFG)
fired5 = []
t = 0.0
for phase, n in (("stand", 5), ("inspect", 14), ("stand", 18)):
    body = {"stand": Body(STANDING), "inspect": Body(INSPECT)}[phase]
    for _ in range(n):
        t += 0.1
        fired5 += [e for e, _ in g5.update(body, t)]
check("semelle declenchee une fois", fired5.count("foot_inspect"), 1)

for label, posture, reason in (
        ("coup de pied", KICK, "jambe levee mais tendue"),
        ("station debout", STANDING, "aucun pied leve")):
    gx = GestureSet.from_config(CFG)
    hits = []
    tt = 0.0
    for _ in range(30):
        tt += 0.1
        hits += [e for e, _ in gx.update(Body(posture), tt)]
    check(f"{label} != semelle ({reason})", "foot_inspect" in hits, False)

g6 = GestureSet.from_config(CFG)
twice = 0
t = 0.0
for _ in range(2):
    for phase, n in (("inspect", 12), ("stand", 18)):
        body = {"inspect": Body(INSPECT), "stand": Body(STANDING)}[phase]
        for _ in range(n):
            t += 0.1
            twice += sum(1 for e, _ in g6.update(body, t) if e == "foot_inspect")
check("deux inspections, deux evenements", twice, 2)

# ------------------------------------------------------------------ anti-rafale
print("\n6) Posture tenue longtemps : un seul declenchement")
g7 = GestureSet.from_config(CFG)
held = 0
t = 0.0
for _ in range(80):                       # flexion tenue 8 s sans se relever
    t += 0.1
    held += sum(1 for e, _ in g7.update(Body(BENT), t) if e == "pickup")
check("une posture tenue ne declenche qu'une fois", held, 1)

print("\n7) Deux flexions successives = deux declenchements")
g8 = GestureSet.from_config(CFG)
total = 0
t = 0.0
for _ in range(2):
    for phase, n in (("bent", 10), ("stand", 15)):
        body = {"bent": Body(BENT), "stand": Body(STANDING)}[phase]
        for _ in range(n):
            t += 0.1
            total += sum(1 for e, _ in g8.update(body, t) if e == "pickup")
check("deux gestes, deux evenements", total, 2)

print("\n8) Deux squats successifs = deux annonces au fond")
g9 = GestureSet.from_config(CFG)
deep = 0
t = 0.0
for _ in range(2):
    for phase, n in (("deep", 8), ("stand", 8)):
        body = {"deep": Body(DEEP), "stand": Body(STANDING)}[phase]
        for _ in range(n):
            t += 0.1
            deep += sum(1 for e, _ in g9.update(body, t) if e == "squat_deep")
check("deux squats complets, deux annonces", deep, 2)
check("deux reps comptees", g9.squat.reps, 2)

print("\n" + ("TOUS LES TESTS PASSENT" if not FAIL else f"ECHECS : {FAIL}"))
sys.exit(1 if FAIL else 0)
