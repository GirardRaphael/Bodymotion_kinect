"""Estimation de taille, de masse et de tranche d'age a partir de la posture.

Ce que ce module peut et ne peut pas faire
------------------------------------------
Les trois grandeurs demandees ne sont pas du meme ordre de difficulte, et il
serait malhonnete de les presenter avec la meme assurance.

**Taille** — mesurable. Elle demande une echelle physique, que fournissent soit
les points « monde » de MediaPipe (en metres), soit la carte de profondeur du
capteur. Erreur realiste : quelques centimetres si la personne est debout,
entiere dans le champ, de face.

**Masse** — estimee, jamais mesuree. Une camera voit des largeurs, pas des
epaisseurs : le volume du corps est donc reconstruit sous hypothese (sections
elliptiques, rapport epaisseur/largeur fixe, densite corporelle moyenne). Compter
±10 a 15 %. C'est une estimation morphologique, pas une balance.

**Age** — non recuperable depuis la silhouette. Les proportions separent
correctement un enfant d'un adulte, parce que le rapport tete/taille evolue
fortement pendant la croissance. Passe la fin de la croissance, elles ne
distinguent plus rien : rien dans la forme d'un corps ne separe 25 ans de 45 ans.
Ce module rend donc une **tranche** avec le rapport mesure, et refuse de produire
un age en annees, qui serait un chiffre invente.

Toutes les valeurs sont accompagnees d'un intervalle et d'un indice de confiance.
"""

import math
from dataclasses import dataclass, field

from .landmarks import (L_ANKLE, L_EAR, L_HIP, L_KNEE, L_SHOULDER, L_WRIST,
                        L_ELBOW, NOSE, R_ANKLE, R_EAR, R_ELBOW, R_HIP, R_KNEE,
                        R_SHOULDER, R_WRIST, midpoint)

# Densite moyenne du corps humain, kg/m3. Varie d'environ 1 % selon l'adiposite.
BODY_DENSITY = 1010.0
# Rapport epaisseur/largeur suppose pour les sections du corps. Une camera ne
# voit que la largeur : cette hypothese est la principale source d'erreur.
DEPTH_RATIO = {"torse": 0.72, "membre": 0.95, "tete": 0.95}
# Distance verticale entre le nez et le sommet du crane, en fraction de la
# hauteur de tete. Le modele ne fournit aucun point au sommet du crane.
SKULL_ABOVE_NOSE = 0.55


def dist3(a, b) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


@dataclass
class Measure:
    """Une grandeur estimee, avec son incertitude et sa provenance."""
    value: float
    low: float
    high: float
    unit: str
    confidence: str          # "bonne" | "moyenne" | "faible" | "indicative"
    note: str = ""

    def __str__(self):
        return (f"{self.value:.1f} {self.unit} "
                f"[{self.low:.1f}-{self.high:.1f}] ({self.confidence})")


@dataclass
class Anthropometry:
    """Mesures brutes en metres, tirees des points monde."""
    stature: float = 0.0
    shoulder_w: float = 0.0
    hip_w: float = 0.0
    torso_h: float = 0.0
    thigh: float = 0.0
    shank: float = 0.0
    upper_arm: float = 0.0
    forearm: float = 0.0
    head_h: float = 0.0
    visible: float = 0.0
    extras: dict = field(default_factory=dict)


def measure(world) -> Anthropometry:
    """Longueurs segmentaires en metres depuis les points monde de MediaPipe."""
    sh = midpoint(world[L_SHOULDER], world[R_SHOULDER])
    hp = midpoint(world[L_HIP], world[R_HIP])
    an = midpoint(world[L_ANKLE], world[R_ANKLE])
    kn = midpoint(world[L_KNEE], world[R_KNEE])
    # Hauteur de tete deduite de l'ecart entre les deux oreilles (largeur
    # bitragionale), et non d'une distance oreille-nez : prendre le milieu des
    # oreilles annule justement l'ecart lateral, et la tete se retrouvait
    # estimee a une dizaine de centimetres. Rapport hauteur/largeur ~1.6.
    ear_span = dist3(world[L_EAR], world[R_EAR])

    thigh = (dist3(world[L_HIP], world[L_KNEE])
             + dist3(world[R_HIP], world[R_KNEE])) / 2
    shank = (dist3(world[L_KNEE], world[L_ANKLE])
             + dist3(world[R_KNEE], world[R_ANKLE])) / 2
    upper = (dist3(world[L_SHOULDER], world[L_ELBOW])
             + dist3(world[R_SHOULDER], world[R_ELBOW])) / 2
    fore = (dist3(world[L_ELBOW], world[L_WRIST])
            + dist3(world[R_ELBOW], world[R_WRIST])) / 2
    torso = dist3(sh, hp)
    head = (ear_span * 1.6) if ear_span > 0.02 else 0.22

    # La stature se reconstruit segment par segment : c'est valable meme si la
    # personne est flechie, alors qu'une simple hauteur pieds-tete ne le serait
    # pas. On ajoute la hauteur de cheville au sol et la calotte cranienne.
    ankle_to_ground = 0.07
    neck_face = dist3(sh, world[NOSE])
    stature = (ankle_to_ground + shank + thigh + torso
               + neck_face + head * SKULL_ABOVE_NOSE)

    keys = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE,
            L_ANKLE, R_ANKLE)
    return Anthropometry(
        stature=stature,
        shoulder_w=dist3(world[L_SHOULDER], world[R_SHOULDER]),
        hip_w=dist3(world[L_HIP], world[R_HIP]),
        torso_h=torso, thigh=thigh, shank=shank,
        upper_arm=upper, forearm=fore, head_h=head,
        visible=min(world[i].visible for i in keys),
        extras={"knee_mid": kn, "ankle_mid": an})


def _cylinder(length, width, ratio):
    """Volume d'un cylindre a section elliptique, largeur mesuree."""
    a = width / 2.0
    b = a * ratio
    return math.pi * a * b * length


def estimate_mass(a: Anthropometry) -> Measure:
    """Masse par reconstruction volumique segmentaire.

    Chaque segment est assimile a un cylindre elliptique dont on mesure la
    largeur ; l'epaisseur est deduite par un rapport fixe. Le volume total,
    multiplie par la densite corporelle, donne la masse. La faiblesse assumee est
    l'epaisseur : c'est elle qui distingue deux personnes de meme silhouette
    frontale et de corpulence differente, et une camera ne la voit pas.
    """
    torso_w = (a.shoulder_w + a.hip_w) / 2
    v_torso = _cylinder(a.torso_h, torso_w, DEPTH_RATIO["torse"])
    # Membres : largeur deduite de la longueur par des proportions usuelles.
    v_legs = 2 * (_cylinder(a.thigh, a.thigh * 0.32, DEPTH_RATIO["membre"])
                  + _cylinder(a.shank, a.shank * 0.24, DEPTH_RATIO["membre"]))
    v_arms = 2 * (_cylinder(a.upper_arm, a.upper_arm * 0.28, DEPTH_RATIO["membre"])
                  + _cylinder(a.forearm, a.forearm * 0.22, DEPTH_RATIO["membre"]))
    v_head = _cylinder(a.head_h, a.head_h * 0.78, DEPTH_RATIO["tete"])
    volume = v_torso + v_legs + v_arms + v_head
    mass = volume * BODY_DENSITY

    return Measure(mass, mass * 0.85, mass * 1.15, "kg", "faible",
                   "reconstruction volumique ; l'epaisseur du corps est supposee")


def estimate_height(a: Anthropometry) -> Measure:
    conf = "moyenne" if a.visible > 0.6 else "faible"
    cm = a.stature * 100
    band = 4.0 if conf == "moyenne" else 8.0
    return Measure(cm, cm - band, cm + band, "cm", conf,
                   "somme des segments, points monde MediaPipe")


def age_band(a: Anthropometry):
    """Tranche d'age d'apres le rapport tete/stature. Jamais un age en annees.

    Ce rapport vaut environ 1/4 chez le nourrisson, 1/6 vers six ans et 1/7,5 a
    1/8 chez l'adulte : il suit la croissance, puis se fige. Au-dela de la fin de
    la croissance il ne porte plus aucune information — d'ou l'absence de valeur
    numerique en sortie.
    """
    if a.stature <= 0 or a.head_h <= 0:
        return "indeterminee", 0.0, "mesures insuffisantes"
    ratio = a.stature / a.head_h
    if ratio < 5.0:
        band = "jeune enfant"
    elif ratio < 6.3:
        band = "enfant"
    elif ratio < 7.1:
        band = "adolescent"
    else:
        band = "adulte"
    return band, ratio, ("proportions seules ; aucun age en annees n'est "
                         "recuperable depuis la silhouette")


class BodyEstimator:
    """Accumule des mesures sur plusieurs images et rend une estimation stable.

    Une image isolee est bruitee et depend fortement de la posture. On n'accepte
    donc que les images ou la personne est debout et entiere, et on prend la
    mediane d'un lot — une valeur aberrante ne deplace pas une mediane.
    """

    def __init__(self, need=25, min_visibility=0.55):
        self.need = need
        self.min_visibility = min_visibility
        self.samples = []
        self.result = None

    def acceptable(self, body, a: Anthropometry):
        """Debout, jambes tendues, buste droit, corps entier visible."""
        if a.visible < self.min_visibility:
            return False, "corps partiellement visible"
        if body.knee_angle < 155:
            return False, "tenez-vous debout, jambes tendues"
        if body.torso_tilt3 > 25:
            return False, "redressez le buste"
        if a.stature < 0.9 or a.stature > 2.3:
            return False, "echelle invraisemblable"
        return True, "ok"

    def add(self, body, world):
        if world is None:
            return False, "points monde indisponibles"
        a = measure(world)
        ok, why = self.acceptable(body, a)
        if not ok:
            return False, why
        self.samples.append(a)
        if len(self.samples) >= self.need:
            self.result = self._finish()
            return True, "termine"
        return False, f"mesure {len(self.samples)}/{self.need}"

    def _median(self, attr):
        vals = sorted(getattr(s, attr) for s in self.samples)
        n = len(vals)
        return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2

    def _finish(self):
        med = Anthropometry(
            stature=self._median("stature"),
            shoulder_w=self._median("shoulder_w"),
            hip_w=self._median("hip_w"),
            torso_h=self._median("torso_h"),
            thigh=self._median("thigh"),
            shank=self._median("shank"),
            upper_arm=self._median("upper_arm"),
            forearm=self._median("forearm"),
            head_h=self._median("head_h"),
            visible=self._median("visible"))
        band, ratio, note = age_band(med)
        height = estimate_height(med)
        mass = estimate_mass(med)
        bmi = mass.value / max((height.value / 100) ** 2, 1e-6)
        return {
            "taille": height,
            "masse": mass,
            "imc": Measure(bmi, bmi * 0.85, bmi * 1.15, "kg/m2", "faible",
                           "derive de la masse estimee"),
            "tranche_age": band,
            "rapport_tete_taille": ratio,
            "note_age": note,
            "epaules_cm": med.shoulder_w * 100,
            "hanches_cm": med.hip_w * 100,
            "echantillons": len(self.samples),
        }

    def reset(self):
        self.samples.clear()
        self.result = None

    def summary_lines(self):
        if not self.result:
            return [("mesure", f"{len(self.samples)}/{self.need}")]
        r = self.result
        return [
            ("taille", str(r["taille"])),
            ("masse", str(r["masse"])),
            ("imc", f"{r['imc'].value:.1f} (estime)"),
            ("epaules", f"{r['epaules_cm']:.0f} cm"),
            ("hanches", f"{r['hanches_cm']:.0f} cm"),
            ("age", f"{r['tranche_age']} (tete/taille {r['rapport_tete_taille']:.1f})"),
        ]
