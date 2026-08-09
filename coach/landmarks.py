"""Enveloppe MediaPipe Pose + géométrie corporelle.

MediaPipe 1.0 a retiré l'ancienne API `mp.solutions.pose` : on passe donc par
l'API Tasks, qui demande un fichier de modèle `.task`.

Repère image : x et y sont normalisés dans [0, 1] et **y croît vers le bas**.
Un point « plus haut » dans la pièce a donc un y plus petit. Toutes les mesures
ci-dessous en tiennent compte explicitement.
"""

import math
import os
from dataclasses import dataclass

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Indices des points caractéristiques (33 au total)
NOSE = 0
L_EAR, R_EAR = 7, 8
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_KNEE, R_KNEE = 25, 26
L_ANKLE, R_ANKLE = 27, 28
L_HEEL, R_HEEL = 29, 30
L_TOE, R_TOE = 31, 32

SKELETON = [
    (L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST),
    (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, R_HIP),
    (L_HIP, L_KNEE), (L_KNEE, L_ANKLE), (L_ANKLE, L_TOE), (L_ANKLE, L_HEEL),
    (R_HIP, R_KNEE), (R_KNEE, R_ANKLE), (R_ANKLE, R_TOE), (R_ANKLE, R_HEEL),
]


@dataclass
class Point:
    x: float
    y: float
    z: float = 0.0
    visible: float = 0.0


def midpoint(a: Point, b: Point) -> Point:
    return Point((a.x + b.x) / 2, (a.y + b.y) / 2, (a.z + b.z) / 2,
                 min(a.visible, b.visible))


def angle_at(a: Point, b: Point, c: Point) -> float:
    """Angle ABC en degrés (B est le sommet). 180° = segment tendu."""
    v1 = (a.x - b.x, a.y - b.y)
    v2 = (c.x - b.x, c.y - b.y)
    n1 = math.hypot(*v1) or 1e-9
    n2 = math.hypot(*v2) or 1e-9
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos))


def tilt_from_vertical(top: Point, bottom: Point) -> float:
    """Inclinaison d'un segment par rapport à la verticale, en degrés.

    0° = parfaitement droit, 90° = horizontal. Sert à distinguer un squat
    (buste redressé) d'un ramassage en charnière de hanche (buste basculé).
    """
    dx = top.x - bottom.x
    dy = bottom.y - top.y          # positif quand `top` est réellement au-dessus
    return math.degrees(math.atan2(abs(dx), abs(dy) or 1e-9))


class PoseReader:
    """Extrait les 33 points d'une image BGR."""

    def __init__(self, model_path, min_confidence=0.5, running_video=True):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Modèle de pose introuvable : {model_path}\n"
                "Télécharger pose_landmarker_full.task depuis "
                "storage.googleapis.com/mediapipe-models/pose_landmarker/")
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=(vision.RunningMode.VIDEO if running_video
                          else vision.RunningMode.IMAGE),
            num_poses=1,
            min_pose_detection_confidence=min_confidence,
            min_pose_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence)
        self.landmarker = vision.PoseLandmarker.create_from_options(opts)
        self.video_mode = running_video
        # Points en mètres, origine au bassin. C'est la seule sortie du modèle qui
        # porte une échelle physique : les points image sont normalisés 0-1 et ne
        # disent donc rien de la taille réelle de la personne.
        self.last_world = None

    def __call__(self, frame_bgr, timestamp_ms: int):
        rgb = mp.Image(image_format=mp.ImageFormat.SRGB,
                       data=frame_bgr[:, :, ::-1].copy())
        if self.video_mode:
            res = self.landmarker.detect_for_video(rgb, timestamp_ms)
        else:
            res = self.landmarker.detect(rgb)
        if not res.pose_landmarks:
            self.last_world = None
            return None
        world = getattr(res, "pose_world_landmarks", None)
        self.last_world = ([Point(p.x, p.y, getattr(p, "z", 0.0),
                                  getattr(p, "visibility", 1.0))
                            for p in world[0]] if world else None)
        return [Point(p.x, p.y, getattr(p, "z", 0.0),
                      getattr(p, "visibility", 1.0))
                for p in res.pose_landmarks[0]]

    def close(self):
        try:
            self.landmarker.close()
        except Exception:                                   # noqa: BLE001
            pass


class Body:
    """Mesures corporelles dérivées, toutes sans dimension.

    Rien n'est exprimé en pixels : les rapports restent valables quelle que soit
    la distance à la caméra ou la résolution.
    """

    def __init__(self, pts):
        self.pts = pts
        self.hip = midpoint(pts[L_HIP], pts[R_HIP])
        self.shoulder = midpoint(pts[L_SHOULDER], pts[R_SHOULDER])
        self.knee = midpoint(pts[L_KNEE], pts[R_KNEE])
        self.ankle = midpoint(pts[L_ANKLE], pts[R_ANKLE])
        self.nose = pts[NOSE]

    # -------------------------------------------------- mesures de base
    @property
    def visibility(self) -> float:
        """Confiance minimale sur les points qui comptent pour nos gestes."""
        keys = (L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE,
                L_SHOULDER, R_SHOULDER)
        return min(self.pts[i].visible for i in keys)

    @property
    def knee_angle(self) -> float:
        """Moyenne des deux genoux. ~175° debout, ~90° à la parallèle."""
        left = angle_at(self.pts[L_HIP], self.pts[L_KNEE], self.pts[L_ANKLE])
        right = angle_at(self.pts[R_HIP], self.pts[R_KNEE], self.pts[R_ANKLE])
        return (left + right) / 2

    def knee_angle_of(self, side: str) -> float:
        """Angle d'un genou en particulier. 'L' ou 'R'.

        Indispensable pour la posture sur une jambe : la moyenne des deux genoux
        y est trompeuse, puisque l'une des jambes est tendue et l'autre repliee.
        """
        hip, knee, ankle = ((L_HIP, L_KNEE, L_ANKLE) if side == "L"
                            else (R_HIP, R_KNEE, R_ANKLE))
        return angle_at(self.pts[hip], self.pts[knee], self.pts[ankle])

    @property
    def torso_tilt(self) -> float:
        """Bascule du buste vue dans l'image : 0° droit, 90° horizontal.

        Fiable de profil, **trompeuse de face** : se pencher vers l'objectif
        écrase le buste en un point, dx et dy s'annulent tous les deux et l'angle
        retombe vers 0° alors que la personne est pliée en deux.
        """
        return tilt_from_vertical(self.shoulder, self.hip)

    @property
    def torso_tilt3(self) -> float:
        """Bascule du buste en tenant compte de la profondeur estimée.

        MediaPipe fournit un z par point, à peu près à la même échelle que x. En
        combinant l'écart latéral et l'écart de profondeur, une flexion vers
        l'objectif se mesure aussi bien qu'une flexion de profil — c'est la seule
        version utilisable avec une caméra placée face à la personne.
        """
        dx = self.shoulder.x - self.hip.x
        dz = self.shoulder.z - self.hip.z
        dy = self.hip.y - self.shoulder.y
        horizontal = math.hypot(dx, dz)
        return math.degrees(math.atan2(horizontal, abs(dy) or 1e-9))

    @property
    def depth(self) -> float:
        """Profondeur de squat, normalisée.

            0.0  bassin à hauteur des genoux (la « parallèle »)
            1.0  bassin à hauteur des chevilles (fesses au sol)
            < 0  bassin au-dessus des genoux (debout ou descente entamée)

        Construite comme un rapport entre deux écarts verticaux, elle est donc
        indépendante de la taille de la personne et de sa distance à l'objectif.
        """
        span = self.ankle.y - self.knee.y          # genou -> cheville, > 0
        if abs(span) < 1e-6:
            return 0.0
        return (self.hip.y - self.knee.y) / span

    @property
    def head_drop(self) -> float:
        """Chute de la tete par rapport au bassin, rapportee a la longueur de jambe.

            < 0   tete au-dessus du bassin (posture normale, debout ou accroupi)
            0.0   tete a hauteur de bassin
            > 0   tete passee SOUS le bassin — signature du buste plie en deux

        C'est la mesure qui distingue une flexion avant profonde d'un simple
        penchement : dans un squat, meme tres bas, la tete reste au-dessus des
        hanches.
        """
        span = self.ankle.y - self.hip.y
        if abs(span) < 1e-6:
            return 0.0
        return (self.nose.y - self.hip.y) / span

    @property
    def hand_height(self) -> float:
        """Hauteur de la main la plus basse, 0 = au sol, 1 = à hauteur de hanche.

        Mesurée entre la cheville (le sol) et la hanche, ce qui reste stable
        même si la personne s'accroupit.
        """
        low_wrist = max(self.pts[L_WRIST].y, self.pts[R_WRIST].y)   # y grand = bas
        span = self.ankle.y - self.hip.y
        if abs(span) < 1e-6:
            return 1.0
        return max(0.0, min(1.5, (self.ankle.y - low_wrist) / span))

    def raised_foot(self, threshold=0.12):
        """Renvoie ('L'|'R', hauteur relative) si un pied est nettement levé."""
        la, ra = self.pts[L_ANKLE], self.pts[R_ANKLE]
        leg = abs(self.ankle.y - self.hip.y) or 1e-9
        diff = (ra.y - la.y) / leg          # > 0 : le pied gauche est plus haut
        if diff > threshold:
            return "L", diff
        if -diff > threshold:
            return "R", -diff
        return None, abs(diff)

    def head_to_foot(self, side):
        """Distance nez -> pied levé, rapportée à la longueur de jambe."""
        ankle = self.pts[L_ANKLE if side == "L" else R_ANKLE]
        leg = abs(self.ankle.y - self.hip.y) or 1e-9
        return math.hypot(self.nose.x - ankle.x, self.nose.y - ankle.y) / leg

    def hand_to_foot(self, side):
        """Distance de la main la plus proche au pied levé, même normalisation."""
        ankle = self.pts[L_ANKLE if side == "L" else R_ANKLE]
        leg = abs(self.ankle.y - self.hip.y) or 1e-9
        return min(math.hypot(self.pts[w].x - ankle.x, self.pts[w].y - ankle.y)
                   for w in (L_WRIST, R_WRIST)) / leg
