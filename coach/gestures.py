"""Trois détecteurs de gestes, construits sur les mesures de `landmarks.Body`.

Principe commun : **l'événement part dès que la posture visée est atteinte**, une
seule fois, et le détecteur ne se réarme qu'après un relâchement franc. Une
posture tenue trente secondes produit donc un seul déclenchement, à son début.

Chaque détecteur est une machine à états, pas un test image par image : une
condition doit tenir un court instant avant de compter, sinon la moindre
oscillation d'un point produirait une rafale.

Aucun seuil n'est codé en dur : tout vient de `config.json`, et les valeurs
mesurées s'affichent à l'écran pour permettre le réglage en direct.
"""

from dataclasses import dataclass, field

STANDING, DESCENDING, DEEP, ASCENDING = "debout", "descente", "profond", "remontee"


@dataclass
class HoldLatch:
    """Déclenche une fois quand la condition tient `hold`, se réarme après `release`.

    Le relâchement exigé est ce qui empêche une posture maintenue de déclencher
    en boucle : tant que la personne reste dans la position, rien ne repart.
    """
    hold: float = 0.25
    release: float = 0.6
    _since: float = None
    _armed: bool = True
    _off_since: float = None
    _engaged: bool = False

    @property
    def engaged(self) -> bool:
        return self._engaged

    def update(self, condition: bool, t: float) -> bool:
        if condition:
            self._off_since = None
            if self._since is None:
                self._since = t
            if (t - self._since) >= self.hold:
                self._engaged = True
                if self._armed:
                    self._armed = False
                    return True
        else:
            self._since = None
            self._engaged = False
            if self._off_since is None:
                self._off_since = t
            elif (t - self._off_since) >= self.release:
                self._armed = True
        return False


class SquatDetector:
    """Squat : consigne tant que c'est trop haut, réussite dès la profondeur atteinte.

    La profondeur est le rapport `Body.depth` :
        0.0 = bassin à hauteur de genou (parallèle)
        1.0 = bassin à hauteur de cheville (fesses au sol)

    La ligne de réussite part **au fond du mouvement**, à l'instant précis où la
    cible est franchie — c'est là qu'un retour est utile. La consigne, elle, se
    tait immédiatement.
    """

    def __init__(self, cfg):
        self.stand_angle = cfg.get("stand_knee_angle", 158.0)
        self.squat_angle = cfg.get("squat_knee_angle", 138.0)
        self.target_depth = cfg.get("target_depth", 0.80)
        self.repeat_s = cfg.get("cue_repeat_s", 1.6)
        self.max_torso_tilt = cfg.get("max_torso_tilt", 62.0)
        self.state = STANDING
        self.reps = 0
        self.best_depth = -1.0
        self.deepest_this_rep = -1.0
        self._last_cue = -99.0
        self._reached = False

    def update(self, body, t):
        events = []
        angle, depth = body.knee_angle, body.depth
        self.best_depth = max(self.best_depth, depth)

        # Un buste très basculé signe une flexion avant, pas un squat : le coach
        # de squat doit se taire pendant que la personne se penche.
        upright = body.torso_tilt <= self.max_torso_tilt
        squatting = angle < self.squat_angle and upright

        if self.state == STANDING:
            if squatting:
                self.state = DESCENDING
                self.deepest_this_rep = depth
                self._reached = False
                self._last_cue = -99.0

        elif self.state in (DESCENDING, DEEP):
            self.deepest_this_rep = max(self.deepest_this_rep, depth)
            if depth >= self.target_depth and not self._reached:
                # Cible franchie : retour immédiat, au fond du mouvement.
                self._reached = True
                self.state = DEEP
                events.append(("squat_deep", {"profondeur": depth,
                                              "rep": self.reps + 1}))
            elif not self._reached and (t - self._last_cue) >= self.repeat_s:
                self._last_cue = t
                events.append(("squat_cue", {"profondeur": depth,
                                             "manque": self.target_depth - depth}))
            if angle > self.stand_angle:
                self.state = ASCENDING

        if self.state != STANDING and angle > self.stand_angle:
            self.reps += 1
            # Une seule ligne par répétition : si la profondeur a déjà été
            # annoncée au fond, la remontée reste silencieuse.
            if not self._reached:
                events.append(("squat_rep", {"profondeur_max": self.deepest_this_rep,
                                             "rep": self.reps}))
            self.state = STANDING

        return events

    def telemetry(self, body):
        return {
            "etat": self.state,
            "genou": f"{body.knee_angle:.0f}deg",
            "profondeur": f"{body.depth:+.2f} / {self.target_depth:.2f}"
                          f" {'ok' if body.depth >= self.target_depth else 'X'}",
            # Le meilleur atteint sert a regler la cible : si les reps sont
            # comptees sans que le son parte, c'est la valeur a viser.
            "meilleur": f"rep {self.deepest_this_rep:+.2f}"
                        f"  max {self.best_depth:+.2f}",
            "reps": self.reps,
        }


class BentOverDetector:
    """Flexion avant profonde : se pencher pour ramasser quelque chose au sol.

    Calquée sur la posture de référence : **jambes tendues, buste plié vers
    l'horizontale, tête descendue sous le bassin**. Trois conditions, toutes
    nécessaires :

      buste      inclinaison proche de l'horizontale
      genoux     restés tendus — c'est ce qui sépare la flexion du squat
      tête       passée sous la ligne des hanches

    La condition sur les genoux est la plus discriminante : dans un squat, même
    très profond, la tête reste au-dessus des hanches et les genoux sont pliés.
    On ne teste volontairement pas la hauteur des mains : dans la posture de
    référence, elles pendent vers les genoux, pas au ras du sol.
    """

    def __init__(self, cfg):
        self.tilt_min = cfg.get("torso_tilt_min", 45.0)
        self.knee_min = cfg.get("knee_angle_min", 130.0)
        self.head_drop_min = cfg.get("head_drop_min", -0.15)
        self.latch = HoldLatch(hold=cfg.get("hold_s", 0.30),
                               release=cfg.get("release_s", 0.9))

    def _checks(self, body):
        """Chaque critère séparément, pour pouvoir dire lequel bloque."""
        return {
            "tete": body.head_drop >= self.head_drop_min,
            "genou": body.knee_angle >= self.knee_min,
            # Version 3D : indispensable face à la caméra, où la bascule 2D
            # s'effondre alors même que la personne est pliée en deux.
            "buste": body.torso_tilt3 >= self.tilt_min,
        }

    def update(self, body, t):
        if self.latch.update(all(self._checks(body).values()), t):
            return [("pickup", {"buste3d": body.torso_tilt3,
                                "genou": body.knee_angle,
                                "tete": body.head_drop})]
        return []

    def telemetry(self, body):
        ok = self._checks(body)
        miss = [k for k, v in ok.items() if not v]
        return {
            "buste3d": f"{body.torso_tilt3:.0f} / {self.tilt_min:.0f}deg"
                       f" {'ok' if ok['buste'] else 'X'}",
            "genou_tendu": f"{body.knee_angle:.0f} / {self.knee_min:.0f}deg"
                           f" {'ok' if ok['genou'] else 'X'}",
            "tete_bassin": f"{body.head_drop:+.2f} / {self.head_drop_min:+.2f}"
                           f" {'ok' if ok['tete'] else 'X'}",
            "penche": "OUI" if self.latch.engaged else ("manque " + ",".join(miss)),
        }


# Ancien nom conservé : le reste du programme et la configuration parlent encore
# de « pickup », qui reste le nom de l'événement sonore.
PickupDetector = BentOverDetector


class FootInspectDetector:
    """Personne debout sur une jambe qui releve l'autre pied pour en voir la semelle.

    Calquee sur la posture de reference : appui sur une jambe tendue, genou
    oppose fortement replie, pied remonte derriere ou sur le cote.

    La proximite tete-pied, qui semblait naturelle, s'est revelee inutilisable :
    dans cette posture la personne reste droite et se contente de baisser les
    yeux, si bien que la distance nez-cheville depasse deux fois la longueur de
    jambe. Trois criteres geometriques la remplacent, tous necessaires :

      pied leve      nettement plus haut que le pied d'appui
      genou replie   la jambe levee est franchement flechie
      appui tendu    l'autre jambe reste droite

    C'est cette combinaison — et non l'un des trois pris isolement — qui separe
    la posture d'un simple pas ou d'un appui hesitant.
    """

    def __init__(self, cfg):
        self.lift_min = cfg.get("foot_lift_min", 0.18)
        self.knee_bend_max = cfg.get("raised_knee_max", 120.0)
        self.support_min = cfg.get("support_knee_min", 150.0)
        self.head_max = cfg.get("head_to_foot_max", 3.5)
        self.latch = HoldLatch(hold=cfg.get("hold_s", 0.45),
                               release=cfg.get("release_s", 1.0))
        self.last = {"cote": "-", "leve": 0.0, "genou": 999.0, "appui": 0.0}

    def update(self, body, t):
        side, lift = body.raised_foot(self.lift_min)
        if side is None:
            self.last = {"cote": "-", "leve": lift, "genou": 999.0, "appui": 0.0}
            self.latch.update(False, t)
            return []

        support = "R" if side == "L" else "L"
        bent = body.knee_angle_of(side)
        straight = body.knee_angle_of(support)
        head = body.head_to_foot(side)
        self.last = {"cote": side, "leve": lift, "genou": bent, "appui": straight}

        ok = (bent <= self.knee_bend_max and straight >= self.support_min
              and head <= self.head_max)
        if self.latch.update(ok, t):
            return [("foot_inspect", {"cote": side, "leve": lift,
                                      "genou_leve": bent, "appui": straight})]
        return []

    def telemetry(self, body):
        return {
            "pied_leve": f"{self.last['cote']} {self.last['leve']:.2f}"
                         f" / {self.lift_min:.2f}",
            "genou_leve": f"{self.last['genou']:.0f} / {self.knee_bend_max:.0f}deg",
            "jambe_appui": f"{self.last['appui']:.0f} / {self.support_min:.0f}deg",
            "semelle": "OUI" if self.latch.engaged else "-",
        }


@dataclass
class GestureSet:
    """Regroupe les trois détecteurs et fusionne leurs événements."""
    squat: SquatDetector
    pickup: BentOverDetector
    foot: FootInspectDetector
    history: list = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg):
        return cls(SquatDetector(cfg.get("squat", {})),
                   BentOverDetector(cfg.get("pickup", {})),
                   FootInspectDetector(cfg.get("foot_inspect", {})))

    def update(self, body, t):
        events = (self.squat.update(body, t)
                  + self.pickup.update(body, t)
                  + self.foot.update(body, t))
        for name, data in events:
            self.history.append((t, name, data))
        del self.history[:-200]
        return events

    def telemetry(self, body):
        out = {}
        out.update(self.squat.telemetry(body))
        out.update(self.pickup.telemetry(body))
        out.update(self.foot.telemetry(body))
        return out
