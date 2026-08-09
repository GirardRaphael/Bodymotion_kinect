"""Coach de mouvement : squat, ramassage au sol, inspection de semelle.

    python pose_coach.py --source 0
    python pose_coach.py --source 0 --mirror          # vue en miroir, plus naturelle
    python pose_coach.py --source video.mp4 --save sortie.mp4
    python pose_coach.py --list-cameras

Trois gestes reconnus, chacun déclenchant une ligne vocale :

  squat_cue      en squat mais pas encore assez bas — la consigne se répète
  squat_deep     profondeur cible atteinte (fesses au sol) — une seule fois
  squat_rep      remontée complète, répétition comptée
  pickup         ramassage d'un objet au sol
  foot_inspect   personne regardant la semelle de son pied

Le programme tourne sans les MP3 : les événements s'affichent, et il suffit de
déposer les fichiers dans `audio/` pour qu'ils soient joués au lancement suivant.

Tout le texte incrusté est en ASCII : cv2.putText ne rend pas les accents.
"""

import argparse
import json
import os
import sys
import time

import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from collections import deque                                    # noqa: E402

from coach.anthropometry import BodyEstimator                    # noqa: E402
from coach.audio import VoicePlayer                              # noqa: E402
from coach.gestures import GestureSet                            # noqa: E402
from coach.landmarks import (L_ANKLE, L_ELBOW, L_HIP, L_KNEE,    # noqa: E402
                             L_SHOULDER, L_WRIST, R_ANKLE, R_ELBOW,
                             R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
                             SKELETON, Body, PoseReader)
from coach.xtion import open_source                              # noqa: E402

# Membres gauches, droits et tronc en couleurs distinctes : c'est ce qui rend un
# squelette lisible quand la personne se tourne ou se penche.
LEFT = {(L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST), (L_HIP, L_KNEE),
        (L_KNEE, L_ANKLE)}
RIGHT = {(R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST), (R_HIP, R_KNEE),
         (R_KNEE, R_ANKLE)}
COL_LEFT, COL_RIGHT, COL_TRUNK = (90, 200, 255), (255, 170, 90), (150, 235, 150)
TRAIL_JOINTS = ((L_WRIST, (255, 120, 220)), (R_WRIST, (255, 120, 220)),
                (L_ANKLE, (120, 220, 255)), (R_ANKLE, (120, 220, 255)),
                (L_HIP, (140, 255, 170)))

FONT = cv2.FONT_HERSHEY_SIMPLEX
WIN = "Coach de mouvement - Q pour quitter"

EVENT_STYLE = {
    "squat_cue":    ((60, 190, 250), "PLUS BAS"),
    "squat_deep":   ((80, 230, 90),  "PROFONDEUR ATTEINTE"),
    "squat_rep":    ((230, 190, 70), "REPETITION"),
    "pickup":       ((240, 140, 240), "RAMASSAGE"),
    "foot_inspect": ((120, 200, 255), "SEMELLE"),
}


def parse_args():
    p = argparse.ArgumentParser(description="Coach de mouvement par pose")
    p.add_argument("--source", default="0",
                   help="index de camera, 'xtion' (capteur OpenNI2), ou fichier video")
    p.add_argument("--skeleton-only", action="store_true",
                   help="squelette sur fond noir des le depart (touche S)")
    p.add_argument("--config", default="config.json")
    p.add_argument("--model", default=None, help="remplace le modele du config")
    p.add_argument("--mirror", action="store_true", help="image en miroir")
    p.add_argument("--no-show", action="store_true")
    p.add_argument("--save", default=None)
    p.add_argument("--mute", action="store_true", help="detection sans son")
    p.add_argument("--list-cameras", action="store_true")
    return p.parse_args()


def list_cameras():
    print("Recherche des cameras ouvrables...\n")
    found = []
    for i in range(6):
        cap = cv2.VideoCapture(i, cv2.CAP_MSMF)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok:
                print(f"  index {i} : {frame.shape[1]}x{frame.shape[0]}")
                found.append(i)
        cap.release()
    if not found:
        print("  aucune camera ouvrable")
    print("\nCapteurs de profondeur (PrimeSense, Xtion, Kinect) :")
    ok = cv2.VideoCapture(cv2.CAP_OPENNI2).isOpened()
    print(f"  backend OPENNI2 : {'disponible' if ok else 'INDISPONIBLE'}")
    if not ok:
        print("  opencv-python n'est pas compile avec OpenNI2 : ces capteurs")
        print("  ne peuvent pas etre ouverts par cv2, meme pilotes installes.")
    return found


# ------------------------------------------------------------------ affichage
def draw_skeleton(frame, pts, thick=3):
    h, w = frame.shape[:2]

    def xy(p):
        return int(p.x * w), int(p.y * h)

    for a, b in SKELETON:
        if pts[a].visible <= 0.4 or pts[b].visible <= 0.4:
            continue
        pair = (a, b)
        colour = (COL_LEFT if pair in LEFT else
                  COL_RIGHT if pair in RIGHT else COL_TRUNK)
        cv2.line(frame, xy(pts[a]), xy(pts[b]), (0, 0, 0), thick + 3, cv2.LINE_AA)
        cv2.line(frame, xy(pts[a]), xy(pts[b]), colour, thick, cv2.LINE_AA)

    for i, p in enumerate(pts):
        if p.visible <= 0.4:
            continue
        big = i in (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE,
                    L_ANKLE, R_ANKLE, L_WRIST, R_WRIST, L_ELBOW, R_ELBOW)
        cv2.circle(frame, xy(p), 6 if big else 3, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(frame, xy(p), 4 if big else 2, (255, 255, 255), -1, cv2.LINE_AA)


def draw_trails(frame, trails):
    """Sillage des articulations : la trajectoire du mouvement, pas seulement sa pose."""
    h, w = frame.shape[:2]
    for idx, colour in TRAIL_JOINTS:
        pts = trails.get(idx)
        if not pts or len(pts) < 2:
            continue
        n = len(pts)
        for i in range(1, n):
            fade = i / n
            c = tuple(int(v * (0.25 + 0.75 * fade)) for v in colour)
            cv2.line(frame,
                     (int(pts[i - 1][0] * w), int(pts[i - 1][1] * h)),
                     (int(pts[i][0] * w), int(pts[i][1] * h)),
                     c, max(1, int(1 + 3 * fade)), cv2.LINE_AA)


def draw_depth_gauge(frame, depth, target):
    """Jauge verticale : ou en est le bassin par rapport a la cible."""
    h, w = frame.shape[:2]
    x, y0, y1, bw = w - 62, 110, h - 120, 26
    cv2.rectangle(frame, (x, y0), (x + bw, y1), (55, 55, 60), -1)

    def to_y(value):                      # -0.4 en haut, 1.1 en bas
        u = (value + 0.4) / 1.5
        return int(y1 - max(0.0, min(1.0, u)) * (y1 - y0))

    ty = to_y(target)
    cv2.rectangle(frame, (x, ty), (x + bw, y1), (40, 90, 55), -1)
    reached = depth >= target
    col = (80, 230, 90) if reached else (60, 190, 250)
    dy = to_y(depth)
    cv2.rectangle(frame, (x, dy), (x + bw, y1), col, -1)
    cv2.line(frame, (x - 6, ty), (x + bw + 6, ty), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(frame, (x, y0), (x + bw, y1), (170, 170, 170), 1)
    cv2.putText(frame, "SOL", (x - 6, y1 + 18), FONT, 0.42, (170, 170, 170), 1,
                cv2.LINE_AA)
    cv2.putText(frame, f"{depth:+.2f}", (x - 12, dy - 8), FONT, 0.48, col, 1,
                cv2.LINE_AA)


def draw_panel(frame, lines, x=12, y=100, width=330):
    sub = frame[y:y + 26 + 22 * len(lines), x:x + width]
    if sub.size:
        cv2.addWeighted(sub * 0, 0.55, sub, 0.45, 0, sub)
    yy = y + 22
    for k, v in lines:
        cv2.putText(frame, f"{k:<12}{v}", (x + 10, yy), FONT, 0.46,
                    (225, 225, 225), 1, cv2.LINE_AA)
        yy += 22


def draw_events(frame, recent, now):
    h = frame.shape[0]
    y = h - 22
    for t, name, _ in reversed(recent[-6:]):
        age = now - t
        if age > 6.0:
            continue
        colour, label = EVENT_STYLE.get(name, ((200, 200, 200), name.upper()))
        fade = max(0.25, 1.0 - age / 6.0)
        c = tuple(int(v * fade) for v in colour)
        cv2.putText(frame, f"{age:4.1f}s  {label}", (14, y), FONT, 0.52, c, 1,
                    cv2.LINE_AA)
        y -= 24


def flash(frame, name):
    colour, label = EVENT_STYLE.get(name, ((255, 255, 255), name))
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), colour, 6)
    size = cv2.getTextSize(label, FONT, 1.1, 3)[0]
    cv2.putText(frame, label, ((w - size[0]) // 2, 78), FONT, 1.1, (0, 0, 0), 5,
                cv2.LINE_AA)
    cv2.putText(frame, label, ((w - size[0]) // 2, 78), FONT, 1.1, colour, 2,
                cv2.LINE_AA)


# ------------------------------------------------------------------ principal
def main():
    args = parse_args()
    if args.list_cameras:
        list_cameras()
        return

    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, args.config), encoding="utf-8") as f:
        cfg = json.load(f)

    model = args.model or os.path.join(here, cfg.get("model"))
    reader = PoseReader(model, cfg.get("min_confidence", 0.5))
    gestures = GestureSet.from_config(cfg)

    acfg = cfg.get("audio", {})
    player = VoicePlayer(os.path.join(here, acfg.get("folder", "audio")),
                         acfg.get("files", {}), acfg.get("cooldown_s", {}),
                         acfg.get("volume", 1.0))
    print(player.status())
    if args.mute:
        print("  --mute : detection seule, aucun son")

    cap = open_source(args.source, mirror=args.mirror)

    writer = None
    t0 = time.time()
    frames = 0
    last_flash = (0.0, None)
    skeleton_only = args.skeleton_only
    show_trails = True
    trails = {idx: deque(maxlen=45) for idx, _ in TRAIL_JOINTS}
    estimator = BodyEstimator()
    measuring = False
    measure_msg = ""

    print("\nGestes suivis : squat (profondeur), ramassage au sol, semelle.")
    print("Touches : Q quitter | S squelette seul | T sillage | C effacer")
    print("          M mesurer la morphologie (debout, corps entier dans le champ)\n")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            now = time.time()
            t = now - t0
            frames += 1

            pts = reader(frame, int(t * 1000))
            if skeleton_only:
                frame = frame * 0
            if pts:
                body = Body(pts)
                for idx in trails:
                    if pts[idx].visible > 0.4:
                        trails[idx].append((pts[idx].x, pts[idx].y))
                if show_trails:
                    draw_trails(frame, trails)
                draw_skeleton(frame, pts)
                if body.visibility > 0.4:
                    for name, data in gestures.update(body, t):
                        if not args.mute:
                            state = player.play(name, now)
                        else:
                            state = "muet"
                        last_flash = (t, name)
                        detail = "  ".join(f"{k}={v:.2f}" if isinstance(v, float)
                                           else f"{k}={v}" for k, v in data.items())
                        print(f"[{t:7.2f}s] {name:<13} {state:<10} {detail}")
                    draw_depth_gauge(frame, body.depth, gestures.squat.target_depth)
                    draw_panel(frame, list(gestures.telemetry(body).items()))

                    if measuring:
                        done, why = estimator.add(body, reader.last_world)
                        measure_msg = why
                        if done:
                            measuring = False
                            print("\n--- morphologie estimee ---")
                            for k, v in estimator.summary_lines():
                                print(f"  {k:<10}{v}")
                            print("  " + estimator.result["note_age"] + "\n")
                else:
                    cv2.putText(frame, "corps partiellement visible", (14, 122),
                                FONT, 0.6, (60, 190, 250), 1, cv2.LINE_AA)
            else:
                cv2.putText(frame, "aucune personne detectee", (14, 122), FONT,
                            0.6, (60, 190, 250), 1, cv2.LINE_AA)

            fps = frames / max(now - t0, 1e-6)
            cv2.putText(frame, f"{fps:4.1f} img/s   reps {gestures.squat.reps}",
                        (14, 34), FONT, 0.62, (235, 235, 235), 2, cv2.LINE_AA)
            if measuring or estimator.result:
                lines = estimator.summary_lines()
                if measuring:
                    lines = [("mesure", f"{len(estimator.samples)}/{estimator.need}"),
                             ("consigne", measure_msg[:34])]
                draw_panel(frame, lines, x=12,
                           y=frame.shape[0] - 40 - 22 * len(lines), width=390)

            draw_events(frame, gestures.history, t)
            if last_flash[1] and (t - last_flash[0]) < 0.7:
                flash(frame, last_flash[1])

            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(
                        args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20.0,
                        (frame.shape[1], frame.shape[0]))
                writer.write(frame)
            if not args.no_show:
                cv2.imshow(WIN, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    skeleton_only = not skeleton_only
                elif key == ord("t"):
                    show_trails = not show_trails
                elif key == ord("c"):
                    for d in trails.values():
                        d.clear()
                elif key == ord("m"):
                    estimator.reset()
                    measuring = True
                    measure_msg = "tenez-vous debout, corps entier visible"
                    print("\nMesure morphologique : debout, jambes tendues, "
                          "corps entier dans le champ...")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
            print(f"\nVideo -> {args.save}")
        reader.close()
        player.stop_all()
        cv2.destroyAllWindows()

    print(f"\n{frames} images, {gestures.squat.reps} squats comptes, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
