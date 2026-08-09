# Bodymotion_kinect — pose-driven movement recognition with audio cues

Reads a person's skeleton from a depth sensor or a plain webcam, recognises
specific whole-body movements, fires a sound cue the moment each one is
completed, and estimates body morphology from the same skeleton.

Built on MediaPipe Pose (33 landmarks) with an OpenNI2 capture path for
Asus Xtion / PrimeSense Carmine / Kinect-class sensors.

---

## What it actually does

### 1. Skeleton tracking

33 body landmarks per frame, from either camera. Rendered as a colour-coded
skeleton — **blue for left limbs, orange for right, green for the trunk** — with
black outlining so it stays readable against any background.

Motion trails follow both wrists, both ankles and the hip centre: fading polylines
over the last 45 frames that trace the actual path of a movement rather than just
its current pose. A skeleton-only mode blanks the video and leaves the figure on
black for clean tracing.

### 2. Movement recognition

Three movements, each defined by a combination of geometric conditions rather than
a single threshold. Every condition is measured as a **ratio or an angle**, never
in pixels — so nothing depends on the person's distance from the camera, their
body size, or the resolution.

#### Full squat

| Measure | Meaning |
|---|---|
| `depth = (hip_y − knee_y) / (ankle_y − knee_y)` | **0.0** = hips level with knees (parallel) · **1.0** = hips level with ankles (glutes at floor) · **negative** = standing |
| Knee angle | ~175° standing, <138° counts as squatting |
| Torso tilt | must stay upright, or it's a forward bend, not a squat |

The success cue fires **the instant the depth target is crossed** — at the bottom
of the movement, where feedback is useful. A coaching cue repeats while the person
is squatting but still above target, and goes silent the moment target is reached.
Repetitions are counted independently of whether depth was achieved.

Default target is **0.12** — below parallel. The panel shows the deepest value
reached per rep and overall, which is the number to tune the target against.

#### Bending over to pick something up

| Condition | Default | Role |
|---|---|---|
| 3D torso tilt | ≥ 45° | the fold itself |
| Knee angle | ≥ 130° | **legs stay straight — separates it from a squat** |
| Head drop | ≥ −0.15 | head descended toward/below the hip line |

`head_drop = (nose_y − hip_y) / (ankle_y − hip_y)`. About −1.2 standing, positive
when folded in half. It's the cleanest separator available, because in a squat —
however deep — the head stays above the hips.

The torso tilt is computed **in 3D, using MediaPipe's depth estimate**. This is not
a refinement, it's a requirement: with a camera facing the person, bending toward
the lens foreshortens the torso to nearly a point, so the 2D tilt collapses to ~0°
while the person is fully folded. A 2D-only version never fires from the front.

#### Looking at the sole of a foot

| Condition | Default | Role |
|---|---|---|
| Foot lift | ≥ 0.18 | one foot clearly above the other |
| Raised knee | ≤ 120° | that knee sharply bent |
| Support knee | ≥ 150° | standing leg straight |

Head-to-foot proximity is deliberately **not** a criterion — only a loose sanity
bound. In this posture the person stays upright and just glances down, so the
nose-to-ankle distance runs past twice the leg length. The three geometric
conditions together are what make it specific: a raised but *straight* leg — a
kick — is rejected by the bent-knee condition alone.

### 3. Trigger discipline

Every detector is a state machine with hysteresis, not a per-frame test:

- A condition must hold for a short interval before it counts, so landmark jitter
  can't produce a burst of triggers.
- After firing, the detector re-arms only once the condition has been **released**
  for a set interval. A posture held for thirty seconds produces exactly one event,
  at its start.
- Two successive occurrences produce two events. Both behaviours are covered by
  tests.

### 4. Audio cues

MP3 / OGG / WAV via `pygame.mixer`, one channel per event.

- **A playing sound is never interrupted** — the player refuses to start a cue whose
  channel is still busy, so clips are always heard in full.
- **Cooldowns are auto-corrected**: any cooldown shorter than its own file is raised
  to the file's length at load time. A 23-second clip on a 3-second cooldown would
  otherwise restart itself endlessly. Any file added later is protected the same way.
- **Missing files are not errors.** Events print to console and flash on screen, so
  detection can be tuned before any audio exists.

### 5. Body morphology estimation

Press **M**, stand still with the whole body in frame. The estimator collects 25
accepted samples and reports the median — rejecting frames where the person is
crouching, leaning, partly out of shot, or where the reconstructed scale is
implausible.

Three quantities, and they are **not** of equal reliability. The module is explicit
about this because pretending otherwise would be the easiest way to produce
confident nonsense:

| Quantity | Status | Why |
|---|---|---|
| **Height** | Measured | Needs a physical scale, supplied by MediaPipe's metric world landmarks. Reconstructed segment by segment (ankle→knee→hip→shoulder→head), so it holds even if the person isn't perfectly straight. |
| **Mass** | Estimated, ±15 % | A camera sees widths, not thicknesses. Body volume is rebuilt as elliptical-section cylinders under an assumed depth-to-width ratio, times average body density (1010 kg/m³). It's a morphological estimate, not a scale. |
| **Age** | **Band only — never a number** | Head-to-stature ratio tracks growth (~1:4 infant, ~1:6 at six years, ~1:8 adult) and then stops carrying information. Nothing in adult body shape separates 25 from 45. The module returns a band with the measured ratio and refuses to output years. |

Also reported: shoulder breadth, hip breadth, and a BMI derived from the estimated
mass (inheriting its uncertainty). Every value carries an interval and a confidence
label.

---

## Hardware

**Depth sensor** — Asus Xtion PRO LIVE, PrimeSense Carmine, or any PS1080 device.
Its colour stream is **not** a standard webcam: it exists only through the OpenNI2
PS1080 driver, which is why `cv2.VideoCapture(index)` never finds it no matter how
many indices you try. Verified at 640×480 / 27 fps.

**Any UVC webcam** — works with no extra setup. Everything except depth is
identical; the 3D torso tilt still works, since MediaPipe estimates per-landmark
depth from RGB alone.

---

## Install

```bash
pip install -r requirements.txt
```

**Pose model** (~9 MB, not in the repo):

```bash
curl -o models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
```

**For the depth sensor**, install the OpenNI2 SDK — it provides the PS1080 driver
and NiViewer. The canonical Windows build is `OpenNI-Windows-x64-2.2.0.33.zip` from
Occipital's distribution bucket. Note that this MSI is **unsigned** and dates from
2013; it installs a USB driver. After installing, `NiViewer.exe` in
`Tools/` confirms the sensor works before Python touches it.

MediaPipe 1.0 removed the legacy `mp.solutions.pose` API — this project uses the
Tasks API, hence the model file.

---

## Usage

```bash
python pose_coach.py --source 0                  # laptop webcam
python pose_coach.py --source xtion --mirror     # depth sensor
python pose_coach.py --source clip.mp4 --save out.mp4
python pose_coach.py --list-cameras              # what's openable, incl. OpenNI2 status
python pose_coach.py --mute                      # detection without audio
```

| Key | Action |
|---|---|
| **Q** | Quit |
| **S** | Skeleton-only view on black |
| **T** | Motion trails on/off |
| **C** | Clear trails |
| **M** | Measure body morphology |

Two instances can run at once on different cameras — add `--mute` to the second so
cues don't double up.

### Audio files

Drop into `audio/` with these names:

| File | Fires when |
|---|---|
| `squat_deep.mp3` | Squat depth target reached |
| `squat_cue.mp3` | Repeats while squatting but still too high |
| `squat_rep.mp3` | Rep completed without reaching depth |
| `pickup.mp3` | Bent over to pick something up |
| `foot_inspect.mp3` | Looking at the sole of a foot |

---

## Live tuning

The on-screen panel shows every measured value against its threshold, with `ok` or
`X` per condition, so when something won't trigger you can see exactly which one is
short:

```
buste3d          83 / 45deg ok
genou_tendu     178 / 130deg ok
tete_bassin    +0.29 / -0.15 ok
penche          OUI
profondeur     +0.31 / 0.12 ok
meilleur       rep +0.31  max +0.42
```

All thresholds live in `config.json`, grouped per gesture, each with a note
explaining what loosening it costs.

---

## Tests

```bash
python tests/test_gestures.py        # 44 assertions
python tests/test_anthropometry.py   # 30 assertions
```

No camera or model needed — synthetic landmark sets of known geometry. Beyond
checking that each gesture fires, the suites verify what must **not** fire: a deep
squat is not a bend-over, a mild lean is not a bend-over, a kick is not sole
inspection. They also cover scale invariance, single-fire-per-occurrence, and the
front-facing bend that broke the 2D tilt.

---

## Engineering notes

Decisions that aren't obvious, each found by testing rather than by design:

**2D torso tilt is unusable from the front.** Bending toward the lens collapses both
`dx` and `dy`, so the angle reads ~0° on a person folded double. The 3D version
using MediaPipe's depth estimate is the only one that works head-on.

**A parked posture is measured by displacement, not speed.** A stationary landmark
jitters several pixels between frames — enough to keep any speed-based threshold
permanently above its limit.

**Head height comes from inter-ear breadth**, not from an ear-to-nose distance.
Averaging the two ears into a midpoint discards exactly the lateral separation that
carries the scale; done that way, head height came out at 11 cm.

**A squat depth target of 0.80 never fires.** That's glutes essentially on the floor.
Reps were counted while the cue stayed silent. Below parallel is ~0.12.

**Two independent filters guard the morphology estimate**: a sanity gate rejects
implausible scales on entry, and the median absorbs plausible-but-wrong frames that
pass the gate. Tests cover both separately.

---

## Limitations

- Mass is an estimate under assumptions about body thickness a camera cannot see.
- Age resolves to a band, never a number, and only during growth.
- Morphology needs the whole body in frame, standing; results degrade quickly with
  partial visibility.
- Occlusion and loose clothing shift landmark positions and therefore every derived
  measure.
- Single person: the model tracks one pose at a time.
- Force-killing the process skips sensor release and can leave a PS1080 device in a
  bad state until it is unplugged and reconnected. Quit with **Q**.
