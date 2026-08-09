"""Source video pour capteurs OpenNI2 (Asus Xtion PRO LIVE, PrimeSense Carmine).

Expose la meme interface que `cv2.VideoCapture` — `read()`, `isOpened()`,
`release()` — pour que le reste du programme n'ait pas a savoir d'ou vient
l'image.

Le flux couleur de l'Xtion PRO LIVE n'est PAS accessible comme webcam standard :
il passe obligatoirement par le pilote PS1080 d'OpenNI2. C'est pourquoi
`cv2.VideoCapture(index)` ne le trouve jamais, meme capteur branche et pilote
installe.

Prerequis : SDK OpenNI2 installe (fournit Redist/ et le pilote PS1080), plus
`pip install primesense`.
"""

import os

import numpy as np

DEFAULT_REDIST = r"C:\Program Files\OpenNI2\Redist"
_initialised = False


def available(redist=None):
    """Le capteur est-il utilisable ? Ne leve jamais."""
    try:
        from primesense import openni2                      # noqa: F401
    except ImportError:
        return False, "bindings 'primesense' absentes (pip install primesense)"
    path = redist or os.environ.get("OPENNI2_REDIST", DEFAULT_REDIST)
    if not os.path.isdir(path):
        return False, f"SDK OpenNI2 introuvable : {path}"
    return True, path


class XtionSource:
    """Flux couleur (et profondeur en option) d'un capteur OpenNI2."""

    def __init__(self, redist=None, width=640, height=480, fps=30,
                 with_depth=False, mirror=False):
        from primesense import openni2
        from primesense import _openni2 as c_api

        global _initialised
        path = redist or os.environ.get("OPENNI2_REDIST", DEFAULT_REDIST)
        if not _initialised:
            openni2.initialize(path)
            _initialised = True
        self._openni2 = openni2

        self.dev = openni2.Device.open_any()
        info = self.dev.get_device_info()
        self.name = f"{info.name.decode(errors='ignore')} ({info.vendor.decode(errors='ignore')})"

        self.color = self.dev.create_color_stream()
        try:
            self.color.set_video_mode(c_api.OniVideoMode(
                pixelFormat=c_api.OniPixelFormat.ONI_PIXEL_FORMAT_RGB888,
                resolutionX=width, resolutionY=height, fps=fps))
        except Exception:                                   # noqa: BLE001
            pass            # le capteur garde son mode par defaut (320x240)
        self.color.start()
        try:
            self.color.set_mirroring_enabled(bool(mirror))
        except Exception:                                   # noqa: BLE001
            pass

        self.depth = None
        if with_depth:
            self.depth = self.dev.create_depth_stream()
            try:
                self.depth.set_video_mode(c_api.OniVideoMode(
                    pixelFormat=c_api.OniPixelFormat.ONI_PIXEL_FORMAT_DEPTH_1_MM,
                    resolutionX=width, resolutionY=height, fps=fps))
            except Exception:                               # noqa: BLE001
                pass
            self.depth.start()

        self._open = True

    # ---------------------------------------------------- interface VideoCapture
    def isOpened(self):                                     # noqa: N802
        return self._open

    def read(self):
        if not self._open:
            return False, None
        try:
            frame = self.color.read_frame()
            h, w = frame.height, frame.width
            buf = np.frombuffer(frame.get_buffer_as_uint8(), dtype=np.uint8)
            rgb = buf.reshape(h, w, 3)
            return True, rgb[:, :, ::-1].copy()             # RGB -> BGR
        except Exception:                                   # noqa: BLE001
            return False, None

    def read_depth(self):
        """Profondeur en millimetres (uint16), ou None si non demandee."""
        if self.depth is None:
            return None
        try:
            frame = self.depth.read_frame()
            buf = np.frombuffer(frame.get_buffer_as_uint16(), dtype=np.uint16)
            return buf.reshape(frame.height, frame.width)
        except Exception:                                   # noqa: BLE001
            return None

    def get(self, prop):
        return 0.0

    def grab(self):
        ok, _ = self.read()
        return ok

    def release(self):
        if not self._open:
            return
        self._open = False
        for st in (self.color, self.depth):
            if st is None:
                continue
            try:
                st.stop()
                st.close()
            except Exception:                               # noqa: BLE001
                pass
        try:
            self.dev.close()
        except Exception:                                   # noqa: BLE001
            pass


def open_source(spec, mirror=False):
    """`spec` = 'xtion', un index de camera, ou un chemin de fichier."""
    import cv2
    if str(spec).lower() in ("xtion", "openni", "depth", "primesense"):
        ok, detail = available()
        if not ok:
            raise RuntimeError(f"capteur OpenNI2 indisponible : {detail}")
        src = XtionSource(mirror=mirror)
        print(f"Source : {src.name} via OpenNI2")
        return src
    cap = cv2.VideoCapture(int(spec) if str(spec).isdigit() else spec)
    if not cap.isOpened():
        raise RuntimeError(f"source illisible : {spec}")
    print(f"Source : {spec} via OpenCV")
    return cap
