"""Coach de mouvement : pose MediaPipe, gestes, lignes vocales."""

from .audio import VoicePlayer
from .gestures import FootInspectDetector, GestureSet, PickupDetector, SquatDetector
from .landmarks import Body, PoseReader

__all__ = ["VoicePlayer", "GestureSet", "SquatDetector", "PickupDetector",
           "FootInspectDetector", "Body", "PoseReader"]
