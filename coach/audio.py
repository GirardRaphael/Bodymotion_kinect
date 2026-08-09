"""Lecture des lignes vocales, avec temporisation par événement.

Conçu pour fonctionner **avant** que les MP3 n'existent : un fichier manquant
n'interrompt rien, l'événement est simplement journalisé à l'écran. On peut donc
régler les seuils de détection tout de suite et déposer les voix ensuite.

Un canal audio distinct par événement : la consigne de squat, qui se répète,
ne coupe pas la ligne de ramassage si les deux surviennent coup sur coup.
"""

import os
import time

_MIXER_OK = False
try:
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    pygame.mixer.set_num_channels(8)
    _MIXER_OK = True
except Exception as exc:                                    # noqa: BLE001
    print(f"[audio] mixer indisponible ({exc}) — mode silencieux")


class VoicePlayer:
    """Associe un nom d'événement à un fichier son, et respecte un délai minimal."""

    def __init__(self, folder, mapping, cooldowns=None, volume=1.0):
        self.folder = folder
        self.mapping = mapping
        self.cooldowns = cooldowns or {}
        self.volume = volume
        self.sounds = {}
        self.channels = {}
        self.lengths = {}
        self._last = {}
        self.missing = []
        self.adjusted = []
        if _MIXER_OK:
            self._load()

    def _load(self):
        for i, (event, filename) in enumerate(self.mapping.items()):
            path = os.path.join(self.folder, filename)
            if not os.path.exists(path):
                self.missing.append(filename)
                continue
            try:
                snd = pygame.mixer.Sound(path)
                snd.set_volume(self.volume)
                self.sounds[event] = snd
                self.channels[event] = pygame.mixer.Channel(i % 8)
                self.lengths[event] = snd.get_length()

                # Un delai plus court que le son lui-meme le ferait redemarrer
                # avant sa fin, en boucle. On releve donc le plancher a la duree
                # reelle du fichier : n'importe quel MP3 depose ensuite est
                # protege sans avoir a toucher au reglage.
                configured = self.cooldowns.get(event, 0.0)
                if configured < self.lengths[event]:
                    self.cooldowns[event] = self.lengths[event]
                    self.adjusted.append(
                        f"{event} {configured:.1f}s -> {self.lengths[event]:.1f}s")
            except Exception as exc:                        # noqa: BLE001
                print(f"[audio] illisible {filename}: {exc}")
                self.missing.append(filename)

    # ------------------------------------------------------------------
    def play(self, event, now=None) -> str:
        """Joue la ligne associée, sans jamais couper une lecture en cours.

        Deux verrous, dans cet ordre : une lecture déjà en cours n'est jamais
        interrompue — le son est donc toujours entendu en entier — puis le délai
        minimal empêche un redéclenchement trop rapproché.
        """
        now = time.time() if now is None else now
        snd = self.sounds.get(event)
        if snd is None:
            self._last[event] = now
            return "sans_son"

        ch = self.channels.get(event)
        if ch is not None and ch.get_busy():
            return "deja_en_cours"

        gap = self.cooldowns.get(event, 0.0)
        if gap and (now - self._last.get(event, -1e9)) < gap:
            return "temporise"

        self._last[event] = now
        try:
            (ch.play(snd) if ch is not None else snd.play())
            return "joue"
        except Exception as exc:                            # noqa: BLE001
            return f"erreur:{exc}"

    def stop(self, event):
        ch = self.channels.get(event)
        if ch is not None:
            ch.stop()

    def stop_all(self):
        if _MIXER_OK:
            pygame.mixer.stop()

    # ------------------------------------------------------------------
    def status(self):
        ready = sorted(self.sounds)
        lines = [f"Dossier audio : {self.folder}"]
        if not _MIXER_OK:
            lines.append("  mixer indisponible — aucun son ne sera joué")
        for ev in ready:
            lines.append(f"  {ev:<14} {self.mapping[ev]}  ({self.lengths[ev]:.1f} s)")
        if not ready:
            lines.append("  aucune ligne vocale chargée")
        if self.adjusted:
            lines.append("  délai relevé à la durée du son : "
                         + " ; ".join(self.adjusted))
        if self.missing:
            lines.append(f"  manquantes : {', '.join(self.missing)}")
            lines.append("  (les événements seront affichés sans son)")
        return "\n".join(lines)
