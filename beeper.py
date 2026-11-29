# =============================================================
#  beeper.py — Signal sonore quand l'alarme se declenche
# =============================================================
"""
Joue un bip long ("biiiiip") quand l'alarme est active, SANS bloquer
la boucle de detection (le son est joue dans un thread separe).

  - 1 bip des que l'alarme se declenche
  - puis 1 bip toutes les BEEP_REPEAT_S secondes tant qu'elle reste active
    (BEEP_REPEAT_S = 0  ->  un seul bip par alarme)

Reglages optionnels (a ajouter dans config.py si besoin, sinon valeurs
par defaut ci-dessous) :

    BEEP_ENABLED     = True
    BEEP_FREQ_HZ     = 1000    # hauteur du son (37 a 32767)
    BEEP_DURATION_MS = 800     # longueur du bip
    BEEP_REPEAT_S    = 2.0     # delai entre deux bips pendant l'alarme

Sur Windows : module standard `winsound`.
Ailleurs (Linux / carte embarquee) : cloche du terminal en secours.
"""

import threading
import time

import config

try:
    import winsound                      # Windows uniquement
except ImportError:
    winsound = None


class Beeper:
    """Bip sonore non bloquant, declenche par l'etat d'alarme."""

    def __init__(self, time_fn=time.monotonic):
        self.enabled     = getattr(config, "BEEP_ENABLED", True)
        self.freq        = int(min(max(getattr(config, "BEEP_FREQ_HZ", 1000), 37), 32767))
        self.duration_ms = int(max(getattr(config, "BEEP_DURATION_MS", 800), 50))
        self.repeat_s    = getattr(config, "BEEP_REPEAT_S", 2.0)
        self.muted       = False

        self._time       = time_fn
        self._prev_alarm = False
        self._last_beep  = None              # instant du dernier bip
        self._playing    = False
        self._lock       = threading.Lock()

        # Ecart minimum entre deux bips : jamais de chevauchement
        self._min_gap = self.duration_ms / 1000.0 + 0.2

        print("[Beeper] Signal sonore " +
              ("active" if self.enabled else "desactive") +
              "  (touche m = muet)")

    # ----------------------------------------------------------
    def update(self, alarm_active: bool) -> None:
        """A appeler a chaque frame avec l'etat d'alarme (report["alarm"])."""
        now = self._time()

        if alarm_active and self.enabled and not self.muted:
            since = None if self._last_beep is None else now - self._last_beep
            rising   = not self._prev_alarm
            ready    = since is None or since >= self._min_gap
            repeat   = (self.repeat_s > 0 and since is not None
                        and since >= self.repeat_s)
            if (rising and ready) or repeat or (since is None):
                self._start_beep(now)

        self._prev_alarm = alarm_active

    # ----------------------------------------------------------
    def _start_beep(self, now) -> None:
        with self._lock:
            if self._playing:                # un bip est deja en cours
                return
            self._playing   = True
            self._last_beep = now
        threading.Thread(target=self._play, daemon=True).start()

    def _play(self) -> None:
        try:
            if winsound is not None:
                winsound.Beep(self.freq, self.duration_ms)
            else:
                print("\a", end="", flush=True)
                time.sleep(self.duration_ms / 1000.0)
        except Exception as exc:             # pas de sortie audio, etc.
            print(f"[Beeper] Impossible de jouer le son : {exc}")
        finally:
            with self._lock:
                self._playing = False
