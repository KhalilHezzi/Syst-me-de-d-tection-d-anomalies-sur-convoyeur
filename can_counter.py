# =============================================================
#  can_counter.py — Comptage des canettes
#                   (normales / renversees / ecrasees)
# =============================================================
"""
Suit chaque canette d'une frame a l'autre (rapprochement par position
+ vitesse) et compte :

  EN VUE : combien de canettes de chaque type sont visibles maintenant
  TOTAL  : combien de canettes differentes sont passees depuis le
           demarrage (une canette n'est comptee qu'une seule fois,
           meme si la detection clignote d'une frame a l'autre)

Reglages optionnels (a ajouter dans config.py si besoin, sinon valeurs
par defaut ci-dessous) :

    COUNT_MIN_HITS    = 3     # frames de presence avant de compter
    COUNT_MAX_AGE     = 15    # frames d'absence avant d'oublier une canette
    COUNT_MATCH_SCALE = 1.2   # distance max de rapprochement (x taille canette)
"""

import math

import cv2

import config

NORMAL      = 0      # class_id "canette_normale"
REVERSED    = 1      # class_id "canette_renversee"
CRUSHED     = 3      # class_id "canette_ecrasee"
CAN_CLASSES = (NORMAL, REVERSED, CRUSHED)

# (texte affiche, class_id, couleur BGR par defaut)
ROWS = (("Normales",   NORMAL,   (0, 200, 0)),
        ("Renversees", REVERSED, (0, 0, 255)),
        ("Ecrasees",   CRUSHED,  (255, 0, 255)))


def _zero():
    return {c: 0 for c in CAN_CLASSES}


class _Track:
    """Une canette suivie d'une frame a l'autre."""

    def __init__(self, cx, cy, size, cls):
        self.cx, self.cy = cx, cy
        self.vx, self.vy = 0.0, 0.0          # vitesse en px / frame
        self.size        = size
        self.votes       = _zero()
        self.votes[cls] += 1
        self.last_cls    = cls
        self.hits        = 1                 # nb de frames ou elle a ete vue
        self.missed      = 0                 # frames consecutives sans detection

    @property
    def cls(self):
        """Classe majoritaire (en cas d'egalite : la plus recente)."""
        return max(CAN_CLASSES,
                   key=lambda c: (self.votes[c], c == self.last_cls))

    def predicted(self):
        """Position attendue dans la prochaine frame (vitesse constante)."""
        n = self.missed + 1
        return self.cx + self.vx * n, self.cy + self.vy * n

    def update(self, cx, cy, size, cls):
        n = self.missed + 1                  # frames ecoulees depuis la derniere vue
        a = 1.0 if self.hits == 1 else 0.5   # lissage de la vitesse
        self.vx = a * ((cx - self.cx) / n) + (1 - a) * self.vx
        self.vy = a * ((cy - self.cy) / n) + (1 - a) * self.vy
        self.cx, self.cy = cx, cy
        self.size        = 0.5 * size + 0.5 * self.size
        self.votes[cls] += 1
        self.last_cls    = cls
        self.hits       += 1
        self.missed      = 0


class CanCounter:
    """Compte les canettes normales, renversees et ecrasees."""

    def __init__(self):
        self.min_hits    = getattr(config, "COUNT_MIN_HITS", 3)
        self.max_age     = getattr(config, "COUNT_MAX_AGE", 15)
        self.match_scale = getattr(config, "COUNT_MATCH_SCALE", 1.2)
        self.reset()
        print("[Counter] Compteur de canettes initialise")

    # ----------------------------------------------------------
    def reset(self):
        """Remet les compteurs a zero."""
        self.tracks = []                     # canettes actuellement suivies
        self._done  = _zero()                # canettes terminees (deja sorties)
        self._view  = _zero()

    # ----------------------------------------------------------
    def update(self, detections: list[dict]) -> dict:
        """
        Met a jour le suivi avec les detections d'une frame.

        Returns
        -------
        {"in_view": {0: n, 1: n, 3: n}, "total": {0: n, 1: n, 3: n}}
        """
        # 1. Ne garder que les canettes (pas les zones vides)
        dets = []
        for d in detections:
            cls = d["class_id"]
            if cls not in CAN_CLASSES:
                continue
            x1, y1, x2, y2 = d["bbox"]
            dets.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0,
                         (abs(x2 - x1) + abs(y2 - y1)) / 2.0, cls))

        self._view = {c: sum(1 for d in dets if d[3] == c)
                      for c in CAN_CLASSES}

        # 2. Rapprocher detections et canettes suivies
        matches, used_t, used_d = self._match(dets)
        for ti, di in matches:
            cx, cy, size, cls = dets[di]
            self.tracks[ti].update(cx, cy, size, cls)

        # 3. Canettes non retrouvees : une frame d'absence de plus
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missed += 1

        # 4. Detections sans canette associee : nouvelle canette
        for di, (cx, cy, size, cls) in enumerate(dets):
            if di not in used_d:
                self.tracks.append(_Track(cx, cy, size, cls))

        # 5. Oublier les canettes absentes depuis trop longtemps
        alive = []
        for t in self.tracks:
            if t.missed > self.max_age:
                if t.hits >= self.min_hits:
                    self._done[t.cls] += 1
            else:
                alive.append(t)
        self.tracks = alive

        return self.counts()

    # ----------------------------------------------------------
    def counts(self) -> dict:
        """Compteurs courants (sans nouvelle detection)."""
        total = dict(self._done)
        for t in self.tracks:
            if t.hits >= self.min_hits:
                total[t.cls] += 1
        return {"in_view": dict(self._view), "total": total}

    # ----------------------------------------------------------
    def summary(self, counts: dict) -> str:
        """Texte court pour la console."""
        return (f"Normales={counts['total'][NORMAL]} "
                f"Renversees={counts['total'][REVERSED]} "
                f"Ecrasees={counts['total'][CRUSHED]}")

    # ----------------------------------------------------------
    def _match(self, dets):
        """Association gloutonne : les paires les plus proches d'abord."""
        pairs = []
        for ti, t in enumerate(self.tracks):
            px, py = t.predicted()
            gate = self.match_scale * t.size * min(1 + 0.25 * t.missed, 2.0)
            for di, d in enumerate(dets):
                dist = math.hypot(d[0] - px, d[1] - py)
                if dist <= gate:
                    pairs.append((dist, ti, di))
        pairs.sort()

        used_t, used_d, matches = set(), set(), []
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            matches.append((ti, di))
        return matches, used_t, used_d

    # ----------------------------------------------------------
    def draw(self, frame, counts: dict):
        """Dessine le panneau de comptage (haut droite, sous la banniere)."""
        h, w = frame.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        pw, ph = 250, 114
        x0, y0 = w - pw - 10, 60

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + pw, y0 + ph),
                      (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        grey = (200, 200, 200)
        cv2.putText(frame, "COMPTEUR", (x0 + 10, y0 + 20),
                    font, 0.5, grey, 1, cv2.LINE_AA)
        cv2.putText(frame, "EN VUE", (x0 + 128, y0 + 20),
                    font, 0.4, grey, 1, cv2.LINE_AA)
        cv2.putText(frame, "TOTAL", (x0 + 196, y0 + 20),
                    font, 0.4, grey, 1, cv2.LINE_AA)

        for i, (label, cls, default_color) in enumerate(ROWS):
            y     = y0 + 48 + i * 28
            color = config.CLASS_COLORS.get(cls, default_color)
            cv2.rectangle(frame, (x0 + 10, y - 12), (x0 + 22, y),
                          color, -1)
            cv2.putText(frame, label, (x0 + 30, y),
                        font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, f"{counts['in_view'][cls]}", (x0 + 140, y),
                        font, 0.6, color, 2, cv2.LINE_AA)
            cv2.putText(frame, f"{counts['total'][cls]}", (x0 + 205, y),
                        font, 0.6, color, 2, cv2.LINE_AA)
        return frame
