# =============================================================
#  analyzer.py — Analyse des anomalies sur le convoyeur
# =============================================================
"""
Reçoit la liste des détections et retourne :
  - Liste des anomalies détectées
  - Distances inter-canettes (le long de l'axe du convoyeur)
  - Décision finale (OK / ALARME)
"""

import config


# ── Types d'anomalies ─────────────────────────────────────────
ANOMALY_REVERSED   = "CANETTE_RENVERSEE"
ANOMALY_CRUSHED    = "CANETTE_ECRASEE"
ANOMALY_EMPTY_ZONE = "ZONE_VIDE"
ANOMALY_SPACING    = "ESPACEMENT_ANORMAL"

# Classes qui sont de vraies canettes (pour le calcul des écarts) :
# 0 = normale, 1 = renversée, 3 = écrasée  (2 = zone vide, exclue)
CAN_CLASSES = (0, 1, 3)


class ConveyorAnalyzer:
    """Analyse la scène détectée et identifie les anomalies."""

    def __init__(self, axis: str = None):
        self.max_gap      = config.MAX_GAP_PX
        self.alarm_frames = config.ALARM_FRAMES
        self.axis         = (axis or getattr(config, "CONVEYOR_AXIS", "x")).lower()
        if self.axis not in ("x", "y"):
            raise ValueError(f"CONVEYOR_AXIS doit être 'x' ou 'y' (reçu : {self.axis!r})")
        self.reset_alarm()

    # ----------------------------------------------------------
    def reset_alarm(self) -> None:
        """Remet à zéro la persistance d'alarme (alarme levée)."""
        # Compteur d'anomalie : +1 par frame anormale, -1 par frame
        # normale, PLAFONNÉ à ALARM_FRAMES (sinon une longue anomalie le
        # ferait monter sans limite et l'alarme durerait très longtemps).
        self._alarm_counter = 0
        self._normal_streak = 0       # frames normales consécutives
        self._alarm         = False

    # ----------------------------------------------------------
    def analyze(self, detections: list[dict]) -> dict:
        """
        Analyse complète d'une frame.

        Returns
        -------
        report : dict
          {
            "anomalies": [ {"type": str, "detail": str, "position": (x,y)} ],
            "distances": [ {"from": (x,y), "to": (x,y), "px": float,
                            "too_far": bool} ],
            "alarm": bool,
            "summary": str,
            "counter": int
          }
        """
        anomalies = []
        distances = []

        # ── 1. Canettes renversées / écrasées, zones vides ─────
        for det in detections:
            cid = det["class_id"]
            if cid == 1:                       # canette_renversee
                anomalies.append({
                    "type":     ANOMALY_REVERSED,
                    "detail":   f"Confiance {det['confidence']:.0%}",
                    "position": det["center"]
                })
            elif cid == 3:                     # canette_ecrasee
                anomalies.append({
                    "type":     ANOMALY_CRUSHED,
                    "detail":   f"Confiance {det['confidence']:.0%}",
                    "position": det["center"]
                })
            elif cid == 2:                     # zone_vide
                anomalies.append({
                    "type":     ANOMALY_EMPTY_ZONE,
                    "detail":   "Zone vide détectée par le modèle",
                    "position": det["center"]
                })

        # ── 2. Écarts entre canettes voisines ─────────────────
        # Toutes les canettes comptent (normale, renversée, écrasée) :
        # une canette renversée entre deux normales n'est pas un "trou".
        # Tri le long de l'axe du convoyeur (x = horizontal, y = vertical).
        k = 0 if self.axis == "x" else 1
        canettes = sorted((d for d in detections if d["class_id"] in CAN_CLASSES),
                          key=lambda d: d["center"][k])
        for a, b in zip(canettes, canettes[1:]):
            # Bord "aval" de A → bord "amont" de B (bbox = x1, y1, x2, y2)
            gap_px  = max(0, b["bbox"][k] - a["bbox"][k + 2])
            too_far = gap_px > self.max_gap

            distances.append({
                "from":    a["center"],
                "to":      b["center"],
                "px":      gap_px,
                "too_far": too_far,
            })

            if too_far:
                anomalies.append({
                    "type":     ANOMALY_SPACING,
                    "detail":   f"Écart {gap_px:.0f}px > seuil {self.max_gap}px",
                    "position": (
                        (a["center"][0] + b["center"][0]) // 2,
                        (a["center"][1] + b["center"][1]) // 2
                    )
                })

        # ── 3. Décision alarme (persistance + hystérésis) ──────
        if anomalies:
            self._alarm_counter = min(self._alarm_counter + 1, self.alarm_frames)
            self._normal_streak = 0
            if self._alarm_counter >= self.alarm_frames:
                self._alarm = True
        else:
            self._alarm_counter = max(0, self._alarm_counter - 1)
            self._normal_streak += 1
            # L'alarme se lève après exactement ALARM_FRAMES frames normales
            if self._normal_streak >= self.alarm_frames:
                self._alarm = False

        # ── 4. Résumé textuel ──────────────────────────────────
        if not anomalies:
            summary = "✅ Convoyeur normal"
        else:
            types = sorted({a["type"] for a in anomalies})
            summary = "⚠️  " + " | ".join(types)

        return {
            "anomalies": anomalies,
            "distances": distances,
            "alarm":     self._alarm,
            "summary":   summary,
            "counter":   self._alarm_counter
        }
