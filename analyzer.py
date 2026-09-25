# =============================================================
#  analyzer.py — Analyse des anomalies sur le convoyeur
# =============================================================
"""
Reçoit la liste des détections et retourne :
  - Liste des anomalies détectées
  - Distances inter-canettes
  - Décision finale (OK / ALARME)
"""

import math
import numpy as np
import config


# ── Types d'anomalies ─────────────────────────────────────────
ANOMALY_REVERSED   = "CANETTE_RENVERSEE"
ANOMALY_EMPTY_ZONE = "ZONE_VIDE"
ANOMALY_SPACING    = "ESPACEMENT_ANORMAL"


class ConveyorAnalyzer:
    """Analyse la scène détectée et identifie les anomalies."""

    def __init__(self):
        self.min_dist  = config.MIN_DISTANCE_PX
        # Compteur de frames consécutives avec anomalie
        self._alarm_counter = 0

    # ----------------------------------------------------------
    def analyze(self, detections: list[dict]) -> dict:
        """
        Analyse complète d'une frame.

        Returns
        -------
        report : dict
          {
            "anomalies": [ {"type": str, "detail": str, "position": (x,y)} ],
            "distances": [ {"from": int, "to": int, "px": float} ],
            "alarm": bool,
            "summary": str
          }
        """
        anomalies = []
        distances = []

        # ── 1. Canettes renversées ─────────────────────────────
        for i, det in enumerate(detections):
            if det["class_id"] == 1:          # canette_renversee
                anomalies.append({
                    "type":     ANOMALY_REVERSED,
                    "detail":   f"Confiance {det['confidence']:.0%}",
                    "position": det["center"]
                })

        # ── 2. Zones vides explicitement détectées ────────────
        for det in detections:
            if det["class_id"] == 2:           # zone_vide
                anomalies.append({
                    "type":     ANOMALY_EMPTY_ZONE,
                    "detail":   "Zone vide détectée par le modèle",
                    "position": det["center"]
                })

        # ── 3. Analyse des espacements entre canettes normales ─
        normales = [d for d in detections if d["class_id"] == 0]
        for i in range(len(normales) - 1):
            a = normales[i]
            b = normales[i + 1]
            # Distance bord droit de A → bord gauche de B
            x1_right = a["bbox"][2]   # x2 de A
            x2_left  = b["bbox"][0]   # x1 de B
            gap_px   = max(0, x2_left - x1_right)

            distances.append({
                "from": i,
                "to":   i + 1,
                "px":   gap_px
            })

            if gap_px > self.min_dist:
                anomalies.append({
                    "type":     ANOMALY_SPACING,
                    "detail":   f"Écart {gap_px:.0f}px > seuil {self.min_dist}px",
                    "position": (
                        (a["center"][0] + b["center"][0]) // 2,
                        (a["center"][1] + b["center"][1]) // 2
                    )
                })

        # ── 4. Décision alarme (persistance sur N frames) ──────
        if anomalies:
            self._alarm_counter += 1
        else:
            self._alarm_counter = max(0, self._alarm_counter - 1)

        alarm = self._alarm_counter >= config.ALARM_FRAMES

        # ── 5. Résumé textuel ──────────────────────────────────
        if not anomalies:
            summary = "✅ Convoyeur normal"
        else:
            types = list({a["type"] for a in anomalies})
            summary = "⚠️  " + " | ".join(types)

        return {
            "anomalies": anomalies,
            "distances": distances,
            "alarm":     alarm,
            "summary":   summary,
            "counter":   self._alarm_counter
        }
