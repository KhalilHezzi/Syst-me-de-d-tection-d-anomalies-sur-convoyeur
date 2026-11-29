# =============================================================
#  visualizer.py — Affichage temps réel avec OpenCV
# =============================================================
"""
Dessine sur la frame :
  - Bounding boxes colorées par classe
  - Labels (classe + confiance)
  - Distances inter-canettes
  - Panneau de statut (FPS, temps inférence, alarme)

NB : les polices OpenCV (Hershey) ne savent dessiner que l'ASCII.
     Tout texte affiché sur l'image doit donc être SANS accents ni emoji,
     sinon il apparaît sous forme de "???".
"""
import cv2
import numpy as np
import config


class Visualizer:
    """Rendu visuel temps réel de la détection."""

    FONT       = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.55
    THICKNESS  = 2

    def __init__(self):
        self._fps_buffer = []
        print("[Visualizer] Visualiseur initialisé ✓")

    # ----------------------------------------------------------
    def draw(self, frame: np.ndarray, detections: list[dict],
             report: dict, inference_ms: float, fps: float) -> np.ndarray:
        """
        Dessine toutes les annotations sur la frame.

        Returns
        -------
        frame annoté (copie)
        """
        out = frame.copy()
        h, w = out.shape[:2]

        # ── Zone du convoyeur (ROI) ────────────────────────────
        roi = getattr(config, "ROI", None)
        if roi is not None:
            x1, y1, x2, y2 = map(int, roi)
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 200, 0), 1, cv2.LINE_AA)
            cv2.putText(out, "ROI convoyeur", (x1 + 4, max(y1 - 6, 12)),
                        self.FONT, 0.45, (255, 200, 0), 1, cv2.LINE_AA)

        # ── Bounding boxes + labels ────────────────────────────
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cid   = det["class_id"]
            color = config.CLASS_COLORS.get(cid, (255, 255, 255))
            label = f"{det['class_name']}  {det['confidence']:.0%}"

            # Boîte
            cv2.rectangle(out, (x1, y1), (x2, y2), color, self.THICKNESS)

            # Fond du label
            (lw, lh), _ = cv2.getTextSize(label, self.FONT,
                                           self.FONT_SCALE, self.THICKNESS)
            cv2.rectangle(out, (x1, y1 - lh - 8), (x1 + lw + 4, y1),
                          color, -1)
            cv2.putText(out, label, (x1 + 2, y1 - 4),
                        self.FONT, self.FONT_SCALE, (255, 255, 255),
                        self.THICKNESS, cv2.LINE_AA)

            # Centre (petit cercle)
            cx, cy = det["center"]
            cv2.circle(out, (cx, cy), 4, color, -1)

        # ── Distances inter-canettes ───────────────────────────
        for gap_info in report["distances"]:
            pa, pb = gap_info["from"], gap_info["to"]
            mx = (pa[0] + pb[0]) // 2
            my = min(pa[1], pb[1]) - 15
            color_gap = (0, 0, 255) if gap_info["too_far"] else (0, 255, 255)
            cv2.line(out, pa, pb, color_gap, 1, cv2.LINE_AA)
            cv2.putText(out, f"{gap_info['px']:.0f}px", (mx, my),
                        self.FONT, 0.45, color_gap, 1, cv2.LINE_AA)

        # ── Marqueurs d'anomalies ──────────────────────────────
        for anomaly in report["anomalies"]:
            ax, ay = anomaly["position"]
            cv2.drawMarker(out, (ax, ay), (0, 0, 255),
                           cv2.MARKER_CROSS, 20, 2)

        # ── Panneau de statut (coin bas-gauche) ───────────────
        out = self._draw_status_panel(out, report, inference_ms, fps,
                                      len(detections))

        # ── Bannière d'alarme ──────────────────────────────────
        if report["alarm"]:
            cv2.rectangle(out, (0, 0), (w, 50), (0, 0, 200), -1)
            cv2.putText(out, "!! ALARME - ANOMALIE DETECTEE !!",
                        (20, 35), self.FONT, 1.0,
                        (255, 255, 255), 2, cv2.LINE_AA)

        return out

    # ----------------------------------------------------------
    def _draw_status_panel(self, frame, report, inference_ms,
                            fps, n_objects):
        h, w = frame.shape[:2]
        panel_h = 130
        # Fond semi-transparent
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h - panel_h), (320, h),
                      (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        color_ok    = (0, 220, 0)
        color_warn  = (0, 0, 255)
        color_white = (220, 220, 220)

        lines = [
            (f"FPS        : {fps:5.1f}",
             color_ok if fps >= 15 else color_warn),
            (f"Reponse    : {inference_ms:5.1f} ms",
             color_ok if inference_ms < config.MAX_RESPONSE_MS else color_warn),
            (f"Objets     : {n_objects:3d} detectes",  color_white),
            (f"Anomalies  : {len(report['anomalies']):3d}",
             color_ok if not report["anomalies"] else color_warn),
            (f"Statut     : {'ALARME' if report['alarm'] else 'NORMAL'}",
             color_warn if report["alarm"] else color_ok),
        ]

        y0 = h - panel_h + 20
        for i, (text, color) in enumerate(lines):
            cv2.putText(frame, text, (10, y0 + i * 22),
                        self.FONT, 0.50, color, 1, cv2.LINE_AA)
        return frame
