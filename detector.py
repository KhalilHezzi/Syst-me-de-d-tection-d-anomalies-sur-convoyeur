# =============================================================
#  detector.py — Détection d'objets avec YOLOv8
# =============================================================
"""
Ce module charge le modèle YOLOv8 et effectue l'inférence
sur chaque frame capturée par la webcam.

Résultat par frame :
  Liste de dicts : [
    { "class_id": int, "class_name": str,
      "confidence": float, "bbox": (x1,y1,x2,y2),
      "center": (cx, cy) }
  ]
"""

import time
import numpy as np
from ultralytics import YOLO
import config


class CanDetector:
    """Détecteur de canettes basé sur YOLOv8."""

    def __init__(self, model_path: str = config.MODEL_PATH):
        print(f"[Detector] Chargement du modèle : {model_path}")
        self.model = YOLO(model_path)
        self.conf   = config.CONFIDENCE_THRESH
        self.iou    = config.IOU_THRESH
        print("[Detector] Modèle prêt ✓")

    # ----------------------------------------------------------
    def detect(self, frame: np.ndarray) -> tuple[list[dict], float]:
        """
        Effectue une inférence sur une frame.

        Returns
        -------
        detections : liste de dicts (voir module docstring)
        inference_ms : temps d'inférence en millisecondes
        """
        t0 = time.perf_counter()

        results = self.model(
            frame,
            conf=self.conf,
            iou=self.iou,
            verbose=False
        )

        inference_ms = (time.perf_counter() - t0) * 1000

        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                class_id   = int(box.cls[0])
                confidence = float(box.conf[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                detections.append({
                    "class_id":   class_id,
                    "class_name": config.CLASS_NAMES.get(class_id, "inconnu"),
                    "confidence": confidence,
                    "bbox":       (x1, y1, x2, y2),
                    "center":     (cx, cy),
                    "width":      x2 - x1,
                    "height":     y2 - y1,
                })

        # Trier par position X (gauche → droite, sens du convoyeur)
        detections.sort(key=lambda d: d["center"][0])

        return detections, inference_ms
