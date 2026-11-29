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

Identifiants de classes STABLES (utilisés par tout le programme) :
  0 = canette_normale | 1 = canette_renversee
  2 = zone_vide       | 3 = canette_ecrasee

Les détections dont le centre est hors de config.ROI sont ignorées.
"""

import time
import numpy as np
import config


# Identifiants stables utilisés partout (analyzer, visualizer, compteur).
# On ne se fie PAS à l'ordre des classes du modèle : Roboflow peut
# renuméroter les classes quand on en ajoute une. On associe donc chaque
# classe d'après son NOM, enregistré à l'intérieur du modèle entraîné.
KNOWN_CLASS_IDS = {
    "canette_normale":   0,
    "canette_renversee": 1,
    "zone_vide":         2,
    "canette_ecrasee":   3,
}


def build_id_map(model_names, class_names=None):
    """
    Associe chaque numéro de classe du modèle à un identifiant stable
    d'après le nom de la classe.

    Returns
    -------
    id_map  : {numéro_du_modèle: identifiant_stable}
    labels  : {numéro_du_modèle: nom_affiché}
    unknown : noms de classes non reconnus (numéro conservé)
    """
    class_names = config.CLASS_NAMES if class_names is None else class_names
    stable = {v: k for k, v in class_names.items()}
    stable.update(KNOWN_CLASS_IDS)

    model_names = model_names or {}
    if isinstance(model_names, (list, tuple)):
        model_names = dict(enumerate(model_names))

    id_map, labels, unknown = {}, {}, []
    for raw_id, name in model_names.items():
        raw_id = int(raw_id)
        if name in stable:
            id_map[raw_id] = stable[name]
            labels[raw_id] = name
        else:                           # nom inconnu : comportement d'origine
            id_map[raw_id] = raw_id
            labels[raw_id] = class_names.get(raw_id, name)
            unknown.append(name)
    return id_map, labels, unknown


def in_roi(center, roi) -> bool:
    """True si le point (cx, cy) est dans la ROI (x1, y1, x2, y2) ou si ROI = None."""
    if roi is None:
        return True
    x1, y1, x2, y2 = roi
    cx, cy = center
    return x1 <= cx <= x2 and y1 <= cy <= y2


class CanDetector:
    """Détecteur de canettes basé sur YOLOv8."""

    def __init__(self, model_path: str = None, conf: float = None,
                 roi=None, axis: str = None, warmup: bool = True):
        from ultralytics import YOLO
        model_path = model_path or config.MODEL_PATH
        print(f"[Detector] Chargement du modèle : {model_path}")
        self.model = YOLO(model_path)
        self.conf  = config.CONFIDENCE_THRESH if conf is None else conf
        self.iou   = config.IOU_THRESH
        self.roi   = roi if roi is not None else getattr(config, "ROI", None)
        self.axis  = (axis or getattr(config, "CONVEYOR_AXIS", "x")).lower()

        model_names = getattr(self.model, "names", None)
        self._id_map, self._labels, unknown = build_id_map(model_names)
        if model_names:
            names = (dict(enumerate(model_names))
                     if isinstance(model_names, (list, tuple)) else model_names)
            print("[Detector] Classes du modèle : " +
                  ", ".join(f"{k}={v}" for k, v in sorted(names.items())))
        if unknown:
            print(f"[Detector] Noms de classes inconnus (numéro conservé) : {unknown}")

        # Inférences "à vide" : les premières sont toujours lentes
        # (initialisation de PyTorch / du post-traitement), on ne veut pas
        # les compter dans le temps de réponse de la 1re vraie frame.
        if warmup:
            rng   = np.random.default_rng(0)
            dummy = rng.integers(0, 255, (config.FRAME_HEIGHT, config.FRAME_WIDTH, 3),
                                 dtype=np.uint8)
            t0 = time.perf_counter()
            for _ in range(3):
                self.detect(dummy)
            print(f"[Detector] Préchauffage : {(time.perf_counter() - t0) * 1000:.0f} ms")

        print(f"[Detector] Modèle prêt ✓  (confiance {self.conf:.0%}, "
              f"ROI {self.roi if self.roi else 'image entière'})")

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
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                if not in_roi((cx, cy), self.roi):
                    continue                # hors de la zone du convoyeur

                raw_id     = int(box.cls[0])
                class_id   = self._id_map.get(raw_id, raw_id)
                detections.append({
                    "class_id":   class_id,
                    "class_name": self._labels.get(
                        raw_id, config.CLASS_NAMES.get(class_id, "inconnu")),
                    "confidence": float(box.conf[0]),
                    "bbox":       (x1, y1, x2, y2),
                    "center":     (cx, cy),
                    "width":      x2 - x1,
                    "height":     y2 - y1,
                })

        # Trier dans le sens du convoyeur (x : gauche → droite, y : haut → bas)
        k = 0 if self.axis == "x" else 1
        detections.sort(key=lambda d: d["center"][k])

        return detections, inference_ms
