# =============================================================
#  annotations.py — Jeu de données réel au format YOLO
# =============================================================
"""
Enregistre des images réelles avec les boîtes proposées par le modèle
(touche d de main.py) et relit des annotations YOLO (pour evaluate.py).

Une ligne de fichier .txt par objet (valeurs relatives, entre 0 et 1) :
    classe  x_centre  y_centre  largeur  hauteur

Dossier produit, importable tel quel dans Roboflow :
    dataset_reel/
      data.yaml              noms des classes (rang = numéro de classe)
      images/reel_<date>.jpg
      labels/reel_<date>.txt
"""

import os
from datetime import datetime

import cv2
import yaml

import config
from detector import KNOWN_CLASS_IDS, build_id_map

# Numéros de classe = identifiants stables du programme
CLASS_ORDER = [name for name, _ in sorted(KNOWN_CLASS_IDS.items(), key=lambda kv: kv[1])]
IMAGE_EXT   = (".jpg", ".jpeg", ".png", ".bmp")


# ── Écriture ──────────────────────────────────────────────────
def yolo_lines(detections: list[dict], width: int, height: int) -> list[str]:
    """Détections (boîtes en pixels) → lignes YOLO normalisées."""
    lines = []
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        x1, x2 = min(max(x1, 0), width),  min(max(x2, 0), width)
        y1, y2 = min(max(y1, 0), height), min(max(y2, 0), height)
        if x2 <= x1 or y2 <= y1:
            continue                         # boîte vide ou hors image
        lines.append(f"{d['class_id']} "
                     f"{(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return lines


def write_data_yaml(folder: str) -> str:
    """Crée data.yaml (noms des classes) s'il n'existe pas encore."""
    path = os.path.join(folder, "data.yaml")
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("# Jeu de données réel DIDAMIND : boîtes proposées par le modèle,\n"
                    "# à vérifier et corriger (Roboflow) avant usage.\n"
                    "train: images\n"
                    "val: images\n"
                    f"nc: {len(CLASS_ORDER)}\n"
                    f"names: {CLASS_ORDER}\n")
    return path


def save_sample(frame, detections: list[dict], folder: str = None) -> tuple[str, int]:
    """
    Enregistre l'image et ses boîtes (format YOLO).

    Returns
    -------
    (chemin de l'image, nombre de boîtes écrites)
    """
    folder  = folder or config.REAL_DATASET_DIR
    img_dir = os.path.join(folder, "images")
    lbl_dir = os.path.join(folder, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    write_data_yaml(folder)

    base = "reel_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    name, k = base, 1
    while os.path.exists(os.path.join(img_dir, name + ".jpg")):   # même milliseconde
        name, k = f"{base}_{k}", k + 1
    img_path = os.path.join(img_dir, name + ".jpg")
    cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

    h, w  = frame.shape[:2]
    lines = yolo_lines(detections, w, h)
    with open(os.path.join(lbl_dir, name + ".txt"), "w", encoding="utf-8") as f:
        f.write("".join(line + "\n" for line in lines))
    return img_path, len(lines)


def count_samples(folder: str = None) -> int:
    """Nombre d'images déjà enregistrées dans le jeu de données réel."""
    img_dir = os.path.join(folder or config.REAL_DATASET_DIR, "images")
    if not os.path.isdir(img_dir):
        return 0
    return sum(f.lower().endswith(IMAGE_EXT) for f in os.listdir(img_dir))


# ── Lecture ───────────────────────────────────────────────────
def load_class_names(data_yaml: str) -> dict:
    """{numéro: nom} lus dans un data.yaml (liste ou dictionnaire)."""
    with open(data_yaml, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    names = data.get("names") or {}
    if isinstance(names, (list, tuple)):
        names = dict(enumerate(names))
    return {int(k): str(v) for k, v in names.items()}


def read_labels(path: str, width: int, height: int, names: dict) -> list[tuple]:
    """
    Lit un fichier d'annotations YOLO.

    Les numéros du fichier sont convertis en identifiants stables d'après
    les noms (`names` = contenu du data.yaml du jeu de données) : l'ordre
    des classes d'un export Roboflow n'a donc pas d'importance.
    Les polygones (segmentation) sont convertis en boîtes englobantes.

    Returns
    -------
    [(class_id_stable, (x1, y1, x2, y2))] en pixels
    """
    if not os.path.exists(path):
        return []                            # image sans objet
    id_map, _, _ = build_id_map(names)
    boxes = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            raw = int(float(parts[0]))
            vals = [float(v) for v in parts[1:]]
            if len(vals) == 4:               # boîte : centre + taille
                cx, cy, bw, bh = vals
                x1, x2 = cx - bw / 2, cx + bw / 2
                y1, y2 = cy - bh / 2, cy + bh / 2
            else:                            # polygone : x1 y1 x2 y2 ...
                xs, ys = vals[0::2], vals[1::2]
                x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            boxes.append((id_map.get(raw, raw),
                          (int(round(max(x1, 0) * width)), int(round(max(y1, 0) * height)),
                           int(round(min(x2, 1) * width)), int(round(min(y2, 1) * height)))))
    return boxes
