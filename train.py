# =============================================================
#  train.py — Entraînement du modèle YOLOv8 sur dataset canettes
# =============================================================
"""
Étapes pour créer votre propre dataset et entraîner le modèle :

1. Collecter des images (webcam, smartphone) :
      - canettes normales debout sur tapis
      - canettes renversées (couchées)
      - zones vides

2. Annoter avec Roboflow (gratuit) ou LabelImg :
      - 3 classes : canette_normale / canette_renversee / zone_vide
      - Format YOLO (.txt)

3. Structure du dataset :
      dataset/
      ├── data.yaml
      ├── images/
      │   ├── train/   (70%)
      │   ├── val/     (20%)
      │   └── test/    (10%)
      └── labels/
          ├── train/
          ├── val/
          └── test/

4. Lancer : python train.py

Nombre d'images recommandé :
  - Minimum : 200 par classe (600 total)
  - Optimal : 500 par classe (1500 total)
"""

from ultralytics import YOLO
import yaml
import os


# ── Configuration d'entraînement ──────────────────────────────
DATASET_YAML = "dataset/data.yaml"
BASE_MODEL   = "yolov8n.pt"   # Partir du modèle pré-entraîné (transfer learning)
EPOCHS       = 100
IMG_SIZE     = 640
BATCH_SIZE   = 16
PROJECT_NAME = "didamind_canettes"


def create_dataset_yaml():
    """
    Crée le fichier data.yaml si absent.
    À adapter selon votre structure de dossiers.
    """
    os.makedirs("dataset/images/train", exist_ok=True)
    os.makedirs("dataset/images/val",   exist_ok=True)
    os.makedirs("dataset/images/test",  exist_ok=True)
    os.makedirs("dataset/labels/train", exist_ok=True)
    os.makedirs("dataset/labels/val",   exist_ok=True)
    os.makedirs("dataset/labels/test",  exist_ok=True)

    data = {
        "path": os.path.abspath("dataset"),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    3,
        "names": ["canette_normale", "canette_renversee", "zone_vide"]
    }

    with open(DATASET_YAML, "w") as f:
        yaml.dump(data, f, default_flow_style=False, allow_unicode=True)

    print(f"[Train] data.yaml créé → {DATASET_YAML}")
    return data


def train():
    print("\n" + "="*55)
    print("  DIDAMIND — Entraînement YOLOv8")
    print("="*55)

    # Créer dataset yaml si besoin
    if not os.path.exists(DATASET_YAML):
        print("[Train] data.yaml absent — création de la structure…")
        create_dataset_yaml()
        print("\n[Train] ⚠️  Veuillez placer vos images dans dataset/images/")
        print("[Train]    et vos annotations dans dataset/labels/")
        print("[Train]    puis relancez train.py\n")
        return

    # ── Chargement du modèle de base ──────────────────────────
    print(f"[Train] Modèle de base : {BASE_MODEL}")
    model = YOLO(BASE_MODEL)

    # ── Entraînement ──────────────────────────────────────────
    print(f"[Train] Démarrage — {EPOCHS} epochs, imgsz={IMG_SIZE}")
    results = model.train(
        data      = DATASET_YAML,
        epochs    = EPOCHS,
        imgsz     = IMG_SIZE,
        batch     = BATCH_SIZE,
        project   = f"runs/{PROJECT_NAME}",
        name      = "train",
        patience  = 20,          # Early stopping si pas d'amélioration
        save      = True,
        plots     = True,        # Courbes loss/mAP
        cache     = True,        # Mise en cache images (+ rapide)
        augment   = True,        # Augmentation auto (rotation, flip, etc.)
        # Augmentations spécifiques à l'environnement industriel :
        hsv_h     = 0.015,       # Variation teinte (reflets alu)
        hsv_s     = 0.5,         # Variation saturation
        hsv_v     = 0.4,         # Variation luminosité (éclairage variable)
        fliplr    = 0.5,         # Flip horizontal (sens convoyeur)
        mosaic    = 1.0,         # Mosaïque (augmente diversité)
    )

    # ── Évaluation sur jeu de test ────────────────────────────
    print("\n[Train] Évaluation sur le jeu de test…")
    metrics = model.val(data=DATASET_YAML, split="test")

    print("\n" + "="*55)
    print("  RÉSULTATS FINAUX")
    print("="*55)
    print(f"  mAP50     : {metrics.box.map50:.3f}")
    print(f"  mAP50-95  : {metrics.box.map:.3f}")
    print(f"  Précision : {metrics.box.mp:.3f}")
    print(f"  Rappel    : {metrics.box.mr:.3f}")
    print("="*55)

    best_model = f"runs/{PROJECT_NAME}/train/weights/best.pt"
    print(f"\n[Train] Meilleur modèle sauvegardé → {best_model}")
    print(f"[Train] Mettez à jour config.py :")
    print(f"        MODEL_PATH = \"{best_model}\"")


def export_model(model_path: str, format: str = "onnx"):
    """
    Exporte le modèle entraîné pour déploiement embarqué.
    Formats : onnx, engine (TensorRT), tflite, ncnn…
    """
    print(f"\n[Export] Export vers {format.upper()}…")
    model = YOLO(model_path)
    model.export(format=format, imgsz=640)
    print(f"[Export] Terminé ✓")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", type=str, default=None,
                        help="Exporter un modèle .pt vers onnx/engine/tflite")
    parser.add_argument("--model", type=str, default="best.pt",
                        help="Chemin du modèle à exporter")
    args = parser.parse_args()

    if args.export:
        export_model(args.model, args.export)
    else:
        train()
