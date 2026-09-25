from roboflow import Roboflow
from ultralytics import YOLO

# ── 1. Télécharger le dataset depuis Roboflow ──────────────────
rf = Roboflow(api_key="QB6YfgNvcBcvujxKPPfY")
project = rf.workspace("khalils-workspace-tp99w").project("canettes-didamind")
version = project.version(3)
dataset = version.download("yolov8")

# ── 2. Entraîner YOLOv8 sur vos canettes ──────────────────────
model = YOLO("yolov8n.pt")

model.train(
    data    = f"{dataset.location}/data.yaml",
    epochs  = 100,
    imgsz   = 640,
    batch   = 8,
    patience= 20,
    project = "runs/didamind",
    name    = "canettes_v1",
    hsv_v   = 0.4,
    fliplr  = 0.5,
)

print("\n✅ Entraînement terminé !")
print("Meilleur modèle → runs/didamind/canettes_v1/weights/best.pt")