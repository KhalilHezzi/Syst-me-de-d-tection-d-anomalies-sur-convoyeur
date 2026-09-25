# DIDAMIND — Système de Détection d'Anomalies Convoyeur
## Guide Complet — Prototype PC

---

## 📁 Structure du Projet

```
conveyor_detection/
├── config.py             ← ⚙️  Tous les paramètres réglables
├── main.py               ← 🚀  Point d'entrée principal
├── detector.py           ← 🤖  Détection YOLOv8
├── analyzer.py           ← 🔍  Analyse des anomalies
├── alarm.py              ← 🚨  Simulation signal PLC
├── visualizer.py         ← 🖥️  Affichage OpenCV
├── train.py              ← 🏋️  Entraînement du modèle
├── capture_dataset.py    ← 📷  Capture images dataset
├── requirements.txt      ← 📦  Dépendances Python
└── logs/                 ← 📊  Logs CSV + images anomalies
```

---

## 🧠 Pourquoi YOLOv8 ?

| Critère | YOLOv8 | Autres (SSD, EfficientDet…) |
|---|---|---|
| Vitesse inférence | ✅ ~5ms (GPU) / ~30ms (CPU) | ⚠️ 50-200ms CPU |
| Précision (mAP) | ✅ 95%+ atteignable | ⚠️ Variable |
| Facilité fine-tuning | ✅ Transfer learning simple | ⚠️ Plus complexe |
| Déploiement embarqué | ✅ Export ONNX/TensorRT | ⚠️ Moins optimisé |
| Dataset requis | ✅ ~200 images/classe | ⚠️ 500+ souvent |
| Communauté | ✅ Très active (Ultralytics) | ⚠️ Moins de support |

**Variante choisie : YOLOv8n (nano)**
- Le plus léger et rapide
- Parfait pour prototype PC
- Temps réponse < 50ms sur CPU standard
- Passage facile à YOLOv8s/m si précision insuffisante

---

## 🔄 Architecture du Pipeline

```
Webcam
  │
  ▼
[1] Acquisition frame  (OpenCV)
  │
  ▼
[2] Prétraitement       (automatique dans YOLOv8)
  │  • Redimensionnement 640×640
  │  • Normalisation pixels
  │  • Augmentation contraste si besoin
  ▼
[3] Inférence YOLOv8    (detector.py)
  │  • Détection bounding boxes
  │  • Classification 3 classes
  │  • Score de confiance
  ▼
[4] Analyse anomalies   (analyzer.py)
  │  • Canette renversée ?
  │  • Zone vide > seuil ?
  │  • Espacement anormal ?
  ▼
[5] Décision            (alarm.py)
  │  • N frames consécutives avec anomalie ?
  │  → Signal TOR simulé console
  │  → Log CSV
  │  → Image sauvegardée
  ▼
[6] Affichage           (visualizer.py)
     • Bounding boxes colorées
     • Distances inter-canettes
     • Panneau statut FPS/ms
     • Bannière rouge si alarme
```

---

## ⚙️ Installation

### 1. Prérequis
- Python 3.10 ou 3.11
- Windows 10/11 ou Ubuntu 20.04+
- Webcam intégrée ou USB
- GPU optionnel (CUDA) — fonctionne sur CPU

### 2. Créer un environnement virtuel
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

Si vous avez un GPU NVIDIA :
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

---

## 🚀 Utilisation

### Étape 1 — Test rapide avec modèle générique
```bash
python main.py
```
→ Le modèle YOLOv8n pré-entraîné se télécharge automatiquement (~6 MB)
→ Il détecte des objets génériques pour valider le pipeline

### Étape 2 — Capturer votre propre dataset
```bash
# Capturer canettes normales (minimum 200 images)
python capture_dataset.py --class normale

# Capturer canettes renversées (minimum 200 images)
python capture_dataset.py --class renversee

# Capturer zones vides (minimum 100 images)
python capture_dataset.py --class vide
```

### Étape 3 — Annoter avec LabelImg (gratuit)
```bash
pip install labelImg
labelImg raw_images
```
- Choisir format YOLO
- Dessiner les bounding boxes
- Exporter dans dataset/labels/

### Étape 4 — Entraîner le modèle
```bash
python train.py
```
→ Durée : ~30 min (CPU) / ~5 min (GPU)
→ Le meilleur modèle est sauvegardé dans runs/

### Étape 5 — Utiliser le modèle entraîné
Dans `config.py`, modifier :
```python
MODEL_PATH = "runs/didamind_canettes/train/weights/best.pt"
```
Puis relancer :
```bash
python main.py
```

### Tester sur une vidéo
```bash
python main.py --source ma_video.mp4
```

---

## ⚙️ Paramètres à ajuster (config.py)

| Paramètre | Défaut | Description |
|---|---|---|
| `CONFIDENCE_THRESH` | 0.50 | Baisser si manque de détections |
| `MIN_DISTANCE_PX` | 80 | Adapter à l'échelle réelle de la caméra |
| `ALARM_FRAMES` | 3 | Nb frames avant alarme (anti faux positifs) |
| `CAMERA_INDEX` | 0 | Changer si mauvaise webcam sélectionnée |

---

## 📊 Performances attendues sur PC standard

| Configuration | FPS | Inférence |
|---|---|---|
| CPU seul (i5/i7) | 15–25 fps | 30–70 ms |
| CPU + GPU NVIDIA (GTX/RTX) | 60+ fps | 5–15 ms |

Objectif CDC (< 250 ms) ✅ facilement atteint même sur CPU.

---

## 🔮 Migration vers carte embarquée (étape suivante)

1. Exporter le modèle :
```bash
python train.py --export onnx --model best.pt      # Pour ONNX (Raspberry Pi)
python train.py --export engine --model best.pt    # Pour TensorRT (Jetson Nano)
```

2. Modifier `config.py` :
   - `SIMULATE_PLC = False`
   - Configurer `PLC_SERIAL_PORT`

3. Décommenter le code port série dans `alarm.py`
