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
├── can_counter.py        ← 🔢  Suivi + comptage des canettes
├── beeper.py             ← 🔊  Bip sonore pendant l'alarme
├── train.py              ← 🏋️  Entraînement générique (ancien)
├── train_custom.py       ← 🏋️  Entraînement 4 classes (Roboflow v4)
├── lancer_entrainement.bat ← ▶️  Lance train_custom.py (reprise auto)
├── capture_dataset.py    ← 📷  Capture images dataset
├── report.py             ← 📈  Rapport de session (stats + graphiques)
├── annotations.py        ← 🏷️  Jeu de données réel (touche d, format YOLO)
├── evaluate.py           ← 🎯  Précision sur images réelles annotées (CDC 95 %)
├── tests/                ← 🧪  Tests automatiques (pytest)
├── requirements.txt      ← 📦  Dépendances Python
├── requirements-dev.txt  ← 🧪  + pytest (développement)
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
[2] Prétraitement       (detector.py — image comme à l'entraînement)
  │  • Éclaircissement si l'image est trop sombre (TARGET_BRIGHTNESS)
  │  • Étirement en 640×640 comme le jeu Roboflow (INFER_STRETCH)
  │  • Normalisation pixels (YOLOv8)
  ▼
[3] Inférence YOLOv8    (detector.py)
  │  • Détection bounding boxes
  │  • Classification 4 classes (normale, renversée, zone vide, écrasée)
  │  • Score de confiance
  ▼
[4] Analyse anomalies   (analyzer.py)
  │  • Canette renversée / écrasée ?
  │  • Zone vide détectée ?
  │  • Écart entre deux canettes > MAX_GAP_PX ?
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
Double-cliquer sur `lancer_entrainement.bat` (lance `train_custom.py`).
- Reprend tout seul après une coupure (`last.pt`)
- Si le jeu de données Roboflow n'est pas encore présent, définir d'abord la clé API
  (elle n'est plus écrite dans le code) :
```bash
setx ROBOFLOW_API_KEY "votre_cle"
```
→ Le meilleur modèle est sauvegardé dans `runs/detect/runs/didamind/canettes_v2/weights/best.pt`

### Étape 5 — Utiliser le modèle entraîné
Dans `config.py`, modifier :
```python
MODEL_PATH = r"runs\detect\runs\didamind\canettes_v2\weights\best.pt"
```
Puis relancer :
```bash
python main.py
```

### Tester sur une vidéo
```bash
python main.py --source ma_video.mp4
```

### Options de main.py
| Option | Rôle |
|---|---|
| `--source 0` / `--source video.mp4` | Webcam (index) ou fichier vidéo |
| `--model chemin.pt` | Autre modèle que `config.MODEL_PATH` |
| `--conf 0.6` | Autre seuil de confiance que `config.CONFIDENCE_THRESH` |
| `--headless` | Sans fenêtre (PC sans écran) — arrêt propre avec **Ctrl+C** |
| `--save sortie.mp4` | Enregistre la vidéo annotée |
| `--mute` | Pas de bip sonore |

Exemple : `python main.py --source essai.mp4 --headless --save logs/essai_annote.mp4`

Touches (mode fenêtre) : `q` quitter · `p` pause · `s` capture d'écran ·
`d` image pour le jeu de données réel · `r` réinitialiser l'alarme ·
`c` remettre le comptage à zéro · `m` couper le bip

Au chargement, le modèle fait 3 inférences « à vide » : la 1re vraie frame
n'est donc pas comptée comme lente.

---

## 📈 Rapport de session (report.py)

Chaque frame est enregistrée dans `logs/detection_log.csv` :

| Colonne | Contenu |
|---|---|
| `timestamp` | Date + heure (ms) |
| `session` | Identifiant de l'exécution (heure de démarrage) |
| `frame` | Numéro de frame dans la session |
| `alarm` | True / False |
| `anomaly_types` | Types séparés par `\|` ou `NONE` |
| `n_anomalies` / `n_objects` | Nombre d'anomalies / d'objets détectés |
| `inference_ms` | Temps d'inférence YOLO seul |
| `response_ms` | Temps de réponse total (détection + analyse) |

Le fichier reste ouvert pendant la session. Un ancien journal avec d'autres
colonnes est renommé automatiquement en `detection_log_archive_<date>.csv`.

```bash
python report.py            # toutes les sessions
python report.py --last     # uniquement la dernière exécution
```
Produit `logs/report/report.txt` (frames, sessions, alarmes : nombre et durée
moyenne, frames par type d'anomalie, temps de réponse moyenne / médiane / p95 /
p99 / max, **verdict CDC** : conforme si ≥ 99 % des frames < `MAX_RESPONSE_MS`)
et `logs/report/report.png` (temps de réponse par frame avec la ligne 250 ms
et les périodes d'alarme, histogramme, anomalies par type).

---

## 🎯 Zone du convoyeur et sens de défilement

Dans `config.py` :
```python
ROI = (0, 120, 640, 360)   # x1, y1, x2, y2 — None = image entière
CONVEYOR_AXIS = "x"        # "x" = horizontal, "y" = convoyeur vertical dans l'image
```
Les détections dont le centre est hors de la ROI sont ignorées ; la ROI est
dessinée sur la vidéo. Les écarts entre canettes sont mesurés le long de l'axe
choisi.

---

## 🔆 Prétraitement : l'image doit ressembler à l'entraînement

Le modèle ne reconnaît bien que des images proches de celles du jeu
d'entraînement. Or le jeu Roboflow v4 a été capturé en 1280×720, bien éclairé
(luminosité moyenne ≈ 114/255), puis **étiré** en 640×640 par Roboflow. La
webcam de `main.py` donne du 640×480, souvent beaucoup plus sombre (≈ 20/255
lors du premier essai réel). Avant chaque inférence :

```python
TARGET_BRIGHTNESS = 110   # image trop sombre → éclaircie (gamma) ; None = désactivé
INFER_STRETCH     = True  # image étirée en carré 640×640 comme à l'entraînement
```

Si des canettes ne sont toujours pas détectées :
- **Éclairage** : éclairer la scène plutôt que compter sur la correction (moins de bruit).
- **Hauteur de caméra** : la même que pendant la capture du jeu de données
  (les canettes ne doivent pas paraître beaucoup plus grosses ou plus petites).
- **Réentraîner avec des images réelles** : chaque image du jeu v4 ne contient
  qu'**une seule** canette. Ajouter des photos de la vraie scène avec
  plusieurs canettes (toutes annotées, même celles coupées par le bord) est la
  correction durable.

---

## 🎯 Précision sur images réelles (exigence CDC ≥ 95 %)

Les 99 % obtenus à l'entraînement sont mesurés sur les images de test
Roboflow, qui ne ressemblent pas à la vraie scène (une seule canette par
image, autre éclairage). La précision exigée par le CDC (`MIN_ACCURACY`) se
mesure sur des **photos réelles annotées** :

1. **Installer la scène définitive** : lampe au-dessus du convoyeur, caméra
   fixée à sa hauteur finale.
2. **Photographier** : `python main.py`, disposer les canettes, puis touche
   **`d`** (ou `p` pour figer l'image, puis `d`). L'image brute et les
   boîtes proposées par le modèle sont enregistrées dans `dataset_reel/`
   (`images/`, `labels/`, `data.yaml`). Viser ~150 images : plusieurs
   canettes par image, tous les types d'anomalie, canettes qui se touchent ou
   coupées par le bord, écarts, convoyeur vide.
3. **Corriger dans Roboflow** : importer le dossier `dataset_reel/` dans le
   projet, vérifier **chaque** boîte (corriger, supprimer, ajouter les
   canettes oubliées).
4. **Créer une version** : répartition train / valid / test (ex. 70/20/10),
   prétraitement « Stretch to 640x640 » comme la v4, export **YOLOv8** à
   dézipper dans le dossier du projet (ex. `canettes-didamind-5/`).
5. **Évaluer** sur la partie test (images jamais vues à l'entraînement) :
```bash
python evaluate.py --data canettes-didamind-5 --split test
```
→ `logs/evaluation/evaluation.txt` : objets justes / faux / manqués,
précision et rappel par classe, décision anomalie par image, erreurs les plus
fréquentes et **verdict CDC** (précision ET rappel globaux ≥ 95 %) ;
`details.csv` (une ligne par image) et `erreurs/` (vérité en blanc,
détections en couleur).

6. **Si NON CONFORME** : réentraîner avec cette version (images réelles dans
   train), puis réévaluer sur la **même** partie test.

⚠️ Évaluer les boîtes proposées **avant** correction donne ~100 % (le modèle
se compare à lui-même) : ce chiffre ne prouve rien.

---

## 🧪 Tests automatiques

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```
Couvre : chaque type d'anomalie, les écarts (axes x et y), l'alarme
(déclenchement, plafond, levée après `ALARM_FRAMES` frames normales), le journal
CSV, la limite d'images, la liaison série avec un faux port (débranchement,
battement de coeur, reconnexion), la correspondance nom de classe → rôle,
la ROI, le prétraitement (éclaircissement, étirement carré avec un faux
modèle), `report.py`, le jeu de données réel (écriture / relecture YOLO,
ordre des classes Roboflow) et `evaluate.py` (justes / fausses / manquées,
verdict, export Roboflow avec `--split`).

---

## ⚙️ Paramètres à ajuster (config.py)

| Paramètre | Défaut | Description |
|---|---|---|
| `CONFIDENCE_THRESH` | 0.40 | Baisser (ex. `--conf 0.35`) si des canettes manquent, monter si fausses détections |
| `MAX_GAP_PX` | 80 | Écart max entre deux canettes voisines — adapter à l'échelle de la caméra |
| `ALARM_FRAMES` | 3 | Nb frames avant alarme, et nb de frames normales avant de la lever |
| `TARGET_BRIGHTNESS` | 110 | Luminosité visée pour une image trop sombre (None = pas de correction) |
| `INFER_STRETCH` | True | Étire l'image en 640×640 comme le jeu Roboflow |
| `ROI` | None | Zone du convoyeur (x1, y1, x2, y2) |
| `CONVEYOR_AXIS` | "x" | Sens de défilement : "x" ou "y" |
| `SIMULATE_PLC` | True | False = envoi réel sur le port série |
| `PLC_HEARTBEAT_S` | 1.0 | Répétition de l'octet PLC (s), 0 = seulement sur changement |
| `ANOMALY_IMG_INTERVAL_S` | 2.0 | Pendant une alarme : 1 image sauvée max toutes les N s |
| `REAL_DATASET_DIR` | "dataset_reel" | Dossier des images enregistrées avec la touche `d` |
| `MIN_ACCURACY` | 0.95 | Précision exigée par le CDC (verdict de `evaluate.py`) |
| `CAMERA_INDEX` | 0 | Changer si mauvaise webcam sélectionnée |

---

## 📊 Performances attendues sur PC standard

| Configuration | FPS | Inférence |
|---|---|---|
| CPU seul (i5/i7) | 15–25 fps | 30–70 ms |
| CPU + GPU NVIDIA (GTX/RTX) | 60+ fps | 5–15 ms |

Objectif CDC (< 250 ms) ✅ facilement atteint même sur CPU.

Mesuré en direct sur le PC du projet (webcam 640×480, 300 frames, **sur secteur**) :

| Version | Réponse médiane | p99 | Frames < 250 ms |
|---|---|---|---|
| Sans prétraitement | 68 ms | 128 ms | 100 % |
| Avec prétraitement (étirement 640×640 + éclaircissement) | 95 ms | 135 ms | 99,7 % |

⚠️ **Mesurer sur secteur** : sur batterie presque vide, Windows bride le
processeur et le temps de réponse est 2 à 3 fois plus long (médiane ≈ 240 ms
mesurée à 2 % de batterie) — le verdict CDC échoue alors pour une raison
qui n'a rien à voir avec le programme.

---

## 🔮 Migration vers carte embarquée (étape suivante)

1. Exporter le modèle :
```bash
python train.py --export onnx --model best.pt      # Pour ONNX (Raspberry Pi)
python train.py --export engine --model best.pt    # Pour TensorRT (Jetson Nano)
```

2. Sortie PLC réelle — dans `config.py` :
   - `SIMULATE_PLC = False`
   - `PLC_SERIAL_PORT = "COM3"` (Windows) ou `"/dev/ttyUSB0"` (Linux), `PLC_BAUD_RATE`

   Le programme envoie **1 octet** (pyserial) : `0x00` = normal, `0x01` = alarme,
   à chaque changement d'état et toutes les `PLC_HEARTBEAT_S` secondes (le PLC peut
   ainsi détecter l'arrêt du système). Si le port est absent ou débranché, le
   programme ne plante pas : il repasse en simulation console et retente
   l'ouverture toutes les `PLC_RETRY_S` secondes.
