# =============================================================
#  config.py — Paramètres globaux du système de détection
# =============================================================

# ── Caméra ────────────────────────────────────────────────────
CAMERA_INDEX      = 0          # 0 = webcam intégrée
FRAME_WIDTH       = 640     # Résolution horizontale
FRAME_HEIGHT      = 480      # Résolution verticale
FRAME_FPS         = 30         # Images par seconde

# ── Zone du convoyeur ─────────────────────────────────────────
# ROI = (x1, y1, x2, y2) en pixels : seules les détections dont le CENTRE
# est dans ce rectangle sont prises en compte. None = toute l'image.
ROI               = None       # ex. (0, 120, 640, 360)
# Sens de défilement du convoyeur dans l'image :
#   "x" = horizontal (gauche → droite)   "y" = vertical (haut → bas)
CONVEYOR_AXIS     = "x"

# ── Modèle IA ─────────────────────────────────────────────────
MODEL_PATH = r"C:\Users\LENOVO\Desktop\pfe\runs\detect\runs\didamind\canettes_v2\weights\best.pt"   # v2 : 4 classes (dont canette_ecrasee)
# Ancien modèle 3 classes : r"...\runs\detect\runs\didamind\canettes_v1\weights\best.pt"
CONFIDENCE_THRESH = 0.40           # Seuil de confiance minimum (0.50 ratait des canettes réelles)
IOU_THRESH        = 0.45           # Seuil IoU pour NMS

# ── Prétraitement : l'image doit ressembler aux images d'entraînement ──
# Le jeu Roboflow v4 a été capturé en 1280x720 puis ÉTIRÉ en 640x640 (sans
# bandes noires) : chaque frame est donc aussi étirée en carré avant
# l'inférence, sinon les canettes n'ont pas la même forme qu'à
# l'entraînement et le modèle en rate. False = redimensionnement YOLO
# standard (bandes noires), pour un modèle entraîné sans étirement.
INFER_STRETCH     = True
INFER_SIZE        = 640            # Taille d'entrée du modèle (px)
# Les images d'entraînement sont bien éclairées (luminosité moyenne ≈ 114/255).
# Une frame plus sombre est éclaircie (correction gamma) vers cette valeur ;
# une frame déjà assez claire n'est pas modifiée. None = pas de correction.
TARGET_BRIGHTNESS = 110

CLASS_NAMES = {
    0: "canette_normale",
    1: "canette_renversee",
    2: "zone_vide",
    3: "canette_ecrasee",      
}
CLASS_COLORS = {
    0: (0, 200, 0),
    1: (0, 0, 255),
    2: (0, 165, 255),
    3: (255, 0, 255),         
}

# ── Seuils d'anomalie ─────────────────────────────────────────
# Écart MAXIMAL autorisé entre deux canettes voisines (bord à bord, en
# pixels — à calibrer). Au-delà : "trou" dans la file → ESPACEMENT_ANORMAL.
# 100 mm réel ≈ 80 px avec une webcam standard à ~40 cm de hauteur
MAX_GAP_PX        = 80

# Persistance de l'alarme (anti faux positifs) :
#   - l'alarme se déclenche après ALARM_FRAMES frames avec anomalie
#   - elle se lève après ALARM_FRAMES frames normales CONSÉCUTIVES
ALARM_FRAMES      = 3

# ── Performances attendues (CDC) ──────────────────────────────
MAX_RESPONSE_MS   = 250    # Temps de réponse max en ms
MIN_ACCURACY      = 0.95   # Précision minimale requise

# ── Logging ───────────────────────────────────────────────────
LOG_FILE          = "logs/detection_log.csv"
SAVE_ANOMALY_IMG  = True           # Sauvegarder les frames d'anomalie
ANOMALY_IMG_DIR   = "logs/anomalies"
ANOMALY_IMG_INTERVAL_S = 2.0       # Pendant une alarme : 1 image max toutes les N s (0 = 1 seule par alarme)

# ── Jeu de données réel (touche d de main.py) ─────────────────
# Image brute de la caméra + boîtes proposées par le modèle (format YOLO),
# à corriger dans Roboflow, puis utilisée pour evaluate.py et le réentraînement.
REAL_DATASET_DIR  = "dataset_reel"

# ── Simulation PLC ────────────────────────────────────────────
SIMULATE_PLC      = True           # True = log console, False = port série réel
PLC_SERIAL_PORT   = "COM3"         # Port série (Windows) ou "/dev/ttyUSB0" (Linux)
PLC_BAUD_RATE     = 9600
# Octet envoyé : 0x00 = normal, 0x01 = alarme. Envoyé à chaque changement
# d'état ET répété toutes les PLC_HEARTBEAT_S secondes (le PLC peut ainsi
# détecter une perte de liaison). 0 = uniquement sur changement.
PLC_HEARTBEAT_S   = 1.0
# Si le port est absent / débranché : retour automatique en simulation
# console, puis nouvelle tentative d'ouverture toutes les N secondes.
PLC_RETRY_S       = 5.0
