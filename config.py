# =============================================================
#  config.py — Paramètres globaux du système de détection
# =============================================================

# ── Caméra ────────────────────────────────────────────────────
CAMERA_INDEX      = 0          # 0 = webcam intégrée
FRAME_WIDTH       = 640     # Résolution horizontale
FRAME_HEIGHT      = 480      # Résolution verticale
FRAME_FPS         = 30         # Images par seconde

# ── Modèle IA ─────────────────────────────────────────────────
MODEL_PATH        = r"C:\Users\LENOVO\Desktop\pfe\runs\detect\runs\didamind\canettes_v1\weights\best.pt"   # yolov8n (nano) par défaut
                                   # Remplacer par "best.pt" après entraînement
CONFIDENCE_THRESH = 0.50           # Seuil de confiance minimum (50%)
IOU_THRESH        = 0.45           # Seuil IoU pour NMS

# ── Classes détectées ─────────────────────────────────────────
CLASS_NAMES = {
    0: "normale",       # ← sans accent
    1: "renversee",     # ← sans accent
    2: "vide"
}

# Couleurs BGR pour chaque classe (OpenCV)
CLASS_COLORS = {
    0: (0, 200, 0),      # Vert  → normale
    1: (0, 0, 255),      # Rouge → renversée
    2: (0, 165, 255),    # Orange → zone vide
}

# ── Seuils d'anomalie ─────────────────────────────────────────
# Distance minimale entre canettes (en pixels — à calibrer)
# 100 mm réel ≈ 80 px avec une webcam standard à ~40 cm de hauteur
MIN_DISTANCE_PX   = 80

# Nombre max de frames d'anomalie avant déclenchement alarme
ALARM_FRAMES      = 3

# ── Performances attendues (CDC) ──────────────────────────────
MAX_RESPONSE_MS   = 250    # Temps de réponse max en ms
MIN_ACCURACY      = 0.95   # Précision minimale requise

# ── Logging ───────────────────────────────────────────────────
LOG_FILE          = "logs/detection_log.csv"
SAVE_ANOMALY_IMG  = True           # Sauvegarder les frames d'anomalie
ANOMALY_IMG_DIR   = "logs/anomalies"

# ── Simulation PLC ────────────────────────────────────────────
SIMULATE_PLC      = True           # True = log console, False = port série réel
PLC_SERIAL_PORT   = "COM3"         # Port série (Windows) ou "/dev/ttyUSB0" (Linux)
PLC_BAUD_RATE     = 9600
