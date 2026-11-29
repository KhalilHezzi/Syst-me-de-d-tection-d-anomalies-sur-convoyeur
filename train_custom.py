# ──────────────────────────────────────────────────────────────────────────
# Entraînement YOLOv8n — DIDAMIND (4 classes, jeu de données Roboflow v4)
#   * reprend tout seul après une coupure (fichier last.pt)
#   * refuse de se lancer si un autre entraînement tourne déjà
#   * empêche la mise en veille de Windows pendant l'entraînement
# Lancement : double-clic sur lancer_entrainement.bat (ou bouton Run de VS Code)
# ──────────────────────────────────────────────────────────────────────────
import ctypes
import glob
import os
import socket
import sys

DOSSIER = os.path.dirname(os.path.abspath(__file__))
os.chdir(DOSSIER)

# ── 0. Un seul entraînement à la fois ─────────────────────────────────────
_verrou = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    _verrou.bind(("127.0.0.1", 47653))
except OSError:
    print("\nUn entrainement tourne deja sur ce PC : cette fenetre ne fait rien.")
    print("Laissez l'autre fenetre ouverte, puis fermez celle-ci.")
    sys.exit(1)

# ── 0b. Pas de mise en veille pendant l'entraînement (Windows) ────────────
if os.name == "nt":
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))
    except Exception:
        pass

from ultralytics import YOLO

# ── 1. Jeu de données Roboflow (téléchargé une seule fois) ────────────────
DOSSIER_DATA = os.path.join(DOSSIER, "canettes-didamind-4")
DATA_YAML = os.path.join(DOSSIER_DATA, "data.yaml")
if os.path.exists(DATA_YAML):
    print("Jeu de donnees deja present :", DOSSIER_DATA)
else:
    from roboflow import Roboflow
    # Cle API lue dans une variable d'environnement (jamais dans le code) :
    #   setx ROBOFLOW_API_KEY "votre_cle"   puis rouvrir la fenetre
    cle_api = os.environ.get("ROBOFLOW_API_KEY")
    if not cle_api:
        print("Variable ROBOFLOW_API_KEY absente : impossible de telecharger le jeu de donnees.")
        sys.exit(1)
    rf = Roboflow(api_key=cle_api)
    project = rf.workspace("khalils-workspace-tp99w").project("canettes-didamind")
    version = project.version(4)
    dataset = version.download("yolov8", location=DOSSIER_DATA)
    DATA_YAML = f"{dataset.location}/data.yaml"

# ── 2. Entraînement (ou reprise après une coupure) ────────────────────────
derniers = sorted(glob.glob(os.path.join(DOSSIER, "runs", "**", "canettes_v2", "weights", "last.pt"),
                            recursive=True))
model = None
if derniers:
    print("Reprise de l'entrainement depuis :", derniers[-1])
    try:
        model = YOLO(derniers[-1])
    except Exception as erreur:
        print("last.pt illisible (", erreur, ") -> nouvel entrainement depuis le debut.")
        os.replace(derniers[-1], derniers[-1] + ".illisible")
        model = None
    else:
        try:
            model.train(resume=True)
        except AssertionError as erreur:
            print("Rien a reprendre (entrainement deja termine) :", erreur)

if model is None:
    model = YOLO("yolov8n.pt")
    model.train(
        data     = DATA_YAML,
        epochs   = 100,
        imgsz    = 640,
        batch    = 8,
        patience = 20,
        project  = "runs/didamind",
        name     = "canettes_v2",
        exist_ok = True,
        hsv_v    = 0.4,
        fliplr   = 0.5,
    )

print("\nEntrainement termine !")
print("Meilleur modele : dossier runs ... canettes_v2 ... weights ... best.pt")
