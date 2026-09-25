# =============================================================
#  main.py — Pipeline principal de détection temps réel
# =============================================================
"""
Lancement :
    python main.py                     # webcam par défaut
    python main.py --source video.mp4  # fichier vidéo test
    python main.py --source 0          # webcam index 0

Touches :
    q  → quitter
    p  → pause / reprendre
    s  → sauvegarder screenshot
    r  → réinitialiser compteur d'alarmes
"""

import argparse
import time
import os
import cv2
import numpy as np

import config
from detector   import CanDetector
from analyzer   import ConveyorAnalyzer
from alarm      import AlarmSystem
from visualizer import Visualizer


# ── Utilitaire FPS ────────────────────────────────────────────
class FPSCounter:
    def __init__(self, buffer=30):
        self._times  = []
        self._buffer = buffer

    def tick(self) -> float:
        now = time.perf_counter()
        self._times.append(now)
        self._times = self._times[-self._buffer:]
        if len(self._times) < 2:
            return 0.0
        return (len(self._times) - 1) / (self._times[-1] - self._times[0])


# ── Pipeline principal ────────────────────────────────────────
def run(source):
    os.makedirs("logs/anomalies", exist_ok=True)

    print("\n" + "="*55)
    print("  DIDAMIND — Système de détection convoyeur v1.0")
    print("="*55)
    print(f"  Source     : {source}")
    print(f"  Modèle     : {config.MODEL_PATH}")
    print(f"  Confiance  : {config.CONFIDENCE_THRESH:.0%}")
    print(f"  Seuil dist : {config.MIN_DISTANCE_PX} px")
    print("="*55 + "\n")

    # ── Initialisation des composants ─────────────────────────
    detector   = CanDetector()
    analyzer   = ConveyorAnalyzer()
    alarm_sys  = AlarmSystem()
    visualizer = Visualizer()
    fps_ctr    = FPSCounter()

    # ── Ouverture source vidéo ─────────────────────────────────
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)

    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir la source : {source}")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          config.FRAME_FPS)

    print("[Main] Démarrage de la boucle de détection…")
    print("       Appuyez sur  q  pour quitter\n")

    paused    = False
    frame_idx = 0

    while True:
        # ── Lecture frame ──────────────────────────────────────
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[Main] Fin du flux vidéo.")
                break
            frame_idx += 1

        # ── Détection IA ───────────────────────────────────────
        t_start = time.perf_counter()
        detections, inference_ms = detector.detect(frame)

        # ── Analyse anomalies ──────────────────────────────────
        report = analyzer.analyze(detections)

        total_ms = (time.perf_counter() - t_start) * 1000
        fps      = fps_ctr.tick()

        # ── Alarme / PLC ───────────────────────────────────────
        alarm_sys.trigger(report, inference_ms, frame)

        # ── Affichage ──────────────────────────────────────────
        annotated = visualizer.draw(frame, detections, report,
                                    inference_ms, fps)

        # Indicateur pause
        if paused:
            cv2.putText(annotated, "⏸  PAUSE", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 200, 255), 2, cv2.LINE_AA)

        cv2.imshow("DIDAMIND — Détection Convoyeur", annotated)

        # ── Affichage console (toutes les 30 frames) ───────────
        if frame_idx % 30 == 0:
            print(f"[Frame {frame_idx:05d}] "
                  f"FPS={fps:4.1f} | "
                  f"Inférence={inference_ms:5.1f}ms | "
                  f"Objets={len(detections)} | "
                  f"{report['summary']}")

        # ── Gestion clavier ────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if   key == ord("q"):
            print("[Main] Arrêt demandé.")
            break
        elif key == ord("p"):
            paused = not paused
            print("[Main] " + ("PAUSE" if paused else "REPRISE"))
        elif key == ord("s"):
            fname = f"logs/screenshot_{frame_idx:05d}.jpg"
            cv2.imwrite(fname, annotated)
            print(f"[Main] Screenshot sauvegardé → {fname}")
        elif key == ord("r"):
            analyzer._alarm_counter = 0
            print("[Main] Compteur alarme réinitialisé.")

    # ── Nettoyage ──────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    alarm_sys.close()
    print(f"\n[Main] Terminé — {frame_idx} frames traitées.")
    print(f"[Main] Logs disponibles dans : {config.LOG_FILE}")


# ── Point d'entrée ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DIDAMIND — Détection anomalies convoyeur")
    parser.add_argument(
        "--source", default=str(config.CAMERA_INDEX),
        help="Index webcam (0) ou chemin fichier vidéo")
    args = parser.parse_args()
    run(args.source)
