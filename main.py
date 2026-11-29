# =============================================================
#  main.py — Pipeline principal de détection temps réel
# =============================================================
"""
Lancement :
    python main.py                       # webcam par défaut
    python main.py --source video.mp4    # fichier vidéo test
    python main.py --source 0            # webcam index 0

Options :
    --model chemin.pt   modèle à utiliser (défaut : config.MODEL_PATH)
    --conf 0.6          seuil de confiance (défaut : config.CONFIDENCE_THRESH)
    --headless          sans fenêtre (arrêt propre avec Ctrl+C)
    --save sortie.mp4   enregistre la vidéo annotée
    --mute              pas de bip sonore

Touches (mode fenêtre) :
    q  → quitter
    p  → pause / reprendre
    s  → sauvegarder screenshot
    r  → réinitialiser l'alarme
    c  → remettre à zéro le comptage des canettes
    m  → couper / remettre le bip sonore
    d  → enregistrer l'image + les boîtes proposées (jeu de données réel,
         config.REAL_DATASET_DIR) ; marche aussi en pause
"""

import argparse
import time
import os
import sys
import cv2

# Console Windows : forcer l'UTF-8 pour les accents / emoji des print()
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

import config
import annotations
from detector    import CanDetector
from analyzer    import ConveyorAnalyzer
from alarm       import AlarmSystem
from visualizer  import Visualizer
from can_counter import CanCounter
from beeper      import Beeper

WINDOW = "DIDAMIND - Detection Convoyeur"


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
def run(source, model_path=None, conf=None, headless=False,
        save_path=None, mute=False):
    os.makedirs(config.ANOMALY_IMG_DIR, exist_ok=True)

    model_path = model_path or config.MODEL_PATH
    conf       = config.CONFIDENCE_THRESH if conf is None else conf

    print("\n" + "="*55)
    print("  DIDAMIND — Système de détection convoyeur v1.1")
    print("="*55)
    print(f"  Source     : {source}")
    print(f"  Modèle     : {model_path}")
    print(f"  Confiance  : {conf:.0%}")
    print(f"  Écart max  : {config.MAX_GAP_PX} px  (axe {config.CONVEYOR_AXIS})")
    print(f"  ROI        : {config.ROI if config.ROI else 'image entière'}")
    etirement = (f"étirement {config.INFER_SIZE}x{config.INFER_SIZE}"
                 if config.INFER_STRETCH else "sans étirement")
    print(f"  Prétrait.  : {etirement} | luminosité cible "
          f"{config.TARGET_BRIGHTNESS or 'désactivée'}")
    print(f"  Mode       : {'sans fenêtre (Ctrl+C pour arrêter)' if headless else 'fenêtre'}")
    if save_path:
        print(f"  Vidéo      : {save_path}")
    print("="*55 + "\n")

    # ── Ouverture source vidéo ─────────────────────────────────
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir la source : {source}")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          config.FRAME_FPS)

    # ── Initialisation des composants ─────────────────────────
    detector   = CanDetector(model_path, conf=conf)   # + inférence à vide
    analyzer   = ConveyorAnalyzer()
    alarm_sys  = AlarmSystem()
    visualizer = Visualizer()
    fps_ctr    = FPSCounter()
    counter    = CanCounter()
    beeper     = Beeper()
    beeper.muted = mute

    writer    = None
    paused    = False
    frame_idx = 0
    counts    = counter.counts()
    annotated = None
    flash     = None        # (texte, fin d'affichage) après la touche d

    print("[Main] Démarrage de la boucle de détection…")
    if not headless:
        print("       q = quitter | p = pause | s = capture | d = image dataset"
              " | c = RAZ comptage | m = bip muet\n")

    try:
        while True:
            if not paused:
                # ── Lecture frame ──────────────────────────────
                ret, raw = cap.read()             # image brute de la caméra
                if not ret:
                    print("[Main] Fin du flux vidéo.")
                    break
                frame_idx += 1

                # ── Prétraitement + détection IA + analyse (= temps de réponse)
                t_start = time.perf_counter()
                frame = detector.prepare(raw)     # éclaircie comme l'entraînement
                detections, inference_ms = detector.detect(frame)
                report = analyzer.analyze(detections)
                response_ms = (time.perf_counter() - t_start) * 1000
                fps = fps_ctr.tick()

                # ── Alarme / PLC (log CSV + image) ─────────────
                alarm_sys.trigger(report, inference_ms, frame,
                                  frame_idx=frame_idx,
                                  n_objects=len(detections),
                                  response_ms=response_ms)

                # ── Comptage des canettes + bip sonore ─────────
                counts = counter.update(detections)
                beeper.update(report["alarm"])

                # ── Image annotée ──────────────────────────────
                annotated = visualizer.draw(frame, detections, report,
                                            response_ms, fps)
                annotated = counter.draw(annotated, counts)
                display   = annotated

                # ── Enregistrement vidéo ───────────────────────
                if save_path:
                    if writer is None:
                        writer = _open_writer(save_path, annotated, cap)
                    writer.write(annotated)

                # ── Console (toutes les 30 frames) ─────────────
                if frame_idx % 30 == 0:
                    print(f"[Frame {frame_idx:05d}] "
                          f"FPS={fps:4.1f} | "
                          f"Réponse={response_ms:5.1f}ms | "
                          f"Objets={len(detections)} | "
                          f"{counter.summary(counts)} | "
                          f"{report['summary']}")
            else:
                # En pause : on n'analyse plus rien (pas de log, pas
                # d'image d'anomalie, pas de bip), on fige la dernière image.
                beeper.update(False)
                display = annotated.copy()
                cv2.putText(display, "PAUSE", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (0, 200, 255), 2, cv2.LINE_AA)

            if headless:
                continue                     # pas de fenêtre ni de clavier

            if flash and time.perf_counter() < flash[1]:
                display = display.copy()
                cv2.putText(display, flash[0],
                            (display.shape[1] - 260, display.shape[0] - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 0), 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, display)

            # ── Gestion clavier ────────────────────────────────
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
                analyzer.reset_alarm()
                print("[Main] Alarme réinitialisée.")
            elif key == ord("c"):
                counter.reset()
                counts = counter.counts()
                print("[Main] Comptage des canettes remis à zéro.")
            elif key == ord("m"):
                beeper.muted = not beeper.muted
                print("[Main] Bip " + ("COUPÉ" if beeper.muted else "ACTIVÉ"))
            elif key == ord("d") and annotated is not None:
                # Image BRUTE (comme la caméra la donne) + boîtes du modèle
                # à corriger ensuite dans Roboflow
                path, n_boxes = annotations.save_sample(raw, detections)
                n_total = annotations.count_samples()
                flash = (f"DATASET +1 ({n_total})", time.perf_counter() + 1.0)
                print(f"[Main] Image dataset → {path} ({n_boxes} boîte(s) "
                      f"proposée(s), {n_total} image(s) au total)")

    except KeyboardInterrupt:
        print("\n[Main] Ctrl+C reçu — arrêt propre.")

    finally:
        # ── Nettoyage ──────────────────────────────────────────
        cap.release()
        if writer is not None:
            writer.release()
            print(f"[Main] Vidéo annotée enregistrée → {save_path}")
        if not headless:
            cv2.destroyAllWindows()
        alarm_sys.close()
        print(f"\n[Main] Terminé — {frame_idx} frames traitées.")
        print(f"[Main] Totaux : {counter.summary(counter.counts())}")
        print(f"[Main] Logs disponibles dans : {config.LOG_FILE}")
        print("[Main] Rapport de session : python report.py --last")


def _open_writer(path, frame, cap):
    """Crée l'enregistreur vidéo à la taille de l'image annotée."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1 or fps > 120:
        fps = config.FRAME_FPS
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Impossible de créer la vidéo : {path}")
    return writer


# ── Point d'entrée ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="DIDAMIND — Détection anomalies convoyeur")
    parser.add_argument(
        "--source", default=str(config.CAMERA_INDEX),
        help="Index webcam (0) ou chemin fichier vidéo")
    parser.add_argument(
        "--model", default=None,
        help="Chemin du modèle .pt (défaut : config.MODEL_PATH)")
    parser.add_argument(
        "--conf", type=float, default=None,
        help="Seuil de confiance 0-1 (défaut : config.CONFIDENCE_THRESH)")
    parser.add_argument(
        "--headless", action="store_true",
        help="Sans fenêtre d'affichage (arrêt avec Ctrl+C)")
    parser.add_argument(
        "--save", default=None, metavar="SORTIE.mp4",
        help="Enregistre la vidéo annotée dans ce fichier")
    parser.add_argument(
        "--mute", action="store_true",
        help="Désactive le bip sonore")
    args = parser.parse_args()
    if args.conf is not None and not 0 < args.conf < 1:
        parser.error("--conf doit être entre 0 et 1")
    run(args.source, model_path=args.model, conf=args.conf,
        headless=args.headless, save_path=args.save, mute=args.mute)
