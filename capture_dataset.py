# =============================================================
#  capture_dataset.py — Outil de capture d'images pour le dataset
# =============================================================
"""
Permet de capturer rapidement des images depuis votre webcam
pour constituer votre dataset d'entraînement.

Utilisation :
    python capture_dataset.py --class normale
    python capture_dataset.py --class renversee
    python capture_dataset.py --class vide
    python capture_dataset.py --class ecrasee

Touches :
    ESPACE  → capturer une image
    q       → quitter
"""

import cv2
import os
import argparse
import time


CLASS_MAP = {
    "normale":    "canette_normale",
    "renversee":  "canette_renversee",
    "vide":       "zone_vide",
    "ecrasee":    "canette_ecrasee",
}


def capture(class_name: str, output_dir: str, camera_index: int = 0):
    label = CLASS_MAP.get(class_name, class_name)
    save_dir = os.path.join(output_dir, label)
    os.makedirs(save_dir, exist_ok=True)

    # Compter images existantes
    existing = len([f for f in os.listdir(save_dir) if f.endswith(".jpg")])
    count = existing

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print(f"\n[Capture] Classe : {label}")
    print(f"[Capture] Dossier : {save_dir}")
    print(f"[Capture] Images existantes : {existing}")
    print("[Capture] ESPACE = capturer | q = quitter\n")

    last_capture = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        display = frame.copy()

        # Overlay info
        cv2.rectangle(display, (0, 0), (frame.shape[1], 55), (30, 30, 30), -1)
        cv2.putText(display,
                    f"Classe: {label}  |  Images: {count}  |  ESPACE=capturer  q=quitter",
                    (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (0, 220, 255), 2, cv2.LINE_AA)

        # Flash vert si capture récente
        if time.time() - last_capture < 0.3:
            cv2.rectangle(display, (0, 0), (frame.shape[1], frame.shape[0]),
                          (0, 255, 0), 8)

        cv2.imshow("Capture Dataset - DIDAMIND", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            fname = os.path.join(save_dir, f"{label}_{count:04d}.jpg")
            cv2.imwrite(fname, frame)
            count += 1
            last_capture = time.time()
            print(f"  ✓ Capturé : {fname}")

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n[Capture] {count - existing} nouvelles images ajoutées")
    print(f"[Capture] Total : {count} images pour '{label}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Capture d'images pour dataset DIDAMIND")
    parser.add_argument(
        "--class", dest="cls", required=True,
        choices=["normale", "renversee", "vide", "ecrasee"],
        help="Classe à capturer")
    parser.add_argument(
        "--output", default="raw_images",
        help="Dossier de sortie (défaut: raw_images)")
    parser.add_argument(
        "--camera", type=int, default=0,
        help="Index caméra (défaut: 0)")
    args = parser.parse_args()

    capture(args.cls, args.output, args.camera)
