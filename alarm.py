# =============================================================
#  alarm.py — Simulation du signal PLC et gestion des alarmes
# =============================================================
"""
Sur PC  → imprime le signal dans la console + log CSV
Sur carte embarquée → remplacer par envoi port série réel (RS232/Modbus)

Signal TOR (Tout Ou Rien) :
  0 = normal
  1 = alarme (anomalie détectée)
"""

import csv
import os
import datetime
import cv2
import config


class AlarmSystem:
    """Gère les alarmes et la communication vers le PLC."""

    def __init__(self):
        # Créer le répertoire de logs si besoin
        os.makedirs(os.path.dirname(config.LOG_FILE), exist_ok=True)
        os.makedirs(config.ANOMALY_IMG_DIR, exist_ok=True)

        # Initialiser le fichier CSV
        if not os.path.exists(config.LOG_FILE):
            with open(config.LOG_FILE, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "alarm", "anomaly_types",
                    "n_anomalies", "inference_ms"
                ])

        self._last_alarm_state = False

        # Port série (décommentez pour une vraie carte)
        # if not config.SIMULATE_PLC:
        #     import serial
        #     self.ser = serial.Serial(config.PLC_SERIAL_PORT, config.PLC_BAUD_RATE)

        print("[Alarm] Système d'alarme initialisé ✓")

    # ----------------------------------------------------------
    def trigger(self, report: dict, inference_ms: float,
                frame=None) -> None:
        """
        Évalue le rapport d'analyse et déclenche l'alarme si nécessaire.
        """
        alarm  = report["alarm"]
        ts     = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        types  = [a["type"] for a in report["anomalies"]]

        # ── Signal PLC ────────────────────────────────────────
        signal = 1 if alarm else 0
        self._send_plc_signal(signal, ts, alarm)

        # ── Log CSV ───────────────────────────────────────────
        with open(config.LOG_FILE, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                ts, alarm,
                "|".join(set(types)) if types else "NONE",
                len(types),
                f"{inference_ms:.1f}"
            ])

        # ── Sauvegarder image d'anomalie ──────────────────────
        if alarm and config.SAVE_ANOMALY_IMG and frame is not None:
            fname = f"{config.ANOMALY_IMG_DIR}/anomaly_{ts.replace(':','-').replace(' ','_')}.jpg"
            cv2.imwrite(fname, frame)

    # ----------------------------------------------------------
    def _send_plc_signal(self, signal: int, ts: str, alarm: bool) -> None:
        """Envoie le signal TOR (simulé ou réel)."""
        if config.SIMULATE_PLC:
            if alarm and not self._last_alarm_state:
                print(f"\n{'='*50}")
                print(f"  🚨 ALARME PLC — Signal TOR = {signal}  [{ts}]")
                print(f"{'='*50}\n")
            elif not alarm and self._last_alarm_state:
                print(f"  ✅ Alarme levée — Signal TOR = {signal}  [{ts}]")
        else:
            # Envoi réel sur port série
            # self.ser.write(bytes([signal]))
            pass

        self._last_alarm_state = alarm

    # ----------------------------------------------------------
    def close(self):
        """Ferme les ressources."""
        # if not config.SIMULATE_PLC:
        #     self.ser.close()
        print("[Alarm] Système fermé.")
