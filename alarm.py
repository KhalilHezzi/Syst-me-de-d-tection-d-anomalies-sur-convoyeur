# =============================================================
#  alarm.py — Signal PLC, journal CSV et images d'anomalies
# =============================================================
"""
Signal TOR (Tout Ou Rien) vers le PLC :
  0x00 = normal
  0x01 = alarme (anomalie détectée)

  SIMULATE_PLC = True  → le signal est seulement affiché dans la console
  SIMULATE_PLC = False → 1 octet est envoyé sur le port série (pyserial)
                         à chaque changement d'état + toutes les
                         PLC_HEARTBEAT_S secondes.
                         Port absent ou débranché → retour automatique en
                         simulation console (pas de plantage), nouvelle
                         tentative toutes les PLC_RETRY_S secondes.

Journal CSV (config.LOG_FILE), une ligne par frame : voir LOG_COLUMNS.
Le fichier reste ouvert pendant toute la session. Si un ancien journal a
d'autres colonnes, il est archivé (renommé) et un nouveau est créé.
"""

import csv
import os
import datetime
import time
import cv2
import config


# Colonnes du journal CSV (lu par report.py)
LOG_COLUMNS = [
    "timestamp",      # date + heure (ms)
    "session",        # identifiant de la session (heure de démarrage)
    "frame",          # numéro de frame dans la session
    "alarm",          # True / False
    "anomaly_types",  # types séparés par "|" ou NONE
    "n_anomalies",    # nombre d'anomalies dans la frame
    "n_objects",      # nombre d'objets détectés (dans la ROI)
    "inference_ms",   # temps d'inférence YOLO seul
    "response_ms",    # temps de réponse total (détection + analyse)
]

SIGNAL_NORMAL = b"\x00"
SIGNAL_ALARM  = b"\x01"


def _open_serial_port(port, baudrate):
    """Ouvre le port série réel (pyserial). Lève une exception si impossible."""
    import serial                                 # pip install pyserial
    return serial.Serial(port, baudrate, timeout=0, write_timeout=0.2)


class AlarmSystem:
    """Gère les alarmes, le journal CSV et la communication vers le PLC."""

    def __init__(self, log_file=None, serial_factory=None,
                 time_fn=time.monotonic):
        self.log_file = log_file or config.LOG_FILE
        self._time    = time_fn

        log_dir = os.path.dirname(self.log_file)
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
        os.makedirs(config.ANOMALY_IMG_DIR, exist_ok=True)

        # ── Journal CSV (ouvert une seule fois) ───────────────
        self.session = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self._csv_file, self._writer = self._open_log()
        self._rows_since_flush = 0

        # ── Etat de l'alarme / images ─────────────────────────
        self._last_alarm_state = False
        self._last_img_time    = None
        # Pendant une alarme : 1 image au déclenchement, puis au plus
        # 1 image toutes les ANOMALY_IMG_INTERVAL_S secondes (0 = une seule).
        self._img_interval = getattr(config, "ANOMALY_IMG_INTERVAL_S", 2.0)

        # ── Liaison PLC ───────────────────────────────────────
        self._serial_factory = serial_factory or _open_serial_port
        self._heartbeat_s    = getattr(config, "PLC_HEARTBEAT_S", 1.0)
        self._retry_s        = getattr(config, "PLC_RETRY_S", 5.0)
        self.ser             = None
        self._last_sent      = None     # dernier octet envoyé
        self._last_send_time = None
        self._last_retry     = None
        if not config.SIMULATE_PLC:
            self._connect_plc()

        print("[Alarm] Système d'alarme initialisé ✓  "
              f"(PLC : {'port ' + config.PLC_SERIAL_PORT if self.ser else 'simulation console'})")

    # ----------------------------------------------------------
    @property
    def simulated(self) -> bool:
        """True si le signal n'est envoyé qu'à la console."""
        return self.ser is None

    # ----------------------------------------------------------
    def _open_log(self):
        """Ouvre le CSV en ajout ; archive un ancien journal incompatible."""
        if os.path.exists(self.log_file):
            with open(self.log_file, newline="", encoding="utf-8") as f:
                header = next(csv.reader(f), None)
            if header != LOG_COLUMNS:
                base, ext = os.path.splitext(self.log_file)
                stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                archive = f"{base}_archive_{stamp}{ext}"
                os.replace(self.log_file, archive)
                print(f"[Alarm] Ancien journal (autres colonnes) archivé → {archive}")

        new_file = not os.path.exists(self.log_file)
        f = open(self.log_file, "a", newline="", encoding="utf-8")
        writer = csv.writer(f)
        if new_file:
            writer.writerow(LOG_COLUMNS)
            f.flush()
        return f, writer

    # ----------------------------------------------------------
    def trigger(self, report: dict, inference_ms: float, frame=None,
                frame_idx: int = 0, n_objects: int = 0,
                response_ms: float = None) -> None:
        """
        Évalue le rapport d'analyse : signal PLC, ligne CSV, image.
        """
        alarm  = report["alarm"]
        ts     = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        types  = [a["type"] for a in report["anomalies"]]
        if response_ms is None:
            response_ms = inference_ms

        # Front montant (avant que _send_plc_signal ne mette l'état à jour)
        rising = alarm and not self._last_alarm_state

        # ── Signal PLC ────────────────────────────────────────
        self._send_plc_signal(1 if alarm else 0, ts, alarm)

        # ── Log CSV ───────────────────────────────────────────
        self._writer.writerow([
            ts, self.session, frame_idx, alarm,
            "|".join(sorted(set(types))) if types else "NONE",
            len(types), n_objects,
            f"{inference_ms:.1f}", f"{response_ms:.1f}",
        ])
        self._rows_since_flush += 1
        if rising or self._rows_since_flush >= 30:
            self._csv_file.flush()
            self._rows_since_flush = 0

        # ── Sauvegarder image d'anomalie ──────────────────────
        if alarm and config.SAVE_ANOMALY_IMG and frame is not None:
            now = self._time()
            due = (self._img_interval > 0 and self._last_img_time is not None
                   and now - self._last_img_time >= self._img_interval)
            if not (rising or due):
                return
            self._last_img_time = now
            fname = f"{config.ANOMALY_IMG_DIR}/anomaly_{ts.replace(':','-').replace(' ','_')}.jpg"
            cv2.imwrite(fname, frame)

    # ----------------------------------------------------------
    def _connect_plc(self) -> None:
        """Tente d'ouvrir le port série ; sinon reste en simulation."""
        self._last_retry = self._time()
        try:
            self.ser = self._serial_factory(config.PLC_SERIAL_PORT,
                                            config.PLC_BAUD_RATE)
            self._last_sent = None          # forcer un envoi immédiat
            print(f"[Alarm] Port PLC ouvert : {config.PLC_SERIAL_PORT} "
                  f"@ {config.PLC_BAUD_RATE} bauds")
        except Exception as exc:
            self.ser = None
            print(f"[Alarm] ⚠️  Port PLC {config.PLC_SERIAL_PORT} indisponible "
                  f"({exc}) → simulation console")

    def _drop_plc(self, exc) -> None:
        """Port débranché en cours de route : on repasse en simulation."""
        print(f"[Alarm] ⚠️  Liaison PLC perdue ({exc}) → simulation console")
        try:
            self.ser.close()
        except Exception:
            pass
        self.ser = None
        self._last_retry = self._time()

    # ----------------------------------------------------------
    def _send_plc_signal(self, signal: int, ts: str, alarm: bool) -> None:
        """Envoie le signal TOR (réel si possible, sinon console)."""
        now = self._time()

        # Port perdu : nouvelle tentative de temps en temps
        if (not config.SIMULATE_PLC and self.ser is None and self._retry_s > 0
                and (self._last_retry is None
                     or now - self._last_retry >= self._retry_s)):
            self._connect_plc()

        # Messages console sur changement d'état (dans tous les modes)
        if alarm and not self._last_alarm_state:
            print(f"\n{'='*50}")
            print(f"  🚨 ALARME PLC — Signal TOR = {signal}  [{ts}]")
            print(f"{'='*50}\n")
        elif not alarm and self._last_alarm_state:
            print(f"  ✅ Alarme levée — Signal TOR = {signal}  [{ts}]")
        self._last_alarm_state = alarm

        # Envoi réel : sur changement ou battement de coeur
        if self.ser is not None:
            byte = SIGNAL_ALARM if signal else SIGNAL_NORMAL
            changed   = byte != self._last_sent
            heartbeat = (self._heartbeat_s > 0 and self._last_send_time is not None
                         and now - self._last_send_time >= self._heartbeat_s)
            if changed or heartbeat:
                try:
                    self.ser.write(byte)
                    self._last_sent      = byte
                    self._last_send_time = now
                except Exception as exc:
                    self._drop_plc(exc)

    # ----------------------------------------------------------
    def close(self):
        """Ferme le journal et le port série.
        (On n'envoie PAS 0x00 à l'arrêt : c'est l'absence de battement de
        coeur qui indique au PLC que la détection ne tourne plus.)"""
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None
        if self._csv_file and not self._csv_file.closed:
            self._csv_file.close()
        print("[Alarm] Système fermé.")
