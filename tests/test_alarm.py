# Tests de alarm.py : journal CSV, limite d'images, liaison série PLC
import csv
import os

import numpy as np
import pytest

import config
import alarm as alarm_mod
from alarm import AlarmSystem, LOG_COLUMNS

FRAME = np.zeros((48, 64, 3), np.uint8)
ALARME = {"alarm": True,  "anomalies": [{"type": "CANETTE_ECRASEE"},
                                        {"type": "CANETTE_ECRASEE"}]}
NORMAL = {"alarm": False, "anomalies": []}


class Horloge:
    """Temps simulé pour tester les délais sans attendre."""
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class FauxPort:
    """Imite serial.Serial : enregistre les octets écrits."""
    def __init__(self, panne_apres=None):
        self.ecrits = []
        self.ferme = False
        self.panne_apres = panne_apres

    def write(self, data):
        if self.panne_apres is not None and len(self.ecrits) >= self.panne_apres:
            raise OSError("port débranché")
        self.ecrits.append(bytes(data))
        return len(data)

    def close(self):
        self.ferme = True


def lire_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


# ── Journal CSV ───────────────────────────────────────────────
def test_csv_entete_et_ligne():
    a = AlarmSystem()
    a.trigger(ALARME, 12.34, None, frame_idx=7, n_objects=4, response_ms=15.67)
    a.close()
    lignes = lire_csv(config.LOG_FILE)
    assert lignes[0] == LOG_COLUMNS
    row = dict(zip(LOG_COLUMNS, lignes[1]))
    assert row["frame"] == "7"
    assert row["alarm"] == "True"
    assert row["anomaly_types"] == "CANETTE_ECRASEE"
    assert row["n_anomalies"] == "2"
    assert row["n_objects"] == "4"
    assert row["inference_ms"] == "12.3"
    assert row["response_ms"] == "15.7"
    assert row["session"] == a.session


def test_csv_fichier_garde_ouvert(monkeypatch):
    a = AlarmSystem()
    ouvertures = []
    with monkeypatch.context() as m:
        m.setattr("builtins.open", lambda *x, **k: ouvertures.append(x))
        for i in range(50):
            a.trigger(NORMAL, 5.0, None, frame_idx=i)
    assert ouvertures == []                          # jamais rouvert
    a.close()
    assert len(lire_csv(config.LOG_FILE)) == 51


def test_csv_ancien_format_archive():
    with open(config.LOG_FILE, "w", newline="") as f:
        csv.writer(f).writerows([["timestamp", "alarm", "anomaly_types",
                                  "n_anomalies", "inference_ms"],
                                 ["2026-01-01 00:00:00.000", "False", "NONE", "0", "30.0"]])
    a = AlarmSystem()
    a.close()
    dossier = os.path.dirname(config.LOG_FILE)
    archives = [f for f in os.listdir(dossier) if "_archive_" in f]
    assert len(archives) == 1
    assert lire_csv(os.path.join(dossier, archives[0]))[1][-1] == "30.0"
    assert lire_csv(config.LOG_FILE) == [LOG_COLUMNS]


def test_csv_meme_format_conserve():
    a = AlarmSystem(); a.trigger(NORMAL, 5.0, None); a.close()
    b = AlarmSystem(); b.trigger(NORMAL, 5.0, None); b.close()
    lignes = lire_csv(config.LOG_FILE)
    assert len(lignes) == 3                          # 1 entête + 2 lignes
    assert not [f for f in os.listdir(os.path.dirname(config.LOG_FILE)) if "_archive_" in f]


# ── Limite d'images d'anomalie ────────────────────────────────
def test_limite_images(monkeypatch):
    monkeypatch.setattr(config, "ANOMALY_IMG_INTERVAL_S", 2.0)
    h = Horloge()
    a = AlarmSystem(time_fn=h)
    noms = []
    monkeypatch.setattr(alarm_mod.cv2, "imwrite", lambda n, f: noms.append(n))

    for _ in range(30):                              # 30 frames en 1 s
        a.trigger(ALARME, 5.0, FRAME); h.t += 1 / 30
    assert len(noms) == 1                            # image du déclenchement
    h.t += 1.5
    a.trigger(ALARME, 5.0, FRAME)
    assert len(noms) == 2                            # 2 s plus tard : une de plus
    a.trigger(NORMAL, 5.0, FRAME)
    a.trigger(ALARME, 5.0, FRAME)                    # nouvelle alarme = nouvelle image
    assert len(noms) == 3
    a.close()


# ── Liaison série PLC ─────────────────────────────────────────
def test_simulation_par_defaut_sans_port():
    appels = []
    a = AlarmSystem(serial_factory=lambda *x: appels.append(x))
    assert a.simulated and appels == []
    a.close()


def test_port_introuvable_bascule_en_simulation(monkeypatch, capsys):
    monkeypatch.setattr(config, "SIMULATE_PLC", False)

    def introuvable(port, baud):
        raise OSError(f"could not open port {port}")

    a = AlarmSystem(serial_factory=introuvable)
    assert a.simulated
    a.trigger(ALARME, 5.0, None)                     # ne plante pas
    a.close()
    assert "simulation console" in capsys.readouterr().out


def test_octets_sur_changement_et_battement(monkeypatch):
    monkeypatch.setattr(config, "SIMULATE_PLC", False)
    monkeypatch.setattr(config, "PLC_HEARTBEAT_S", 1.0)
    h, port = Horloge(), FauxPort()
    a = AlarmSystem(serial_factory=lambda p, b: port, time_fn=h)
    assert not a.simulated

    a.trigger(NORMAL, 5.0, None)                     # 1er envoi : 0x00
    h.t += 0.1; a.trigger(NORMAL, 5.0, None)         # rien (pas de changement)
    h.t += 0.1; a.trigger(ALARME, 5.0, None)         # changement : 0x01
    h.t += 0.5; a.trigger(ALARME, 5.0, None)         # rien
    h.t += 0.6; a.trigger(ALARME, 5.0, None)         # battement (1.1 s) : 0x01
    h.t += 0.1; a.trigger(NORMAL, 5.0, None)         # changement : 0x00
    assert port.ecrits == [b"\x00", b"\x01", b"\x01", b"\x00"]
    a.close()
    assert port.ferme


def test_port_debranche_bascule_puis_reconnexion(monkeypatch):
    monkeypatch.setattr(config, "SIMULATE_PLC", False)
    monkeypatch.setattr(config, "PLC_RETRY_S", 5.0)
    h = Horloge()
    ports = [FauxPort(panne_apres=1), FauxPort()]
    ouverts = []

    def usine(p, b):
        port = ports[len(ouverts)]
        ouverts.append(port)
        return port

    a = AlarmSystem(serial_factory=usine, time_fn=h)
    a.trigger(NORMAL, 5.0, None)                     # OK
    a.trigger(ALARME, 5.0, None)                     # écriture échoue → simulation
    assert a.simulated and ports[0].ferme
    h.t += 1; a.trigger(ALARME, 5.0, None)           # pas encore de nouvel essai
    assert len(ouverts) == 1
    h.t += 5; a.trigger(ALARME, 5.0, None)           # nouvel essai → port 2
    assert not a.simulated
    assert ports[1].ecrits == [b"\x01"]
    a.close()


def test_vrai_port_inexistant_ne_plante_pas(monkeypatch):
    pytest.importorskip("serial")
    monkeypatch.setattr(config, "SIMULATE_PLC", False)
    monkeypatch.setattr(config, "PLC_SERIAL_PORT", "COM_INEXISTANT_99")
    a = AlarmSystem()                                # vrai pyserial
    assert a.simulated
    a.trigger(ALARME, 5.0, None)
    a.close()
