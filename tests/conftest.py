# Configuration commune des tests pytest
import os
import sys

import pytest

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RACINE not in sys.path:
    sys.path.insert(0, RACINE)

import config  # noqa: E402


@pytest.fixture(autouse=True)
def config_isolee(tmp_path, monkeypatch):
    """Chaque test écrit dans un dossier temporaire, jamais dans logs/."""
    monkeypatch.setattr(config, "LOG_FILE", str(tmp_path / "log.csv"))
    monkeypatch.setattr(config, "ANOMALY_IMG_DIR", str(tmp_path / "anomalies"))
    monkeypatch.setattr(config, "REAL_DATASET_DIR", str(tmp_path / "dataset_reel"))
    monkeypatch.setattr(config, "ROI", None)
    monkeypatch.setattr(config, "ALARM_FRAMES", 3)
    monkeypatch.setattr(config, "MAX_GAP_PX", 80)
    monkeypatch.setattr(config, "CONVEYOR_AXIS", "x")
    monkeypatch.setattr(config, "SIMULATE_PLC", True)
    return tmp_path


def make_det(class_id, x1, y1=100, x2=None, y2=None, conf=0.9):
    """Fabrique une détection au format de detector.py."""
    x2 = x1 + 50 if x2 is None else x2
    y2 = y1 + 60 if y2 is None else y2
    return {
        "class_id": class_id,
        "class_name": config.CLASS_NAMES[class_id],
        "confidence": conf,
        "bbox": (x1, y1, x2, y2),
        "center": ((x1 + x2) // 2, (y1 + y2) // 2),
        "width": x2 - x1,
        "height": y2 - y1,
    }
