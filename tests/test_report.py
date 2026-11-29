# Tests de report.py : lecture du journal, statistiques, fichiers produits
import csv
import datetime

import pytest

import report
from alarm import LOG_COLUMNS


def ecrire_journal(path, sessions):
    """
    sessions : liste de listes de (alarm, types, response_ms),
    une frame toutes les 100 ms.
    """
    t = datetime.datetime(2026, 11, 29, 10, 0, 0)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(LOG_COLUMNS)
        for s, frames in enumerate(sessions):
            sid = f"20261129_10000{s}"
            for i, (alarm, types, rt) in enumerate(frames, start=1):
                w.writerow([t.strftime(report.TS_FORMAT)[:-3], sid, i, alarm,
                            "|".join(types) or "NONE", len(types), 2,
                            f"{rt * 0.8:.1f}", f"{rt:.1f}"])
                t += datetime.timedelta(milliseconds=100)
            t += datetime.timedelta(minutes=5)


N, A = (False, [], 40.0), (True, ["CANETTE_ECRASEE"], 40.0)


@pytest.fixture
def journal(tmp_path):
    path = tmp_path / "log.csv"
    s1 = [N] * 10 + [A] * 5 + [N] * 5 + [(True, ["CANETTE_RENVERSEE", "ZONE_VIDE"], 300.0)] * 2
    s2 = [N] * 3 + [A] * 3 + [N] * 4
    ecrire_journal(path, [s1, s2])
    return str(path)


def test_lecture_et_last(journal):
    assert len(report.load_rows(journal)) == 32
    last = report.load_rows(journal, last_only=True)
    assert len(last) == 10
    assert {r["session"] for r in last} == {"20261129_100001"}


def test_statistiques(journal):
    s = report.summarize(report.load_rows(journal), max_ms=250)
    assert s["frames"] == 32
    assert s["sessions"] == 2
    # 3 alarmes : 5 frames, 2 frames (fin de session 1), 3 frames
    assert s["alarms"] == 3
    durees = sorted(round(p["duration_s"], 2) for p in s["periods"])
    assert durees == [0.1, 0.3, 0.5]
    assert s["alarm_mean_s"] == pytest.approx(0.3)
    assert s["by_type"]["CANETTE_ECRASEE"] == 8
    assert s["by_type"]["CANETTE_RENVERSEE"] == 2
    assert s["by_type"]["ZONE_VIDE"] == 2
    assert s["by_type"]["ESPACEMENT_ANORMAL"] == 0
    assert s["rt_max"] == 300.0
    assert s["rt_median"] == 40.0
    assert s["share_ok"] == pytest.approx(30 / 32)
    assert s["cdc_ok"] is False                      # 93.75 % < 99 %


def test_verdict_conforme(tmp_path):
    path = tmp_path / "ok.csv"
    ecrire_journal(path, [[N] * 199 + [(False, [], 400.0)]])   # 99.5 % sous 250 ms
    s = report.summarize(report.load_rows(str(path)), max_ms=250)
    assert s["cdc_ok"] is True


def test_format_texte(journal):
    s = report.summarize(report.load_rows(journal), max_ms=250)
    texte = report.format_summary(s)
    for mot in ("Frames", "Sessions", "Alarmes", "CANETTE_ECRASEE", "p95", "p99",
                "NON CONFORME"):
        assert mot in texte


def test_main_ecrit_txt_et_png(journal, tmp_path):
    out = tmp_path / "rapport"
    assert report.main(["--log", journal, "--out", str(out), "--last"]) == 0
    assert "session 20261129_100001" in (out / "report.txt").read_text(encoding="utf-8")
    png = (out / "report.png").read_bytes()
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 10_000


def test_journal_absent(tmp_path):
    assert report.main(["--log", str(tmp_path / "rien.csv"), "--out", str(tmp_path)]) == 1


def test_ancien_format_refuse(tmp_path):
    path = tmp_path / "vieux.csv"
    path.write_text("timestamp,alarm,anomaly_types,n_anomalies,inference_ms\n", encoding="utf-8")
    with pytest.raises(ValueError):
        report.load_rows(str(path))
