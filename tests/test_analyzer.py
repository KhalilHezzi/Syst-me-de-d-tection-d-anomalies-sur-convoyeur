# Tests de analyzer.py : types d'anomalies, espacements, alarme
import pytest

from analyzer import (ConveyorAnalyzer, ANOMALY_REVERSED, ANOMALY_CRUSHED,
                      ANOMALY_EMPTY_ZONE, ANOMALY_SPACING)
from conftest import make_det


def types_of(report):
    return {a["type"] for a in report["anomalies"]}


def test_ligne_normale_sans_anomalie():
    r = ConveyorAnalyzer().analyze([make_det(0, 0), make_det(0, 70), make_det(0, 140)])
    assert r["anomalies"] == []
    assert r["alarm"] is False
    assert [d["px"] for d in r["distances"]] == [20, 20]


@pytest.mark.parametrize("class_id, attendu", [
    (1, ANOMALY_REVERSED),
    (3, ANOMALY_CRUSHED),
    (2, ANOMALY_EMPTY_ZONE),
])
def test_chaque_type_anomalie(class_id, attendu):
    r = ConveyorAnalyzer().analyze([make_det(0, 0), make_det(class_id, 70)])
    assert types_of(r) == {attendu}


def test_ecart_trop_grand():
    r = ConveyorAnalyzer().analyze([make_det(0, 0), make_det(0, 200)])
    assert types_of(r) == {ANOMALY_SPACING}
    assert r["distances"][0]["px"] == 150
    assert r["distances"][0]["too_far"] is True


def test_ecart_egal_au_seuil_accepte():
    r = ConveyorAnalyzer().analyze([make_det(0, 0), make_det(0, 130)])   # écart = 80
    assert ANOMALY_SPACING not in types_of(r)


def test_canette_renversee_ne_cree_pas_de_trou():
    # normale - renversée - normale, serrées : seule la renversée compte
    r = ConveyorAnalyzer().analyze([make_det(0, 0), make_det(1, 70), make_det(0, 140)])
    assert types_of(r) == {ANOMALY_REVERSED}
    assert len(r["distances"]) == 2


def test_zone_vide_exclue_des_ecarts():
    r = ConveyorAnalyzer().analyze([make_det(0, 0), make_det(2, 60), make_det(0, 300)])
    assert len(r["distances"]) == 1                 # zone vide ignorée
    assert types_of(r) == {ANOMALY_EMPTY_ZONE, ANOMALY_SPACING}


def test_ordre_des_detections_indifferent():
    r = ConveyorAnalyzer().analyze([make_det(0, 200), make_det(0, 0)])
    assert r["distances"][0]["px"] == 150


def test_axe_vertical():
    an = ConveyorAnalyzer(axis="y")
    proches = an.analyze([make_det(0, 100, y1=0), make_det(0, 100, y1=80)])  # écart 20
    assert proches["anomalies"] == []
    loin = an.analyze([make_det(0, 100, y1=0), make_det(0, 100, y1=300)])     # écart 240
    assert types_of(loin) == {ANOMALY_SPACING}
    # en vertical, un grand écart horizontal ne compte pas
    cote = an.analyze([make_det(0, 0, y1=0), make_det(0, 400, y1=40)])
    assert cote["anomalies"] == []


def test_axe_invalide():
    with pytest.raises(ValueError):
        ConveyorAnalyzer(axis="z")


# ── Alarme ────────────────────────────────────────────────────
ANORMAL = [make_det(1, 0)]
NORMAL  = [make_det(0, 0)]


def test_alarme_apres_alarm_frames():
    an = ConveyorAnalyzer()
    assert [an.analyze(ANORMAL)["alarm"] for _ in range(3)] == [False, False, True]


def test_un_trou_de_detection_ne_reset_pas_le_declenchement():
    an = ConveyorAnalyzer()
    etats = [an.analyze(f)["alarm"] for f in (ANORMAL, ANORMAL, NORMAL, ANORMAL, ANORMAL)]
    assert etats == [False, False, False, False, True]


def test_compteur_plafonne_et_alarme_levee_apres_alarm_frames():
    an = ConveyorAnalyzer()
    for _ in range(500):                             # très longue anomalie
        r = an.analyze(ANORMAL)
    assert r["alarm"] is True
    assert r["counter"] == 3                         # plafonné à ALARM_FRAMES
    etats = [an.analyze(NORMAL)["alarm"] for _ in range(4)]
    assert etats == [True, True, False, False]       # levée après 3 frames normales


def test_alarme_maintenue_si_anomalie_revient():
    an = ConveyorAnalyzer()
    for _ in range(5):
        an.analyze(ANORMAL)
    an.analyze(NORMAL); an.analyze(NORMAL)
    assert an.analyze(ANORMAL)["alarm"] is True      # la série normale repart à 0
    assert [an.analyze(NORMAL)["alarm"] for _ in range(3)] == [True, True, False]


def test_reset_alarm():
    an = ConveyorAnalyzer()
    for _ in range(5):
        an.analyze(ANORMAL)
    an.reset_alarm()
    assert an.analyze(NORMAL)["alarm"] is False
