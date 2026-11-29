# Tests de annotations.py : jeu de données réel au format YOLO
# (écriture par la touche d de main.py, lecture par evaluate.py)
import os

import numpy as np

import config
from annotations import (CLASS_ORDER, count_samples, load_class_names,
                         read_labels, save_sample, yolo_lines)
from conftest import make_det


def _label_de(image_path):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(os.path.dirname(os.path.dirname(image_path)), "labels", stem + ".txt")


def test_ordre_des_classes_stable():
    assert CLASS_ORDER == ["canette_normale", "canette_renversee",
                           "zone_vide", "canette_ecrasee"]


def test_lignes_yolo_normalisees():
    d = make_det(3, 100, y1=120, x2=300, y2=360)          # écrasée
    assert yolo_lines([d], 640, 480) == ["3 0.312500 0.500000 0.312500 0.500000"]


def test_boite_au_bord_rognee_boite_hors_image_ignoree():
    au_bord = make_det(0, -20, y1=-10, x2=40, y2=50)
    hors_image = make_det(0, 700, y1=10, x2=760, y2=50)
    assert yolo_lines([au_bord, hors_image], 640, 480) == \
        ["0 0.031250 0.052083 0.062500 0.104167"]


def test_sauvegarde_image_boites_et_data_yaml():
    path, n = save_sample(np.zeros((480, 640, 3), np.uint8),
                          [make_det(0, 100), make_det(1, 300)])
    assert n == 2 and os.path.exists(path)
    dossier = config.REAL_DATASET_DIR                    # dossier temporaire (conftest)
    assert path.startswith(dossier)
    with open(_label_de(path), encoding="utf-8") as f:
        assert [l.split()[0] for l in f.read().splitlines()] == ["0", "1"]
    assert load_class_names(os.path.join(dossier, "data.yaml")) == dict(enumerate(CLASS_ORDER))
    assert count_samples() == 1


def test_deux_images_dans_la_meme_milliseconde():
    img = np.zeros((48, 64, 3), np.uint8)
    p1, _ = save_sample(img, [])
    p2, _ = save_sample(img, [])
    assert p1 != p2 and count_samples() == 2


def test_image_sans_objet_fichier_vide():
    path, n = save_sample(np.zeros((48, 64, 3), np.uint8), [])
    assert n == 0
    with open(_label_de(path), encoding="utf-8") as f:
        assert f.read() == ""


def test_aller_retour_ecriture_lecture():
    path, _ = save_sample(np.zeros((480, 640, 3), np.uint8),
                          [make_det(3, 100, y1=120, x2=300, y2=360)])
    names = load_class_names(os.path.join(config.REAL_DATASET_DIR, "data.yaml"))
    assert read_labels(_label_de(path), 640, 480, names) == [(3, (100, 120, 300, 360))]


def test_lecture_export_roboflow_ordre_alphabetique(tmp_path):
    names = {0: "canette_ecrasee", 1: "canette_normale",
             2: "canette_renversee", 3: "zone_vide"}
    lbl = tmp_path / "a.txt"
    lbl.write_text("0 0.5 0.5 0.25 0.5\n1 0.25 0.25 0.1 0.1\n", encoding="utf-8")
    boites = read_labels(str(lbl), 640, 480, names)
    assert [c for c, _ in boites] == [3, 0]               # écrasée, normale
    assert boites[0][1] == (240, 120, 400, 360)


def test_polygone_converti_en_boite(tmp_path):
    lbl = tmp_path / "p.txt"
    lbl.write_text("1 0.1 0.2 0.3 0.2 0.3 0.6 0.1 0.6\n", encoding="utf-8")
    assert read_labels(str(lbl), 100, 100, {1: "canette_normale"}) == [(0, (10, 20, 30, 60))]


def test_fichier_absent_aucun_objet(tmp_path):
    assert read_labels(str(tmp_path / "absent.txt"), 640, 480, {}) == []
