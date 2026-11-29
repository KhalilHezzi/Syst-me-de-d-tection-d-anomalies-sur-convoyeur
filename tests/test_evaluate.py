# Tests de evaluate.py : correspondance détections / vérité terrain,
# précision, rappel et verdict CDC (avec un faux détecteur, sans YOLO)
import os

import cv2
import numpy as np

import evaluate
from annotations import load_class_names, save_sample
from conftest import make_det


# ── Correspondance ────────────────────────────────────────────
def test_iou():
    assert evaluate.box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert evaluate.box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(evaluate.box_iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def test_detection_juste():
    counts, conf = evaluate.match_image([(0, (0, 0, 10, 10), 0.9)], [(0, (1, 0, 11, 10))])
    assert counts[0] == {"tp": 1, "fp": 0, "fn": 0}
    assert conf == []


def test_mauvaise_classe():
    counts, conf = evaluate.match_image([(3, (0, 0, 10, 10), 0.9)], [(1, (0, 0, 10, 10))])
    assert counts[3] == {"tp": 0, "fp": 1, "fn": 0}
    assert counts[1] == {"tp": 0, "fp": 0, "fn": 1}
    assert conf == [(1, 3)]                                # renversée prise pour écrasée


def test_doublon_compte_comme_fausse_detection():
    preds = [(0, (1, 1, 10, 10), 0.6), (0, (0, 0, 10, 10), 0.9)]
    counts, conf = evaluate.match_image(preds, [(0, (0, 0, 10, 10))])
    assert counts[0] == {"tp": 1, "fp": 1, "fn": 0}       # la plus sûre est validée
    assert conf == [(None, 0)]


def test_recouvrement_insuffisant():
    # IoU 1/3 < 0.5 : l'objet est manqué ET la détection est fausse
    counts, conf = evaluate.match_image([(0, (5, 0, 15, 10), 0.9)], [(0, (0, 0, 10, 10))])
    assert counts[0] == {"tp": 0, "fp": 1, "fn": 1}
    assert conf == [(0, None), (None, 0)]


# ── Dossier complet ───────────────────────────────────────────
def _jeu(dossier):
    """2 images annotées, une canette normale (carré blanc) chacune."""
    for x in (100, 300):
        img = np.zeros((480, 640, 3), np.uint8)
        img[100:160, x:x + 50] = 255
        save_sample(img, [make_det(0, x)], folder=str(dossier))
    return str(dossier)


def detecteur_parfait(img):
    ys, xs = np.nonzero(img[:, :, 0] > 128)
    return [make_det(0, int(xs.min()), y1=int(ys.min()),
                     x2=int(xs.max()) + 1, y2=int(ys.max()) + 1)]


def test_evaluation_dossier_precision_rappel_verdict(tmp_path):
    dossier = _jeu(tmp_path / "jeu")
    appels = []

    def faux(img):
        appels.append(1)
        # 1re image : canette trouvée + fausse « écrasée » ; 2e : rien
        return [make_det(0, 100), make_det(3, 500)] if len(appels) == 1 else []

    res = evaluate.evaluate_folder(
        os.path.join(dossier, "images"), os.path.join(dossier, "labels"),
        load_class_names(os.path.join(dossier, "data.yaml")), faux,
        errors_dir=str(tmp_path / "erreurs"))
    s = evaluate.summarize(res, min_acc=0.95)
    assert (s["images"], s["tp"], s["fp"], s["fn"]) == (2, 1, 1, 1)
    assert s["precision"] == 0.5 and s["recall"] == 0.5
    assert s["decision_ok"] == 1                          # 1re image : fausse alarme
    assert not s["cdc_ok"]
    assert len(os.listdir(tmp_path / "erreurs")) == 2
    texte = evaluate.format_summary(s)
    assert "NON CONFORME" in texte and "fausse détection « canette_ecrasee »" in texte


def test_main_conforme_avec_detecteur_parfait(tmp_path):
    dossier = _jeu(tmp_path / "jeu")
    out = str(tmp_path / "eval")
    assert evaluate.main(["--data", dossier, "--out", out], detect_fn=detecteur_parfait) == 0
    with open(os.path.join(out, "evaluation.txt"), encoding="utf-8") as f:
        texte = f.read()
    assert "✅ CONFORME" in texte
    assert os.path.exists(os.path.join(out, "details.csv"))
    erreurs = os.path.join(out, "erreurs")                # aucune image d'erreur
    assert not os.path.isdir(erreurs) or os.listdir(erreurs) == []


def test_main_export_roboflow_avec_split(tmp_path):
    # Export Roboflow : data.yaml à la racine (ordre alphabétique), test/images + test/labels
    racine = tmp_path / "export"
    (racine / "test" / "images").mkdir(parents=True)
    (racine / "test" / "labels").mkdir()
    img = np.zeros((480, 640, 3), np.uint8)
    img[100:160, 200:250] = 255
    cv2.imwrite(str(racine / "test" / "images" / "a.jpg"), img)
    # canette_normale = classe 1 dans l'ordre alphabétique
    (racine / "test" / "labels" / "a.txt").write_text(
        f"1 {225 / 640:.6f} {130 / 480:.6f} {50 / 640:.6f} {60 / 480:.6f}\n", encoding="utf-8")
    (racine / "data.yaml").write_text(
        "names: ['canette_ecrasee', 'canette_normale', 'canette_renversee', 'zone_vide']\n",
        encoding="utf-8")
    out = str(tmp_path / "eval")
    assert evaluate.main(["--data", str(racine), "--split", "test", "--out", out],
                         detect_fn=detecteur_parfait) == 0
    with open(os.path.join(out, "evaluation.txt"), encoding="utf-8") as f:
        assert "✅ CONFORME" in f.read()


def test_main_dossier_absent(tmp_path):
    assert evaluate.main(["--data", str(tmp_path / "rien"), "--out", str(tmp_path / "o")],
                         detect_fn=detecteur_parfait) == 1


def test_main_sans_data_yaml(tmp_path):
    (tmp_path / "jeu" / "images").mkdir(parents=True)
    assert evaluate.main(["--data", str(tmp_path / "jeu"), "--out", str(tmp_path / "o")],
                         detect_fn=detecteur_parfait) == 1
