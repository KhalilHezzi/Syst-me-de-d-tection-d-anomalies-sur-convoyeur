# Tests de detector.py : correspondance nom de classe → rôle, ROI,
# prétraitement (luminosité, étirement carré)
# (sans charger de vrai modèle YOLO : un faux modèle est fourni)
import numpy as np

import config
from detector import (build_id_map, in_roi, normalize_brightness,
                      CanDetector, KNOWN_CLASS_IDS)


def test_ordre_roboflow_v4_remappe_par_nom():
    # Ordre du data.yaml v4 : ecrasee=0, normale=1, renversee=2, vide=3
    names = {0: "canette_ecrasee", 1: "canette_normale",
             2: "canette_renversee", 3: "zone_vide"}
    id_map, labels, unknown = build_id_map(names)
    assert id_map == {0: 3, 1: 0, 2: 1, 3: 2}
    assert labels[0] == "canette_ecrasee"
    assert unknown == []


def test_ancien_modele_3_classes_liste():
    id_map, _, unknown = build_id_map(["canette_normale", "canette_renversee", "zone_vide"])
    assert id_map == {0: 0, 1: 1, 2: 2}
    assert unknown == []


def test_nom_inconnu_garde_son_numero():
    id_map, labels, unknown = build_id_map({0: "person", 5: "canette_ecrasee"})
    assert id_map == {0: 0, 5: 3}
    assert labels[0] == "canette_normale"            # libellé de config.CLASS_NAMES
    assert unknown == ["person"]


def test_modele_sans_noms():
    assert build_id_map(None) == ({}, {}, [])


def test_tous_les_roles_connus():
    assert sorted(KNOWN_CLASS_IDS.values()) == [0, 1, 2, 3]


def test_roi():
    roi = (100, 50, 300, 200)
    assert in_roi((150, 100), roi)
    assert in_roi((100, 50), roi)                    # bord inclus
    assert not in_roi((99, 100), roi)
    assert not in_roi((150, 201), roi)
    assert in_roi((5000, -3), None)                  # pas de ROI = tout accepté


# ── Luminosité ────────────────────────────────────────────────
def test_image_sombre_eclaircie_vers_la_cible():
    sombre = np.full((48, 64, 3), 20, np.uint8)
    out = normalize_brightness(sombre, 110)
    assert out.shape == sombre.shape and out.dtype == np.uint8
    assert 105 <= out.mean() <= 115


def test_image_deja_claire_inchangee():
    claire = np.full((48, 64, 3), 150, np.uint8)
    assert normalize_brightness(claire, 110) is claire


def test_correction_desactivee():
    sombre = np.full((48, 64, 3), 20, np.uint8)
    assert normalize_brightness(sombre, None) is sombre


def test_image_noire_sans_erreur():
    noire = np.zeros((48, 64, 3), np.uint8)
    assert normalize_brightness(noire, 110).max() == 0


def test_reflets_pas_brules():
    img = np.full((10, 10, 3), 10, np.uint8)
    img[9:] = 255                                    # reflet blanc
    out = normalize_brightness(img, 110)
    assert out[0, 0, 0] > 10                         # zones sombres éclaircies
    assert out[9, 9, 0] == 255                       # le blanc reste blanc


# ── Étirement carré (même géométrie qu'à l'entraînement) ──────
class FausseBoite:
    def __init__(self, xyxy, cls=0, conf=0.9):
        self.xyxy = np.array([xyxy], dtype=float)
        self.cls  = np.array([cls])
        self.conf = np.array([conf])


class FauxResultat:
    def __init__(self, boites):
        self.boxes = boites


class FauxModele:
    """Renvoie des boîtes fixes et retient l'image reçue."""
    names = {0: "canette_normale", 1: "canette_ecrasee"}

    def __init__(self, boites):
        self.boites = boites
        self.forme_recue = None
        self.options = None

    def __call__(self, image, **options):
        self.forme_recue = image.shape
        self.options = options
        return [FauxResultat(self.boites)]


def _detecteur(boites, stretch):
    modele = FauxModele(boites)
    det = CanDetector(model=modele, stretch=stretch, warmup=False, axis="x")
    return det, modele


def test_etirement_carre_puis_retour_aux_coordonnees_frame():
    # Boîte vue par le modèle dans l'image étirée 640x640
    det, modele = _detecteur([FausseBoite((100, 160, 300, 480))], stretch=True)
    detections, _ = det.detect(np.zeros((480, 640, 3), np.uint8))
    assert modele.forme_recue == (640, 640, 3)
    assert modele.options["imgsz"] == 640
    d = detections[0]
    assert d["bbox"] == (100, 120, 300, 360)         # y × 480/640
    assert d["center"] == (200, 240)
    assert d["class_id"] == 0


def test_sans_etirement_image_et_boites_inchangees():
    det, modele = _detecteur([FausseBoite((100, 160, 300, 400))], stretch=False)
    detections, _ = det.detect(np.zeros((480, 640, 3), np.uint8))
    assert modele.forme_recue == (480, 640, 3)
    assert detections[0]["bbox"] == (100, 160, 300, 400)


def test_roi_appliquee_en_coordonnees_frame():
    # Centre (200, 320) dans l'image étirée = (200, 240) dans la frame
    boites = [FausseBoite((100, 160, 300, 480)),
              FausseBoite((400, 0, 500, 100), cls=1)]
    det, _ = _detecteur(boites, stretch=True)
    det.roi = (0, 200, 640, 280)
    detections, _ = det.detect(np.zeros((480, 640, 3), np.uint8))
    assert [d["center"] for d in detections] == [(200, 240)]


def test_prepare_utilise_la_cible_de_config(monkeypatch):
    monkeypatch.setattr(config, "TARGET_BRIGHTNESS", 110)
    det, _ = _detecteur([], stretch=True)
    assert det.prepare(np.full((48, 64, 3), 20, np.uint8)).mean() > 100
