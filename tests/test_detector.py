# Tests de detector.py : correspondance nom de classe → rôle, ROI
# (sans charger de vrai modèle YOLO)
from detector import build_id_map, in_roi, KNOWN_CLASS_IDS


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
