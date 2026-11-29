# =============================================================
#  evaluate.py — Précision du système sur des images réelles
# =============================================================
"""
Mesure la précision de DIDAMIND sur des images RÉELLES annotées (vérité
terrain), avec exactement les réglages de l'application (prétraitement,
seuil de confiance, ROI), puis la compare à l'exigence du CDC
(config.MIN_ACCURACY).

Lancement :
    python evaluate.py --data canettes-didamind-5 --split test   # export Roboflow (YOLOv8)
    python evaluate.py --data mon_dossier                        # images/ + labels/ + data.yaml
    python evaluate.py --data ... --model autre.pt --conf 0.35

Résultats (dossier logs/evaluation/) :
    evaluation.txt   tableau par classe + verdict CDC
    details.csv      une ligne par image
    erreurs/         images avec au moins une erreur
                     (vérité terrain en blanc, détections en couleur)

Règles de calcul :
  - Une détection est JUSTE si elle recouvre un objet réel de la même
    classe avec un IoU >= --iou (0,5 par défaut) ; un objet réel ne valide
    qu'une seule détection.
  - Précision = justes / détections ; rappel = justes / objets réels.
  - Décision par image : l'application signale-t-elle une anomalie
    exactement quand l'image en contient une ?
  - Verdict CDC : précision ET rappel globaux >= MIN_ACCURACY.

Attention : n'évaluer que des images CORRIGÉES à la main et qui n'ont pas
servi à l'entraînement (split « test » de Roboflow). Sur les boîtes
proposées par le modèle avant correction, le score est forcément ~100 %.
"""

import argparse
import collections
import csv
import os
import sys

import cv2

import config
from analyzer import ConveyorAnalyzer
from annotations import IMAGE_EXT, load_class_names, read_labels
from detector import in_roi


# ── Correspondance détections ↔ objets réels ──────────────────
def box_iou(a, b) -> float:
    """Intersection / union de deux boîtes (x1, y1, x2, y2)."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_image(preds, truths, iou_thr=0.5):
    """
    Associe les détections aux objets réels d'une image.

    preds  : [(classe, bbox, confiance)]
    truths : [(classe, bbox)]

    Returns
    -------
    counts     : {classe: {"tp": justes, "fp": fausses, "fn": manquées}}
    confusions : une entrée par erreur, (classe_réelle, classe_détectée) ;
                 classe_détectée None = objet manqué,
                 classe_réelle None   = fausse détection (rien à cet endroit)
    """
    counts = collections.defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    used, wrong = set(), []
    for i in sorted(range(len(preds)), key=lambda i: -preds[i][2]):   # plus sûres d'abord
        cls, box, _ = preds[i]
        best, best_j = iou_thr, None
        for j, (t_cls, t_box) in enumerate(truths):
            if j in used or t_cls != cls:
                continue
            v = box_iou(box, t_box)
            if v >= best:
                best, best_j = v, j
        if best_j is None:
            counts[cls]["fp"] += 1
            wrong.append(i)
        else:
            counts[cls]["tp"] += 1
            used.add(best_j)

    # Objets non validés : pris pour une autre classe, ou manqués
    confusions, taken = [], set()
    for j, (t_cls, t_box) in enumerate(truths):
        if j in used:
            continue
        counts[t_cls]["fn"] += 1
        best, best_i = iou_thr, None
        for i in wrong:
            if i in taken:
                continue
            v = box_iou(preds[i][1], t_box)
            if v >= best:
                best, best_i = v, i
        if best_i is None:
            confusions.append((t_cls, None))
        else:
            taken.add(best_i)
            confusions.append((t_cls, preds[best_i][0]))
    confusions += [(None, preds[i][0]) for i in wrong if i not in taken]
    return counts, confusions


def as_detections(items) -> list[dict]:
    """[(classe, bbox[, confiance])] → détections au format de detector.py."""
    dets = []
    for item in items:
        cls, (x1, y1, x2, y2) = item[0], item[1]
        dets.append({
            "class_id":   cls,
            "class_name": config.CLASS_NAMES.get(cls, str(cls)),
            "confidence": item[2] if len(item) > 2 else 1.0,
            "bbox":       (x1, y1, x2, y2),
            "center":     ((x1 + x2) // 2, (y1 + y2) // 2),
            "width":      x2 - x1,
            "height":     y2 - y1,
        })
    return dets


def anomaly_types(detections: list[dict]) -> set:
    """Types d'anomalie que l'analyseur signalerait pour ces objets."""
    return {a["type"] for a in ConveyorAnalyzer().analyze(detections)["anomalies"]}


# ── Évaluation d'un dossier ───────────────────────────────────
def evaluate_folder(images_dir, labels_dir, names, detect_fn, iou_thr=0.5,
                    errors_dir=None, roi=None) -> dict:
    """
    detect_fn(image) -> détections (format detector.py) : en pratique le
    détecteur de l'application (prepare + detect).
    names : {numéro: nom} du data.yaml du jeu de données.
    """
    counts = collections.defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})
    confusions = collections.Counter()
    rows = []
    for name in sorted(os.listdir(images_dir)):
        if not name.lower().endswith(IMAGE_EXT):
            continue
        img = cv2.imread(os.path.join(images_dir, name))
        if img is None:
            continue
        h, w = img.shape[:2]
        stem = os.path.splitext(name)[0]
        # Comme l'application : objets dont le centre est hors ROI ignorés
        truths = [(c, b) for c, b in read_labels(os.path.join(labels_dir, stem + ".txt"),
                                                  w, h, names)
                  if in_roi(((b[0] + b[2]) // 2, (b[1] + b[3]) // 2), roi)]
        dets  = detect_fn(img)
        preds = [(d["class_id"], d["bbox"], d["confidence"]) for d in dets]

        img_counts, img_conf = match_image(preds, truths, iou_thr)
        for cls, c in img_counts.items():
            for k, v in c.items():
                counts[cls][k] += v
        confusions.update(img_conf)

        t_types = anomaly_types(as_detections(truths))
        p_types = anomaly_types(dets)
        tp = sum(c["tp"] for c in img_counts.values())
        fp = sum(c["fp"] for c in img_counts.values())
        fn = sum(c["fn"] for c in img_counts.values())
        rows.append({
            "image":             name,
            "objets_reels":      len(truths),
            "detections":        len(dets),
            "justes":            tp,
            "fausses":           fp,
            "manquees":          fn,
            "anomalie_reelle":   bool(t_types),
            "anomalie_detectee": bool(p_types),
            "types_reels":       "|".join(sorted(t_types)) or "NONE",
            "types_detectes":    "|".join(sorted(p_types)) or "NONE",
        })
        if errors_dir and (fp or fn):
            draw_errors(img, truths, dets, os.path.join(errors_dir, stem + ".jpg"))
    return {"counts": counts, "confusions": confusions, "rows": rows}


def _ratio(a, b):
    return a / b if b else None


def summarize(res: dict, min_acc: float = None) -> dict:
    """Précision / rappel par classe et globaux, décisions par image, verdict."""
    min_acc = config.MIN_ACCURACY if min_acc is None else min_acc
    per_class = {}
    for cls in sorted(res["counts"]):
        c = res["counts"][cls]
        per_class[cls] = {**c, "n": c["tp"] + c["fn"],
                          "precision": _ratio(c["tp"], c["tp"] + c["fp"]),
                          "recall":    _ratio(c["tp"], c["tp"] + c["fn"])}
    tp = sum(c["tp"] for c in per_class.values())
    fp = sum(c["fp"] for c in per_class.values())
    fn = sum(c["fn"] for c in per_class.values())
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    rows = res["rows"]
    return {
        "images":      len(rows),
        "objects":     tp + fn,
        "per_class":   per_class,
        "tp": tp, "fp": fp, "fn": fn,
        "precision":   precision,
        "recall":      recall,
        "decision_ok": sum(r["anomalie_reelle"] == r["anomalie_detectee"] for r in rows),
        "types_ok":    sum(r["types_reels"] == r["types_detectes"] for r in rows),
        "confusions":  res["confusions"],
        "min_acc":     min_acc,
        "cdc_ok":      (precision is not None and recall is not None
                        and precision >= min_acc and recall >= min_acc),
    }


# ── Texte ─────────────────────────────────────────────────────
def _name(cls):
    return config.CLASS_NAMES.get(cls, f"classe {cls}")


def _pct(v):
    return "    —  " if v is None else f"{100 * v:6.1f} %"


def format_summary(s: dict, source: str = "", model: str = "", settings: str = "") -> str:
    lines = [
        "=" * 70,
        "  DIDAMIND — Évaluation sur images réelles annotées",
        "=" * 70,
        f"  Données   : {source}  ({s['images']} images, {s['objects']} objets réels)",
        f"  Modèle    : {model}",
        f"  Réglages  : {settings}",
        "",
        f"  {'Classe':20s} {'Objets':>6s} {'Justes':>7s} {'Fausses':>8s} "
        f"{'Manquées':>9s} {'Précision':>10s} {'Rappel':>9s}",
    ]
    for cls, c in s["per_class"].items():
        lines.append(f"  {_name(cls):20s} {c['n']:6d} {c['tp']:7d} {c['fp']:8d} "
                     f"{c['fn']:9d} {_pct(c['precision']):>10s} {_pct(c['recall']):>9s}")
    lines += [
        f"  {'GLOBAL':20s} {s['objects']:6d} {s['tp']:7d} {s['fp']:8d} "
        f"{s['fn']:9d} {_pct(s['precision']):>10s} {_pct(s['recall']):>9s}",
        "",
        f"  Décision par image (anomalie oui / non) : {s['decision_ok']} / {s['images']}"
        f"  ({_pct(_ratio(s['decision_ok'], s['images'])).strip()})",
        f"  Types d'anomalie identiques             : {s['types_ok']} / {s['images']}"
        f"  ({_pct(_ratio(s['types_ok'], s['images'])).strip()})",
    ]
    errors = [(k, n) for k, n in s["confusions"].most_common()]
    if errors:
        lines += ["", "  ── Erreurs les plus fréquentes ──"]
        for (real, det), n in errors[:8]:
            if real is None:
                what = f"fausse détection « {_name(det)} »"
            elif det is None:
                what = f"{_name(real)} manquée"
            else:
                what = f"{_name(real)} prise pour {_name(det)}"
            lines.append(f"  {n:4d} × {what}")
    lines += [
        "",
        "  ── Verdict CDC ──",
        f"  Exigence  : précision ET rappel globaux ≥ {100 * s['min_acc']:.0f} %",
        f"  Résultat  : {'✅ CONFORME' if s['cdc_ok'] else '❌ NON CONFORME'}",
        "=" * 70,
    ]
    return "\n".join(lines)


# ── Images d'erreurs ──────────────────────────────────────────
def draw_errors(img, truths, dets, path) -> None:
    """Vérité terrain en blanc (bas de boîte), détections en couleur (haut)."""
    out = img.copy()
    short = lambda cls: _name(cls).replace("canette_", "")
    for cls, (x1, y1, x2, y2) in truths:
        cv2.rectangle(out, (x1, y1), (x2, y2), (255, 255, 255), 1)
        cv2.putText(out, "vrai: " + short(cls), (x1 + 3, y2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        col = config.CLASS_COLORS.get(d["class_id"], (0, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        cv2.putText(out, f"{short(d['class_id'])} {d['confidence']:.2f}", (x1 + 3, y1 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, out)


# ── Point d'entrée ────────────────────────────────────────────
def _find_yaml(*folders):
    for folder in folders:
        path = os.path.join(folder, "data.yaml")
        if os.path.exists(path):
            return path
    return None


def main(argv=None, detect_fn=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(
        description="DIDAMIND — Précision sur images réelles annotées (verdict CDC)")
    parser.add_argument("--data", required=True,
                        help="Dossier du jeu de données (avec data.yaml)")
    parser.add_argument("--split", default=None,
                        help="Partie à évaluer d'un export Roboflow : test, valid ou train")
    parser.add_argument("--model", default=None,
                        help="Modèle .pt (défaut : config.MODEL_PATH)")
    parser.add_argument("--conf", type=float, default=None,
                        help="Seuil de confiance (défaut : config.CONFIDENCE_THRESH)")
    parser.add_argument("--iou", type=float, default=0.5,
                        help="Recouvrement minimal pour une détection juste (défaut 0.5)")
    parser.add_argument("--out", default=os.path.join("logs", "evaluation"),
                        help="Dossier de sortie")
    args = parser.parse_args(argv)

    base = os.path.join(args.data, args.split) if args.split else args.data
    images_dir = os.path.join(base, "images")
    labels_dir = os.path.join(base, "labels")
    if not os.path.isdir(images_dir):
        print(f"[Évaluation] Dossier d'images introuvable : {images_dir}")
        return 1
    yaml_path = _find_yaml(base, args.data)
    if yaml_path is None:
        print(f"[Évaluation] data.yaml introuvable dans {base} (noms des classes)")
        return 1
    names = load_class_names(yaml_path)

    if detect_fn is None:
        # Exactement le traitement de l'application : prepare() puis detect()
        from detector import CanDetector
        model_path = args.model or config.MODEL_PATH
        det = CanDetector(model_path, conf=args.conf)
        detect_fn = lambda img: det.detect(det.prepare(img))[0]
        # …/canettes_v2/weights/best.pt → « canettes_v2 (best.pt) »
        run = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(model_path))))
        model = f"{run} ({os.path.basename(model_path)})"
        stretch = f"étirement {det.imgsz}x{det.imgsz}" if det.stretch else "sans étirement"
        settings = (f"confiance {det.conf:.2f} | IoU {args.iou:.2f} | {stretch} | "
                    f"luminosité cible {det.brightness or 'désactivée'} | "
                    f"ROI {det.roi or 'image entière'}")
    else:
        model, settings = "détecteur fourni", f"IoU {args.iou:.2f}"

    errors_dir = os.path.join(args.out, "erreurs")
    if os.path.isdir(errors_dir):                     # images de l'évaluation précédente
        for f in os.listdir(errors_dir):
            if f.lower().endswith(".jpg"):
                os.remove(os.path.join(errors_dir, f))

    res = evaluate_folder(images_dir, labels_dir, names, detect_fn,
                          iou_thr=args.iou, errors_dir=errors_dir, roi=config.ROI)
    if not res["rows"]:
        print(f"[Évaluation] Aucune image lisible dans {images_dir}")
        return 1
    s = summarize(res)
    if s["objects"] == 0:
        print("[Évaluation] Aucun objet annoté : vérifier le dossier labels/ et data.yaml")
        return 1

    text = format_summary(s, source=base, model=model, settings=settings)
    print(text)

    os.makedirs(args.out, exist_ok=True)
    txt_path = os.path.join(args.out, "evaluation.txt")
    csv_path = os.path.join(args.out, "details.csv")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(res["rows"][0].keys()))
        writer.writeheader()
        writer.writerows(res["rows"])
    n_err = sum(1 for r in res["rows"] if r["fausses"] or r["manquees"])
    print(f"[Évaluation] Résumé   → {txt_path}")
    print(f"[Évaluation] Détails  → {csv_path}")
    print(f"[Évaluation] Erreurs  → {errors_dir}  ({n_err} image(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
