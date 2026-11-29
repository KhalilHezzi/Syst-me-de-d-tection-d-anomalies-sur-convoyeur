# =============================================================
#  report.py — Rapport de session à partir du journal CSV
# =============================================================
"""
Lit logs/detection_log.csv (écrit par alarm.py) et produit :
  - un résumé dans la console + logs/report/report.txt
  - des graphiques dans logs/report/report.png

Lancement :
    python report.py            # toutes les sessions du journal
    python report.py --last     # uniquement la dernière exécution
    python report.py --log autre.csv --out dossier_rapport

Contenu : frames, sessions, alarmes (nombre + durée moyenne), frames par
type d'anomalie, temps de réponse (moyenne / médiane / p95 / p99 / max)
et verdict CDC : conforme si au moins 99 % des frames ont un temps de
réponse < MAX_RESPONSE_MS.
"""

import argparse
import csv
import datetime
import os
import sys

import numpy as np

import config

ANOMALY_TYPES = ["CANETTE_RENVERSEE", "CANETTE_ECRASEE",
                 "ZONE_VIDE", "ESPACEMENT_ANORMAL"]
CDC_SHARE = 0.99            # part des frames devant respecter MAX_RESPONSE_MS
TS_FORMAT = "%Y-%m-%d %H:%M:%S.%f"


# ── Lecture ───────────────────────────────────────────────────
def load_rows(path: str, last_only: bool = False) -> list[dict]:
    """Charge le journal ; une ligne = une frame (types convertis)."""
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        needed = {"timestamp", "session", "frame", "alarm",
                  "anomaly_types", "response_ms"}
        missing = needed - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Colonnes absentes du journal {path} : {sorted(missing)}")
        for r in reader:
            types = r["anomaly_types"]
            rows.append({
                "time":        datetime.datetime.strptime(r["timestamp"], TS_FORMAT),
                "session":     r["session"],
                "frame":       int(r["frame"]),
                "alarm":       r["alarm"] == "True",
                "types":       [] if types in ("", "NONE") else types.split("|"),
                "n_objects":   int(r.get("n_objects") or 0),
                "response_ms": float(r["response_ms"]),
            })
    if last_only and rows:
        last = rows[-1]["session"]
        rows = [r for r in rows if r["session"] == last]
    return rows


# ── Calculs ───────────────────────────────────────────────────
def alarm_periods(rows: list[dict]) -> list[dict]:
    """
    Périodes d'alarme : [{"session", "start_idx", "end_idx", "duration_s"}].
    end_idx = dernière frame en alarme. Une alarme encore active à la fin
    d'une session se termine sur la dernière frame de cette session.
    """
    periods, start = [], None
    for i, r in enumerate(rows):
        new_session = i > 0 and r["session"] != rows[i - 1]["session"]
        if start is not None and (new_session or not r["alarm"]):
            periods.append(_period(rows, start, i - 1))
            start = None
        if r["alarm"] and start is None:
            start = i
    if start is not None:
        periods.append(_period(rows, start, len(rows) - 1))
    return periods


def _period(rows, a, b):
    # Durée = du début de l'alarme à la frame suivant la dernière frame en
    # alarme (si elle existe dans la même session), sinon à la dernière.
    end = b + 1 if b + 1 < len(rows) and rows[b + 1]["session"] == rows[a]["session"] else b
    return {"session": rows[a]["session"], "start_idx": a, "end_idx": b,
            "duration_s": (rows[end]["time"] - rows[a]["time"]).total_seconds()}


def summarize(rows: list[dict], max_ms: float = None) -> dict:
    """Statistiques de la (ou des) session(s)."""
    max_ms = config.MAX_RESPONSE_MS if max_ms is None else max_ms
    if not rows:
        raise ValueError("Journal vide : aucune frame à analyser.")

    rt = np.array([r["response_ms"] for r in rows], dtype=float)
    periods = alarm_periods(rows)
    durations = [p["duration_s"] for p in periods]
    by_type = {t: 0 for t in ANOMALY_TYPES}
    for r in rows:
        for t in set(r["types"]):
            by_type[t] = by_type.get(t, 0) + 1

    share_ok = float(np.mean(rt < max_ms))
    return {
        "frames":            len(rows),
        "sessions":          len({r["session"] for r in rows}),
        "session_ids":       sorted({r["session"] for r in rows}),
        "start":             rows[0]["time"],
        "end":               rows[-1]["time"],
        "alarm_frames":      sum(r["alarm"] for r in rows),
        "anomaly_frames":    sum(bool(r["types"]) for r in rows),
        "alarms":            len(periods),
        "alarm_mean_s":      float(np.mean(durations)) if durations else 0.0,
        "alarm_max_s":       float(np.max(durations)) if durations else 0.0,
        "by_type":           by_type,
        "rt_mean":           float(rt.mean()),
        "rt_median":         float(np.median(rt)),
        "rt_p95":            float(np.percentile(rt, 95)),
        "rt_p99":            float(np.percentile(rt, 99)),
        "rt_max":            float(rt.max()),
        "max_ms":            max_ms,
        "share_ok":          share_ok,
        "cdc_ok":            share_ok >= CDC_SHARE,
        "periods":           periods,
    }


# ── Texte ─────────────────────────────────────────────────────
def format_summary(s: dict, title: str = "toutes les sessions") -> str:
    pct = lambda n: f"{100 * n / s['frames']:5.1f} %"
    lines = [
        "=" * 58,
        f"  DIDAMIND — Rapport de session ({title})",
        "=" * 58,
        f"  Période         : {s['start']:%Y-%m-%d %H:%M:%S} → {s['end']:%Y-%m-%d %H:%M:%S}",
        f"  Sessions        : {s['sessions']}",
        f"  Frames          : {s['frames']}",
        f"  Frames anomalie : {s['anomaly_frames']}  ({pct(s['anomaly_frames'])})",
        f"  Frames alarme   : {s['alarm_frames']}  ({pct(s['alarm_frames'])})",
        "",
        "  ── Alarmes ──",
        f"  Nombre          : {s['alarms']}",
        f"  Durée moyenne   : {s['alarm_mean_s']:.2f} s",
        f"  Durée maximale  : {s['alarm_max_s']:.2f} s",
        "",
        "  ── Frames par type d'anomalie ──",
    ]
    for t, n in s["by_type"].items():
        lines.append(f"  {t:20s}: {n:6d}  ({pct(n)})")
    lines += [
        "",
        "  ── Temps de réponse (détection + analyse) ──",
        f"  Moyenne         : {s['rt_mean']:7.1f} ms",
        f"  Médiane         : {s['rt_median']:7.1f} ms",
        f"  p95             : {s['rt_p95']:7.1f} ms",
        f"  p99             : {s['rt_p99']:7.1f} ms",
        f"  Max             : {s['rt_max']:7.1f} ms",
        "",
        "  ── Verdict CDC ──",
        f"  Frames < {s['max_ms']:.0f} ms : {100 * s['share_ok']:.2f} %  "
        f"(exigé : ≥ {100 * CDC_SHARE:.0f} %)",
        f"  Résultat        : {'✅ CONFORME' if s['cdc_ok'] else '❌ NON CONFORME'}",
        "=" * 58,
    ]
    return "\n".join(lines)


# ── Graphiques ────────────────────────────────────────────────
def make_charts(rows: list[dict], s: dict, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")                      # pas de fenêtre
    import matplotlib.pyplot as plt

    rt = np.array([r["response_ms"] for r in rows])
    x  = np.arange(1, len(rows) + 1)

    fig = plt.figure(figsize=(12, 8))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])

    # 1. Temps de réponse par frame + seuil CDC + périodes d'alarme
    ax = fig.add_subplot(grid[0, :])
    ax.plot(x, rt, lw=0.8, color="#2b6cb0", label="Temps de réponse")
    ax.axhline(s["max_ms"], color="#c53030", ls="--", lw=1.2,
               label=f"Seuil CDC {s['max_ms']:.0f} ms")
    for i, p in enumerate(s["periods"]):
        ax.axvspan(p["start_idx"] + 0.5, p["end_idx"] + 1.5, color="#fc8181",
                   alpha=0.25, lw=0, label="Alarme" if i == 0 else None)
    # Séparateurs de sessions
    for i in range(1, len(rows)):
        if rows[i]["session"] != rows[i - 1]["session"]:
            ax.axvline(i + 0.5, color="grey", lw=0.8, ls=":")
    ax.set_title("Temps de réponse par frame")
    ax.set_xlabel("Frame (ordre du journal)")
    ax.set_ylabel("ms")
    ax.set_xlim(0.5, len(rows) + 0.5)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=8)

    # 2. Histogramme des temps de réponse
    ax = fig.add_subplot(grid[1, 0])
    ax.hist(rt, bins=min(50, max(10, len(rows) // 10)), color="#2b6cb0")
    ax.axvline(s["max_ms"], color="#c53030", ls="--", lw=1.2)
    ax.axvline(s["rt_p99"], color="#dd6b20", ls=":", lw=1.2,
               label=f"p99 = {s['rt_p99']:.0f} ms")
    ax.set_title("Distribution du temps de réponse")
    ax.set_xlabel("ms")
    ax.set_ylabel("Frames")
    ax.legend(fontsize=8)

    # 3. Anomalies par type
    ax = fig.add_subplot(grid[1, 1])
    labels = list(s["by_type"].keys())
    values = [s["by_type"][t] for t in labels]
    bars = ax.barh([l.replace("_", " ").title() for l in labels], values,
                   color="#dd6b20")
    ax.bar_label(bars, padding=3, fontsize=8)
    ax.invert_yaxis()
    ax.set_title("Frames avec anomalie, par type")
    ax.set_xlabel("Frames")

    verdict = "CONFORME" if s["cdc_ok"] else "NON CONFORME"
    fig.suptitle(f"DIDAMIND — {s['frames']} frames, {s['alarms']} alarme(s) — "
                 f"CDC {verdict} ({100 * s['share_ok']:.1f} % < {s['max_ms']:.0f} ms)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ── Point d'entrée ────────────────────────────────────────────
def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(description="DIDAMIND — Rapport de session")
    parser.add_argument("--log", default=config.LOG_FILE, help="Journal CSV à lire")
    parser.add_argument("--out", default=os.path.join("logs", "report"),
                        help="Dossier de sortie (report.txt, report.png)")
    parser.add_argument("--last", action="store_true",
                        help="Uniquement la dernière exécution")
    args = parser.parse_args(argv)

    if not os.path.exists(args.log):
        print(f"[Rapport] Journal introuvable : {args.log}")
        return 1
    rows = load_rows(args.log, last_only=args.last)
    if not rows:
        print(f"[Rapport] Journal vide : {args.log}")
        return 1

    stats = summarize(rows)
    title = f"session {rows[-1]['session']}" if args.last else "toutes les sessions"
    text  = format_summary(stats, title)
    print(text)

    os.makedirs(args.out, exist_ok=True)
    txt_path = os.path.join(args.out, "report.txt")
    png_path = os.path.join(args.out, "report.png")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    make_charts(rows, stats, png_path)
    print(f"[Rapport] Résumé    → {txt_path}")
    print(f"[Rapport] Graphiques → {png_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
