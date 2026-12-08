"""Blocco C: un esempio tipico per ogni cluster, disegnato su una miniatura del campo (report).

Per ogni cluster si prende il momento vero piu' vicino al centro del cluster (medoide; lo sceglie
"python src/tool_model.py demo" e lo salva in results/tool/examples.json come esempio di tipo
"cluster", caricabile anche nello strumento) e lo si disegna con le posizioni vere dei 10 giocatori
e della palla. Sopra ogni campo: numero e descrizione del cluster, quota degli stati, quota in cui
i giocatori tirano, soglia C con 12 secondi (vincolo 5%) e il giocatore con la palla.

Uso (dalla cartella aidm-basket, dopo la demo):
    python src/cluster_gallery.py
Scrive report/fig_clusters_front.png (i 7 cluster nella meta' campo d'attacco, mezzo campo) e
report/fig_clusters_back.png (i 5 nella meta' campo difensiva, campo intero).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Arc, Circle, Rectangle  # noqa: E402

EXAMPLES = Path("results/tool/examples.json")
P3 = Path("results/phase3")
REPORT = Path("report")
K, TAU = 12, 12
LABELS = {   # descrizioni come nel report (E4) e nello strumento
    5: "close to the basket", 7: "inside the arc, packed defence", 6: "pass in the air near the basket",
    11: "wing at the three-point line", 2: "wing at the three-point line (other side)",
    8: "ball-handler setting up the play", 9: "pass in the air around the arc",
    0: "fast transition over half court", 10: "bringing the ball up, team-mates ahead",
    1: "bringing the ball up, everyone back", 3: "deep in the back court, defender close",
    4: "deep in the back court, defence retreated",
}
WOOD, PAINT, LINE = "#e9c897", "#d9a56b", "#4a2f17"
ATT, DEF, BALL = "#1d4ed8", "#b91c1c", "#f97316"


def draw_court(ax, full):
    """Campo in piedi (attacco verso il canestro di sinistra in (5,25; 25)), 50 ft di larghezza."""
    W = 94 if full else 47
    ax.add_patch(Rectangle((0, 0), W, 50, color=WOOD, zorder=0))
    if not full:
        ax.add_patch(Rectangle((47, 0), 4, 50, color="#f3e3c8", zorder=0))
    else:
        ax.add_patch(Rectangle((47, 0), 47, 50, color="#f1dfbf", zorder=0))
    kw = dict(color=LINE, lw=0.6, zorder=1, fill=False)
    for x0, sign in ((0, 1), (94, -1)) if full else ((0, 1),):
        bx = x0 + sign * 5.25
        ax.add_patch(Rectangle((x0 if sign > 0 else x0 - 19, 17), 19, 16, color=PAINT, alpha=0.45, zorder=0, lw=0))
        ax.add_patch(Rectangle((x0 if sign > 0 else x0 - 19, 17), 19, 16, **kw))
        ax.add_patch(Arc((x0 + sign * 19, 25), 12, 12, theta1=-90 if sign > 0 else 90, theta2=90 if sign > 0 else 270, **kw))
        ax.add_patch(Arc((bx, 25), 47.5, 47.5, theta1=-68 if sign > 0 else 112, theta2=68 if sign > 0 else 248, **kw))
        ax.plot([x0, x0 + sign * 14], [3, 3], color=LINE, lw=0.8, zorder=1)
        ax.plot([x0, x0 + sign * 14], [47, 47], color=LINE, lw=0.8, zorder=1)
        ax.plot([x0 + sign * 4] * 2, [22, 28], color="#1f2937", lw=1.4, zorder=2)
        ax.add_patch(Circle((bx, 25), 0.75, color="#ea580c", fill=False, lw=1.0, zorder=2))
    ax.add_patch(Rectangle((0, 0), W, 50, **kw))
    ax.plot([47, 47], [0, 50], color=LINE, lw=0.8, zorder=1)
    ax.add_patch(Arc((47, 25), 12, 12, theta1=90 if not full else 0, theta2=270 if not full else 360, **kw))
    ax.set_xlim(-0.5, (W if full else 51) + 0.5)
    ax.set_ylim(50.5, -0.5)                       # y verso il basso, come nello strumento
    ax.set_aspect("equal")
    ax.axis("off")


def draw_players(ax, ex):
    for d in ex["defenders"]:
        ax.add_patch(Circle((d["x"], d["y"]), 1.6, color=DEF, ec="white", lw=0.5, zorder=3))
    for a in ex["attackers"]:
        ax.add_patch(Circle((a["x"], a["y"]), 1.7, color=ATT, ec="white", lw=0.5, zorder=4))
    h = ex["attackers"][ex.get("handler", 0)]
    b = ex["ball"]
    z = b.get("z") if b.get("z") is not None else 4.0
    if np.hypot(h["x"] - b["x"], h["y"] - b["y"]) < 4 and z < 11:   # chi ha la palla (regola del modello)
        ax.add_patch(Circle((h["x"], h["y"]), 2.7, fill=False, ec="#f59e0b", lw=1.0, ls=(0, (2, 1.2)), zorder=4))
    ax.add_patch(Circle((b["x"], b["y"]), 1.0, color=BALL, ec="#7c2d12", lw=0.4, zorder=5))


SHORT = {2: "wing at the 3-pt line (other side)", 11: "wing at the three-point line",
         0: "fast transition over half court", 10: "ball brought up, team-mates ahead",
         1: "ball brought up, everyone back", 3: "deep in back court, defender close",
         4: "deep in back court, defence back"}   # titoli brevi per le miniature (testo completo in LABELS)


def caption(ax, ex, prof, C):
    """Tre righe sopra il campo, a distanze fisse in punti tipografici (non si sovrappongono)."""
    c = ex["cluster"]
    p = prof.loc[c]
    name = ex["attackers"][0].get("name") or "?"
    lines = [(f"{c} · {SHORT.get(c, LABELS.get(c, ''))}", dict(fontsize=7.4, fontweight="bold", color="0.05")),
             (f"{p['share']:.0%} of states · players shoot {p['shot_taken']:.0%} · $C_{{12}}$ = {C[c]:.2f}",
              dict(fontsize=6.6, color="0.25")),
             (f"real moment: {name}, {ex['shot_clock']:.0f} s left", dict(fontsize=6.6, color="0.25"))]
    for k, (txt, kw) in enumerate(lines):
        ax.annotate(txt, xy=(0, 1), xycoords="axes fraction", xytext=(0, 2 + 9 * (len(lines) - 1 - k)),
                    textcoords="offset points", va="bottom", ha="left", annotation_clip=False, **kw)


def gallery(exs, prof, C, clusters, full, path):
    """Una figura con un campo per cluster: mezzo campo (full=False) o campo intero.
    Disposizione fatta a mano in pollici: larghezza 6,3 (= 16 cm, il testo del report), cosi'
    LaTeX non rimpicciolisce la figura e le scritte restano di 6,5-7,5 punti."""
    from matplotlib.lines import Line2D
    sel = [e for e in exs if e["cluster"] in clusters]
    W, gap, vgap, text_h, legend_h = 6.3, 0.14, 0.10, 0.40, 0.42
    ncol = 2 if full else 3
    nrow = int(np.ceil(len(sel) / ncol))
    pw = (W - (ncol - 1) * gap) / ncol                  # larghezza di un campo
    ch = pw * 51 / (95 if full else 52)                 # altezza del campo (stesso rapporto dei limiti)
    rh = ch + text_h                                    # campo + tre righe di testo
    H = nrow * rh + (nrow - 1) * vgap + legend_h
    fig = plt.figure(figsize=(W, H))
    for k, ex in enumerate(sel):
        r, c = divmod(k, ncol)
        bottom = H - (r + 1) * rh - r * vgap
        ax = fig.add_axes((c * (pw + gap) / W, bottom / H, pw / W, ch / H))
        draw_court(ax, full)
        draw_players(ax, ex)
        caption(ax, ex, prof, C)
    handles = [Line2D([], [], marker="o", ls="", ms=6, mfc=ATT, mec="white", label="attacker"),
               Line2D([], [], marker="o", ls="", ms=6, mfc=DEF, mec="white", label="defender"),
               Line2D([], [], marker="o", ls="", ms=4.5, mfc=BALL, mec="#7c2d12", label="ball"),
               Line2D([], [], marker="o", ls="", ms=8, mfc="none", mec="#f59e0b", label="ball handler")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7,
               title="attacked basket on the left; positions of a real moment of the 2015-16 season",
               title_fontsize=6.8, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Scritto {path} ({len(sel)} cluster, {W * 2.54:.0f} x {H * 2.54:.1f} cm)")


def main():
    exs = [e for e in json.loads(EXAMPLES.read_text(encoding="utf-8")) if e.get("kind") == "cluster"]
    if not exs:
        raise SystemExit("Nessun esempio di tipo 'cluster' in examples.json: rilanciare python src/tool_model.py demo")
    prof = pd.read_csv(P3 / f"clusters_k{K}.csv").set_index("cluster")
    thr = pd.read_csv(P3 / f"thresholds_k{K}_p0.05.csv", index_col="tau")
    C = {c: float(thr.loc[TAU, f"c{c}"]) for c in range(K)}
    # meta' campo d'attacco o difensiva: secondo il profilo del cluster (quota di stati con palla nel campo d'attacco)
    front = [c for c in prof.index if prof.loc[c, "frontcourt"] >= 0.5]
    back = [c for c in prof.index if prof.loc[c, "frontcourt"] < 0.5]
    order = [5, 7, 6, 11, 2, 8, 9, 0, 10, 1, 3, 4]
    exs = sorted(exs, key=lambda e: order.index(e["cluster"]) if e["cluster"] in order else 99)
    print("Cluster nella meta' campo d'attacco:", [c for c in order if c in front], "| difensiva:",
          [c for c in order if c in back])
    REPORT.mkdir(exist_ok=True)
    gallery(exs, prof, C, front, False, REPORT / "fig_clusters_front.png")
    gallery(exs, prof, C, back, True, REPORT / "fig_clusters_back.png")


if __name__ == "__main__":
    main()
