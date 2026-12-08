"""Figure del report per la politica ottima e il confronto tra politiche (fig_court.png, fig_threshold.png, fig_sweep.png).

Legge solo i risultati gia' scritti da build_mdp.py e solve_mdp.py, quindi si lancia
dopo di loro e ci mette pochi secondi:
    results/phase3/clusters_k{k}.csv              centri e profilo dei cluster
    results/phase3/thresholds_k{k}_p{m}.csv       soglie C con il vincolo
    results/phase3/e3_by_tau_k{k}_p{m}.csv        soglia media e quote di tiro, con il vincolo
    results/phase3/e3_by_tau_k{k}.csv             soglia media senza vincolo
    results/phase3/e4_prop_sweep_k{k}.csv         confronto al variare del vincolo

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/report_figures.py
Opzioni: --k 12, --min-prop 0.05, --tau-court 12. Scrive in report/.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

P3 = Path("results/phase3")
OUT = Path("report")
T = 24
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#c8c8c8"   # stessi colori delle altre figure
CMAP = LinearSegmentedColormap.from_list("blues", ["#d6e6fb", "#257de0", "#0b3576"])

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "0.4", "axes.grid": True, "grid.color": "#eaeaea",
                     "xtick.color": "0.4", "ytick.color": "0.4", "font.size": 10})


def draw_half_court(ax):
    """Meta' campo d'attacco, canestro a (5.25, 25) ft (come in build_mdp.py)."""
    kw = dict(color="0.55", lw=1)
    ax.plot([0, 47, 47, 0, 0], [0, 0, 50, 50, 0], **kw)
    ax.plot([0, 19, 19, 0], [17, 17, 33, 33], **kw)
    th = np.linspace(np.arcsin(-22 / 23.75), np.arcsin(22 / 23.75), 200)
    ax.plot(5.25 + 23.75 * np.cos(th), 25 + 23.75 * np.sin(th), **kw)
    xc = 5.25 + 23.75 * np.cos(np.arcsin(22 / 23.75))
    ax.plot([0, xc], [3, 3], **kw)
    ax.plot([0, xc], [47, 47], **kw)
    ax.add_patch(plt.Circle((5.25, 25), 0.75, fill=False, color="0.3", lw=1.2))
    ax.plot([4, 4], [22, 28], color="0.3", lw=2)
    ax.set_xlim(-1, 48)
    ax.set_ylim(-1, 51)
    ax.set_aspect("equal")
    ax.axis("off")


def fig_court(prof, C, tau, path):
    front = prof[prof["frontcourt"] > 0.5].copy()
    front["C"] = [C[tau, int(c)] for c in front.index]
    front["shot_pct"] = 100 * front["shot_taken"]
    size = 2500 * front["share"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.0))
    panels = [("shot_pct", "(a) Where the clusters are, and how often players shoot",
               "shots taken (% of states)", lambda v: f"{v:.0f}%"),
              ("C", f"(b) Value of waiting with {tau} s left",
               f"threshold $C_{{{tau}}}(c)$ (points)", lambda v: f"{v:.2f}")]
    for ax, (col, title, clab, fmt) in zip(axes, panels):
        draw_half_court(ax)
        sc = ax.scatter(front["ball_x"], front["ball_y"], s=size, c=front[col], cmap=CMAP,
                        edgecolor="white", linewidth=1.5, zorder=3)
        for c, r in front.iterrows():
            # etichetta sotto il cerchio, sopra se subito sotto c'e' un altro cluster
            below = ((front.index != c) & ((front["ball_x"] - r["ball_x"]).abs() < 6)
                     & (r["ball_y"] - front["ball_y"]).between(0, 8)).any()
            ax.annotate(f"{c}\n{fmt(r[col])}", (r["ball_x"], r["ball_y"]),
                        xytext=(0, 14 if below else -24), textcoords="offset points",
                        ha="center", va="bottom" if below else "top", fontsize=9)
        ax.set_title(title, loc="left", fontsize=11)
        cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
        cb.set_label(clab, color="0.4")
        cb.outline.set_visible(False)
    fig.text(0.01, 0.01, f"Ball position of the {len(front)} front-court cluster centres "
             f"(k = {len(prof)}); marker area = share of states. Labels: cluster number and value.",
             fontsize=8, color="0.4")
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_threshold(C, e3c, e3u, path):
    taus = np.arange(1, T + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    for c in range(C.shape[1]):
        ax.plot(taus, C[1:, c], color=GREY, lw=0.9)
    ax.plot(taus, e3u.loc[taus, "soglia"], "--", color=ORANGE, lw=2.2)
    ax.plot(taus, e3c.loc[taus, "soglia"], color=BLUE, lw=2.2)
    ax.annotate("no constraint", (22, e3u.loc[22, "soglia"]), xytext=(0, 10),
                textcoords="offset points", fontsize=10)
    ax.annotate("with propensity\nconstraint", (6, e3c.loc[6, "soglia"]), xytext=(-10, -55),
                textcoords="offset points", fontsize=10,
                arrowprops=dict(arrowstyle="-", color="0.3", lw=0.8))
    ax.annotate("single clusters", (1, C[1].min()), xytext=(-5, 8), textcoords="offset points",
                fontsize=9, color="0.45")
    ax.set_xlabel(r"seconds left on the shot clock $\tau$")
    ax.set_ylabel(r"value of waiting $C_\tau$ (points)")
    ax.set_title(r"(a) Shooting threshold: shoot if $R(s) \geq C_\tau(c)$", loc="left", fontsize=11)
    ax.set_xlim(25, 0)
    ax.set_ylim(min(0.38, C[1:].min() - 0.02), max(1.42, e3u["soglia"].max() + 0.1))
    ax = axes[1]
    ax.plot(taus, 100 * e3c.loc[taus, "tira_ottima"], "-o", color=BLUE, lw=2.2, ms=5,
            label="optimal policy")
    ax.plot(taus, 100 * e3c.loc[taus, "tira_osservata"], "-s", color=ORANGE, lw=2.2, ms=5,
            label="NBA players")
    ax.set_ylim(0, 100)
    ax.set_xlim(25, 0)
    ax.set_xlabel(r"seconds left on the shot clock $\tau$")
    ax.set_ylabel("states where the team shoots (%)")
    ax.set_title("(b) Shooting rate where a realistic shot is available", loc="left", fontsize=11)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_sweep(sw, path):
    x = np.arange(len(sw))
    fig, ax = plt.subplots(figsize=(8.3, 4.6))
    ax.fill_between(x, sw["IC basso"], sw["IC alto"], color=ORANGE, alpha=0.2, lw=0)
    ax.plot(x, sw["ottima - osservata"], "-s", color=ORANGE, lw=2.2, ms=7)
    ax.plot(x, sw["ottima - soglia fissa"], "-o", color=BLUE, lw=2.2, ms=7)
    for xi, (a, b) in enumerate(zip(sw["ottima - osservata"], sw["ottima - soglia fissa"])):
        ax.annotate(f"{a:.3f}", (xi, a), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=9)
        ax.annotate(f"{b:.3f}", (xi, b), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=9)
    ax.text(len(sw) - 0.6, sw["ottima - osservata"].iloc[-3], "optimal − NBA players",
            ha="right", fontsize=10)
    ax.text(len(sw) / 2, 0.05, "optimal − best fixed threshold (value of timing)", ha="center",
            fontsize=10)
    ax.set_xticks(x, [f"{m:.0%}" for m in sw.index])
    ax.set_ylim(0, max(0.26, sw["IC alto"].max() + 0.03))
    ax.set_xlabel("minimum shot propensity for a shot to be allowed")
    ax.set_ylabel("gain (points per chance)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--min-prop", type=float, default=0.05)
    ap.add_argument("--tau-court", type=int, default=12)
    args = ap.parse_args()
    k, m = args.k, args.min_prop
    OUT.mkdir(exist_ok=True)
    C = pd.read_csv(P3 / f"thresholds_k{k}_p{m:g}.csv", index_col=0).to_numpy()
    e3c = pd.read_csv(P3 / f"e3_by_tau_k{k}_p{m:g}.csv", index_col=0)
    e3u = pd.read_csv(P3 / f"e3_by_tau_k{k}.csv", index_col=0)
    prof = pd.read_csv(P3 / f"clusters_k{k}.csv", index_col=0)
    sw = pd.read_csv(P3 / f"e4_prop_sweep_k{k}.csv", index_col=0)
    fig_court(prof, C, args.tau_court, OUT / "fig_court.png")
    fig_threshold(C, e3c, e3u, OUT / "fig_threshold.png")
    fig_sweep(sw, OUT / "fig_sweep.png")
    print(f"Scritti in {OUT}: fig_court.png, fig_threshold.png, fig_sweep.png")


if __name__ == "__main__":
    main()
