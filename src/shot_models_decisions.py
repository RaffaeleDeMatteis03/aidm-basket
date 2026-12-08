"""Modelli del tiro come giudici: il modello che prevede meglio da' anche le decisioni migliori?

Quattro valori del tiro R, tutti calcolati fuori campione per partita (fase 2):
    rf      foresta scelta (20 tiri per foglia, 5 variabili): calibrazione di R migliore
    log     regressione logistica: prevede peggio (log-loss 1,205 contro 1,176)
    rf10_5  foresta con la log-loss migliore (10 tiri per foglia, 5 variabili), ma R meno
            calibrato: sottostima i tiri peggiori
    M0      foresta 20/5 senza le variabili dei giocatori (abilita' al tiro, secondi con la
            palla): prevede un po' peggio (log-loss 1,1786 contro 1,1761)
Con ognuno si risolve Bellman e si ottiene una politica ottima: "tira se R(s) >= C".

Il problema del giudice
-----------------------
Per contare i punti di una politica serve il valore vero dei tiri, che non conosciamo:
abbiamo solo le stime dei modelli. Il modello usato per contare i punti e' il "giudice".
La politica ottima per un R e', per costruzione, la migliore secondo quello stesso R:
giudicare ogni politica con il proprio R, o tutte con un R solo, darebbe ragione al
giudice. Per questo si fa una tabella incrociata (4 x 4):
    riga    = R usato per DECIDERE (la politica)
    colonna = R usato per GIUDICARE (contare i punti)
La diagonale e' l'autovalutazione (ottimista). In ogni colonna si guarda quanto perde
ogni politica rispetto a quella "di casa"; una politica che perde poco sotto tutti i
giudici e' robusta. Si aggiunge come riga di riferimento la politica dei giocatori.

Fuori campione: 5 gruppi di partite (come solve_mdp.py). Le soglie si calcolano sulle 80
partite di addestramento con l'R della riga; le decisioni si applicano alle 20 escluse e
si valutano sulla catena stimata su quelle 20 con l'R della colonna. Intervalli al 95%
con bootstrap sulle partite. Stesso vincolo di propensione del modello principale.

Regioni di tiro (su tutte le partite): quota di stati in cui ogni politica tira, per
secondi rimasti; stati in cui due politiche non sono d'accordo e perche'.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/shot_models_decisions.py > results/blockB/shot_models_decisions.txt
Opzioni: --k 12, --min-prop 0.05, --alpha 20, --n-boot 1000, --models rf,log,rf10_5,M0
(il primo e' il riferimento per i disaccordi).
Scrive in results/blockB: models_cross.csv, models_regions.csv, models_thresholds.csv, models_thresholds.png.
Il giudice dei punti reali (stessa analisi per ogni modello) e' in real_outcomes.py.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from solve_mdp import (N_FOLDS, SEED, T, Cells, absorb_table, apply_min_prop, evaluate, solve,
                       smooth, transition_counts)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

P3 = Path("results/phase3")
OUT = Path("results/blockB")
MODELS = ["rf", "log", "rf10_5", "M0"]          # cambiato da --models
PLOTTED = ["rf", "log", "rf10_5"]                 # politiche disegnate nel grafico
NAMES = {"rf": "forest 20/5 (selected)", "log": "logistic", "rf10_5": "forest 10/5 (best log-loss)"}
SHORT = {"rf": "foresta 20/5", "log": "logistica", "rf10_5": "foresta 10/5",
         "M0": "M0 senza gioc.", "obs": "giocatori"}
COLORS = {"rf": "#1f77b4", "log": "#d55e00", "rf10_5": "#6a3d9a"}   # validati per daltonismo
STYLES = {"rf": "-", "log": "--", "rf10_5": ":"}
BANDS = [-1, 4, 8, 12, 16, 20, 24]
BAND_LABELS = ["0-4", "5-8", "9-12", "13-16", "17-20", "21-24"]


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def load(k, min_prop, prop_model):
    df = pd.read_csv(P3 / f"mdp_states_k{k}.csv")
    miss = [f"R_{m}" for m in MODELS if f"R_{m}" not in df.columns]
    if miss:
        raise SystemExit(f"mancano {miss} in mdp_states_k{k}.csv: rilanciare build_mdp.py")
    base = df["R_rf"].notna()
    for m in MODELS[1:]:
        if not (df[f"R_{m}"].notna() == base).all():
            raise SystemExit(f"R_{m} non e' disponibile negli stessi stati di R_rf")
    if min_prop > 0:
        pr = pd.read_csv(P3 / "propensity.csv", usecols=["chance_id", "t_to_end", f"p_shot_{prop_model}"])
        df = df.merge(pr, on=["chance_id", "t_to_end"], how="left")
        prop = df[f"p_shot_{prop_model}"].fillna(0.0)
        for m in MODELS:                      # stesso insieme di stati ammessi per tutti gli R
            df = apply_min_prop(df, f"R_{m}", prop, min_prop)
    return df


def policy(df, Rcol, C):
    """Politica ottima: tira dove R(s) >= C_tau(c) (R = NaN: non si puo' tirare)."""
    R = df[Rcol].where(df["shot_available"] == 1)
    Cs = C[df["tau"].to_numpy(), df["cluster"].to_numpy()]
    return (R.notna() & (R.fillna(-np.inf) >= Cs)).to_numpy()


def cross_table(df, A, k, alpha, n_boot):
    """Valore per possesso fuori campione di ogni politica (riga) sotto ogni giudice (colonna)."""
    per_chance = {}                           # (decide, giudica) -> lista di Series per azione
    for f, (tr, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(df, groups=df["game_id"]), 1):
        dtr, dte = df.iloc[tr], df.iloc[te]
        Pte = smooth(transition_counts(dte, k), alpha)
        shoots = {"obs": (dte["shot_taken"] == 1).to_numpy()}
        for d in MODELS:
            _, _, _, C_tr, _ = solve(dtr, f"R_{d}", k, A, alpha)
            shoots[d] = policy(dte, f"R_{d}", C_tr)
        for j in MODELS:
            cj = Cells(dte, f"R_{j}")
            for d, sh in shoots.items():
                per_chance.setdefault((d, j), []).append(evaluate(dte, cj, Pte, A, sh))
        print(f"  gruppo {f} fatto", flush=True)
    vals = {key: pd.concat(v) for key, v in per_chance.items()}

    games = df.drop_duplicates("chance_id").set_index("chance_id")["game_id"]
    tab = pd.DataFrame({f"{d}|{j}": v for (d, j), v in vals.items()})
    tab["game_id"] = games.reindex(tab.index).to_numpy()
    by_game_sum = tab.groupby("game_id").sum()
    by_game_n = tab.groupby("game_id").size()
    rng = np.random.default_rng(SEED)
    gids = by_game_sum.index.to_numpy()
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(gids, len(gids), replace=True)
        boot.append(by_game_sum.loc[pick].sum() / by_game_n.loc[pick].sum())
    boot = pd.DataFrame(boot)

    rows = []
    for j in MODELS:
        home = f"{j}|{j}"
        for d in MODELS + ["obs"]:
            col = f"{d}|{j}"
            loss = boot[home] - boot[col]
            rows.append(dict(decide=d, giudica=j, punti=vals[(d, j)].mean(),
                             ic_lo=np.percentile(boot[col], 2.5), ic_hi=np.percentile(boot[col], 97.5),
                             perdita=vals[(j, j)].mean() - vals[(d, j)].mean(),
                             perdita_lo=np.percentile(loss, 2.5), perdita_hi=np.percentile(loss, 97.5)))
    return pd.DataFrame(rows)


def regions(df, A, k, alpha):
    """Politiche su tutte le partite: soglie, quote di tiro, disaccordi."""
    C, shoot = {}, {}
    for m in MODELS:
        _, _, _, C[m], _ = solve(df, f"R_{m}", k, A, alpha)
        shoot[m] = policy(df, f"R_{m}", C[m])
    allowed = df["R_rf"].notna().to_numpy() & (df["shot_available"] == 1).to_numpy()
    band = pd.cut(df["tau"], BANDS, labels=BAND_LABELS)
    x = pd.DataFrame({SHORT[m]: shoot[m] for m in MODELS} | {"giocatori": df["shot_taken"] == 1,
                                                             "fascia": band})[allowed]
    t = x.groupby("fascia", observed=True).mean()
    t.insert(0, "stati", x.groupby("fascia", observed=True).size())
    t.index = t.index.astype(str)
    tot = x.drop(columns="fascia").mean()
    tot["stati"] = len(x)
    t.loc["tutti"] = tot[t.columns]
    t["stati"] = t["stati"].astype(int)
    return C, shoot, allowed, t


def plot(C, n_cell, shares, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    taus = np.arange(1, T + 1)
    w = np.maximum(n_cell[1:], 1e-9)
    ax = axes[0]
    for m in [m for m in PLOTTED if m in C]:
        mean = (C[m][1:] * w).sum(1) / w.sum(1)
        ax.plot(taus, mean, STYLES[m], color=COLORS[m], lw=2, label=NAMES[m])
    ax.set_xlabel("seconds left on the shot clock (tau)")
    ax.set_ylabel("average threshold C (expected points)")
    ax.set_title("(a) Shooting threshold")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    for m in [m for m in PLOTTED if m in shares]:
        ax.plot(taus, shares[m], STYLES[m], color=COLORS[m], lw=2, label=NAMES[m])
    ax.plot(taus, shares["obs"], color="0.45", lw=1.2, label="players")
    ax.set_xlabel("seconds left on the shot clock (tau)")
    ax.set_ylabel("share of states where the policy shoots")
    ax.set_title("(b) Stopping region")
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--min-prop", type=float, default=0.05)
    ap.add_argument("--prop", default="rf")
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--models", default="rf,log,rf10_5,M0")
    args = ap.parse_args()
    global MODELS
    MODELS = [m for m in args.models.split(",") if m]
    k, alpha = args.k, args.alpha
    OUT.mkdir(parents=True, exist_ok=True)

    df = load(k, args.min_prop, args.prop)
    A = absorb_table(json.loads((P3 / "pf_value.json").read_text())["V_pf_by_tau"])

    section("1. Ingressi")
    print(f"Stati di decisione: {len(df):,}  azioni: {df['chance_id'].nunique():,}  "
          f"partite: {df['game_id'].nunique()}  cluster: {k}  alpha: {alpha:g}")
    print(f"Vincolo di propensione ({args.prop}) >= {args.min_prop:g}, uguale per tutti gli R")
    a = df[df["R_rf"].notna() & (df["shot_available"] == 1)]
    print(f"Stati con tiro ammesso: {len(a):,}\n")
    print("Valore del tiro negli stati ammessi:")
    desc = pd.DataFrame({SHORT[m]: a[f"R_{m}"].describe() for m in MODELS}).T
    print(desc[["mean", "std", "min", "25%", "50%", "75%", "max"]].round(3).to_string())
    print("\nCorrelazione tra gli R:")
    print(a[[f"R_{m}" for m in MODELS]].corr().round(3).set_axis(
        [SHORT[m] for m in MODELS], axis=0).set_axis([SHORT[m] for m in MODELS], axis=1).to_string())
    shots = a[a["shot_taken"] == 1]
    print(f"\nSui {len(shots):,} tiri veri, R medio: " + ", ".join(
        f"{SHORT[m]} {shots[f'R_{m}'].mean():.3f}" for m in MODELS))

    # --------------------------------------------------------- regioni
    C, shoot, allowed, t_reg = regions(df, A, k, alpha)
    n_cell = np.zeros((T + 1, k))
    np.add.at(n_cell, (df["tau"].to_numpy(), df["cluster"].to_numpy()), 1)
    w = np.maximum(n_cell, 1e-9)

    section("2. Soglie medie (tutte le partite)")
    th = pd.DataFrame({SHORT[m]: [np.average(C[m][tau], weights=w[tau]) for tau in range(T + 1)]
                       for m in MODELS}).rename_axis("tau")
    print(th.loc[[24, 20, 16, 12, 8, 4, 2, 1]].round(4).to_string())

    section("3. Regioni di tiro: quota di stati ammessi in cui si tira")
    print(t_reg.round(3).to_string())

    section(f"4. Dove le politiche non sono d'accordo con il riferimento ({SHORT[MODELS[0]]})")
    rows = []
    ref = MODELS[0]
    for m in MODELS[1:]:
        s0, s1 = shoot[ref][allowed], shoot[m][allowed]
        aa = df[allowed]
        for lab, mask in [(f"rif. tira, {SHORT[m]} aspetta", s0 & ~s1),
                          (f"rif. aspetta, {SHORT[m]} tira", ~s0 & s1)]:
            sub = aa[mask]
            rows.append({"caso": lab, "quota stati": mask.mean(), "R rif.": sub[f"R_{ref}"].mean(),
                         f"R altro": sub[f"R_{m}"].mean(),
                         "tau medio": sub["tau"].mean(),
                         "tiro vero": sub["shot_taken"].mean()})
        print(f"{SHORT[m]}: decisione diversa nel {(s0 != s1).mean():.1%} degli stati ammessi")
    print()
    print(pd.DataFrame(rows).set_index("caso").round(3).to_string())
    print("\n'R altro' = valore del tiro secondo l'altro modello; 'tiro vero' = quota di questi")
    print("stati in cui il giocatore ha tirato davvero.")

    # --------------------------------------------------------- tabella incrociata
    section("5. Tabella incrociata: decide (riga) x giudica (colonna), fuori campione")
    cross = cross_table(df, A, k, alpha, args.n_boot)
    pts = cross.pivot(index="decide", columns="giudica", values="punti")
    pts = pts.loc[MODELS + ["obs"], MODELS]
    pts.index = [SHORT[d] for d in pts.index]
    pts.columns = [f"giudice: {SHORT[j]}" for j in pts.columns]
    print("Punti per possesso (azioni con almeno uno stato di decisione):\n")
    print(pts.round(4).to_string())
    print("\nPerdita rispetto alla politica 'di casa' del giudice (diagonale meno questa riga),")
    print("con intervallo bootstrap al 95% sulle partite:\n")
    for j in MODELS:
        sub = cross[(cross["giudica"] == j) & (cross["decide"] != j)]
        print(f"giudice {SHORT[j]}:")
        for _, r in sub.iterrows():
            print(f"   {SHORT[r['decide']]:<13s} perde {r['perdita']:+.4f}  "
                  f"[{r['perdita_lo']:+.4f}; {r['perdita_hi']:+.4f}]")
    print("\nLettura: la diagonale e' l'autovalutazione (ottimista). In una colonna, una perdita")
    print("vicina a 0 vuol dire che, se il mondo e' come lo descrive quel giudice, decidere con")
    print("l'altro R costa poco. Le colonne delle foreste sono piu' credibili (prevedono meglio).")

    taus = df["tau"].to_numpy()

    def share_by_tau(x):
        return [x[allowed & (taus == tau)].mean() if (allowed & (taus == tau)).any() else np.nan
                for tau in range(1, T + 1)]

    shares = {m: share_by_tau(shoot[m]) for m in MODELS}
    shares["obs"] = share_by_tau((df["shot_taken"] == 1).to_numpy())
    plot(C, n_cell, shares, OUT / "models_thresholds.png")
    cross.to_csv(OUT / "models_cross.csv", index=False)
    t_reg.to_csv(OUT / "models_regions.csv")
    th.to_csv(OUT / "models_thresholds.csv")
    print(f"\nScritti in {OUT}: models_cross.csv, models_regions.csv, models_thresholds.csv, models_thresholds.png")


if __name__ == "__main__":
    main()
