"""Fase 3, passo 2: modello di decisione. Bellman all'indietro, politica ottima e
confronto tra politiche con validazione incrociata per partite.

Ingressi (scritti da build_mdp.py e pf_value.py):
    results/phase3/mdp_states_k{k}.csv   stati di decisione con tau, cluster, R e transizioni
    results/phase3/pf_value.json         valore del fallo personale per ogni tau
    data/processed/chances.csv           esiti reali delle azioni (controllo di coerenza)

Il modello
----------
Celle (tau, c): secondi rimasti x cluster. Da ogni cella, aspettando un secondo si arriva
in un cluster a tau-1 oppure in uno stato assorbente:
    palla persa (TO) = 0 punti;  fallo personale (PF) = V_pf(tau-1) (da pf_value.py).
Probabilita' di transizione P_tau(. | c) = frequenze osservate, "ammorbidite": le celle con
pochi dati vengono avvicinate alla stessa riga calcolata sui secondi vicini (tau-1..tau+1),
e quella a sua volta alla riga del cluster su tutti i secondi:
    P = (conteggi + alpha * P_vicini) / (n + alpha)
Bellman (bellman.py) da' la soglia C_tau(c): nello stato s si tira se R(s) >= C_tau(c).

Politiche confrontate
--------------------------
    ottima          tira se R(s) >= C_tau(c)
    osservata       tira dove i giocatori hanno tirato davvero
    miope           tira se R(s) >= valore medio dei tiri presi davvero (soglia fissa)
    soglia fissa    la soglia costante che rende di piu' (scelta sulle partite di addestramento)
Valore per possesso = media, sulle azioni, del valore del loro primo stato.
Validazione incrociata: 5 gruppi di partite (come nella fase 2). Le soglie si calcolano
sulle 80 partite di addestramento e si valutano sulle 20 escluse, con le transizioni
stimate su quelle 20. Intervalli al 95% con bootstrap sulle partite.

Vincolo di propensione (shot_propensity.py): con --min-prop m la politica ottima (e le
soglie fisse) possono tirare solo negli stati con propensione al tiro >= m, cioe' dove
situazioni simili finiscono davvero con un tiro abbastanza spesso. Negli istanti dei tiri
veri il tiro resta sempre ammesso. Con --prop-sweep si rifa' il confronto per vari minimi.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/solve_mdp.py --k 12 > results/phase3/solve_k12.txt
    python src/solve_mdp.py --k 12 --prop-sweep > results/phase3/solve_k12_sweep.txt
Opzioni: --R rf|log|M0|rf10_5 (valore del tiro), --alpha 20, --n-boot 2000,
         --min-prop 0.05 (vincolo), --prop rf|log (modello di propensione).
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from bellman import backward_induction, evaluate_policy, state_values

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path("results/phase3")
DATA = Path("data/processed")
T = 24
N_FOLDS = 5
SEED = 0
TO, PF = 0, 1                     # posizione degli assorbenti dopo i k cluster
H_GRID = np.round(np.arange(0.80, 1.62, 0.02), 2)   # soglie costanti provate


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


# ---------------------------------------------------------------------------
# Ingressi del modello da un insieme di partite
# ---------------------------------------------------------------------------
def absorb_table(v_pf_by_tau):
    """Valori degli assorbenti per ogni tau di partenza: il fallo avviene durante il
    secondo da tau a tau-1, quindi vale V_pf(tau-1)."""
    A = np.zeros((T + 1, 2))
    for tau in range(1, T + 1):
        A[tau, PF] = v_pf_by_tau[tau - 1]
    return A


def transition_counts(df, k):
    """Conteggi N[tau, c, destinazione]: k cluster, poi TO e PF."""
    w = df[df["next_kind"] != "none"]
    dest = np.where(w["next_kind"] == "cluster", w["next_cluster"],
                    np.where(w["next_kind"] == "TO", k + TO, k + PF)).astype(int)
    N = np.zeros((T + 1, k, k + 2))
    np.add.at(N, (w["tau"].to_numpy(), w["cluster"].to_numpy(), dest), 1)
    return N


def smooth(N, alpha):
    """Righe ammorbidite: cella -> secondi vicini (tau-1..tau+1) -> cluster su tutti i tau."""
    k = N.shape[1]
    tot_c = N[1:].sum(axis=0)                                   # (k, k+2)
    overall = tot_c.sum(axis=0) / max(tot_c.sum(), 1)
    P_all = np.where(tot_c.sum(1, keepdims=True) > 0,
                     (tot_c + alpha * overall) / (tot_c.sum(1, keepdims=True) + alpha), overall)
    P = np.zeros_like(N)
    for tau in range(1, T + 1):
        lo, hi = max(1, tau - 1), min(T, tau + 1)
        Nw = N[lo:hi + 1].sum(axis=0)
        P_win = (Nw + alpha * P_all) / (Nw.sum(1, keepdims=True) + alpha)
        P[tau] = (N[tau] + alpha * P_win) / (N[tau].sum(1, keepdims=True) + alpha)
    return P


class Cells:
    """Stati raggruppati per cella (tau, c), sempre nello stesso ordine."""

    def __init__(self, df, Rcol):
        self.df = df
        self.idx = {key: g.index.to_numpy() for key, g in df.groupby(["tau", "cluster"])}
        self.R = df[Rcol].where(df["shot_available"] == 1)

    def R_by_cell(self):
        return {key: self.R.loc[ix].to_numpy() for key, ix in self.idx.items()}

    def shoot_by_cell(self, shoot):
        s = pd.Series(np.asarray(shoot, bool), index=self.df.index)
        return {key: s.loc[ix].to_numpy() for key, ix in self.idx.items()}


def possession_values(df, R, C, A, shoot=None):
    """Valore di ogni azione: valore del suo primo stato di decisione."""
    first = df.loc[df.groupby("chance_id")["t_to_end"].idxmax()]
    Rf = R.loc[first.index].to_numpy()
    sh = None if shoot is None else pd.Series(shoot, index=df.index).loc[first.index].to_numpy()
    v = state_values(Rf, first["tau"], first["cluster"], C, sh)
    return pd.Series(v, index=first["chance_id"].to_numpy())


def solve(df, Rcol, k, A, alpha):
    cells = Cells(df, Rcol)
    P = smooth(transition_counts(df, k), alpha)
    V, C, share = backward_induction(cells.R_by_cell(), P, A, T)
    return cells, P, V, C, share


def evaluate(df, cells, P, A, shoot):
    """Valore per possesso di una politica (array vero/falso sugli stati di df)."""
    V, C, share = evaluate_policy(cells.R_by_cell(), cells.shoot_by_cell(shoot), P, A, T)
    return possession_values(df, cells.R, C, A, shoot)


def policies(df, R, C_opt, h_myopic, h_best):
    avail = R.notna().to_numpy()
    Rv = R.fillna(-np.inf).to_numpy()
    Cs = C_opt[df["tau"].to_numpy(), df["cluster"].to_numpy()]
    return {"ottima": avail & (Rv >= Cs),
            "osservata": (df["shot_taken"] == 1).to_numpy(),
            "miope": avail & (Rv >= h_myopic),
            "soglia fissa": avail & (Rv >= h_best)}


def best_constant(df, cells, P, A):
    """Soglia costante con il valore per possesso piu' alto (sulle partite date)."""
    R = cells.R
    vals = [evaluate(df, cells, P, A, (R >= h).to_numpy()).mean() for h in H_GRID]
    return float(H_GRID[int(np.argmax(vals))])


def run_e4(df, Rcol, k, A, alpha, n_cell, n_boot, cells, P, C, verbose=False):
    """Confronto tra politiche: valore per possesso delle quattro politiche, fuori campione, con bootstrap."""
    R = cells.R
    shots = df[(df["shot_taken"] == 1) & R.notna()]
    h_full = float(shots[Rcol].mean())
    h_best_full = best_constant(df, cells, P, A)
    insample = {name: evaluate(df, cells, P, A, sh).mean()
                for name, sh in policies(df, R, C, h_full, h_best_full).items()}
    per_chance, fold_info = {}, []
    for f, (tr, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(df, groups=df["game_id"]), 1):
        dtr, dte = df.iloc[tr], df.iloc[te]
        ctr, Ptr, Vtr, Ctr, _ = solve(dtr, Rcol, k, A, alpha)
        h_my = float(dtr.loc[(dtr["shot_taken"] == 1) & ctr.R.notna(), Rcol].mean())
        h_b = best_constant(dtr, ctr, Ptr, A)
        cte = Cells(dte, Rcol)
        Pte = smooth(transition_counts(dte, k), alpha)
        for name, sh in policies(dte, cte.R, Ctr, h_my, h_b).items():
            per_chance.setdefault(name, []).append(evaluate(dte, cte, Pte, A, sh))
        fold_info.append(dict(fold=f, partite=dte["game_id"].nunique(), soglia_miope=h_my,
                              soglia_fissa=h_b, soglia_media_ottima=np.average(
                                  Ctr[1:], weights=np.maximum(n_cell[1:], 1e-9))))
        if verbose:
            print(f"  gruppo {f} fatto", flush=True)

    vals = {n: pd.concat(v) for n, v in per_chance.items()}
    games = df.drop_duplicates("chance_id").set_index("chance_id")["game_id"]
    tab = pd.DataFrame(vals)
    tab["game_id"] = games.reindex(tab.index).to_numpy()
    by_game = tab.groupby("game_id").agg(["sum", "count"])
    rng = np.random.default_rng(SEED)
    gids = by_game.index.to_numpy()
    boot = {n: [] for n in vals}
    diff = {n: [] for n in vals if n != "ottima"}
    for _ in range(n_boot):
        s = by_game.loc[rng.choice(gids, len(gids), replace=True)].sum()
        m = {n: s[(n, "sum")] / s[(n, "count")] for n in vals}
        for n in vals:
            boot[n].append(m[n])
        for n in diff:
            diff[n].append(m["ottima"] - m[n])
    res = pd.DataFrame({
        "fuori campione": {n: v.mean() for n, v in vals.items()},
        "IC 2,5%": {n: np.percentile(b, 2.5) for n, b in boot.items()},
        "IC 97,5%": {n: np.percentile(b, 97.5) for n, b in boot.items()},
        "stesse partite": insample})
    res["ottima meno questa"] = {n: np.mean(diff[n]) for n in diff}
    res["IC diff 2,5%"] = {n: np.percentile(diff[n], 2.5) for n in diff}
    res["IC diff 97,5%"] = {n: np.percentile(diff[n], 97.5) for n in diff}
    return res, fold_info, h_full, h_best_full


def apply_min_prop(df, Rcol, prop, m):
    """R solo dove la propensione al tiro e' >= m (o dove si e' tirato davvero)."""
    keep = (prop >= m) | (df["shot_taken"] == 1)
    out = df.copy()
    out[Rcol] = df[Rcol].where(keep)
    return out


def sweep(df, Rcol, k, A, alpha, n_cell, prop, tag, mins=(0.0, 0.01, 0.02, 0.05, 0.10, 0.20)):
    section("7. Vincolo di propensione: confronto al variare del minimo")
    print("min = propensione minima per poter tirare (i tiri veri restano sempre ammessi)\n")
    rows = []
    for m in mins:
        d = apply_min_prop(df, Rcol, prop, m)
        cells, P, V, C, share = solve(d, Rcol, k, A, alpha)
        res, _, h_my, h_b = run_e4(d, Rcol, k, A, alpha, n_cell, 500, cells, P, C)
        avail = cells.R.notna()
        opt = avail & (cells.R >= C[d["tau"], d["cluster"]])
        rows.append({"min": m,
                     "stati con tiro ammesso": avail.mean(),
                     "l'ottima tira (quota stati)": opt.mean(),
                     "soglia media tau=12": np.average(C[12], weights=np.maximum(n_cell[12], 1e-9)),
                     "ottima": res.loc["ottima", "fuori campione"],
                     "osservata": res.loc["osservata", "fuori campione"],
                     "ottima - osservata": res.loc["osservata", "ottima meno questa"],
                     "IC basso": res.loc["osservata", "IC diff 2,5%"],
                     "IC alto": res.loc["osservata", "IC diff 97,5%"],
                     "ottima - soglia fissa": res.loc["soglia fissa", "ottima meno questa"],
                     "ottima - miope": res.loc["miope", "ottima meno questa"]})
        print(f"  min = {m:.2f} fatto", flush=True)
    t = pd.DataFrame(rows).set_index("min")
    print()
    print(t.round(4).T.to_string())
    t.to_csv(OUT / f"e4_prop_sweep_{tag}.csv")


# ---------------------------------------------------------------------------
# Esiti reali (controllo di coerenza)
# ---------------------------------------------------------------------------
def realized_value(df, v_oreb, v_pf):
    """Punti reali dell'azione, contati con le stesse regole del modello."""
    ch = pd.read_csv(DATA / "chances.csv", usecols=["chance_id", "outcome", "foul_type",
                                                    "points", "oreb"])
    ch = ch[ch["chance_id"].isin(df["chance_id"].unique())].copy()
    end_tau = df.groupby("chance_id")["tau"].min()
    r = ch["points"].astype(float).to_numpy()
    r = np.where((ch["outcome"] == "shot_missed") & (ch["oreb"] == 1), v_oreb, r)
    pf = (ch["outcome"] == "foul") & (ch["foul_type"] == "personal")
    tau_pf = ch["chance_id"].map(end_tau).fillna(0).astype(int).clip(0, T)
    r = np.where(pf, np.asarray(v_pf)[tau_pf], r)
    return pd.Series(r, index=ch["chance_id"].to_numpy())


# ---------------------------------------------------------------------------
# Grafici
# ---------------------------------------------------------------------------
def plot_thresholds(C, weights, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    taus = np.arange(1, T + 1)
    for c in range(C.shape[1]):
        ax.plot(taus, C[1:, c], color="0.75", lw=0.8)
    w = weights[1:]
    mean = (C[1:] * w).sum(1) / np.maximum(w.sum(1), 1)
    ax.plot(taus, mean, color="C0", lw=2.2, label="average over situations")
    ax.set_xlabel("seconds left on the shot clock (tau)")
    ax.set_ylabel("value of waiting C (expected points)")
    ax.set_title("Shooting threshold: shoot if R(s) >= C")
    ax.invert_xaxis()
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--R", default="rf", help="rf (principale), log, M0, rf10_5")
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--min-prop", type=float, default=0.0,
                    help="propensione minima perche' si possa tirare (0 = nessun vincolo)")
    ap.add_argument("--prop", default="rf", help="modello di propensione: rf o log")
    ap.add_argument("--prop-sweep", action="store_true",
                    help="rifa' il confronto per vari minimi di propensione")
    args = ap.parse_args()
    k, Rcol, alpha = args.k, f"R_{args.R}", args.alpha
    tag = (f"k{k}" + ("" if args.R == "rf" else f"_{args.R}") + ("" if alpha == 20 else f"_a{alpha:g}")
           + ("" if args.min_prop == 0 else f"_p{args.min_prop:g}"))

    df = pd.read_csv(OUT / f"mdp_states_k{k}.csv")
    prop = None
    if args.min_prop > 0 or args.prop_sweep:
        pr = pd.read_csv(OUT / "propensity.csv")
        df = df.merge(pr[["chance_id", "t_to_end", f"p_shot_{args.prop}"]],
                      on=["chance_id", "t_to_end"], how="left")
        prop = df[f"p_shot_{args.prop}"].fillna(0.0)
    df_orig = df
    if args.min_prop > 0:
        df = apply_min_prop(df, Rcol, prop, args.min_prop)
    pf = json.loads((OUT / "pf_value.json").read_text())
    v_pf = pf["V_pf_by_tau"]
    v_oreb = json.loads(Path("results/phase2/oreb_value.json").read_text())["V_oreb"]
    A = absorb_table(v_pf)

    section("1. Ingressi")
    print(f"Stati di decisione: {len(df):,}  azioni: {df['chance_id'].nunique():,}  "
          f"partite: {df['game_id'].nunique()}  cluster: {k}  valore del tiro: {Rcol}")
    print(f"Ammorbidimento alpha = {alpha:g}; fallo personale da {min(v_pf):.3f} a {max(v_pf):.3f}")
    if args.min_prop > 0:
        print(f"Vincolo: si puo' tirare solo con propensione ({args.prop}) >= {args.min_prop:g} "
              f"o dove si e' tirato davvero")

    # ---------------- politica ottima su tutte le partite ----------------
    cells, P, V, C, share = solve(df, Rcol, k, A, alpha)
    R = cells.R
    n_cell = np.zeros((T + 1, k))
    for (tau, c), ix in cells.idx.items():
        n_cell[tau, c] = len(ix)

    section("2. Politica ottima - Soglia di tiro C_tau (media pesata sulle situazioni)")
    avail = R.notna()
    d = df.assign(R=R, C=C[df["tau"], df["cluster"]], avail=avail)
    d["opt_shoot"] = d["avail"] & (d["R"] >= d["C"])
    rows = []
    for tau in range(0, T + 1):
        x = d[d["tau"] == tau]
        xa = x[x["avail"]]
        rows.append(dict(tau=tau, stati=len(x),
                         soglia=np.average(C[tau], weights=np.maximum(n_cell[tau], 1e-9)),
                         R_medio=xa["R"].mean(),
                         tiro_disp=x["avail"].mean(),
                         tira_ottima=xa["opt_shoot"].mean(),
                         tira_osservata=xa["shot_taken"].mean()))
    t3 = pd.DataFrame(rows).set_index("tau")
    print("soglia = C medio; R_medio = valore medio del tiro dove e' disponibile;")
    print("tira_ottima / tira_osservata = quota degli stati con tiro disponibile in cui si tira\n")
    print(t3.round(3).to_string())

    mono = (np.diff(C[1:], axis=0) < -1e-9).sum()
    print(f"\nMonotonia: coppie (tau, cluster) in cui la soglia scende aggiungendo un secondo: "
          f"{mono} su {(T - 1) * k}")

    section("3. Politica ottima - Soglia per cluster a vari secondi rimasti")
    prof_path = OUT / f"clusters_k{k}.csv"
    tc = pd.DataFrame({f"tau={t}": C[t] for t in [24, 18, 12, 8, 4, 2, 1]})
    if prof_path.exists():
        prof = pd.read_csv(prof_path, index_col=0)
        tc = tc.join(prof[["ball_x", "ball_y", "dist_basket", "def_dist1", "frontcourt",
                           "R_rf_mean"]].round(1))
    print(tc.round(3).to_string())

    section("4. Politica ottima - Dove la politica ottima e i giocatori non sono d'accordo")
    xa = d[d["avail"]]
    band = pd.cut(xa["tau"], [-1, 4, 8, 12, 16, 20, 24], labels=["0-4", "5-8", "9-12", "13-16",
                                                                 "17-20", "21-24"])
    flags = pd.DataFrame({
        "stati": 1,
        "d'accordo": (xa["opt_shoot"] == (xa["shot_taken"] == 1)).astype(float),
        "tirano, ottima aspetta": ((xa["shot_taken"] == 1) & ~xa["opt_shoot"]).astype(float),
        "aspettano, ottima tira": ((xa["shot_taken"] == 0) & xa["opt_shoot"]).astype(float)},
        index=xa.index)
    agree = flags.groupby(band, observed=True).agg(
        {"stati": "sum", "d'accordo": "mean", "tirano, ottima aspetta": "mean",
         "aspettano, ottima tira": "mean"})
    print(agree.round(3).to_string())

    # coerenza: politica osservata valutata sulla catena vs punti reali
    section("5. Controllo di coerenza: politica osservata contro punti reali")
    obs = (df["shot_taken"] == 1).to_numpy()
    v_obs = evaluate(df, cells, P, A, obs)
    real = realized_value(df, v_oreb, v_pf)
    common = v_obs.index.intersection(real.index)
    print(f"Azioni con almeno uno stato di decisione: {len(v_obs):,}")
    print(f"Valore per possesso, politica osservata sulla catena stimata: {v_obs.mean():.4f}")
    print(f"Punti reali per azione (stesse regole: V_oreb, V_pf):        {real.loc[common].mean():.4f}")
    print("I due numeri devono essere vicini: se non lo sono, le transizioni non descrivono i dati.")

    # ---------------- confronto tra politiche, validazione incrociata ----
    section("6. Confronto tra politiche (validazione incrociata per partite)")
    res, fold_info, h_full, h_best_full = run_e4(df, Rcol, k, A, alpha, n_cell, args.n_boot,
                                                 cells, P, C, verbose=True)
    print("\nSoglie scelte in ogni gruppo (stabilita'):")
    print(pd.DataFrame(fold_info).set_index("fold").round(3).to_string())
    print("\nPunti attesi per possesso (azioni con almeno uno stato di decisione):")
    print(res.round(4).to_string())
    print(f"\nSoglia miope (tutte le partite) {h_full:.3f}; soglia fissa migliore {h_best_full:.2f}")
    print("'stesse partite' = soglie calcolate e valutate sugli stessi dati: e' ottimista,")
    print("la colonna da usare e' 'fuori campione'.")

    if args.prop_sweep:
        sweep(df_orig, Rcol, k, A, alpha, n_cell, prop, tag)

    # ---------------- salvataggi ---------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(C, columns=[f"c{c}" for c in range(k)]).rename_axis("tau").to_csv(
        OUT / f"thresholds_{tag}.csv")
    t3.to_csv(OUT / f"e3_by_tau_{tag}.csv")
    res.to_csv(OUT / f"e4_policies_{tag}.csv")
    plot_thresholds(C, n_cell, OUT / f"e3_thresholds_{tag}.png")
    np.save(OUT / f"P_{tag}.npy", P)
    print(f"\nScritti in {OUT}: thresholds_{tag}.csv, e3_by_tau_{tag}.csv, "
          f"e4_policies_{tag}.csv, e3_thresholds_{tag}.png, P_{tag}.npy")


if __name__ == "__main__":
    main()
