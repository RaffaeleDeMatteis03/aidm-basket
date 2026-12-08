"""Giudice dei punti reali: il modello di decisione messo alla prova sui punti REALMENTE segnati.

Perche' serve
-------------
Il confronto tra politiche e quello tra modelli del tiro valutano le politiche con il modello stesso (R per i tiri, catena stimata per
le attese). Qui il giudice e' la realta': per ogni stato di decisione s, Y(s) = punti
segnati dall'azione da s in poi (stesse regole del controllo di coerenza del confronto tra politiche: un
rimbalzo offensivo vale V_oreb, un fallo personale V_pf). Non possiamo far giocare la
politica ottima, ma possiamo guardare cosa e' successo quando i giocatori hanno fatto
(per caso) quello che il modello consigliava, e quando hanno fatto il contrario.

Tutto e' "cross-fitted": per gli stati delle 20 partite di un gruppo, le soglie C
vengono dalle altre 80 partite (5 gruppi, come solve_mdp.py), e R e' gia' fuori
campione per partita (fase 2). Intervalli al 95% con bootstrap sulle partite.

Cosa calcola
------------
1. Tabella 2 x 2 negli stati con tiro ammesso (stesso vincolo di propensione del
   modello): consiglio del modello (tira se R >= C) x scelta del giocatore (ha tirato /
   ha aspettato). In ogni casella: stati, partite, punti reali medi, R e C medi.
2. "A parita' di situazione". Le caselle non sono confrontabili cosi' come sono: il
   modello dice "tira" dove R e' alto, i giocatori tirano dove vedono un'occasione.
   Si dividono gli stati in strati simili e, dentro ogni strato, si confronta chi ha
   tirato con chi ha aspettato:
     effetto(tira)    = punti(tiro) - punti(attesa) negli stati in cui il modello dice tira
     effetto(aspetta) = lo stesso negli stati in cui il modello dice aspetta
     differenza delle differenze (DdD) = effetto(tira) - effetto(aspetta)
   Media pesata sugli strati (peso n_tiro*n_attesa/(n_tiro+n_attesa), cioe' la
   precisione della differenza). DdD > 0: il consiglio del modello riconosce gli stati
   in cui tirare rende di piu' rispetto ad aspettare. Due definizioni di strato:
     A  fascia di secondi (6) x quinto di propensione (5)
        -> mette alla prova tutta la regola "R >= C";
     B  A x decile di R (10)
        -> a parita' anche di R: mette alla prova solo la parte "soglia C" della regola.
   (Il segno dei singoli effetti non basta: dopo un'attesa reale giocano i giocatori,
   non la politica ottima, quindi anche dove il modello dice "aspetta" tirare puo'
   rendere piu' dell'attesa reale. Conta la differenza tra le due righe.)
   Accanto ai punti reali, gli stessi effetti calcolati con i valori PREVISTI dal
   modello per la scelta fatta: R(s) se il giocatore ha tirato, C_oss se ha aspettato.
   Se coincidono, il modello prevede bene anche QUANTO rende tirare invece di aspettare.
3. I quattro modelli del tiro (foresta 20/5, logistica, foresta 10/5, M0) davanti ai
   punti reali: per ognuno la sua politica ottima, la tabella 2 x 2 e la DdD reale e
   prevista (C_oss calcolato con l'R di quel modello).
4. Calibrazione del valore di aspettare. Va calibrato C_oss = valore di aspettare se
   poi si gioca come i giocatori (stessa catena, politica osservata): negli stati in
   cui il giocatore ha aspettato, punti reali contro C_oss previsto, per decili. Accanto
   C_ott (valore di aspettare se poi si gioca in modo ottimo): la differenza
   C_ott - C_oss e' il guadagno che il modello promette.
5. Calibrazione di R sui tiri veri (gia' vista nel modello del tiro, qui con le stesse regole di Y).

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/real_outcomes.py > results/blockB/real_outcomes.txt
Opzioni: --k 12, --min-prop 0.05, --alpha 20, --n-boot 1000.
Scrive in results/blockB: real_2x2.csv, real_did.csv, real_calib_C.csv,
real_calib_R.csv, real_by_model.csv (i quattro modelli del tiro), real_calibration.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from bellman import evaluate_policy
from solve_mdp import (N_FOLDS, SEED, T, Cells, absorb_table, apply_min_prop, realized_value,
                       solve)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

P3 = Path("results/phase3")
OUT = Path("results/blockB")
MODELS = ["rf", "log", "rf10_5", "M0"]
SHORT = {"rf": "foresta 20/5", "log": "logistica", "rf10_5": "foresta 10/5", "M0": "M0 senza gioc."}
BANDS = [-1, 4, 8, 12, 16, 20, 24]
BAND_LABELS = ["0-4", "5-8", "9-12", "13-16", "17-20", "21-24"]
BLUE, ORANGE = "#257de0", "#f47230"


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def policy(df, Rcol, C):
    R = df[Rcol].where(df["shot_available"] == 1)
    Cs = C[df["tau"].to_numpy(), df["cluster"].to_numpy()]
    return (R.notna() & (R.fillna(-np.inf) >= Cs)).to_numpy()


def cross_fit(df, models, k, A, alpha):
    """Per ogni stato: consiglio di ogni modello, C_ott e C_oss (soglie dalle altre partite)."""
    out = pd.DataFrame(index=df.index)
    for m in models:
        out[f"adv_{m}"] = False
    out["C_opt"] = np.nan
    for m in models:
        out[f"C_obs_{m}"] = np.nan
    out["fold"] = 0
    for f, (tr, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(df, groups=df["game_id"]), 1):
        dtr, dte = df.iloc[tr], df.iloc[te]
        tau, cl = dte["tau"].to_numpy(), dte["cluster"].to_numpy()
        for m in models:
            cells, P, _, C, _ = solve(dtr, f"R_{m}", k, A, alpha)
            out.loc[dte.index, f"adv_{m}"] = policy(dte, f"R_{m}", C)
            _, C_obs, _ = evaluate_policy(cells.R_by_cell(),
                                          cells.shoot_by_cell(dtr["shot_taken"] == 1), P, A, T)
            out.loc[dte.index, f"C_obs_{m}"] = C_obs[tau, cl]
            if m == "rf":
                out.loc[dte.index, "C_opt"] = C[tau, cl]
        out.loc[dte.index, "fold"] = f
        print(f"  gruppo {f} fatto", flush=True)
    out["C_obs"] = out["C_obs_rf"]
    return out


# ---------------------------------------------------------------- DdD con bootstrap
def did_tensor(game_idx, n_games, stratum, n_strata, advice, shot, y):
    """Somme e conteggi per (partita, strato, consiglio, scelta)."""
    key = ((np.asarray(game_idx, np.int64) * n_strata + np.asarray(stratum, np.int64)) * 2
           + np.asarray(advice, np.int64)) * 2 + np.asarray(shot, np.int64)
    size = n_games * n_strata * 4
    n = np.bincount(key, minlength=size).reshape(n_games, n_strata, 2, 2).astype(float)
    s = np.bincount(key, weights=y, minlength=size).reshape(n_games, n_strata, 2, 2)
    return n, s


def did_stats(n, s, w_games):
    """effetto(tira), effetto(aspetta), DdD con pesi di partita w_games (bootstrap)."""
    N = np.tensordot(w_games, n, axes=1)            # (strati, consiglio, scelta)
    S = np.tensordot(w_games, s, axes=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = S / N
        diff = mean[:, :, 1] - mean[:, :, 0]           # tiro - attesa
        w = N[:, :, 1] * N[:, :, 0] / (N[:, :, 1] + N[:, :, 0])
    ok = (N[:, :, 1] > 0) & (N[:, :, 0] > 0)
    w = np.where(ok, w, 0.0)
    diff = np.where(ok, diff, 0.0)
    eff = (w * diff).sum(0) / np.maximum(w.sum(0), 1e-12)   # [aspetta, tira]
    return eff[1], eff[0], eff[1] - eff[0], w.sum(0)


def did_with_ci(n, s, n_boot, rng):
    G = n.shape[0]
    point = did_stats(n, s, np.ones(G))
    boots = []
    for _ in range(n_boot):
        wg = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        boots.append(did_stats(n, s, wg)[:3])
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return point, lo, hi, boots


def fmt_ci(v, lo, hi):
    return f"{v:+.3f} [{lo:+.3f}; {hi:+.3f}]"


# ---------------------------------------------------------------- calibrazione
def calib_table(pred, y, game, n_bins, rng, n_boot):
    """Decili della previsione: media prevista, media reale, IC bootstrap della media reale."""
    q = pd.qcut(pred, n_bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"pred": pred, "y": y, "game": game, "bin": q})
    tab = d.groupby("bin").agg(stati=("y", "size"), previsto=("pred", "mean"), reale=("y", "mean"))
    games = d["game"].unique()
    gs = d.groupby(["game", "bin"])["y"].agg(["sum", "count"]).unstack(fill_value=0)
    S, Nn = gs["sum"].to_numpy(), gs["count"].to_numpy()
    tot_s, tot_n = d.groupby("game")["y"].sum(), d.groupby("game")["y"].size()
    tot_p = d.groupby("game")["pred"].sum()
    bins_b, bias_b = [], []
    for _ in range(n_boot):
        wg = np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games))
        bins_b.append((wg @ S) / np.maximum(wg @ Nn, 1))
        bias_b.append((wg @ tot_s.to_numpy() - wg @ tot_p.to_numpy()) / (wg @ tot_n.to_numpy()))
    bins_b = np.array(bins_b)
    tab["IC 2,5%"] = np.percentile(bins_b, 2.5, axis=0)
    tab["IC 97,5%"] = np.percentile(bins_b, 97.5, axis=0)
    bias = d["y"].mean() - d["pred"].mean()
    return tab, bias, np.percentile(bias_b, [2.5, 97.5])


def plot(cal_C, cal_Copt, cal_R, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, title in zip(axes, ["(a) Value of waiting: predicted vs actual points",
                                "(b) Value of the shot: predicted vs actual points"]):
        ax.plot([0, 3], [0, 3], color="0.6", lw=1, ls=":")
        ax.set_title(title, loc="left", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#eaeaea")
    ax = axes[0]
    ax.errorbar(cal_C["previsto"], cal_C["reale"],
                yerr=[cal_C["reale"] - cal_C["IC 2,5%"], cal_C["IC 97,5%"] - cal_C["reale"]],
                fmt="o-", color=BLUE, lw=2, ms=6, capsize=2,
                label=r"$C^{obs}$ (players keep playing)")
    ax.plot(cal_Copt["previsto"], cal_Copt["reale"], "s--", color=ORANGE, lw=2, ms=6,
            label=r"$C^{opt}$ (optimal continuation)")
    lo = min(cal_C["previsto"].min(), cal_Copt["previsto"].min(), cal_C["reale"].min()) - 0.05
    hi = max(cal_C["previsto"].max(), cal_Copt["previsto"].max(), cal_C["reale"].max()) + 0.05
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("predicted value of waiting (points, decile mean)")
    ax.set_ylabel("actual points after waiting")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax = axes[1]
    ax.errorbar(cal_R["previsto"], cal_R["reale"],
                yerr=[cal_R["reale"] - cal_R["IC 2,5%"], cal_R["IC 97,5%"] - cal_R["reale"]],
                fmt="o-", color=BLUE, lw=2, ms=6, capsize=2)
    lo = min(cal_R["previsto"].min(), cal_R["reale"].min()) - 0.05
    hi = max(cal_R["previsto"].max(), cal_R["reale"].max()) + 0.05
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("predicted value of the shot R (points, decile mean)")
    ax.set_ylabel("actual points of the shot")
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
    args = ap.parse_args()
    k, alpha = args.k, args.alpha
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(P3 / f"mdp_states_k{k}.csv")
    models = [m for m in MODELS if f"R_{m}" in df.columns]
    pr = pd.read_csv(P3 / "propensity.csv", usecols=["chance_id", "t_to_end", f"p_shot_{args.prop}"])
    df = df.merge(pr, on=["chance_id", "t_to_end"], how="left")
    prop = df[f"p_shot_{args.prop}"].fillna(0.0)
    df["prop"] = prop
    for m in models:
        df = apply_min_prop(df, f"R_{m}", prop, args.min_prop)
    v_oreb = json.loads(Path("results/phase2/oreb_value.json").read_text())["V_oreb"]
    v_pf = json.loads((P3 / "pf_value.json").read_text())["V_pf_by_tau"]
    A = absorb_table(v_pf)
    real = realized_value(df, v_oreb, v_pf)
    df["Y"] = df["chance_id"].map(real)
    if df["Y"].isna().any():
        raise SystemExit(f"{df['Y'].isna().sum()} stati senza punti reali (chances.csv?)")

    section("1. Ingressi")
    print(f"Stati di decisione: {len(df):,}  azioni: {df['chance_id'].nunique():,}  "
          f"partite: {df['game_id'].nunique()}")
    print(f"Punti reali per azione (V_oreb = {v_oreb:.2f}, V_pf per secondi): {real.mean():.4f}")
    print(f"Y(s) = punti reali dell'azione da s in poi; R e soglie fuori campione per partita.")
    print("Calcolo delle soglie sulle altre partite (5 gruppi)...")
    cf = cross_fit(df, models, k, A, alpha)
    df = pd.concat([df, cf], axis=1)

    allowed = (df["R_rf"].notna() & (df["shot_available"] == 1)).to_numpy()
    a = df[allowed].copy()
    a["shot"] = (a["shot_taken"] == 1).astype(int)
    a["fascia"] = pd.cut(a["tau"], BANDS, labels=BAND_LABELS)
    print(f"Stati con tiro ammesso: {len(a):,} (tiri veri {a['shot'].sum():,})")

    # ------------------------------------------------------------ 2x2
    section("2. Tabella 2 x 2: consiglio del modello (foresta 20/5) x scelta del giocatore")
    a["consiglio"] = np.where(a["adv_rf"], "tira", "aspetta")
    a["scelta"] = np.where(a["shot"] == 1, "ha tirato", "ha aspettato")
    t2 = a.groupby(["consiglio", "scelta"]).agg(
        stati=("Y", "size"), partite=("game_id", "nunique"), punti_reali=("Y", "mean"),
        R=("R_rf", "mean"), C_ott=("C_opt", "mean"), C_oss=("C_obs", "mean"),
        secondi=("tau", "mean"), propensione=("prop", "mean"))
    print(t2.round(3).to_string())
    follow = (a["adv_rf"].astype(int) == a["shot"]).mean()
    print(f"\nIl giocatore fa quello che consiglia il modello nel {follow:.1%} degli stati.")
    print("Attenzione: le caselle differiscono per R, secondi e propensione: non si confrontano")
    print("direttamente (vedi sezione 3).")

    # ------------------------------------------------------------ DdD
    section("3. A parita' di situazione: differenza delle differenze (punti reali)")
    games = a["game_id"].astype("category")
    gidx, G = games.cat.codes.to_numpy().astype(np.int64), len(games.cat.categories)
    pq = pd.qcut(a["prop"].rank(method="first"), 5, labels=False).to_numpy()
    band = a["fascia"].cat.codes.to_numpy().astype(np.int64)
    rbar = a[[f"R_{m}" for m in models]].mean(axis=1)
    rdec = pd.qcut(rbar.rank(method="first"), 10, labels=False).to_numpy()
    strata = {"A": (band * 5 + pq, 6 * 5),
              "B": ((band * 5 + pq) * 10 + rdec, 6 * 5 * 10)}
    y = a["Y"].to_numpy()
    shot = a["shot"].to_numpy()
    yhats = {m: np.where(shot == 1, a[f"R_{m}"].to_numpy(), a[f"C_obs_{m}"].to_numpy())
             for m in models}
    yhat = yhats["rf"]
    rows, boots_A = [], {}
    for sname, (st, ns) in strata.items():
        for m in (models if sname == "A" else ["rf"]):
            adv = a[f"adv_{m}"].to_numpy().astype(int)
            for yname, yy in [("reali", y), ("previsti", yhats[m])]:
                n, s = did_tensor(gidx, G, st, ns, adv, shot, yy)
                (e1, e0, dd, wsum), lo, hi, boots = did_with_ci(n, s, args.n_boot, rng)
                if sname == "A" and yname == "reali":
                    boots_A[m] = boots[:, 2]
                rows.append(dict(strati=sname, modello=m, punti=yname,
                                 eff_tira=e1, eff_tira_lo=lo[0], eff_tira_hi=hi[0],
                                 eff_aspetta=e0, eff_aspetta_lo=lo[1], eff_aspetta_hi=hi[1],
                                 DdD=dd, DdD_lo=lo[2], DdD_hi=hi[2],
                                 peso_tira=wsum[1], peso_aspetta=wsum[0]))
    did = pd.DataFrame(rows)
    for sname, desc in [("A", "strati A: fascia di secondi x quinto di propensione"),
                        ("B", "strati B: A x decile di R (a parita' anche di R)")]:
        sel = (did["strati"] == sname) & (did["modello"] == "rf")
        r = did[sel & (did["punti"] == "reali")].iloc[0]
        p = did[sel & (did["punti"] == "previsti")].iloc[0]
        print(f"\n{desc} -- consiglio della foresta 20/5")
        print(f"   {'':31s}{'punti reali':<26s}previsti dal modello")
        for lab, key in [("dove il modello dice TIRA:", "eff_tira"),
                         ("dove il modello dice ASPETTA:", "eff_aspetta"), ("differenza delle differenze:", "DdD")]:
            print(f"   {lab:<31s}{fmt_ci(r[key], r[key + '_lo'], r[key + '_hi']):<26s}"
                  f"{fmt_ci(p[key], p[key + '_lo'], p[key + '_hi'])}")
    print("\nLettura: le righe sono 'tiro - attesa' tra stati simili. DdD > 0 vuol dire che")
    print("tirare rende piu' (rispetto ad aspettare) proprio dove il modello consiglia di tirare.")
    print("'Previsti': stessi calcoli con R (tiro) e C_oss (attesa) al posto dei punti reali.")

    # dove nasce la differenza tra reali e previsti: scarto medio per casella
    a["previsto"] = yhat
    a["scarto"] = a["Y"] - a["previsto"]
    cells = a.groupby(["consiglio", "scelta"])
    gsum = a.groupby(["game_id", "consiglio", "scelta"])["scarto"].agg(["sum", "count"]).unstack(
        ["consiglio", "scelta"], fill_value=0)
    S, Nn = gsum["sum"].to_numpy(), gsum["count"].to_numpy()
    bb = []
    for _ in range(args.n_boot):
        wg = np.bincount(rng.integers(0, len(S), len(S)), minlength=len(S))
        bb.append((wg @ S) / np.maximum(wg @ Nn, 1))
    bb = np.array(bb)
    t3 = cells.agg(stati=("Y", "size"), previsto=("previsto", "mean"), reale=("Y", "mean"),
                   scarto=("scarto", "mean"))
    ci = pd.DataFrame({"IC 2,5%": np.percentile(bb, 2.5, axis=0),
                       "IC 97,5%": np.percentile(bb, 97.5, axis=0)},
                      index=gsum["sum"].columns)
    t3 = t3.join(ci)
    print("\nScarto punti reali - previsti in ogni casella (previsto = R se ha tirato, C_oss se")
    print("ha aspettato):")
    print(t3.round(3).to_string())
    print("Uno scarto positivo dove il giocatore NON segue il modello indica che i giocatori")
    print("vedono qualcosa che il modello non vede (scelgono bene quando deviano).")

    # ------------------------------------------------------------ i quattro modelli del tiro
    section("4. I quattro modelli del tiro davanti ai punti reali (strati A)")
    print("Per ogni modello: la sua politica ottima (soglie dalle altre partite) da' un consiglio")
    print("in ogni stato; si rifanno la tabella 2 x 2 e il confronto a parita' di situazione.")
    t4 = did[(did["strati"] == "A") & (did["punti"] == "reali")].set_index("modello")
    p4 = did[(did["strati"] == "A") & (did["punti"] == "previsti")].set_index("modello")
    bm_rows = []
    for m in models:
        adv = a[f"adv_{m}"].to_numpy()
        follow = (adv.astype(int) == shot)
        cell = lambda av, sh: y[(adv == av) & (shot == sh)].mean()
        dev_ws = (y - yhats[m])[(~adv) & (shot == 1)].mean()      # dice aspetta, ha tirato
        dev_sw = (y - yhats[m])[adv & (shot == 0)].mean()         # dice tira, ha aspettato
        r, pp = t4.loc[m], p4.loc[m]
        row = {"modello": m, "consiglio tira": adv.mean(), "seguito": follow.mean(),
               "aspetta/aspettato": cell(False, 0), "aspetta/tirato": cell(False, 1),
               "tira/aspettato": cell(True, 0), "tira/tirato": cell(True, 1),
               "eff_tira": r["eff_tira"], "eff_aspetta": r["eff_aspetta"],
               "DdD": r["DdD"], "DdD_lo": r["DdD_lo"], "DdD_hi": r["DdD_hi"],
               "DdD previsto": pp["DdD"], "reale/previsto": r["DdD"] / pp["DdD"],
               "scarto aspetta/tirato": dev_ws, "scarto tira/aspettato": dev_sw}
        if m != "rf":
            dlt = boots_A[m] - boots_A["rf"]
            row.update({"diff da 20/5": r["DdD"] - t4.loc["rf", "DdD"],
                        "diff lo": np.percentile(dlt, 2.5), "diff hi": np.percentile(dlt, 97.5),
                        "consiglio diverso da 20/5": (a["adv_rf"].to_numpy() != adv).mean()})
        bm_rows.append(row)
    bm = pd.DataFrame(bm_rows).set_index("modello")
    bm.index = [SHORT[m] for m in bm.index]
    print("\nQuota di stati: consiglio 'tira' e consiglio seguito dal giocatore; punti reali medi")
    print("nelle quattro caselle (consiglio / scelta del giocatore):")
    print(bm[["consiglio tira", "seguito", "aspetta/aspettato", "aspetta/tirato", "tira/aspettato",
              "tira/tirato"]].round(3).to_string())
    print("\nA parita' di situazione (tiro - attesa) e differenza delle differenze:")
    print(bm[["eff_tira", "eff_aspetta", "DdD", "DdD_lo", "DdD_hi", "DdD previsto",
              "reale/previsto"]].round(3).to_string())
    print("\nScarto reale - previsto dove il giocatore NON segue il consiglio:")
    print(bm[["scarto aspetta/tirato", "scarto tira/aspettato"]].round(3).to_string())
    if len(models) > 1:
        print("\nDifferenza della DdD dalla foresta 20/5 (intervalli appaiati, stesse partite):")
        print(bm.iloc[1:][["consiglio diverso da 20/5", "diff da 20/5", "diff lo", "diff hi"]]
              .round(3).to_string())

    # ------------------------------------------------------------ calibrazione di C
    section("5. Calibrazione del valore di aspettare (stati in cui il giocatore ha aspettato)")
    w = df[(df["shot_taken"] == 0) & df["C_obs"].notna()]
    print(f"Stati: {len(w):,} (tutti gli stati di decisione senza tiro, anche senza tiro ammesso)")
    cal_C, bias_C, ci_C = calib_table(w["C_obs"].to_numpy(), w["Y"].to_numpy(),
                                      w["game_id"].to_numpy(), 10, rng, args.n_boot)
    cal_Co, bias_Co, ci_Co = calib_table(w["C_opt"].to_numpy(), w["Y"].to_numpy(),
                                         w["game_id"].to_numpy(), 10, rng, args.n_boot)
    print("\nC_oss (si continua a giocare come i giocatori), per decili:")
    print(cal_C.round(3).to_string())
    print(f"Punti reali - C_oss in media: {bias_C:+.4f} [{ci_C[0]:+.4f}; {ci_C[1]:+.4f}]")
    print("\nC_ott (si continua in modo ottimo), per decili:")
    print(cal_Co.round(3).to_string())
    print(f"Punti reali - C_ott in media: {bias_Co:+.4f} [{ci_Co[0]:+.4f}; {ci_Co[1]:+.4f}]")
    by_band = (w.assign(fascia=pd.cut(w["tau"], BANDS, labels=BAND_LABELS))
               .groupby("fascia", observed=True)
               .agg(stati=("Y", "size"), C_oss=("C_obs", "mean"), C_ott=("C_opt", "mean"),
                    reale=("Y", "mean")))
    by_band["reale - C_oss"] = by_band["reale"] - by_band["C_oss"]
    print("\nPer fascia di secondi:")
    print(by_band.round(3).to_string())

    # ------------------------------------------------------------ calibrazione di R
    section("6. Calibrazione del valore del tiro sui tiri veri (stesse regole di Y)")
    sh = df[df["shot_taken"] == 1]
    cal_R, bias_R, ci_R = calib_table(sh["R_rf"].to_numpy(), sh["Y"].to_numpy(),
                                      sh["game_id"].to_numpy(), 10, rng, args.n_boot)
    print(cal_R.round(3).to_string())
    print(f"Punti reali - R in media: {bias_R:+.4f} [{ci_R[0]:+.4f}; {ci_R[1]:+.4f}]")

    plot(cal_C, cal_Co, cal_R, OUT / "real_calibration.png")
    t2.join(t3[["previsto", "scarto", "IC 2,5%", "IC 97,5%"]]).to_csv(OUT / "real_2x2.csv")
    did.to_csv(OUT / "real_did.csv", index=False)
    pd.concat({"C_oss": cal_C, "C_ott": cal_Co}).to_csv(OUT / "real_calib_C.csv")
    cal_R.to_csv(OUT / "real_calib_R.csv")
    bm.to_csv(OUT / "real_by_model.csv")
    print(f"\nScritti in {OUT}: real_2x2.csv, real_did.csv, real_calib_C.csv, "
          "real_calib_R.csv, real_by_model.csv, real_calibration.png")


if __name__ == "__main__":
    main()
