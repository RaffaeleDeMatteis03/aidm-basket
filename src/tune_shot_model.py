"""Fase 2: ottimizzazione degli iperparametri del modello del tiro.

Per ogni combinazione di iperparametri si fa la stessa validazione di shot_model.py
(5 gruppi di partite) e si misurano log-loss e Brier fuori campione. Si sceglie la
combinazione con la log-loss piu' bassa.

Griglie:
  random forest
    min_samples_leaf : tiri minimi per foglia (foglie piccole = alberi profondi)
    max_features     : variabili tra cui scegliere a ogni domanda (11 = tutte)
  regressione logistica
    C       : forza della penalizzazione (piccolo = modello piu' "prudente")
    n_knots : nodi delle spline su distanza, difensore e angolo (piu' nodi = curve piu' libere)

Per la foresta si usano 300 alberi invece di 400 per risparmiare tempo: oltre qualche
centinaio di alberi le metriche non cambiano.

Variabili: quelle di shot_model.model_features(), cioe' le 15 di base piu' i blocchi dei
giocatori di PLAYER_BLOCKS (o quelli indicati con --players). Con piu' di 20 variabili la
griglia di max_features comprende anche 15 e 20.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/tune_shot_model.py
Puo' richiedere 20-40 minuti. Scrive results/phase2/tuning_*.csv e
stampa un riepilogo da incollare in chat.
"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss

from shot_model import (CLASSES, OUT, clean_features, estimate_ft_pct, expected_points,
                        load_shots, load_v_oreb, make_forest, make_logit, model_features,
                        oof_predict, parse_blocks)

FOREST_GRID = {"min_samples_leaf": [5, 10, 20, 40, 80, 160],
               "max_features": [2, 3, 5, 7, 11]}
LOGIT_GRID = {"C": [0.01, 0.1, 1.0, 10.0],
              "n_knots": [3, 5, 8, 12]}
CALIB_FOREST_GRID = {"min_samples_leaf": [10, 20, 40, 80], "max_features": [3, 5, 7]}
CALIB_LOGIT_GRID = {"C": [0.1, 1.0], "n_knots": [5, 12]}
TUNE_TREES = 300
V = FT = V_OREB = None   # valore dei tiri, FT% e V_oreb, impostati in main()


def scores(P, y):
    """log-loss, Brier e calibrazione dei punti attesi R per decili.

    err_punti_medio: scarto medio |previsto - osservato| tra i 10 decili di R
    err_punti_max:   scarto massimo tra i decili
    """
    Y = np.eye(len(CLASSES))[y]
    r_hat, r_obs = expected_points(P, V, FT, V_OREB), expected_points(Y, V, FT, V_OREB)
    bins = pd.qcut(r_hat, 10, labels=False, duplicates="drop")
    t = pd.DataFrame({"b": bins, "p": r_hat, "o": r_obs}).groupby("b").mean()
    gap = (t["p"] - t["o"]).abs()
    return {"log_loss": log_loss(y, P, labels=range(len(CLASSES))),
            "brier": np.mean(np.sum((P - Y) ** 2, axis=1)),
            "err_punti_medio": gap.mean(), "err_punti_max": gap.max(),
            "decile_basso": f"{t['p'].iloc[0]:.3f}/{t['o'].iloc[0]:.3f}",
            "decile_alto": f"{t['p'].iloc[-1]:.3f}/{t['o'].iloc[-1]:.3f}"}


def tree_shape(X, y, msl, mf):
    """Profondita' e foglie medie degli alberi addestrati su tutti i tiri."""
    m = make_forest(min_samples_leaf=msl, max_features=mf, n_estimators=50)
    m.fit(X, y)
    depth = np.mean([t.get_depth() for t in m.estimators_])
    leaves = np.mean([t.get_n_leaves() for t in m.estimators_])
    return depth, leaves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="griglia ridotta (solo per prova)")
    ap.add_argument("--calib", action="store_true",
                    help="griglia ridotta attorno ai migliori, con la calibrazione dei punti")
    ap.add_argument("--players", default=None,
                    help="blocchi di variabili dei giocatori (default: PLAYER_BLOCKS)")
    args = ap.parse_args()
    blocks = parse_blocks(args.players)
    feats = model_features(blocks)
    fg, lg = dict(FOREST_GRID), LOGIT_GRID
    if len(feats) > 20 and not args.calib:
        fg["max_features"] = fg["max_features"] + [15, 20]
    if args.calib:
        fg, lg = CALIB_FOREST_GRID, CALIB_LOGIT_GRID
    if args.quick:
        fg = {"min_samples_leaf": [20, 40], "max_features": [3, 5]}
        lg = {"C": [0.1, 1.0], "n_knots": [5]}
    OUT.mkdir(parents=True, exist_ok=True)

    global V, FT, V_OREB
    df = clean_features(load_shots(), [])
    if blocks:
        from player_features import add_player_features
        df = add_player_features(df)
    X, y, g = df[feats], df["y"].to_numpy(), df["game_id"]
    V = df["v"].to_numpy()
    FT = estimate_ft_pct(df)[0]
    V_OREB = load_v_oreb()
    print(f"Tiri: {len(df):,}   partite: {g.nunique()}")
    print(f"Variabili ({len(feats)}): {', '.join(feats)}")

    # ---- Random forest --------------------------------------------------------
    rows = []
    n = len(fg["min_samples_leaf"]) * len(fg["max_features"])
    print(f"\nRandom forest: {n} combinazioni")
    for msl in fg["min_samples_leaf"]:
        for mf in fg["max_features"]:
            t0 = time.time()
            P = oof_predict(lambda: make_forest(min_samples_leaf=msl, max_features=mf,
                                                n_estimators=TUNE_TREES), X, y, g)
            depth, leaves = tree_shape(X, y, msl, mf)
            r = {"min_samples_leaf": msl, "max_features": mf, **scores(P, y),
                 "profondita_media": depth, "foglie_medie": leaves}
            rows.append(r)
            print(f"  foglia>={msl:>3}  variabili={mf:>2}  log_loss={r['log_loss']:.4f}  "
                  f"brier={r['brier']:.4f}  err_punti={r['err_punti_medio']:.3f}/{r['err_punti_max']:.3f}  "
                  f"profondita={depth:.1f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
    rf = pd.DataFrame(rows).sort_values("log_loss")
    tag = ("_calib" if args.calib else "") + ("_pl-" + "-".join(blocks) if blocks else "")
    rf.to_csv(OUT / f"tuning_rf{tag}.csv", index=False)

    # ---- Regressione logistica ----------------------------------------------
    rows = []
    print(f"\nRegressione logistica: {len(lg['C']) * len(lg['n_knots'])} combinazioni")
    for C in lg["C"]:
        for k in lg["n_knots"]:
            P = oof_predict(lambda: make_logit(feats, C=C, n_knots=k), X, y, g)
            r = {"C": C, "n_knots": k, **scores(P, y)}
            rows.append(r)
            print(f"  C={C:<5}  nodi={k:>2}  log_loss={r['log_loss']:.4f}  "
                  f"brier={r['brier']:.4f}  err_punti={r['err_punti_medio']:.3f}/{r['err_punti_max']:.3f}",
                  flush=True)
    lr = pd.DataFrame(rows).sort_values("log_loss")
    lr.to_csv(OUT / f"tuning_logit{tag}.csv", index=False)

    # ---- Riepilogo ------------------------------------------------------------
    print("\n" + "=" * 60)
    print("RANDOM FOREST: log-loss per combinazione (righe: tiri per foglia, colonne: variabili)")
    print("=" * 60)
    print(rf.pivot(index="min_samples_leaf", columns="max_features",
                   values="log_loss").round(4).to_string())
    print("\nRANDOM FOREST: errore medio di calibrazione dei punti tra i decili")
    print(rf.pivot(index="min_samples_leaf", columns="max_features",
                   values="err_punti_medio").round(3).to_string())
    print("\nTutte, ordinate per log-loss (decili: previsto/osservato):")
    print(rf.drop(columns=["foglie_medie"]).round(4).to_string(index=False))

    print("\n" + "=" * 60)
    print("REGRESSIONE LOGISTICA: log-loss (righe: C, colonne: nodi)")
    print("=" * 60)
    print(lr.pivot(index="C", columns="n_knots", values="log_loss").round(4).to_string())
    print("\nTutte, ordinate per log-loss (decili: previsto/osservato):")
    print(lr.round(4).to_string(index=False))
    print(f"\nFile scritti in {OUT}/")


if __name__ == "__main__":
    main()
