"""Fase 2, passo 3: valore del tiro R(s) in ogni stato (ogni secondo di ogni azione).

Per ogni stato si chiede: "se il giocatore con la palla tirasse adesso, quanti punti
varrebbe?". Il modello del tiro (shot_model.py) e' addestrato sui tiri veri e applicato
a tutti gli stati.

Fuori campione per partita: gli stati di una partita sono valutati da un modello
addestrato sui tiri delle ALTRE partite (stessi 5 gruppi di shot_model.py). Cosi' negli
stati dei tiri veri il modello non "conosce gia' la risposta".

Tiro disponibile (shot_available) solo se:
  - qualcuno ha la palla in mano (has_ball = 1);
  - il portatore e' nella meta' campo d'attacco (frontcourt = 1);
  - la distanza dal canestro e' entro quelle viste nei tiri di addestramento
    (al massimo il 99,5-esimo percentile): oltre, il modello estrapolerebbe.
Negli altri stati resta solo l'opzione "aspettare".

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/score_states.py
Scrive data/processed/states_scored.csv e stampa un riepilogo da incollare in chat.

Variante per l'esperimento E5 (foresta con altri iperparametri, file a parte):
    python src/score_states.py --forest 20 7
Scrive data/processed/states_scored_rf20_7.csv con le sole chiavi, le probabilita' e R
di quella foresta (colonne con suffisso _rf20_7). I parametri finali in shot_model.py
e il file states_scored.csv non vengono toccati.

Variabili dei giocatori: quelle di PLAYER_BLOCKS in shot_model.py (la scelta finale);
con --players si possono indicare altri blocchi (es. --players none, senza giocatori).
Abilita' al tiro, altezze e iper-ruoli sono quelli del portatore e del difensore piu'
vicino in ogni stato; l'abilita' esclude la partita dello stato.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from shot_model import (CLASSES, DATA, MISS_O, N_FOLDS, add_rebound_features,
                        clean_features, estimate_ft_pct, expected_points, load_shots,
                        load_states, load_v_oreb, make_forest, make_logit, model_features,
                        normalize, parse_blocks)

OUT_FILE = DATA / "states_scored.csv"
DIST_QUANTILE = 0.995


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def prepare_states(states, speed_median):
    """Stesse feature dei tiri, calcolate su tutti gli stati."""
    X = states.copy()
    X["handler_speed"] = X["handler_speed"].fillna(speed_median)
    X["mate_open_none"] = X["mate_open_best"].isna().astype(int)
    X["mate_open_best"] = X["mate_open_best"].fillna(0.0)
    # Valore del tiro ipotetico: piedi a terra, three_zone e' affidabile.
    X["v_hyp"] = np.where(X["three_zone"] == 1, 3, 2)
    return add_rebound_features(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--forest", nargs=2, type=int, metavar=("MIN_SAMPLES_LEAF", "MAX_FEATURES"),
                    help="solo una foresta con questi iperparametri, scritta in un file a parte")
    ap.add_argument("--players", default=None,
                    help="blocchi di variabili dei giocatori (default: PLAYER_BLOCKS)")
    args = ap.parse_args()
    blocks = parse_blocks(args.players)
    feats = model_features(blocks)
    if args.forest:
        msl, mf = args.forest
        tag = f"rf{msl}_{mf}"
        models = [(tag, lambda: make_forest(min_samples_leaf=msl, max_features=mf))]
        out_file = DATA / f"states_scored_{tag}.csv"
    else:
        models = [("rf", make_forest), ("log", lambda: make_logit(feats))]
        out_file = OUT_FILE
    names = [n for n, _ in models]

    report = []
    shots = clean_features(load_shots(), report)
    ft, _, _ = estimate_ft_pct(shots)
    v_oreb = load_v_oreb()
    speed_median = shots["handler_speed"].median()

    states = load_states()
    X = prepare_states(states, speed_median)
    if blocks:
        from player_features import add_player_features
        shots = add_player_features(shots)
        X = add_player_features(X)
    print(f"Variabili ({len(feats)}): {', '.join(feats)}")

    # ---- Tiro disponibile ---------------------------------------------------
    dist_max = shots["dist_basket"].quantile(DIST_QUANTILE)
    c_ball = X["has_ball"] == 1
    c_front = X["frontcourt"] == 1
    c_dist = X["dist_basket"] <= dist_max
    avail = c_ball & c_front & c_dist

    section("1. Tiro disponibile")
    print(f"Distanza massima ammessa (percentile {DIST_QUANTILE:.1%} dei tiri): {dist_max:.1f} ft")
    print(f"Stati totali:                      {len(X):,}")
    print(f"  has_ball = 1:                    {c_ball.mean():.1%}")
    print(f"  frontcourt = 1:                  {c_front.mean():.1%}")
    print(f"  distanza entro il limite:        {c_dist.mean():.1%}")
    print(f"  tiro disponibile (tutte e tre):  {avail.mean():.1%}  ({avail.sum():,} stati)")
    # Istanti in cui si e' scelto di tirare (compresi falli su tiro e i 114 tiri esclusi).
    is_shot_state = (X["t_to_end"] == 0) & (
        X["outcome"].isin(["shot_made", "shot_missed"]) | (X["foul_type"] == "shooting"))
    print(f"\nControllo sui tiri veri ({is_shot_state.sum():,} istanti di tiro):")
    print(f"  has_ball = 1:     {c_ball[is_shot_state].mean():.1%}")
    print(f"  frontcourt = 1:   {c_front[is_shot_state].mean():.1%}")
    print(f"  disponibili:      {avail[is_shot_state].mean():.1%}  "
          "(deve essere vicino al 100%: se no, le regole sono troppo severe)")

    # ---- Previsioni fuori campione per partita -----------------------------
    games = np.array(sorted(X["game_id"].unique()))
    P = {n: np.full((len(X), len(CLASSES)), np.nan) for n in names}
    gkf = GroupKFold(n_splits=N_FOLDS)
    print("\nAddestramento e previsione (5 gruppi di partite)... ", end="", flush=True)
    for k, (_, test_idx) in enumerate(gkf.split(games, groups=games)):
        test_games = set(games[test_idx])
        tr = shots[~shots["game_id"].isin(test_games)]
        te = X["game_id"].isin(test_games).to_numpy()
        for name, make in models:
            m = make()
            m.fit(tr[feats], tr["y"].to_numpy())
            p = np.zeros((te.sum(), len(CLASSES)))
            p[:, m.classes_] = m.predict_proba(X.loc[te, feats])
            P[name][te] = normalize(p)
        print(f"{k + 1}", end=" ", flush=True)
    print("fatto.")

    out = X[["game_id", "chance_id", "t_to_end", "shot_clock_clean", "three_zone", "v_hyp"]].copy()
    out["shot_available"] = avail.astype(int)
    for name in names:
        for i, c in enumerate(CLASSES):
            out[f"p_{c}_{name}"] = P[name][:, i]
        out[f"R_{name}"] = expected_points(P[name], X["v_hyp"].to_numpy(), ft, v_oreb)
        out.loc[~avail, f"R_{name}"] = np.nan
    out["shot_taken"] = is_shot_state.astype(int)
    out.to_csv(out_file, index=False)

    if args.forest:
        a = out[out["shot_available"] == 1]
        section(f"2. Valore del tiro R(s) negli stati con tiro disponibile ({names[0]})")
        print(a[f"R_{names[0]}"].describe().round(3).to_string())
        print(f"\nFile scritto: {out_file}")
        return

    # ---- Riepilogo ------------------------------------------------------------
    a = out[out["shot_available"] == 1]
    section("2. Valore del tiro R(s) negli stati con tiro disponibile (random forest)")
    print(a["R_rf"].describe().round(3).to_string())

    section("3. Per cronometro dei 24: stati in cui si e' tirato vs non tirato")
    bins = [0, 4, 8, 12, 16, 20, 24.01]
    labels = ["0-4", "4-8", "8-12", "12-16", "16-20", "20-24"]
    a = a.assign(clock=pd.cut(a["shot_clock_clean"], bins, labels=labels, right=False))
    t = a.groupby(["clock", "shot_taken"], observed=True)["R_rf"].agg(["count", "mean"]).unstack()
    t.columns = [f"{s}_{'tiro' if k == 1 else 'no_tiro'}" for s, k in t.columns]
    print(t.round(3).to_string())

    section("4. Differenza tra i due modelli (R_rf - R_log) negli stati disponibili")
    print((a["R_rf"] - a["R_log"]).describe().round(3).to_string())

    print(f"\nFile scritto: {OUT_FILE}")


if __name__ == "__main__":
    main()
