"""Controllo dei falli al tiro: le variabili misurate al fischio gonfiano R?

Il sospetto
-----------
Nel dataset (build_dataset.py) l'istante finale di un TIRO (segnato, sbagliato o con canestro
e fallo, "and-one") e' il rilascio; quello di un FALLO AL TIRO SENZA CANESTRO e' l'ultimo
istante prima del fischio in cui l'attacco controlla la palla, cioe' il momento del contatto.
Al contatto il difensore e' per forza addosso: la distanza del difensore (def_dist1) e la
velocita' del portatore (handler_speed) dei falli potrebbero essere misurate "piu' vicine" di
quanto fossero al rilascio. Il modello del tiro imparerebbe allora "difensore addosso =
fallo" anche per come misuriamo, e negli stati con un difensore vicino darebbe troppa
probabilita' di fallo (che vale circa 1,5 punti) e un R troppo alto.

Tre parti
---------
1. La misura. Per ogni tiro vero: le variabili all'istante finale (t = 0) e un secondo prima
   (t = 1, stessa azione). Il confronto chiave e' tra i falli SENZA canestro (misurati al
   fischio) e quelli CON canestro (and-one, misurati al rilascio): entrambi sono falli
   nell'atto di tirare. Se un secondo prima si somigliano e all'istante finale no, la
   differenza la crea la misura. Differenza delle variazioni con intervallo bootstrap sulle
   partite.
2. Quanto pesa il fallo in R. Punti dovuti ai falli = p(and-one) x liberi + p(fallo) x
   valore x liberi. Negli stati con tiro ammesso: tiri veri, stati in cui l'ottima tira e i
   giocatori no, stati in cui l'ottima tira e i giocatori pure, stati in cui l'ottima aspetta.
   Se il fallo pesa molto di piu' dove l'ottima tira e i giocatori no, li' R e' sospetto.
3. Una correzione di prova. Per i falli senza canestro, le variabili sospette
   (def_dist1, def_dist2, n_def_closer_to_basket, handler_speed) sono ricostruite "come al
   rilascio": valore un secondo prima + variazione media degli and-one tra un secondo prima
   e il rilascio. Si riaddestra la foresta (stesse variabili e iperparametri, stessi 5 gruppi
   di partite) con e senza la correzione e si confrontano R e le decisioni (soglie della
   politica ottima attuale, vincolo 5%). Due foreste addestrate su dati appena diversi
   cambiano qualche decisione anche per caso (gli alberi pescano a caso): una terza foresta
   "placebo", con i dati originali e solo un seme casuale diverso, misura questo rumore di
   fondo, e la correzione si giudica al netto del placebo.

Regola (fissata prima dei risultati): la correzione si adotta, e si rifa' la catena (R,
celle, politiche, esperimenti), se l'artefatto della parte 1 e' confermato (intervallo della
differenza fuori da 0) E la correzione, al netto del placebo, cambia il consiglio in almeno
il 2% degli stati con tiro ammesso oppure l'R medio degli stati "l'ottima tira, i giocatori
no" di almeno 0,02 punti. Altrimenti si riporta nel report come verifica fatta, con i numeri.

Uso (dalla cartella aidm-basket, ambiente attivo):
    python src/foul_check.py > results/blockB/foul_check.txt
Opzioni: --n-boot 1000, --min-prop 0.05, --alpha 20.
Scrive results/blockB/foul_check_measure.csv, foul_check_groups.csv, foul_check_change.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from real_outcomes import policy
from score_states import DIST_QUANTILE, prepare_states
from shot_model import (AND1, CLASSES, FOUL, MADE, MISS_D, MISS_O, N_FOLDS, clean_features,
                        estimate_ft_pct, expected_points, load_shots, load_states, load_v_oreb,
                        make_forest, model_features, normalize, parse_blocks)
from solve_mdp import SEED, absorb_table, apply_min_prop, solve

P3 = Path("results/phase3")
OUT = Path("results/blockB")
K = 12
SUSPECT = ["def_dist1", "def_dist2", "n_def_closer_to_basket", "handler_speed"]
LOOK = SUSPECT + ["dist_basket"]
LABEL = {MISS_D: "sbagliato (rimb. dif.)", MISS_O: "sbagliato (rimb. off.)", MADE: "segnato",
         AND1: "canestro + fallo (rilascio)", FOUL: "fallo senza canestro (fischio)"}
CLOSE = 2.0          # ft: "difensore addosso"


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def boot_ci(values, games, n_boot, rng, stat):
    """Intervallo al 95% di stat(valori) ricampionando le partite."""
    g = pd.Series(games).astype("category")
    codes, G = g.cat.codes.to_numpy(), len(g.cat.categories)
    idx = [np.where(codes == j)[0] for j in range(G)]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, G, G)
        rows = np.concatenate([idx[j] for j in pick])
        out.append(stat(rows))
    return np.percentile(out, [2.5, 97.5])


def part1(shots, X, n_boot, rng):
    section("1. La misura: istante finale (t = 0) contro un secondo prima (t = 1)")
    t1 = X.loc[X["t_to_end"] == 1, ["chance_id"] + LOOK].rename(columns={c: c + "_t1" for c in LOOK})
    s = shots.merge(t1, on="chance_id", how="left")
    has = s["def_dist1_t1"].notna()
    print(f"Tiri veri: {len(s):,}; con lo stato di un secondo prima: {has.sum():,} ({has.mean():.1%})")
    print("(le azioni piu' corte di un secondo non hanno t = 1)")
    s = s[has].copy()
    rows = []
    for y, lab in LABEL.items():
        g = s[s["y"] == y]
        r = {"esito": lab, "n": len(g)}
        for c in ["def_dist1", "handler_speed", "def_dist2", "n_def_closer_to_basket", "dist_basket"]:
            r[f"{c} t1"] = g[c + "_t1"].mean()
            r[f"{c} t0"] = g[c].mean()
        r[f"difensore < {CLOSE:g} ft t1"] = (g["def_dist1_t1"] < CLOSE).mean()
        r[f"difensore < {CLOSE:g} ft t0"] = (g["def_dist1"] < CLOSE).mean()
        rows.append(r)
    t = pd.DataFrame(rows).set_index("esito")
    with pd.option_context("display.width", 200):
        print("\nMedie per esito (distanze in piedi, velocita' in ft/s):")
        print(t[["n", "def_dist1 t1", "def_dist1 t0", f"difensore < {CLOSE:g} ft t1",
                 f"difensore < {CLOSE:g} ft t0"]].round(3).to_string())
        print()
        print(t[["handler_speed t1", "handler_speed t0", "def_dist2 t1", "def_dist2 t0",
                 "n_def_closer_to_basket t1", "n_def_closer_to_basket t0",
                 "dist_basket t1", "dist_basket t0"]].round(2).to_string())

    # confronto chiave: falli senza canestro contro and-one (stesso tipo di azione)
    print("\nConfronto chiave: fallo senza canestro (fischio) contro canestro + fallo (rilascio).")
    print("Variazione = valore a t0 - valore a t1. Differenza = variazione(fallo) - variazione(and-one).")
    pair = s[s["y"].isin([FOUL, AND1])].reset_index(drop=True)
    is_f = (pair["y"] == FOUL).to_numpy()
    out = []
    for c in ["def_dist1", "handler_speed", "def_dist2", "n_def_closer_to_basket"]:
        ch = (pair[c] - pair[c + "_t1"]).to_numpy()
        lvl1 = pair[c + "_t1"].to_numpy()

        def dd(r, ch=ch):
            f = is_f[r]
            return ch[r][f].mean() - ch[r][~f].mean()

        def d1(r, lvl1=lvl1):
            f = is_f[r]
            return lvl1[r][f].mean() - lvl1[r][~f].mean()
        lo, hi = boot_ci(ch, pair["game_id"].to_numpy(), n_boot, rng, dd)
        lo1, hi1 = boot_ci(lvl1, pair["game_id"].to_numpy(), n_boot, rng, d1)
        out.append({"variabile": c,
                    "a t1: fallo - and-one": d1(np.arange(len(pair))), "IC t1 lo": lo1, "IC t1 hi": hi1,
                    "variazione fallo": ch[is_f].mean(), "variazione and-one": ch[~is_f].mean(),
                    "differenza": dd(np.arange(len(pair))), "IC lo": lo, "IC hi": hi})
    m = pd.DataFrame(out).set_index("variabile")
    print(m.round(3).to_string())
    art = (m.loc["def_dist1", "IC hi"] < 0) or (m.loc["handler_speed", "IC hi"] < 0)
    print("\nArtefatto della misura " + ("CONFERMATO" if art else "NON confermato") +
          " (intervallo della differenza sotto 0 per def_dist1 o handler_speed).")
    print("Lettura: se a t1 falli e and-one si somigliano (prima colonna vicina a 0) ma la variazione")
    print("dei falli e' molto piu' negativa, all'istante del fischio il difensore risulta piu' vicino")
    print("(e il portatore piu' lento) solo perche' lo misuriamo al contatto.")

    if "release_method" in s.columns:
        f = s[s["y"] == FOUL]
        print("\nFalli senza canestro per metodo di localizzazione dell'istante finale:")
        print(f.groupby("release_method").agg(n=("def_dist1", "size"), def_dist1_t1=("def_dist1_t1", "mean"),
                                              def_dist1_t0=("def_dist1", "mean"),
                                              speed_t1=("handler_speed_t1", "mean"),
                                              speed_t0=("handler_speed", "mean")).round(2).to_string())
    shift = {c: (s.loc[s["y"] == AND1, c] - s.loc[s["y"] == AND1, c + "_t1"]).mean() for c in SUSPECT}
    return t, m, art, shift


def corrected_shots(shots, X, shift):
    """Falli senza canestro: variabili sospette = valore a t1 + variazione media degli and-one."""
    t1 = X.loc[X["t_to_end"] == 1, ["chance_id"] + SUSPECT].rename(columns={c: c + "_t1" for c in SUSPECT})
    s = shots.merge(t1, on="chance_id", how="left")
    fix = (s["y"] == FOUL) & s["def_dist1_t1"].notna()
    for c in SUSPECT:
        s[c] = s[c].astype(float)
        s.loc[fix, c] = s.loc[fix, c + "_t1"] + shift[c]
    s["def_dist1"] = s["def_dist1"].clip(lower=0)
    s["def_dist2"] = np.maximum(s["def_dist2"], s["def_dist1"])
    s["handler_speed"] = s["handler_speed"].clip(lower=0)
    s["n_def_closer_to_basket"] = s["n_def_closer_to_basket"].round().clip(0, 5)
    return s.drop(columns=[c + "_t1" for c in SUSPECT]), int(fix.sum()), int((s["y"] == FOUL).sum())


def fit_predict(shots_a, shots_b, X, feats):
    """Tre foreste, stessi 5 gruppi di partite, previsione sugli stati: dati originali,
    dati corretti, dati originali con un altro seme (placebo: il rumore di fondo)."""
    games = np.array(sorted(X["game_id"].unique()))
    Pa = np.full((len(X), len(CLASSES)), np.nan)
    Pb, Pc = Pa.copy(), Pa.copy()
    for k, (_, test_idx) in enumerate(GroupKFold(n_splits=N_FOLDS).split(games, groups=games)):
        test_games = set(games[test_idx])
        te = X["game_id"].isin(test_games).to_numpy()
        for sh, P, seed in ((shots_a, Pa, SEED), (shots_b, Pb, SEED), (shots_a, Pc, SEED + 1)):
            tr = sh[~sh["game_id"].isin(test_games)]
            m = make_forest()
            m.set_params(random_state=seed)
            m.fit(tr[feats], tr["y"].to_numpy())
            p = np.zeros((te.sum(), len(CLASSES)))
            p[:, m.classes_] = m.predict_proba(X.loc[te, feats])
            P[te] = normalize(p)
        print(f"  gruppo {k + 1} fatto", flush=True)
    return Pa, Pb, Pc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--min-prop", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--players", default=None, help="blocchi dei giocatori (default: come score_states)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    blocks = parse_blocks(args.players)
    feats = model_features(blocks)
    report = []
    shots = clean_features(load_shots(), report)
    ft, _, _ = estimate_ft_pct(shots)
    v_oreb = load_v_oreb()
    X = prepare_states(load_states(), shots["handler_speed"].median())
    if blocks:
        from player_features import add_player_features
        shots = add_player_features(shots)
        X = add_player_features(X)
    for line in report:
        print(line)

    t_meas, t_diff, artefact, shift = part1(shots, X, args.n_boot, rng)

    # ------------------------------------------------------------------ parte 2 e 3
    df = pd.read_csv(P3 / f"mdp_states_k{K}.csv")
    pr = pd.read_csv(P3 / "propensity.csv", usecols=["chance_id", "t_to_end", "p_shot_rf"])
    df = df.merge(pr, on=["chance_id", "t_to_end"], how="left")
    df["prop"] = df["p_shot_rf"].fillna(0.0)
    df = apply_min_prop(df, "R_rf", df["prop"], args.min_prop)
    v_pf = json.loads((P3 / "pf_value.json").read_text())["V_pf_by_tau"]
    A = absorb_table(v_pf)
    _, _, _, C, _ = solve(df, "R_rf", K, A, args.alpha)
    df["adv"] = policy(df, "R_rf", C)
    df["C_opt"] = C[df["tau"].to_numpy(), df["cluster"].to_numpy()]

    section("3a. Correzione di prova: falli senza canestro misurati 'come al rilascio'")
    shots_c, n_fix, n_foul = corrected_shots(shots, X, shift)
    print(f"Falli senza canestro corretti: {n_fix:,} su {n_foul:,} (gli altri non hanno t = 1)")
    print("Variazione media degli and-one tra un secondo prima e il rilascio (aggiunta a t1):")
    print("  " + ", ".join(f"{c} {v:+.2f}" for c, v in shift.items()))
    f0, f1 = shots[shots["y"] == FOUL], shots_c[shots_c["y"] == FOUL]
    print(f"def_dist1 dei falli: prima {f0['def_dist1'].mean():.2f} ft, dopo {f1['def_dist1'].mean():.2f} ft; "
          f"handler_speed prima {f0['handler_speed'].mean():.2f}, dopo {f1['handler_speed'].mean():.2f} ft/s")

    keys = df[["chance_id", "t_to_end"]]
    Xd = X.merge(keys, on=["chance_id", "t_to_end"], how="inner").reset_index(drop=True)
    print(f"\nAddestramento di tre foreste (originale, corretta, placebo) e previsione su {len(Xd):,} stati...")
    Pa, Pb, Pc = fit_predict(shots, shots_c, Xd, feats)
    v = Xd["v_hyp"].to_numpy()
    pts = pd.DataFrame({"chance_id": Xd["chance_id"], "t_to_end": Xd["t_to_end"],
                        "def_dist1_s": Xd["def_dist1"],
                        "R_a": expected_points(Pa, v, ft, v_oreb), "R_b": expected_points(Pb, v, ft, v_oreb),
                        "R_c": expected_points(Pc, v, ft, v_oreb),
                        "foul_a": Pa[:, AND1] * ft + Pa[:, FOUL] * v * ft,
                        "foul_b": Pb[:, AND1] * ft + Pb[:, FOUL] * v * ft,
                        "pf_a": Pa[:, FOUL] + Pa[:, AND1], "pf_b": Pb[:, FOUL] + Pb[:, AND1]})
    df = df.merge(pts, on=["chance_id", "t_to_end"], how="left")
    allowed = df["R_rf"].notna() & (df["shot_available"] == 1)
    a = df[allowed].copy()
    print(f"Controllo: correlazione tra R di questa foresta e R_rf della catena {a['R_a'].corr(a['R_rf']):.4f}"
          f" (deve essere circa 1)")

    section("2. Quanto pesa il fallo in R (stati con tiro ammesso, foresta originale)")
    a["gruppo"] = np.select(
        [a["shot_taken"] == 1, a["adv"] & (a["shot_taken"] == 0), ~a["adv"]],
        ["tiri veri", "l'ottima tira, i giocatori no", "l'ottima aspetta"], "altro")
    g = a.groupby("gruppo").agg(stati=("R_a", "size"), R=("R_a", "mean"), punti_da_falli=("foul_a", "mean"),
                                p_fallo=("pf_a", "mean"), def_dist1=("def_dist1_s", "mean"),
                                difensore_addosso=("def_dist1_s", lambda x: (x < CLOSE).mean()))
    g["quota di R dai falli"] = g["punti_da_falli"] / g["R"]
    print(g.round(3).to_string())
    print(f"(p_fallo = probabilita' di fallo con o senza canestro; difensore addosso = def_dist1 < {CLOSE:g} ft)")
    print("\nPer distanza del difensore (tutti gli stati con tiro ammesso):")
    bins = [0, 2, 4, 6, 10, 100]
    a["fascia difensore"] = pd.cut(a["def_dist1_s"], bins, right=False)
    b = a.groupby("fascia difensore", observed=True).agg(
        stati=("R_a", "size"), quota_tiri=("shot_taken", "mean"), p_fallo=("pf_a", "mean"),
        p_fallo_corretta=("pf_b", "mean"), R=("R_a", "mean"), R_corretto=("R_b", "mean"),
        ottima_tira=("adv", "mean"))
    print(b.round(3).to_string())

    section("3b. Cosa cambia con la correzione")
    a["adv_b"] = a["R_rf"] + (a["R_b"] - a["R_a"]) >= a["C_opt"]
    a["adv_c"] = a["R_rf"] + (a["R_c"] - a["R_a"]) >= a["C_opt"]
    ch = a["adv"] != a["adv_b"]
    chp = a["adv"] != a["adv_c"]
    d = a["R_b"] - a["R_a"]
    print(f"R: variazione media {d.mean():+.4f}, mediana {d.median():+.4f}, 5-95% {d.quantile(0.05):+.4f} / "
          f"{d.quantile(0.95):+.4f}")
    dp = a["R_c"] - a["R_a"]
    print(f"Placebo (solo un altro seme): variazione media {dp.mean():+.4f}, 5-95% {dp.quantile(0.05):+.4f} / "
          f"{dp.quantile(0.95):+.4f}")
    gg = a.groupby("gruppo").agg(stati=("R_a", "size"), R=("R_a", "mean"), R_corretto=("R_b", "mean"),
                                 R_placebo=("R_c", "mean"),
                                 p_fallo=("pf_a", "mean"), p_fallo_corretta=("pf_b", "mean"))
    gg["variazione R"] = gg["R_corretto"] - gg["R"]
    gg["variazione placebo"] = gg["R_placebo"] - gg["R"]
    print(gg.round(4).to_string())
    print(f"\nConsiglio diverso (soglie attuali): {ch.mean():.2%} degli stati con tiro ammesso "
          f"({ch.sum():,} su {len(a):,}): da tira ad aspetta {(a['adv'] & ~a['adv_b']).sum():,}, "
          f"da aspetta a tira {(~a['adv'] & a['adv_b']).sum():,}")
    print(f"Placebo: consiglio diverso {chp.mean():.2%} ({chp.sum():,}) -> al netto del placebo "
          f"{ch.mean() - chp.mean():+.2%}")
    print("\nPer fascia di distanza del difensore: quota di consigli cambiati (correzione / placebo)")
    print(a.assign(corr=ch, plac=chp).groupby("fascia difensore", observed=True)[["corr", "plac"]]
          .mean().round(4).to_string())
    grp = "l'ottima tira, i giocatori no"
    dR = (gg.loc[grp, "variazione R"] - gg.loc[grp, "variazione placebo"]) if grp in gg.index else 0.0
    net = ch.mean() - chp.mean()
    big = (net >= 0.02) or (abs(dR) >= 0.02)
    print("\nRegola: si corregge e si rifa' la catena se l'artefatto e' confermato E la correzione, al netto")
    print("del placebo, cambia il consiglio in almeno il 2% degli stati o l'R di 'l'ottima tira, i")
    print("giocatori no' di almeno 0,02.")
    print(f"  artefatto confermato: {'si' if artefact else 'no'}; consiglio diverso al netto {net:+.2%}; "
          f"variazione R nel gruppo al netto {dR:+.4f}")
    print("  -> " + ("CORREGGERE e rifare la catena" if (artefact and big) else
                     "riportare come verifica fatta, senza rifare la catena"))
    print("(Le soglie restano quelle attuali: e' una stima al primo ordine. Se si corregge, la catena")
    print(" rifatta ricalcola anche le soglie.)")

    t_meas.to_csv(OUT / "foul_check_measure.csv")
    g.join(gg[["R_corretto", "p_fallo_corretta", "variazione R"]]).to_csv(OUT / "foul_check_groups.csv")
    b.to_csv(OUT / "foul_check_change.csv")
    t_diff.to_csv(OUT / "foul_check_diff.csv")
    print(f"\nScritti foul_check_measure.csv, foul_check_diff.csv, foul_check_groups.csv, "
          f"foul_check_change.csv in {OUT}  (tempo {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
