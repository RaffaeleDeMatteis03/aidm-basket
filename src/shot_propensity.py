"""Fase 3: propensione al tiro, cioe' quanto e' "normale" tirare in uno stato.

Perche' serve
-------------
Il valore del tiro R(s) e' stimato dai tiri presi davvero. Negli stati in cui i giocatori
non tirano quasi mai (per esempio il portatore che imposta a 27 piedi) R e' un'estrapolazione
non verificata, probabilmente ottimista: chi tira li' sceglie di farlo quando e' pronto.
Bellman cerca gli stati con R alto e finisce proprio li'.

Il modello di propensione risponde a un'altra domanda: "in questo stato, con il tiro
disponibile, il giocatore tira adesso?" e da' per ogni stato una probabilita' p(tiro | s).
Non entra in R: serve come vincolo nel modello di decisione (solve_mdp.py --min-prop):
la politica ottima puo' tirare solo dove p(tiro | s) supera un minimo, cioe' dove nei dati
situazioni simili finiscono davvero con un tiro abbastanza spesso.

Dati: stati con tiro disponibile (compresi gli istanti dei tiri veri). Etichetta = 1 se in
quello stato si e' tirato. Variabili: le 11 del tiratore del modello del tiro, piu'
sec_with_ball (da quanti secondi il giocatore ha la palla: distingue chi ha appena ricevuto
da chi palleggia o imposta). Previsioni fuori campione per partita (5 gruppi, come sempre).

Iper-ruoli (blocco B, 2/12): con --roles si aggiungono le variabili 0/1 dell'iper-ruolo
(player_roles.py, k = 4) del portatore e del difensore piu' vicino. Con --compare-roles lo
script NON scrive propensity.csv: addestra la random forest con e senza i ruoli e confronta
la log-loss fuori campione, con intervallo bootstrap appaiato sulle partite (regola: i ruoli
si adottano solo se l'intervallo della differenza e' tutto sotto 0).
Con --compare-lineups lo stesso confronto con la composizione dei due quintetti: quanti
attaccanti e quanti difensori in campo per ciascun iper-ruolo (8 conteggi; stessa regola).
Con --compare-skill lo stesso confronto con l'abilita' al tiro del portatore nella zona del
tiro (shooter_p_zone, come nel modello del tiro M2: senza la partita valutata e corretta per
chi tira poco). I secondi con la palla ci sono gia' (sec_with_ball).

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/shot_propensity.py > results/phase3/propensity.txt
    python src/shot_propensity.py --compare-roles > results/blockB/propensity_roles.txt
    python src/shot_propensity.py --compare-lineups > results/blockB/propensity_lineups.txt
    python src/shot_propensity.py --compare-skill > results/blockB/propensity_skill.txt
Scrive results/phase3/propensity.csv (chance_id, t_to_end, p_shot_rf, p_shot_log).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from shot_model import MAX_SPEED, SHOT_FEATURES, make_forest, make_logit

DATA = Path("data/processed")
OUT = Path("results/phase3")
N_FOLDS = 5
MAX_SEC_BALL = 10
FEATURES = SHOT_FEATURES + ["sec_with_ball"]
STATE_COLS = ["game_id", "chance_id", "t_to_end", "handler_id", "has_ball"] + \
    [f for f in SHOT_FEATURES if f not in ("mate_open_none", "shot_clock_clean")]
MIN_PROPS = [0.01, 0.02, 0.05, 0.10, 0.20]
N_ROLES = 4
ROLE_FEATURES = [f"{w}_role_k{N_ROLES}_{g}" for w in ("sh", "df") for g in range(N_ROLES)]
OFF_IDS = [f"off{i}_id" for i in range(1, 6)]
DEF_IDS = [f"def{i}_id" for i in range(1, 6)]
LINEUP_FEATURES = [f"{s}_r{g}" for s in ("att", "dif") for g in range(N_ROLES)]
SEED = 0


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


def seconds_with_ball(st):
    """Secondi consecutivi (stati da 1 s) in cui lo stesso giocatore ha la palla, fino a ora."""
    st = st.sort_values(["chance_id", "t_to_end"], ascending=[True, False])
    holder = st["handler_id"].where(st["has_ball"] == 1, -1)
    new_run = (holder != holder.shift()) | (st["chance_id"] != st["chance_id"].shift())
    run_id = new_run.cumsum()
    sec = st.groupby(run_id).cumcount() + 1
    sec = sec.where(holder != -1, 0)          # palla non in mano: 0
    return sec.clip(upper=MAX_SEC_BALL).reindex(st.index)


def add_roles(d):
    """Variabili 0/1 dell'iper-ruolo del portatore (sh_) e del difensore piu' vicino (df_)."""
    roles = pd.read_csv(DATA / "player_roles.csv", usecols=["player_id", f"role_k{N_ROLES}"])
    roles = roles.set_index("player_id")[f"role_k{N_ROLES}"]
    for who, col in (("sh", "handler_id"), ("df", "def1_id")):
        r = pd.to_numeric(d[col], errors="coerce").map(roles)
        for g in range(N_ROLES):
            d[f"{who}_role_k{N_ROLES}_{g}"] = (r == g).astype(int)
    return d


def add_lineups(d):
    """Composizione dei quintetti: giocatori in campo per iper-ruolo, in attacco e in difesa."""
    roles = pd.read_csv(DATA / "player_roles.csv", usecols=["player_id", f"role_k{N_ROLES}"])
    roles = roles.set_index("player_id")[f"role_k{N_ROLES}"]
    for side, cols in (("att", OFF_IDS), ("dif", DEF_IDS)):
        r = np.column_stack([pd.to_numeric(d[c], errors="coerce").map(roles).to_numpy() for c in cols])
        for g in range(N_ROLES):
            d[f"{side}_r{g}"] = (r == g).sum(axis=1)
        d[f"{side}_nr"] = np.isnan(r).sum(axis=1)
    return d


def add_skill_zone(d):
    """shooter_p_zone del portatore: percentuale nella zona del tiro ipotetico (da 3 se
    three_zone = 1, altrimenti al ferro se dist_basket <= soglia, altrimenti media distanza),
    senza la partita valutata, corretta con m tiri medi della lega (come player_skill.py)."""
    season = pd.read_csv(DATA / "player_shooting.csv").set_index("player_id")
    by_game = pd.read_csv(DATA / "player_game_shooting.csv").set_index(["game_id", "player_id"])
    prior = json.loads((DATA / "player_skill_prior.json").read_text())
    pid = pd.to_numeric(d["handler_id"], errors="coerce").fillna(-1).astype(np.int64).to_numpy()
    game = pd.to_numeric(d["game_id"]).astype(np.int64).to_numpy()
    idx = pd.MultiIndex.from_arrays([game, pid])
    p = {}
    for z in ("3", "rim", "mid"):
        made = season[f"made{z}"].reindex(pid).fillna(0).to_numpy() - \
            by_game[f"made{z}"].reindex(idx).fillna(0).to_numpy()
        att = season[f"att{z}"].reindex(pid).fillna(0).to_numpy() - \
            by_game[f"att{z}"].reindex(idx).fillna(0).to_numpy()
        p[z] = (made + prior[f"m{z}"] * prior[f"p{z}_league"]) / (att + prior[f"m{z}"])
    three = d["three_zone"].to_numpy() == 1
    rim = d["dist_basket"].to_numpy() <= prior["rim_zone_ft"]
    d["shooter_p_zone"] = np.where(three, p["3"], np.where(rim, p["rim"], p["mid"]))
    d["handler_known"] = np.isin(pid, season.index.to_numpy())
    return d


def load(with_roles=False, with_lineups=False):
    cols = STATE_COLS + (["def1_id"] if with_roles else []) + \
        (OFF_IDS + DEF_IDS if with_lineups else [])
    cols = list(dict.fromkeys(cols))
    st = pd.read_csv(DATA / "states.csv", usecols=cols, low_memory=False)
    sc = pd.read_csv(DATA / "states_scored.csv",
                     usecols=["chance_id", "t_to_end", "shot_clock_clean", "shot_available",
                              "shot_taken"])
    df = st.merge(sc, on=["chance_id", "t_to_end"], how="inner", validate="one_to_one")
    df["sec_with_ball"] = seconds_with_ball(df)
    df.loc[df["shot_taken"] == 1, "shot_available"] = 1     # tiri veri sempre disponibili
    d = df[df["shot_available"] == 1].copy()
    d.loc[d["handler_speed"] > MAX_SPEED, "handler_speed"] = np.nan
    d["handler_speed"] = d["handler_speed"].fillna(d["handler_speed"].median())
    d["mate_open_none"] = d["mate_open_best"].isna().astype(int)
    d["mate_open_best"] = d["mate_open_best"].fillna(0.0)
    for c in FEATURES:
        if d[c].isna().any():
            d[c] = d[c].fillna(d[c].median())
    if with_roles:
        d = add_roles(d)
    if with_lineups:
        d = add_lineups(d)
    return d.reset_index(drop=True)


def oof(model_fn, X, y, g):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, g):
        m = model_fn()
        m.fit(X.iloc[tr], y[tr])
        p[te] = m.predict_proba(X.iloc[te])[:, 1]
    return np.clip(p, 1e-6, 1 - 1e-6)


def forest():
    return make_forest(min_samples_leaf=40, max_features=5, n_estimators=300)


def compare_roles(n_boot=1000):
    """Random forest con e senza gli iper-ruoli: log-loss fuori campione, differenza appaiata."""
    d = load(with_roles=True)
    y = d["shot_taken"].to_numpy()
    section("Iper-ruoli nella propensione: confronto (random forest, 5 gruppi di partite)")
    print(f"Stati con tiro disponibile: {len(d):,}   con tiro preso: {y.sum():,} ({y.mean():.1%})")
    have = d[[c for c in ROLE_FEATURES if c.startswith("sh_")]].sum(axis=1) == 1
    have_d = d[[c for c in ROLE_FEATURES if c.startswith("df_")]].sum(axis=1) == 1
    print(f"Stati con iper-ruolo del portatore: {have.mean():.1%}; del difensore: {have_d.mean():.1%}")
    tab = (d.assign(ruolo=d[[c for c in ROLE_FEATURES if c.startswith('sh_')]].to_numpy().argmax(1)
                    .astype(float))
           .assign(ruolo=lambda x: x["ruolo"].where(have, np.nan))
           .groupby("ruolo", dropna=False)["shot_taken"].agg(["size", "mean"]))
    print("Quota di stati con tiro preso per iper-ruolo del portatore (NaN = senza ruolo):")
    print(tab.round(3).to_string())
    compare_with(d, ROLE_FEATURES, "ruoli", n_boot)


def compare_lineups(n_boot=1000):
    """Random forest con e senza la composizione dei quintetti (8 conteggi per iper-ruolo)."""
    d = load(with_lineups=True)
    y = d["shot_taken"].to_numpy()
    section("Quintetti nella propensione: confronto (random forest, 5 gruppi di partite)")
    print(f"Stati con tiro disponibile: {len(d):,}   con tiro preso: {y.sum():,} ({y.mean():.1%})")
    print(f"Giocatori senza iper-ruolo (media su 5): attacco {d['att_nr'].mean():.2f}, "
          f"difesa {d['dif_nr'].mean():.2f}")
    print("Quota di stati con tiro preso per numero di attaccanti di ciascun ruolo in campo:")
    tab = pd.concat({f"ruolo {g}": d.groupby(f"att_r{g}")["shot_taken"].mean()
                     for g in range(N_ROLES)}, axis=1)
    print(tab.round(3).to_string())
    compare_with(d, LINEUP_FEATURES, "quintetti", n_boot)


def compare_skill(n_boot=1000):
    """Random forest con e senza l'abilita' al tiro del portatore nella zona (shooter_p_zone)."""
    d = add_skill_zone(load())
    y = d["shot_taken"].to_numpy()
    section("Abilita' del portatore nella propensione: confronto (random forest, 5 gruppi di partite)")
    print(f"Stati con tiro disponibile: {len(d):,}   con tiro preso: {y.sum():,} ({y.mean():.1%})")
    print(f"Portatori con statistiche di tiro: {d['handler_known'].mean():.1%}")
    q = pd.qcut(d["shooter_p_zone"].rank(method="first"), 5, labels=False)
    tab = d.groupby(q).agg(stati=("shot_taken", "size"), p_zona=("shooter_p_zone", "mean"),
                           tiro_preso=("shot_taken", "mean"))
    tab.index.name = "quinto di abilita'"
    print("Quota di stati con tiro preso per quinto di abilita' del portatore nella zona:")
    print(tab.round(3).to_string())
    compare_with(d, ["shooter_p_zone"], "abilita'", n_boot)


def compare_with(d, extra, what, n_boot):
    """Log-loss fuori campione senza e con le variabili extra, bootstrap appaiato sulle partite."""
    y, g = d["shot_taken"].to_numpy(), d["game_id"]
    print("\nAddestramento... ", end="", flush=True)
    p0 = oof(forest, d[FEATURES], y, g)
    print(f"senza {what} fatta... ", end="", flush=True)
    p1 = oof(forest, d[FEATURES + extra], y, g)
    print(f"con {what} fatta.")
    ll0 = -(y * np.log(p0) + (1 - y) * np.log(1 - p0))
    ll1 = -(y * np.log(p1) + (1 - y) * np.log(1 - p1))
    print(f"\n{'':22s}{'log-loss':>10s}{'Brier':>9s}{'AUC':>8s}")
    for name, p, ll in [(f"senza {what}", p0, ll0), (f"con {what}", p1, ll1)]:
        print(f"{name:22s}{ll.mean():10.4f}{brier_score_loss(y, p):9.4f}{roc_auc_score(y, p):8.4f}")
    per_game = pd.DataFrame({"g": g, "d": ll1 - ll0}).groupby("g")["d"].agg(["sum", "count"])
    S, N = per_game["sum"].to_numpy(), per_game["count"].to_numpy()
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(S), len(S)), minlength=len(S))
        boot.append((w @ S) / (w @ N))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    diff = (ll1 - ll0).mean()
    print(f"\nDifferenza di log-loss (con - senza {what}): {diff:+.4f}  [{lo:+.4f}; {hi:+.4f}]")
    print(f"Regola: le variabili ({what}) si adottano solo se l'intervallo e' tutto sotto 0 -> "
          + ("ADOTTARE" if hi < 0 else "NON adottare"))
    print("\nEffetto sul vincolo (quota di stati e di tiri veri ammessi):")
    for m in MIN_PROPS:
        print(f"  min {m:.2f}: senza {what} stati {np.mean(p0 >= m):.3f} tiri {np.mean(p0[y == 1] >= m):.3f}"
              f" | con {what} stati {np.mean(p1 >= m):.3f} tiri {np.mean(p1[y == 1] >= m):.3f}")
    print(f"Stati che cambiano lato rispetto al 5%: {np.mean((p0 >= 0.05) != (p1 >= 0.05)):.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", action="store_true", help="aggiunge gli iper-ruoli (k = 4)")
    ap.add_argument("--compare-roles", action="store_true",
                    help="confronta con e senza iper-ruoli, non scrive propensity.csv")
    ap.add_argument("--compare-skill", action="store_true",
                    help="confronta con e senza l'abilita' del portatore, non scrive propensity.csv")
    ap.add_argument("--compare-lineups", action="store_true",
                    help="confronta con e senza la composizione dei quintetti, non scrive propensity.csv")
    args = ap.parse_args()
    if args.compare_roles:
        compare_roles()
        return
    if args.compare_lineups:
        compare_lineups()
        return
    if args.compare_skill:
        compare_skill()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(with_roles=args.roles)
    feats = FEATURES + (ROLE_FEATURES if args.roles else [])
    X, y, g = d[feats], d["shot_taken"].to_numpy(), d["game_id"]

    section("1. Dati")
    print(f"Stati con tiro disponibile: {len(d):,}   con tiro preso: {y.sum():,} ({y.mean():.1%})")
    print(f"Variabili ({len(feats)}): {', '.join(feats)}")
    print("\nQuota di stati con tiro preso per secondi con la palla in mano:")
    print(d.groupby("sec_with_ball")["shot_taken"].agg(["size", "mean"]).round(3).to_string())

    print("\nAddestramento (5 gruppi di partite)... ", end="", flush=True)
    p_log = oof(lambda: make_logit(feats, C=1.0, n_knots=5), X, y, g)      # parametri del 24/11
    print("logistica fatta... ", end="", flush=True)
    p_rf = oof(forest, X, y, g)
    print("random forest fatta.")

    section("2. Accuratezza (fuori campione, per partita)")
    p_null = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, g):
        p_null[te] = y[tr].mean()
    rows = []
    for name, p in [("nullo", p_null), ("logistica", p_log), ("random_forest", p_rf)]:
        rows.append(dict(modello=name, log_loss=log_loss(y, p), brier=brier_score_loss(y, p),
                         auc=roc_auc_score(y, p) if name != "nullo" else 0.5))
    print(pd.DataFrame(rows).set_index("modello").round(4).to_string())

    section("3. Calibrazione per decili (random forest): previsto contro osservato")
    q = pd.qcut(p_rf, 10, duplicates="drop")
    cal = pd.DataFrame({"p": p_rf, "y": y}).groupby(q, observed=True).agg(
        stati=("y", "size"), previsto=("p", "mean"), osservato=("y", "mean"))
    print(cal.round(3).to_string())

    section("4. Effetto del vincolo: quanti stati e quanti tiri veri restano ammessi")
    print("min = propensione minima perche' la politica ottima possa tirare\n")
    tab = []
    for m in [0.0] + MIN_PROPS:
        for name, p in [("rf", p_rf), ("log", p_log)]:
            ok = p >= m
            tab.append(dict(min=m, modello=name, stati_ammessi=ok.mean(),
                            tiri_veri_ammessi=ok[y == 1].mean()))
    print(pd.DataFrame(tab).pivot(index="min", columns="modello").round(3).to_string())

    out = d[["chance_id", "t_to_end"]].copy()
    out["p_shot_rf"], out["p_shot_log"] = p_rf, p_log
    out.to_csv(OUT / "propensity.csv", index=False)
    print(f"\nScritto {OUT / 'propensity.csv'}")


if __name__ == "__main__":
    main()
