"""Fase 2: modello del tiro a cinque esiti, valutato per partita.

Esiti della scelta TIRO (classi):
    0 = sbagliato, rimbalzo della difesa (o nessun rimbalzo)
    1 = sbagliato, rimbalzo dell'attacco
    2 = canestro senza fallo
    3 = canestro con fallo (and-one)
    4 = fallo su tiro senza canestro (solo tiri liberi)

Punti attesi del tiro nello stato s:
    R(s) = p1*V_oreb + p2*v + p3*(v + f) + p4*(v * f)
dove v = 2 o 3, f = percentuale ai liberi e V_oreb = valore medio di un rimbalzo
offensivo (punti segnati da li' finche' la palla non passa all'altra squadra),
calcolato da oreb_value.py e letto da results/phase2/oreb_value.json.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/shot_model.py
    python src/shot_model.py --context         # aggiunge punteggio e tempo come feature
    python src/shot_model.py --no-reb-features # senza le variabili sul rimbalzo (confronto)
    python src/shot_model.py --players skill,touch,size,roles4
                                               # con le variabili dei giocatori scelte
                                               # (blocchi di player_features.py; "none" = senza)
    python src/shot_model.py --players skill --no-loo
                                               # abilita' calcolata anche con la partita
                                               # valutata (solo per il confronto)
Senza --players si usano i blocchi di PLAYER_BLOCKS (la scelta finale).
Scrive i risultati in results/phase2/ e stampa un riepilogo da incollare in chat.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

DATA = Path("data/processed")
OUT = Path("results/phase2")
SEED = 0
N_FOLDS = 5
MAX_SPEED = 35.0          # ft/s: oltre e' un glitch del tracking (~10,7 m/s)
BASKET = (5.25, 25.0)     # canestro attaccato (coordinate specchiate)
NEAR_RIM = 10.0           # ft: "vicino al canestro" per le variabili sul rimbalzo

CLASSES = ["missed_dreb", "missed_oreb", "made", "and_one", "fouled"]
MISS_D, MISS_O, MADE, AND1, FOUL = range(5)

SHOT_FEATURES = ["dist_basket", "angle", "three_zone", "def_dist1", "def_dist2",
                 "n_def_closer_to_basket", "handler_speed", "mate_open_best",
                 "mate_open_none", "mate_open_mean", "shot_clock_clean"]
# Chi c'e' sotto canestro al rilascio (compagni del tiratore e difensori)
REB_FEATURES = ["n_off_near_rim", "n_def_near_rim", "off_best_dist_rim", "reb_edge"]
BASE_FEATURES = SHOT_FEATURES + REB_FEATURES
CONTEXT_FEATURES = ["score_margin", "sec_remaining"]
# Variabili dei giocatori (player_features.py) nel modello finale, scelte con
# player_ablation.py (blocco A, 1/12): abilita' al tiro nella zona del tiro e secondi con
# la palla (M2). Altezze e iper-ruoli non migliorano la previsione e restano fuori.
# Lista vuota = modello senza giocatori (M0, quello della fase 2: --players none).
PLAYER_BLOCKS: list[str] = ["skill", "touch"]
SPLINE_FEATURES = ["dist_basket", "def_dist1", "angle"]   # effetti non lineari


# ---------------------------------------------------------------------------
# Dati
# ---------------------------------------------------------------------------
def add_rebound_features(df):
    """Variabili sul rimbalzo, dalle posizioni grezze (gia' specchiate).

    n_off_near_rim    compagni del giocatore con la palla entro 10 ft dal canestro (0-4)
    n_def_near_rim    difensori entro 10 ft dal canestro (0-5)
    off_best_dist_rim distanza dal canestro del compagno piu' vicino al canestro
    reb_edge          distanza del difensore piu' vicino al canestro meno quella del
                      compagno piu' vicino: > 0 se un attaccante e' piu' "dentro"
    off1 e' il giocatore con la palla (al rilascio il tiratore): escluso.
    """
    bx, by = BASKET

    def dist(prefix, i):
        return np.hypot(df[f"{prefix}{i}_x"] - bx, df[f"{prefix}{i}_y"] - by)

    off = np.column_stack([dist("off", i) for i in range(2, 6)])
    de = np.column_stack([dist("def", i) for i in range(1, 6)])
    out = df.copy()
    out["n_off_near_rim"] = (off < NEAR_RIM).sum(axis=1)
    out["n_def_near_rim"] = (de < NEAR_RIM).sum(axis=1)
    off_best = np.nanmin(np.where(np.isnan(off), np.inf, off), axis=1)
    def_best = np.nanmin(np.where(np.isnan(de), np.inf, de), axis=1)
    out["off_best_dist_rim"] = np.where(np.isfinite(off_best), off_best, 50.0)
    out["reb_edge"] = np.where(np.isfinite(off_best) & np.isfinite(def_best),
                               def_best - off_best, 0.0)
    return out


def model_features(blocks=None, rebound=True, context=False):
    """Variabili del modello: posizione e difesa, rimbalzo, contesto, giocatori."""
    from player_features import block_features
    blocks = PLAYER_BLOCKS if blocks is None else blocks
    return ((BASE_FEATURES if rebound else SHOT_FEATURES)
            + (CONTEXT_FEATURES if context else []) + block_features(blocks))


def load_states():
    """states.csv con i secondi con la palla (touch_time.csv), se il file esiste."""
    states = pd.read_csv(DATA / "states.csv", low_memory=False)
    if (DATA / "touch_time.csv").exists():
        from player_features import attach_touch
        states = attach_touch(states)
    return states


def parse_blocks(text):
    """"skill,touch" -> ["skill", "touch"]; "none" -> []; None -> PLAYER_BLOCKS."""
    if text is None:
        return list(PLAYER_BLOCKS)
    return [] if text.strip().lower() == "none" else [b.strip() for b in text.split(",") if b.strip()]


def load_shots():
    states = load_states()
    chances = pd.read_csv(DATA / "chances.csv", low_memory=False,
                          usecols=["chance_id", "release_method", "pos_incompatible"])
    term = states[states["t_to_end"] == 0].merge(chances, on="chance_id", how="left")

    is_shot = term["outcome"].isin(["shot_made", "shot_missed"])
    is_sfoul = (term["outcome"] == "foul") & (term["foul_type"] == "shooting")
    df = term[is_shot | is_sfoul].copy()

    # Tiro sbagliato: rimbalzo dell'attacco (oreb = 1) o no (0, oppure NaN = nessun
    # rimbalzo, es. errore sulla sirena: la palla non resta all'attacco).
    df["y"] = MISS_D
    df.loc[(df["outcome"] == "shot_missed") & (df["oreb"] == 1), "y"] = MISS_O
    df.loc[(df["outcome"] == "shot_made") & (df["and_one"] == 0), "y"] = MADE
    df.loc[(df["outcome"] == "shot_made") & (df["and_one"] == 1), "y"] = AND1
    df.loc[df["outcome"] == "foul", "y"] = FOUL

    df["v"] = df["shot_value"]
    bad = ~df["v"].isin([2, 3])
    if bad.any():
        raise ValueError(f"{bad.sum()} tiri senza shot_value 2 o 3: controllare il dataset")
    return add_rebound_features(df)


def clean_features(df, report):
    # Controlli di sicurezza: il dataset corretto non dovrebbe averne bisogno.
    n0 = len(df)
    df = df[df["shot_clock_clean"].notna()].copy()
    if n0 - len(df):
        report.append(f"!! Righe tolte per shot_clock_clean mancante: {n0 - len(df)}")
    fast = df["handler_speed"] > MAX_SPEED
    if fast.any():
        report.append(f"!! handler_speed > {MAX_SPEED:.0f} ft/s messe a NaN: {fast.sum()}")
        df.loc[fast, "handler_speed"] = np.nan

    med = df["handler_speed"].median()
    report.append(f"handler_speed mancanti sostituite con la mediana ({med:.1f} ft/s): "
                  f"{df['handler_speed'].isna().sum()}")
    df["handler_speed"] = df["handler_speed"].fillna(med)

    # Tiri con posizione incompatibile col valore (istante o tiratore sbagliato): esclusi.
    wrong = df["pos_incompatible"] == 1
    report.append(f"Tiri esclusi per posizione incompatibile (pos_incompatible = 1): {wrong.sum()}")
    df = df[~wrong].copy()

    # Nel dataset corretto three_zone dei tiri coincide con il valore ufficiale.
    mismatch = (df["three_zone"] == 1) != (df["v"] == 3)
    if mismatch.any():
        raise ValueError(f"{mismatch.sum()} tiri con three_zone diverso dal valore del tiro: "
                         "la correzione del dataset non e' completa")

    # Nessun compagno entro 28 ft dal canestro: indicatore + valore 0 ("nessuna opzione").
    df["mate_open_none"] = df["mate_open_best"].isna().astype(int)
    df["mate_open_best"] = df["mate_open_best"].fillna(0.0)
    return df


def estimate_ft_pct(df):
    """FT% dai dati: liberi segnati / liberi tentati su falli su tiro e and-one."""
    sf = df[df["y"] == FOUL]
    a1 = df[df["y"] == AND1]
    made = sf["points"].sum() + (a1["points"] - a1["v"]).sum()
    att = sf["ft_attempts"].sum() + a1["ft_attempts"].sum()
    return made / att, int(made), int(att)


def load_v_oreb():
    """Valore medio di un rimbalzo offensivo, scritto da oreb_value.py."""
    path = OUT / "oreb_value.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} non trovato: lanciare prima python src/oreb_value.py")
    return float(json.loads(path.read_text())["V_oreb"])


# ---------------------------------------------------------------------------
# Modelli
# ---------------------------------------------------------------------------
# Iperparametri scelti con tune_shot_model.py (validazione per partita). Regola: tra le
# combinazioni con log-loss entro 0,002 dalla migliore, quella con l'errore medio di
# calibrazione dei punti attesi R piu' basso (R e' cio' che entra in Bellman).
# Modello a 5 esiti con le 17 variabili (15 + abilita' + secondi con la palla), griglia
# del 1/12 (results/players/tuning_M2.txt). La foresta resta 20/5 come con le 15 variabili
# del 24/11; per la logistica il 24/11 era stato scelto C = 1 con 5 nodi.
LOGIT_PARAMS = {"C": 10.0, "n_knots": 12}
FOREST_PARAMS = {"min_samples_leaf": 20, "max_features": 5}


def make_logit(features, C=None, n_knots=None):
    C = LOGIT_PARAMS["C"] if C is None else C
    n_knots = LOGIT_PARAMS["n_knots"] if n_knots is None else n_knots
    spline = [f for f in SPLINE_FEATURES if f in features]
    linear = [f for f in features if f not in spline]
    pre = ColumnTransformer([
        ("spline", SplineTransformer(n_knots=n_knots, degree=3), spline),
        ("lin", "passthrough", linear),
    ])
    return Pipeline([("pre", pre), ("sc", StandardScaler()),
                     ("clf", LogisticRegression(C=C, max_iter=3000))])


def make_forest(min_samples_leaf=None, max_features=None, n_estimators=400):
    msl = FOREST_PARAMS["min_samples_leaf"] if min_samples_leaf is None else min_samples_leaf
    mf = FOREST_PARAMS["max_features"] if max_features is None else max_features
    return RandomForestClassifier(n_estimators=n_estimators, min_samples_leaf=msl,
                                  max_features=mf, n_jobs=-1, random_state=SEED)


def oof_predict(model_fn, X, y, groups):
    """Previsioni out-of-fold: ogni partita e' prevista da un modello che non l'ha vista."""
    P = np.zeros((len(y), len(CLASSES)))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, groups):
        m = model_fn()
        m.fit(X.iloc[tr], y[tr])
        p = np.zeros((len(te), len(CLASSES)))
        p[:, m.classes_] = m.predict_proba(X.iloc[te])
        P[te] = p
    return normalize(P)


def normalize(P):
    P = np.clip(P, 1e-6, 1)
    return P / P.sum(axis=1, keepdims=True)


def expected_points(P, v, ft, v_oreb):
    return (P[:, MISS_O] * v_oreb + P[:, MADE] * v + P[:, AND1] * (v + ft)
            + P[:, FOUL] * (v * ft))


# ---------------------------------------------------------------------------
# Metriche
# ---------------------------------------------------------------------------
def groups_of(P):
    """Probabilita' raggruppate: canestro, fallo, rimbalzo offensivo."""
    return {"canestro": P[:, MADE] + P[:, AND1],
            "fallo": P[:, AND1] + P[:, FOUL],
            "rimbalzo_off": P[:, MISS_O]}


def metrics(name, P, y, v, ft, v_oreb):
    Y = np.eye(len(CLASSES))[y]
    pts_obs = expected_points(Y, v, ft, v_oreb)   # valore "pulito" dell'esito osservato
    pts_hat = expected_points(P, v, ft, v_oreb)
    gp, gy = groups_of(P), groups_of(Y)
    miss = (y == MISS_D) | (y == MISS_O)
    p_o_given_miss = P[:, MISS_O] / (P[:, MISS_D] + P[:, MISS_O])
    return {
        "modello": name,
        "log_loss": log_loss(y, P, labels=range(len(CLASSES))),
        "brier": np.mean(np.sum((P - Y) ** 2, axis=1)),
        "AUC_canestro": roc_auc_score(gy["canestro"], gp["canestro"]),
        "AUC_fallo": roc_auc_score(gy["fallo"], gp["fallo"]),
        "AUC_oreb": roc_auc_score(gy["rimbalzo_off"], gp["rimbalzo_off"]),
        "AUC_oreb_sugli_errori": roc_auc_score(y[miss] == MISS_O, p_o_given_miss[miss]),
        "punti_previsti_medi": pts_hat.mean(),
        "punti_osservati_medi": pts_obs.mean(),
        "RMSE_punti": np.sqrt(np.mean((pts_hat - pts_obs) ** 2)),
    }


def reliability(P, y, v, ft, v_oreb, n_bins=10):
    """Tabelle di calibrazione per decili: canestro, fallo, rimbalzo offensivo, punti."""
    Y = np.eye(len(CLASSES))[y]
    gp, gy = groups_of(P), groups_of(Y)
    gp["punti"] = expected_points(P, v, ft, v_oreb)
    gy["punti"] = expected_points(Y, v, ft, v_oreb)
    rows = {}
    for label in ["canestro", "fallo", "rimbalzo_off", "punti"]:
        pred, obs = gp[label], gy[label]
        bins = pd.qcut(pred, n_bins, labels=False, duplicates="drop")
        t = pd.DataFrame({"bin": bins, "prev": pred, "oss": obs}).groupby("bin").agg(
            n=("oss", "size"), previsto=("prev", "mean"), osservato=("oss", "mean"))
        rows[label] = t
    return rows


EN_NAMES = {"logistica": "logistic regression", "random_forest": "random forest"}
EN_TITLES = {"canestro": "Make probability", "fallo": "Foul probability",
             "rimbalzo_off": "Offensive rebound probability", "punti": "Expected points"}


def plot_reliability(tables, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("(matplotlib non installato: grafico saltato)")
        return
    keys = ["canestro", "fallo", "rimbalzo_off", "punti"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8.5))
    for ax, key in zip(axes.ravel(), keys):
        lo, hi = np.inf, -np.inf
        for name, tabs in tables.items():
            t = tabs[key]
            ax.plot(t["previsto"], t["osservato"], "o-", label=EN_NAMES.get(name, name))
            lo = min(lo, t["previsto"].min(), t["osservato"].min())
            hi = max(hi, t["previsto"].max(), t["osservato"].max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_title(EN_TITLES[key])
        ax.set_xlabel("predicted")
        ax.set_ylabel("observed")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"Grafico salvato: {path}")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", action="store_true",
                    help="aggiunge score_margin e sec_remaining alle feature")
    ap.add_argument("--no-reb-features", action="store_true",
                    help="senza le variabili sul rimbalzo (per il confronto)")
    ap.add_argument("--players", default=None,
                    help="blocchi di variabili dei giocatori, es. skill,touch,size,roles4; "
                         "none = senza; se assente, PLAYER_BLOCKS")
    ap.add_argument("--no-loo", action="store_true",
                    help="abilita' al tiro calcolata anche con la partita valutata (confronto)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    blocks = parse_blocks(args.players)
    tag = ("_context" if args.context else "") + ("_noreb" if args.no_reb_features else "") \
        + ("_pl-" + "-".join(blocks) if blocks else "") + ("_noloo" if args.no_loo else "")

    report = []
    df = clean_features(load_shots(), report)
    if blocks:
        from player_features import add_player_features, describe
        df = add_player_features(df, loo=not args.no_loo)
        report.append("Variabili dei giocatori: " + ", ".join(blocks)
                      + (" (abilita' CON la partita valutata)" if args.no_loo else ""))
        report.append(describe(df))
    ft, ft_made, ft_att = estimate_ft_pct(df)
    v_oreb = load_v_oreb()
    features = model_features(blocks, rebound=not args.no_reb_features, context=args.context)

    print("=" * 60)
    print(f"DATASET DEI TIRI {tag}")
    print("=" * 60)
    for line in report:
        print(line)
    print(f"Righe: {len(df):,}   partite: {df['game_id'].nunique()}")
    print("Classi:", {c: int((df['y'] == i).sum()) for i, c in enumerate(CLASSES)})
    miss = df["outcome"] == "shot_missed"
    print(f"Tiri sbagliati: {miss.sum():,}   rimbalzo offensivo: {(df['y'] == MISS_O).sum():,} "
          f"({(df.loc[miss, 'y'] == MISS_O).mean():.1%})   senza rimbalzo: "
          f"{df.loc[miss, 'oreb'].isna().sum()}")
    print(f"FT% stimata: {ft:.3f}  ({ft_made}/{ft_att} liberi)")
    print(f"V_oreb (da oreb_value.py): {v_oreb:.3f} punti")
    print(f"Variabili ({len(features)}): {', '.join(features)}")
    if not args.no_reb_features:
        print("\nVariabili sul rimbalzo nei tiri sbagliati (media per esito):")
        print(df[miss].groupby(df.loc[miss, "y"].map({MISS_D: "rimbalzo difesa",
                                                      MISS_O: "rimbalzo attacco"}))
              [REB_FEATURES].mean().round(2).to_string())
    print("\nrelease_method:")
    print(df["release_method"].value_counts(dropna=False).to_string())

    X, y, v, g = df[features], df["y"].to_numpy(), df["v"].to_numpy(), df["game_id"]

    # Modello nullo: frequenze delle classi (stesso split per partita)
    P_null = np.zeros((len(y), len(CLASSES)))
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, g):
        P_null[te] = np.bincount(y[tr], minlength=len(CLASSES)) / len(tr)
    P_null = normalize(P_null)

    print("\nAddestramento (5 fold per partita)... ", end="", flush=True)
    P_log = oof_predict(lambda: make_logit(features), X, y, g)
    print("logistica fatta... ", end="", flush=True)
    P_rf = oof_predict(make_forest, X, y, g)
    print("random forest fatta.")

    res = pd.DataFrame([metrics("nullo", P_null, y, v, ft, v_oreb),
                        metrics("logistica", P_log, y, v, ft, v_oreb),
                        metrics("random_forest", P_rf, y, v, ft, v_oreb)])
    print("\n" + "=" * 60)
    print("METRICHE (fuori campione, per partita)")
    print("=" * 60)
    print(res.round(4).T.to_string(header=False))
    res.to_csv(OUT / f"metrics{tag}.csv", index=False)

    tables = {"logistica": reliability(P_log, y, v, ft, v_oreb),
              "random_forest": reliability(P_rf, y, v, ft, v_oreb)}
    print("\n" + "=" * 60)
    print("CALIBRAZIONE PER DECILI (previsto vs osservato)")
    print("=" * 60)
    for name, tabs in tables.items():
        for key, t in tabs.items():
            print(f"\n{name} - {key}")
            print(t.round(3).to_string())
    plot_reliability(tables, OUT / f"reliability{tag}.png")

    # Quanto vale il rimbalzo offensivo nel valore del tiro
    contrib = P_rf[:, MISS_O] * v_oreb
    print("\nContributo del rimbalzo offensivo a R (random forest): media "
          f"{contrib.mean():.3f}, 10%-90%: {np.percentile(contrib, 10):.3f}-"
          f"{np.percentile(contrib, 90):.3f} punti")

    # Previsioni out-of-fold salvate per i passi successivi
    out = df[["game_id", "chance_id", "y", "v"]].copy()
    for name, P in [("log", P_log), ("rf", P_rf)]:
        for i, c in enumerate(CLASSES):
            out[f"p_{c}_{name}"] = P[:, i]
        out[f"R_{name}"] = expected_points(P, v, ft, v_oreb)
    out.to_csv(OUT / f"oof_predictions{tag}.csv", index=False)
    print(f"\nFile scritti in {OUT}/")


if __name__ == "__main__":
    main()
