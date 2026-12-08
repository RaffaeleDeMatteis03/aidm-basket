"""Fase 3, passo 1: spazio degli stati finito (k-means x cronometro) per il modello di decisione.

Cosa fa
-------
1. Legge gli stati (states.csv, solo le colonne che servono) e il valore del tiro
   (states_scored.csv: foresta finale R_rf e logistica R_log). Con --extra-R aggiunge
   altri valori del tiro calcolati sugli stessi stati, per gli esperimenti:
     M0      il modello senza variabili dei giocatori (states_scored_M0.csv), per vedere
             cosa cambia con il modello finale M2;
     rf10_5  la foresta con la log-loss migliore (states_scored_rf10_5.csv, da
             score_states.py --forest 10 5), per il confronto tra modelli del tiro.
   I cluster non dipendono dal valore del tiro: tutti gli R condividono le stesse celle
   e le stesse transizioni.
2. Tempo tau = secondi interi rimasti sul cronometro dei 24, contati dalla fine
   dell'azione: tau = parte intera del cronometro all'istante finale + secondi mancanti
   alla fine (al massimo 24). Cosi' tra due stati consecutivi tau scende sempre di 1.
   Se un'azione ha piu' stati a 24, si tiene solo l'ultimo (l'inizio vero del possesso).
3. Tiro sempre disponibile negli istanti in cui si e' tirato davvero: R ricalcolato dalle
   probabilita' del modello, con la stessa formula della fase 2.
4. Ruolo di ogni stato:
   - "decisione": il giocatore puo' scegliere tra tirare e aspettare. Sono tutti gli stati,
     tranne l'istante finale delle azioni chiuse da palla persa o fallo personale;
   - per ogni stato di decisione in cui si e' aspettato (non l'ultimo dell'azione), dove si
     arriva un secondo dopo: un cluster, "palla persa" (TO) o "fallo personale" (PF).
5. k-means sulle variabili della situazione in campo, standardizzate e poi pesate: le due
   variabili della difesa (distanza del difensore piu' vicino, difensori piu' vicini al
   canestro) contano il doppio. Il peso e' scelto con il criterio misurato della sensibilita' delle celle
   (cells_sensitivity.py: errore del valore di aspettare sui punti reali, partite escluse);
   --weights "" toglie i pesi. Con --scan, i controlli per scegliere k: inerzia, quota di
   passaggi che restano nello stesso cluster (diagonale), celle (cluster, tau) con pochi dati.
6. Con --k salva la tabella degli stati con il cluster, i centri dei cluster e il disegno
   dei centri sul campo.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/build_mdp.py --scan > results/phase3/build_scan.txt      # confronto dei k
    python src/build_mdp.py --k 12 > results/phase3/build_k12.txt       # k scelto: salva
    (di default --extra-R M0,rf10_5: i file che mancano vengono saltati con un avviso;
     di default --weights def_dist1=2,n_def_closer_to_basket=2)

Scrive (con --k) in results/phase3/:
    mdp_states_k{k}.csv     uno stato di decisione per riga: chiavi, tau, cluster, R
                            (R_rf, R_log e quelli di --extra-R, per esempio R_M0),
                            tiro disponibile, tiro preso, dove si arriva dopo 1 s
    clusters_k{k}.csv       centri dei cluster nelle unita' originali e frequenze
    clusters_k{k}.png       centri dei cluster disegnati sul campo
    kmeans_k{k}.joblib      scaler, pesi e k-means (servono per lo strumento finale:
                            cluster = kmeans.predict(scaler.transform(X) * weights))
"""
import argparse
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import sklearn
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path("data/processed")
OUT = Path("results/phase3")
SEED = 0
T = 24
K_SCAN = [8, 12, 16, 24, 32]
MIN_CELL = 30          # passaggi per cella (cluster, tau) sotto cui la stima e' fragile

# Variabili della situazione in campo usate dal k-means
CLUSTER_FEATURES = ["ball_x", "ball_y", "dist_basket", "def_dist1", "mate_open_best",
                    "mate_open_none", "n_def_closer_to_basket", "has_ball", "frontcourt"]
DEFAULT_WEIGHTS = "def_dist1=2,n_def_closer_to_basket=2"     # scelti con cells_sensitivity.py
STATE_COLS = ["game_id", "chance_id", "t_to_end", "outcome", "foul_type", "ball_x", "ball_y",
              "dist_basket", "def_dist1", "mate_open_best", "n_def_closer_to_basket",
              "has_ball", "frontcourt"]
CLASSES = ["missed_dreb", "missed_oreb", "made", "and_one", "fouled"]

# Valori del tiro aggiuntivi: nome nel modello -> (file, suffisso delle colonne nel file)
EXTRA_R = {"M0": ("states_scored_M0.csv", "rf"),
           "rf10_5": ("states_scored_rf10_5.csv", "rf10_5")}


def section(title):
    print("\n" + "=" * 68)
    print(title)
    print("=" * 68)


# ---------------------------------------------------------------------------
# Valore del tiro
# ---------------------------------------------------------------------------
def implied_ft_voreb(df, m):
    """FT% e V_oreb usati nella fase 2, ricavati dalle righe dove R e' gia' calcolato.

    R = p_oreb*V_oreb + p_made*v + p_and1*(v + f) + p_fouled*v*f: con due incognite
    (f, V_oreb) e migliaia di righe, i minimi quadrati le ritrovano esattamente."""
    ok = df[f"R_{m}"].notna()
    d = df[ok]
    v = d["v_hyp"].to_numpy(float)
    po, pm, pa, pf = (d[f"p_{c}_{m}"].to_numpy() for c in ["missed_oreb", "made", "and_one", "fouled"])
    y = d[f"R_{m}"].to_numpy() - pm * v - pa * v
    X = np.column_stack([pa + pf * v, po])
    (f, vo), *_ = np.linalg.lstsq(X, y, rcond=None)
    err = np.abs(X @ np.array([f, vo]) - y).max()
    return float(f), float(vo), float(err)


def fill_true_shots(df, m):
    """Negli istanti dei tiri veri il tiro e' disponibile: R dalle probabilita'."""
    f, vo, err = implied_ft_voreb(df, m)
    miss = (df["shot_taken"] == 1) & df[f"R_{m}"].isna()
    v = df.loc[miss, "v_hyp"].to_numpy(float)
    p = {c: df.loc[miss, f"p_{c}_{m}"].to_numpy() for c in CLASSES}
    df.loc[miss, f"R_{m}"] = (p["missed_oreb"] * vo + p["made"] * v
                              + p["and_one"] * (v + f) + p["fouled"] * v * f)
    return int(miss.sum()), f, vo, err


# ---------------------------------------------------------------------------
# Dati
# ---------------------------------------------------------------------------
def load(extra):
    st = pd.read_csv(DATA / "states.csv", usecols=STATE_COLS, low_memory=False)
    sc = pd.read_csv(DATA / "states_scored.csv")
    keys = ["chance_id", "t_to_end"]
    df = st.merge(sc.drop(columns=["game_id"]), on=keys, how="inner", validate="one_to_one")
    if len(df) != len(st):
        raise ValueError(f"states.csv e states_scored.csv non combaciano: {len(st)} vs {len(df)}")
    models = ["rf", "log"]
    for name in extra:
        if name not in EXTRA_R:
            raise ValueError(f"--extra-R: '{name}' sconosciuto (possibili: {', '.join(EXTRA_R)})")
        fname, src = EXTRA_R[name]
        path = DATA / fname
        if not path.exists():
            print(f"AVVISO: {path} non trovato, R_{name} saltato")
            continue
        cols = [f"p_{c}_{src}" for c in CLASSES] + [f"R_{src}"]
        a = pd.read_csv(path, usecols=keys + cols)
        a = a.rename(columns={c: c[: -len(src)] + name for c in cols})
        df = df.merge(a, on=keys, how="left", validate="one_to_one")
        if df[f"p_made_{name}"].isna().any():
            raise ValueError(f"{fname}: {df[f'p_made_{name}'].isna().sum()} stati senza previsione")
        models.append(name)
    return df, models


def add_tau(df):
    """tau ancorato alla fine dell'azione; un solo stato a 24 per azione."""
    term = df.loc[df["t_to_end"] == 0].set_index("chance_id")["shot_clock_clean"]
    base = np.floor(df["chance_id"].map(term))
    if base.isna().any():
        raise ValueError("azioni senza stato finale")
    df["tau"] = np.minimum(T, base + df["t_to_end"]).astype(int)
    # piu' stati a 24 nella stessa azione: si tiene il piu' vicino alla fine
    at24 = df["tau"] == T
    last24 = df[at24].groupby("chance_id")["t_to_end"].transform("min")
    drop = at24 & (df["t_to_end"] > last24.reindex(df.index))
    n_drop = int(drop.sum())
    df = df[~drop].copy()
    return df, n_drop, float((np.floor(df["shot_clock_clean"]) != df["tau"]).mean())


def add_roles(df):
    """Esito finale, stati di decisione e dove si arriva dopo 1 secondo."""
    end = df.loc[df["t_to_end"] == 0].set_index("chance_id")
    kind = np.select([end["outcome"].isin(["shot_made", "shot_missed"]),
                      (end["outcome"] == "foul") & (end["foul_type"] == "shooting"),
                      end["outcome"] == "turnover",
                      (end["outcome"] == "foul") & (end["foul_type"] == "personal")],
                     ["shot", "shot", "TO", "PF"], default="?")
    if (kind == "?").any():
        raise ValueError(f"esiti finali non riconosciuti: {(kind == '?').sum()}")
    df["end_kind"] = df["chance_id"].map(pd.Series(kind, index=end.index))
    absorbing_end = (df["t_to_end"] == 0) & df["end_kind"].isin(["TO", "PF"])
    df["decision"] = ~absorbing_end
    df = df.sort_values(["chance_id", "t_to_end"], ascending=[True, False]).reset_index(drop=True)
    nxt = df.shift(-1)
    same = nxt["chance_id"].eq(df["chance_id"])
    if not (nxt.loc[same, "tau"] == df.loc[same, "tau"] - 1).all():
        raise ValueError("tau non scende di 1 tra stati consecutivi")
    df["next_kind"] = np.where(~same, "none",
                               np.where(nxt["decision"].fillna(False).astype(bool), "cluster",
                                        nxt["end_kind"]))
    df["next_pos"] = np.where(same, df.index + 1, -1)
    return df


def feature_matrix(df):
    X = df[[c for c in CLUSTER_FEATURES if c != "mate_open_none"]].copy()
    X["mate_open_none"] = df["mate_open_best"].isna().astype(int)
    X["mate_open_best"] = df["mate_open_best"].fillna(0.0)
    X = X[CLUSTER_FEATURES]
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(X[c].median())
    return X


# ---------------------------------------------------------------------------
# Controlli per scegliere k
# ---------------------------------------------------------------------------
def diagnostics(dec, labels, k):
    lab = pd.Series(labels, index=dec.index)
    waited = dec[dec["next_kind"] != "none"]
    to_cl = waited[waited["next_kind"] == "cluster"]
    stay = (lab.loc[to_cl.index].to_numpy() == lab.reindex(to_cl["next_pos"]).to_numpy()).mean()
    counts = (waited.assign(c=lab.loc[waited.index])
              .groupby(["tau", "c"]).size()
              .reindex(pd.MultiIndex.from_product([range(1, T + 1), range(k)]), fill_value=0))
    by_tau = counts.groupby(level=0)
    return dict(stay=stay,
                cells_lt=float((counts < MIN_CELL).mean()),
                cells_zero=float((counts == 0).mean()),
                median_cell=float(counts.median()),
                min_tau1=int(by_tau.min().loc[1]), min_tau2=int(by_tau.min().loc[2]),
                smallest_cluster=float(lab.value_counts(normalize=True).min()))


def parse_weights(text):
    """'a=2,b=2' -> vettore dei pesi nell'ordine di CLUSTER_FEATURES (1 dove non indicato)."""
    w = {}
    for item in [x for x in text.split(",") if x.strip()]:
        name, val = item.split("=")
        if name.strip() not in CLUSTER_FEATURES:
            raise ValueError(f"--weights: variabile sconosciuta '{name}'")
        w[name.strip()] = float(val)
    return np.array([w.get(c, 1.0) for c in CLUSTER_FEATURES]), w


def fit_kmeans(Z, k):
    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)


# ---------------------------------------------------------------------------
# Disegno del campo
# ---------------------------------------------------------------------------
def draw_half_court(ax):
    """Meta' campo d'attacco, canestro a (5.25, 25) ft, coordinate in piedi."""
    kw = dict(color="0.55", lw=1)
    ax.plot([0, 47, 47, 0, 0], [0, 0, 50, 50, 0], **kw)                 # bordo
    ax.plot([0, 19, 19, 0], [17, 17, 33, 33], **kw)                    # area
    th = np.linspace(np.arcsin(-22 / 23.75), np.arcsin(22 / 23.75), 200)
    ax.plot(5.25 + 23.75 * np.cos(th), 25 + 23.75 * np.sin(th), **kw)  # arco da 3
    xc = 5.25 + 23.75 * np.cos(np.arcsin(22 / 23.75))
    ax.plot([0, xc], [3, 3], **kw)
    ax.plot([0, xc], [47, 47], **kw)
    ax.add_patch(plt.Circle((5.25, 25), 0.75, fill=False, color="0.3", lw=1.2))
    ax.plot([4, 4], [22, 28], color="0.3", lw=2)                       # tabellone
    ax.set_xlim(-1, 48)
    ax.set_ylim(-1, 51)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_centers(centers, path, k):
    fig, ax = plt.subplots(figsize=(8, 8.4))
    draw_half_court(ax)
    front = centers[centers["frontcourt"] >= 0.5]
    sc = ax.scatter(front["ball_x"], front["ball_y"], s=4000 * front["share"],
                    c=front["def_dist1"], cmap="viridis", alpha=0.75, edgecolor="k")
    for c, r in front.iterrows():
        ax.annotate(str(c), (r["ball_x"], r["ball_y"]), ha="center", va="center",
                    fontsize=9, weight="bold", color="w")
    cb = fig.colorbar(sc, ax=ax, shrink=0.6)
    cb.set_label("distance of the closest defender (ft)")
    back = centers[centers["frontcourt"] < 0.5]
    ax.set_title(f"k-means centres (k = {k}): ball position, size = share of states\n"
                 f"{len(back)} back-court cluster(s) not shown", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--scan", action="store_true", help="confronta i valori di k")
    g.add_argument("--k", type=int, help="k scelto: salva i risultati")
    ap.add_argument("--extra-R", default="M0,rf10_5",
                    help="altri valori del tiro, separati da virgole ('' = nessuno)")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS,
                    help="pesi delle variabili del k-means, es. 'def_dist1=2' ('' = tutti 1)")
    args = ap.parse_args()
    wvec, wdict = parse_weights(args.weights)
    OUT.mkdir(parents=True, exist_ok=True)

    extra = [x for x in args.extra_R.split(",") if x]
    df, models = load(extra)
    section("1. Dati")
    print(f"Stati: {len(df):,}  azioni: {df['chance_id'].nunique():,}  partite: {df['game_id'].nunique()}")
    print(f"Valori del tiro disponibili: {', '.join('R_' + m for m in models)}")
    base = df["R_rf"].notna()
    for m in models[1:]:
        other = df[f"R_{m}"].notna()
        print(f"  R_{m}: tiro disponibile negli stessi stati di R_rf: {(base == other).mean():.2%} "
              f"(deve essere 100%)")

    df, n_drop, changed = add_tau(df)
    section("2. Tempo tau (ancorato alla fine dell'azione)")
    print(f"Stati a 24 s doppi rimossi: {n_drop}")
    print(f"Stati in cui tau differisce dalla parte intera di shot_clock_clean: {changed:.1%}")

    for m in models:
        n, f, vo, err = fill_true_shots(df, m)
        print(f"R_{m}: tiri veri resi disponibili {n} "
              f"(FT% {f:.3f}, V_oreb {vo:.3f}, errore massimo di ricostruzione {err:.1e})")
    df.loc[df["shot_taken"] == 1, "shot_available"] = 1

    df = add_roles(df)
    dec = df[df["decision"]]
    section("3. Ruoli degli stati")
    print(f"Stati di decisione: {len(dec):,}   istanti finali di palla persa / fallo personale: "
          f"{(~df['decision']).sum():,}")
    print("\nDove si arriva aspettando un secondo (stati di decisione non finali):")
    print(dec["next_kind"].value_counts().to_string())
    w = dec[dec["next_kind"] != "none"]
    print("\nPassaggi per tau (da tau a tau-1):")
    print(w.groupby("tau").size().to_string())
    print("\nEsiti per tau dei passaggi: quota verso palla persa e fallo personale")
    print(pd.crosstab(w["tau"], w["next_kind"], normalize="index")[["TO", "PF"]].round(3).to_string())

    X = feature_matrix(dec)
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X) * wvec
    print(f"\nk-means su {len(CLUSTER_FEATURES)} variabili standardizzate; pesi diversi da 1: "
          f"{wdict if wdict else 'nessuno'}")

    if args.scan:
        section("4. Scelta di k")
        print("Controlli (passaggi = stati in cui si e' aspettato):")
        print("  inerzia/stato : distanza media al quadrato dal centro (scende sempre con k)")
        print("  resta         : quota di passaggi che restano nello stesso cluster (diagonale)")
        print(f"  celle<{MIN_CELL}     : quota di celle (cluster, tau) con meno di {MIN_CELL} passaggi")
        print("  min tau1/tau2 : passaggi nella cella piu' povera a tau = 1 e 2")
        print("  silhouette    : separazione dei gruppi (da -1 a 1, su 20.000 stati)\n")
        rng = np.random.default_rng(SEED)
        sample = rng.choice(len(Z), size=min(20_000, len(Z)), replace=False)
        rows = []
        for k in K_SCAN:
            km = fit_kmeans(Z, k)
            d = diagnostics(dec, km.labels_, k)
            # working_memory: le distanze si calcolano a blocchi di ~128 MB (stesso risultato)
            with sklearn.config_context(working_memory=128):
                sil = silhouette_score(Z[sample], km.labels_[sample])
            d.update(k=k, inertia=km.inertia_ / len(Z), silhouette=sil)
            rows.append(d)
            print(f"  k = {k:2d} fatto", flush=True)
        t = pd.DataFrame(rows).set_index("k")[
            ["inertia", "silhouette", "stay", "cells_lt", "cells_zero", "median_cell",
             "min_tau1", "min_tau2", "smallest_cluster"]]
        t.columns = ["inerzia/stato", "silhouette", "resta", f"celle<{MIN_CELL}", "celle vuote",
                     "cella mediana", "min tau1", "min tau2", "cluster piu' piccolo"]
        print()
        print(t.round(3).to_string())
        t.to_csv(OUT / "build_scan.csv")
        return

    k = args.k
    km = fit_kmeans(Z, k)
    dec = dec.assign(cluster=km.labels_)
    d = diagnostics(dec, km.labels_, k)
    section(f"4. k = {k}")
    print(f"inerzia/stato {km.inertia_ / len(Z):.3f}   resta {d['stay']:.3f}   "
          f"celle<{MIN_CELL} {d['cells_lt']:.1%}   celle vuote {d['cells_zero']:.1%}")

    # cluster dello stato di arrivo
    lab = pd.Series(km.labels_, index=dec.index)
    dec["next_cluster"] = np.where(dec["next_kind"] == "cluster",
                                   lab.reindex(dec["next_pos"]).to_numpy(), -1)
    dec["next_cluster"] = dec["next_cluster"].fillna(-1).astype(int)

    # centri nelle unita' originali e profilo dei cluster
    prof = X.assign(cluster=km.labels_).groupby("cluster").mean()
    prof["share"] = pd.Series(km.labels_).value_counts(normalize=True).sort_index()
    prof["shot_available"] = dec.groupby("cluster")["shot_available"].mean()
    prof["shot_taken"] = dec.groupby("cluster")["shot_taken"].mean()
    prof["R_rf_mean"] = dec.groupby("cluster")["R_rf"].mean()
    w = dec[dec["next_kind"] != "none"]
    prof["p_TO"] = w.groupby("cluster")["next_kind"].apply(lambda s: (s == "TO").mean())
    prof["p_PF"] = w.groupby("cluster")["next_kind"].apply(lambda s: (s == "PF").mean())
    prof["p_stay"] = (w[w["next_kind"] == "cluster"]
                      .pipe(lambda x: (x["cluster"] == x["next_cluster"]).groupby(x["cluster"]).mean()))
    prof = prof.sort_values(["frontcourt", "dist_basket"], ascending=[False, True])
    section("5. Profilo dei cluster (medie; ordinati per distanza dal canestro)")
    print(prof.round(2).to_string())

    keep = ["game_id", "chance_id", "t_to_end", "tau", "cluster", "shot_available", "shot_taken",
            "end_kind", "next_kind", "next_cluster"] + [f"R_{m}" for m in models]
    dec[keep].to_csv(OUT / f"mdp_states_k{k}.csv", index=False)
    prof.to_csv(OUT / f"clusters_k{k}.csv")
    joblib.dump({"scaler": scaler, "kmeans": km, "features": CLUSTER_FEATURES, "weights": wvec},
                OUT / f"kmeans_k{k}.joblib")
    plot_centers(prof, OUT / f"clusters_k{k}.png", k)
    print(f"\nScritti in {OUT}: mdp_states_k{k}.csv, clusters_k{k}.csv, "
          f"clusters_k{k}.png, kmeans_k{k}.joblib")


if __name__ == "__main__":
    main()
