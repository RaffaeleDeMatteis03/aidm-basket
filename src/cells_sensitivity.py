"""Sensibilita' delle celle: sensibilita' del modello di decisione a come si costruiscono le celle.

Le celle (tau, cluster) dipendono da tre scelte:
    k       numero di cluster del k-means (base 12)
    alpha   ammorbidimento delle transizioni (base 20): quanto le celle con pochi dati
            prendono in prestito dai secondi vicini e dal cluster su tutti i secondi
    variabili (e pesi) con cui il k-means descrive la situazione in campo (base: le 9
            di build_mdp.py, tutte con peso 1)
Prima erano scelte "a giudizio". Qui sono scelte con un criterio MISURATO, deciso prima di
vedere i risultati:

Criterio. Il compito delle celle e' prevedere cosa succede se si aspetta. Per ogni
configurazione, sulle 80 partite di addestramento si stimano le transizioni e il valore
di aspettare se si continua a giocare come i giocatori (C_oss, la quantita' che il giudice dei punti reali ha
trovato calibrata sui punti reali); sulle 20 partite escluse si misura l'errore
quadratico medio tra C_oss della cella e i punti realmente segnati dall'azione, negli
stati in cui il giocatore ha aspettato. 5 gruppi di partite, come in solve_mdp.py.
Riferimento: k = 1 (le celle sono solo i secondi rimasti). Le differenze tra
configurazioni sono appaiate (stesse partite) con bootstrap sulle partite.
Regola: una configurazione sostituisce quella di base solo se il suo errore e' piu'
basso con l'intervallo al 95% della differenza tutto sotto lo zero; altrimenti si tiene
la base (piu' semplice e gia' descritta).

Per ogni configurazione si riportano anche i risultati principali della politica ottima e del confronto tra politiche (soglia media
a 12 e a 4 secondi, ottima - soglia fissa, ottima - osservata, fuori campione), per
vedere se le conclusioni dipendono dalla scelta.

Configurazioni (--part sceglie quali; la base c'e' sempre; --part all = k, alpha, features):
    k         k = 1, 8, 16, 24
    alpha     alpha = 1, 5, 50, 100 (alpha = 0 non e' definito: nelle celle senza
              transizioni non ci sarebbe nessuna probabilita'; 1 = quasi nessun ammorbidimento)
    features  B solo la palla (ball_x, ball_y, dist_basket, has_ball, frontcourt)
              C base + spaziature (def_dist2, mate_open_mean)
              D base con le variabili della difesa a peso 2 (def_dist1, n_def_closer_to_basket)
              E base con la posizione della palla a peso 2 (ball_x, ball_y, dist_basket)
    roles     iper-ruolo del portatore (player_roles.py, k = 4) dentro la cella: celle D x ruolo,
              D con k = 8 x ruolo, solo secondi x ruolo; riferimento = celle D (quelle in uso)

La base qui e' la configurazione di partenza (9 variabili, pesi 1), il riferimento
rispetto a cui si misurano le alternative. Con l'esito di questo esperimento, build_mdp.py usa ora "D".

Uso (dalla cartella aidm-basket, con l'ambiente attivato; dopo build_mdp.py --k 12):
    python src/cells_sensitivity.py > results/blockB/cells_sensitivity.txt
    (oppure a pezzi: --part k, --part alpha, --part features)
Opzioni: --min-prop 0.05, --n-boot 500 (confronto tra politiche), --n-boot-crit 1000 (criterio).
Scrive results/blockB/cells_sensitivity_<part>.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from bellman import evaluate_policy
from solve_mdp import (N_FOLDS, SEED, T, Cells, absorb_table, apply_min_prop, realized_value,
                       run_e4, smooth, solve, transition_counts)

DATA = Path("data/processed")
P3 = Path("results/phase3")
OUT = Path("results/blockB")
BASE_FEATURES = ["ball_x", "ball_y", "dist_basket", "def_dist1", "mate_open_best",
                 "mate_open_none", "n_def_closer_to_basket", "has_ball", "frontcourt"]
EXTRA_FEATURES = ["def_dist2", "mate_open_mean"]

# nome -> (k, alpha, variabili, pesi)
BASE = dict(k=12, alpha=20.0, feats=BASE_FEATURES, w={})
CONFIGS = {
    "base (k=12, alpha=20)": BASE,
    "k=1 (solo secondi)": dict(BASE, k=1),
    "k=8": dict(BASE, k=8),
    "k=16": dict(BASE, k=16),
    "k=24": dict(BASE, k=24),
    "alpha=1": dict(BASE, alpha=1.0),
    "alpha=5": dict(BASE, alpha=5.0),
    "alpha=50": dict(BASE, alpha=50.0),
    "alpha=100": dict(BASE, alpha=100.0),
    "B solo palla": dict(BASE, feats=["ball_x", "ball_y", "dist_basket", "has_ball", "frontcourt"]),
    "C + spaziature": dict(BASE, feats=BASE_FEATURES + EXTRA_FEATURES),
    "D difesa x2": dict(BASE, w={"def_dist1": 2.0, "n_def_closer_to_basket": 2.0}),
    "E posizione x2": dict(BASE, w={"ball_x": 2.0, "ball_y": 2.0, "dist_basket": 2.0}),
}
# Iper-ruoli (player_roles.py, k = 4): la cella diventa (secondi, cluster, ruolo del portatore).
# Riferimento: le celle attuali D (difesa x2), quelle usate da build_mdp.py.
D_W = {"def_dist1": 2.0, "n_def_closer_to_basket": 2.0}
N_ROLES = 4
CONFIGS.update({
    "D + ruolo portatore": dict(BASE, w=D_W, roles=True),
    "D k=8 + ruolo portatore": dict(BASE, k=8, w=D_W, roles=True),
    "solo secondi + ruolo": dict(BASE, k=1, roles=True),
})
PARTS = {"k": ["k=1 (solo secondi)", "k=8", "k=16", "k=24"],
         "alpha": ["alpha=1", "alpha=5", "alpha=50", "alpha=100"],
         "features": ["B solo palla", "C + spaziature", "D difesa x2", "E posizione x2"],
         "roles": ["D difesa x2", "D + ruolo portatore", "D k=8 + ruolo portatore",
                   "k=1 (solo secondi)", "solo secondi + ruolo"]}
REFERENCE = {"roles": "D difesa x2"}        # per le altre parti: la base


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def load(min_prop, prop_model):
    df = pd.read_csv(P3 / "mdp_states_k12.csv")
    df = df.rename(columns={"cluster": "cluster_file", "next_cluster": "next_cluster_file"})
    head = pd.read_csv(DATA / "states.csv", nrows=0).columns
    want = sorted({c for c in BASE_FEATURES + EXTRA_FEATURES if c != "mate_open_none"})
    missing = [c for c in want if c not in head]
    if missing:
        print(f"AVVISO: colonne assenti in states.csv: {missing}")
    extra = ["handler_id"] if "handler_id" in head else []
    st = pd.read_csv(DATA / "states.csv",
                     usecols=["chance_id", "t_to_end"] + [c for c in want if c in head] + extra,
                     low_memory=False)
    df = df.merge(st, on=["chance_id", "t_to_end"], how="left", validate="one_to_one")
    # iper-ruolo del portatore (k = 4); N_ROLES = giocatore senza ruolo
    roles_path = DATA / "player_roles.csv"
    if extra and roles_path.exists():
        roles = pd.read_csv(roles_path, usecols=["player_id", f"role_k{N_ROLES}"]).set_index("player_id")
        hid = pd.to_numeric(df["handler_id"], errors="coerce")
        df["role"] = hid.map(roles[f"role_k{N_ROLES}"]).fillna(N_ROLES).astype(int)
    else:
        df["role"] = -1
    pr = pd.read_csv(P3 / "propensity.csv", usecols=["chance_id", "t_to_end", f"p_shot_{prop_model}"])
    df = df.merge(pr, on=["chance_id", "t_to_end"], how="left")
    prop = df[f"p_shot_{prop_model}"].fillna(0.0)
    df = apply_min_prop(df, "R_rf", prop, min_prop)
    return df, missing


def feature_matrix(df, feats):
    X = pd.DataFrame(index=df.index)
    for c in feats:
        if c == "mate_open_none":
            X[c] = df["mate_open_best"].isna().astype(int)
        elif c in ("mate_open_best", "mate_open_mean"):
            X[c] = df[c].fillna(0.0)                  # nessun compagno entro 28 ft
        else:
            X[c] = df[c].fillna(df[c].median())
    return X


def labels_for(df, cfg):
    if cfg["k"] == 1:
        lab = np.zeros(len(df), dtype=int)
    else:
        X = feature_matrix(df, cfg["feats"])
        Z = StandardScaler().fit_transform(X)
        for i, c in enumerate(X.columns):
            Z[:, i] *= cfg["w"].get(c, 1.0)
        lab = KMeans(n_clusters=cfg["k"], n_init=10, random_state=SEED).fit(Z).labels_
    if cfg.get("roles"):
        if (df["role"] < 0).any():
            raise SystemExit("ruoli dei giocatori non disponibili (handler_id o player_roles.csv)")
        lab = lab * (N_ROLES + 1) + df["role"].to_numpy()        # +1: giocatore senza ruolo
        _, lab = np.unique(lab, return_inverse=True)              # numeri consecutivi
    return lab


def with_clusters(df, labels):
    """Cluster dello stato e cluster dello stato di decisione un secondo dopo."""
    d = df.copy()
    d["cluster"] = labels
    nxt = pd.Series(labels, index=pd.MultiIndex.from_arrays([d["chance_id"], d["tau"]]))
    key = pd.MultiIndex.from_arrays([d["chance_id"], d["tau"] - 1])
    nc = nxt.reindex(key).to_numpy()
    isc = (d["next_kind"] == "cluster").to_numpy()
    if np.isnan(nc[isc].astype(float)).any():
        raise SystemExit("stato successivo non trovato per alcune transizioni")
    d["next_cluster"] = np.where(isc, nc, -1).astype(int)
    return d


def criterion(d, k, A, alpha):
    """Errore quadratico di C_oss (cella, dalle altre partite) sui punti reali, stati di attesa."""
    pred = pd.Series(np.nan, index=d.index)
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(d, groups=d["game_id"]):
        dtr, dte = d.iloc[tr], d.iloc[te]
        cells = Cells(dtr, "R_rf")
        P = smooth(transition_counts(dtr, k), alpha)
        _, C_obs, _ = evaluate_policy(cells.R_by_cell(), cells.shoot_by_cell(dtr["shot_taken"] == 1),
                                      P, A, T)
        pred.loc[dte.index] = C_obs[dte["tau"].to_numpy(), dte["cluster"].to_numpy()]
    w = d["shot_taken"] == 0
    res = d.loc[w, "Y"] - pred[w]                    # residuo: punti reali - C_oss
    by_game = pd.DataFrame({"sse": res ** 2, "res": res, "game": d.loc[w, "game_id"]}).groupby(
        "game").agg(sse=("sse", "sum"), res=("res", "sum"), count=("sse", "count"))
    return (res ** 2).mean(), res.mean(), by_game


def summary(d, k, A, alpha, n_boot):
    cells, P, V, C, share = solve(d, "R_rf", k, A, alpha)
    n_cell = np.zeros((T + 1, k))
    np.add.at(n_cell, (d["tau"].to_numpy(), d["cluster"].to_numpy()), 1)
    w = np.maximum(n_cell, 1e-9)
    res, _, _, h_b = run_e4(d, "R_rf", k, A, alpha, n_cell, n_boot, cells, P, C)
    w_tr = d[d["next_kind"] != "none"]
    cnt = w_tr.groupby(["tau", "cluster"]).size()
    return {"soglia 12 s": np.average(C[12], weights=w[12]),
            "soglia 4 s": np.average(C[4], weights=w[4]),
            "ottima": res.loc["ottima", "fuori campione"],
            "ottima - soglia fissa": res.loc["soglia fissa", "ottima meno questa"],
            "IC fissa lo": res.loc["soglia fissa", "IC diff 2,5%"],
            "IC fissa hi": res.loc["soglia fissa", "IC diff 97,5%"],
            "ottima - osservata": res.loc["osservata", "ottima meno questa"],
            "celle <30": float((cnt.reindex(pd.MultiIndex.from_product(
                [range(1, T + 1), range(k)]), fill_value=0) < 30).mean()),
            "soglia fissa": h_b}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["all", "k", "alpha", "features", "roles"])
    ap.add_argument("--min-prop", type=float, default=0.05)
    ap.add_argument("--prop", default="rf")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--n-boot-crit", type=int, default=1000)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df, missing = load(args.min_prop, args.prop)
    v_oreb = json.loads(Path("results/phase2/oreb_value.json").read_text())["V_oreb"]
    v_pf = json.loads((P3 / "pf_value.json").read_text())["V_pf_by_tau"]
    A = absorb_table(v_pf)
    df["Y"] = df["chance_id"].map(realized_value(df, v_oreb, v_pf))

    names = ["base (k=12, alpha=20)"]
    parts = {p: v for p, v in PARTS.items() if p != "roles"} if args.part == "all" else \
        {args.part: PARTS[args.part]}
    for part in parts:
        names += [n for n in PARTS[part] if n not in names]
    names = [n for n in names if not any(f in missing for f in CONFIGS[n]["feats"])]
    ref_name = REFERENCE.get(args.part, "base (k=12, alpha=20)")

    section("1. Ingressi")
    print(f"Stati di decisione: {len(df):,}  partite: {df['game_id'].nunique()}  "
          f"stati di attesa: {(df['shot_taken'] == 0).sum():,}")
    print(f"Configurazioni: {len(names)}  (vincolo di propensione {args.min_prop:g}); "
          f"riferimento per le differenze: {ref_name}")
    if args.part == "roles":
        print("Iper-ruolo del portatore (k = 4; 4 = senza ruolo), quota di stati di decisione:")
        print(df["role"].value_counts(normalize=True).sort_index().round(3).to_string())
    print(f"Punti reali medi dopo un'attesa: {df.loc[df['shot_taken'] == 0, 'Y'].mean():.4f}; "
          f"errore quadratico di una previsione costante: "
          f"{df.loc[df['shot_taken'] == 0, 'Y'].var(ddof=0):.4f}")

    labels_cache, rows, games = {}, [], {}
    for name in names:
        cfg = CONFIGS[name]
        lkey = (cfg["k"], tuple(cfg["feats"]), tuple(sorted(cfg["w"].items())), cfg.get("roles", False))
        if lkey not in labels_cache:
            labels_cache[lkey] = labels_for(df, cfg)
        lab = labels_cache[lkey]
        ari = adjusted_rand_score(df["cluster_file"], lab)
        kk = int(lab.max()) + 1                      # gruppi effettivi (cluster x ruolo)
        d = with_clusters(df, lab)
        mse, bias, by_game = criterion(d, kk, A, cfg["alpha"])
        games[name] = by_game
        row = {"configurazione": name, "k": kk, "alpha": cfg["alpha"],
               "errore quadratico": mse, "punti reali - C_oss": bias,
               "Rand vs file": ari}
        row.update(summary(d, kk, A, cfg["alpha"], args.n_boot))
        rows.append(row)
        print(f"  {name:<24s} fatto ({(time.time() - t0) / 60:.1f} min)", flush=True)

    t = pd.DataFrame(rows).set_index("configurazione")
    base = "base (k=12, alpha=20)"
    rng = np.random.default_rng(SEED)
    gids = games[base].index.to_numpy()
    S = {n: games[n].reindex(gids)["sse"].to_numpy() for n in names}   # somme dei quadrati
    R = {n: games[n].reindex(gids)["res"].to_numpy() for n in names}   # somme dei residui
    N = games[base].reindex(gids)["count"].to_numpy()

    def errors(wg, n):
        """(errore quadratico, errore senza distorsione) con le partite pesate da wg."""
        tot = wg @ N
        mse = (wg @ S[n]) / tot
        return mse, mse - ((wg @ R[n]) / tot) ** 2

    diffs = {n: [] for n in names}
    diffs_nb = {n: [] for n in names}
    for _ in range(args.n_boot_crit):
        wg = np.bincount(rng.integers(0, len(gids), len(gids)), minlength=len(gids))
        m_ref, v_ref = errors(wg, ref_name)
        for n in names:
            m, v = errors(wg, n)
            diffs[n].append(m - m_ref)
            diffs_nb[n].append(v - v_ref)
    # errore senza distorsione = errore quadratico - (distorsione media)^2: quello che resta se
    # si corregge C_oss di una costante. Serve a non premiare una configurazione che cambia
    # solo la distorsione media (succede anche con suddivisioni casuali, vedi la prova)
    t["errore senza distorsione"] = t["errore quadratico"] - t["punti reali - C_oss"] ** 2
    t["diff. dal riferimento"] = t["errore quadratico"] - t.loc[ref_name, "errore quadratico"]
    t["IC diff lo"] = [np.percentile(diffs[n], 2.5) for n in t.index]
    t["IC diff hi"] = [np.percentile(diffs[n], 97.5) for n in t.index]
    t["diff. senza distorsione"] = (t["errore senza distorsione"]
                                    - t.loc[ref_name, "errore senza distorsione"])
    t["IC sd lo"] = [np.percentile(diffs_nb[n], 2.5) for n in t.index]
    t["IC sd hi"] = [np.percentile(diffs_nb[n], 97.5) for n in t.index]
    if "k=1 (solo secondi)" in t.index:
        ref = t.loc["k=1 (solo secondi)", "errore quadratico"]
        t["errore ridotto vs k=1 (%)"] = 100 * (ref - t["errore quadratico"]) / ref

    print("\nControllo: indice di Rand corretto tra i cluster di ogni configurazione e quelli di")
    print("mdp_states_k12.csv (1 = stessa suddivisione; deve valere 1 per la configurazione")
    print("usata da build_mdp.py):")
    print(t["Rand vs file"].round(4).to_string())

    section("2. Criterio: errore di C_oss sui punti reali (partite escluse, stati di attesa)")
    cols = ["k", "alpha", "errore quadratico", "diff. dal riferimento", "IC diff lo", "IC diff hi",
            "punti reali - C_oss", "celle <30"]
    if "errore ridotto vs k=1 (%)" in t.columns:
        cols.insert(6, "errore ridotto vs k=1 (%)")
    print(t[cols].round(5).to_string())
    print("\nStesso confronto al netto della distorsione media (errore - distorsione^2):")
    print(t[["errore senza distorsione", "diff. senza distorsione", "IC sd lo", "IC sd hi"]]
          .round(5).to_string())
    not_ref = t.index != ref_name
    better = t[(t["IC diff hi"] < 0) & not_ref]
    strict = t[(t["IC diff hi"] < 0) & (t["IC sd hi"] < 0) & not_ref]
    print(f"\nRiferimento: {ref_name}.")
    print("Regola del criterio: si cambia solo se l'intervallo della differenza e' tutto sotto 0.")
    print("Regola severa (decisa prima dei risultati per i ruoli): devono essere sotto 0 sia")
    print("l'intervallo della differenza sia quello della differenza senza distorsione.")
    print("Migliori con la regola del criterio: " + (", ".join(better.index) if len(better) else "nessuna"))
    print("Migliori con la regola severa:  " + (", ".join(strict.index) if len(strict) else "nessuna"))

    section("3. Conclusioni su politica ottima e confronto tra politiche per ogni configurazione (fuori campione)")
    print(t[["soglia 12 s", "soglia 4 s", "soglia fissa", "ottima", "ottima - soglia fissa",
             "IC fissa lo", "IC fissa hi", "ottima - osservata"]].round(4).to_string())
    t.to_csv(OUT / f"cells_sensitivity_{args.part}.csv")
    print(f"\nScritto {OUT / f'cells_sensitivity_{args.part}.csv'}  (tempo {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
