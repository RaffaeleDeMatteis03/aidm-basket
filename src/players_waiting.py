"""Giocatori in campo: chi c'e' in campo aggiunge informazione al valore di aspettare?
(--set roles: composizione dei quintetti per iper-ruolo; --set skill: abilita' da 3 e assist;
 --set skill_all: abilita' da 3, al ferro e dalla media distanza, e assist)

Domanda
-------
Il test sui ruoli (cells_sensitivity.py --part roles) usava solo il ruolo di chi ha la palla.
Ma il valore di aspettare (C) dipende da chi avra' la palla dopo i passaggi, quindi da
tutto il quintetto in attacco, e da chi difende. Qui si usa la composizione dei quintetti:
per ogni stato, quanti attaccanti e quanti difensori ci sono di ciascun iper-ruolo
(player_roles.py, k = 4): 8 conteggi (4 ruoli x 2 squadre) che sommano a 5 per squadra.

Perche' non dividere le celle per quintetto
-------------------------------------------
Le combinazioni sono centinaia: le celle diventerebbero quasi vuote (il problema visto con i
ruoli, da 12 a 48 celle). Si fa invece una domanda piu' semplice e con piu' potenza: i
conteggi riescono a prevedere l'ERRORE che le celle attuali commettono?

Come
----
1. Per ogni stato di attesa: residuo = punti reali dell'azione da li' in poi (Y, come nel giudice dei punti reali)
   - C_oss della sua cella stimato sulle ALTRE partite (come il criterio di cells_sensitivity.py, celle D).
2. Sugli stessi 5 gruppi di partite, due regressioni del residuo stimate sulle partite di
   addestramento e valutate su quelle escluse:
     base     = secondi rimasti + cluster (variabili 0/1): corregge cio' che le celle gia'
                sanno ma stimano male (distorsione per secondo o per cluster);
     quintetti = base + gli 8 conteggi.
   La differenza di errore quadratico (quintetti - base) misura SOLO l'informazione dei
   quintetti, non la distorsione delle celle.
3. Modello principale: regressione lineare (ridge, pochi parametri: massima potenza).
   Controllo: alberi con gradient boosting (stesse variabili, effetti non lineari e
   interazioni); riportato ma non decide.
4. Intervallo al 95% della differenza con bootstrap appaiato sulle partite.

Regola (fissata prima dei risultati): i quintetti contengono informazione utile solo se
l'intervallo della differenza (lineare) e' tutto sotto 0. In quel caso si decide come
inserirli (variabile del k-means o correzione di C); altrimenti ci si ferma.

Per capire se vale la pena aggiungere partite, lo script stampa anche quanto si
stringerebbe l'intervallo con 2 e 3 volte le partite (circa 1/radice del numero di partite)
e il miglioramento minimo che si potrebbe vedere.

Secondo insieme di variabili (--set skill): l'ABILITA' invece del tipo di giocatore
-------------------------------------------------------------------------------------
I ruoli dicono che tipo di giocatore e' uno (dove tira, quanto passa), non quanto e' bravo.
Per simmetria con il modello del tiro (dove R conosce la percentuale di chi tira adesso),
qui il valore di aspettare riceve l'abilita' di chi potrebbe tirare DOPO:
    hnd_p3        percentuale da 3 del portatore
    mates_p3_mean percentuale da 3 media dei 4 compagni
    mates_p3_max  percentuale da 3 del miglior tiratore tra i compagni
    hnd_ast       quota di assist del portatore (Kaggle, ast_pct)
    mates_ast_max quota di assist del miglior passatore tra i compagni
Percentuali da 3 come in player_skill.py: senza la partita valutata e corrette per chi
tira poco ((segnati + m * p_lega) / (tentati + m)). Quota di assist: della stagione (non
esiste partita per partita; la partita valutata e' 1 su circa 70: fuga trascurabile),
limitata all'intervallo 1-99 percentile dei giocatori con almeno 300 minuti (chi gioca pochi
minuti ha valori estremi per caso).

--set skill_all (deciso il 2/12 prima di vedere i risultati di --set skill, ed e' il test
principale sull'abilita'): le stesse variabili piu' le percentuali al ferro e dalla media
distanza (stesse zone e stessa correzione di player_skill.py), perche' dopo un'attesa la palla
puo' finire anche a chi segna vicino al canestro:
    hnd_prim, hnd_pmid              portatore al ferro e dalla media distanza
    mates_prim_mean, mates_pmid_mean media dei 4 compagni al ferro e dalla media distanza

--plant X (solo per la prova sui dati inventati): aggiunge a Y un effetto artificiale di X
punti per ogni deviazione standard della prima variabile dell'insieme (att_r0 per i ruoli,
hnd_p3 per l'abilita'), per controllare che il test lo trovi.

Uso (dalla cartella aidm-basket, ambiente attivo; dopo build_mdp.py --k 12):
    python src/players_waiting.py > results/blockB/players_waiting.txt
    python src/players_waiting.py --set skill > results/blockB/players_waiting_skill.txt
    python src/players_waiting.py --set skill_all > results/blockB/players_waiting_skill_all.txt
Scrive results/blockB/players_waiting[_skill|_skill_all].csv (errori per modello) e ..._coef.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from bellman import evaluate_policy
from cells_sensitivity import load, section, with_clusters
from solve_mdp import N_FOLDS, SEED, T, Cells, absorb_table, realized_value, smooth, transition_counts

DATA = Path("data/processed")
P3 = Path("results/phase3")
OUT = Path("results/blockB")
ALPHA = 20.0
N_ROLES = 4
OFF_IDS = [f"off{i}_id" for i in range(1, 6)]
DEF_IDS = [f"def{i}_id" for i in range(1, 6)]
COUNTS = [f"{s}_r{g}" for s in ("att", "dif") for g in range(N_ROLES)]
SKILL = ["hnd_p3", "mates_p3_mean", "mates_p3_max", "hnd_ast", "mates_ast_max"]
SKILL_ALL = SKILL + ["hnd_prim", "hnd_pmid", "mates_prim_mean", "mates_pmid_mean"]
MIN_MINUTES = 300


def add_lineups(df):
    """8 conteggi: attaccanti e difensori per iper-ruolo. Giocatori senza ruolo: att_nr, dif_nr."""
    head = pd.read_csv(DATA / "states.csv", nrows=0).columns
    miss = [c for c in OFF_IDS + DEF_IDS if c not in head]
    if miss:
        raise SystemExit(f"colonne assenti in states.csv: {miss}")
    st = pd.read_csv(DATA / "states.csv", usecols=["chance_id", "t_to_end"] + OFF_IDS + DEF_IDS,
                     low_memory=False)
    roles = pd.read_csv(DATA / "player_roles.csv", usecols=["player_id", f"role_k{N_ROLES}"])
    roles = roles.set_index("player_id")[f"role_k{N_ROLES}"]
    for side, cols in (("att", OFF_IDS), ("dif", DEF_IDS)):
        r = np.column_stack([pd.to_numeric(st[c], errors="coerce").map(roles).to_numpy() for c in cols])
        for g in range(N_ROLES):
            st[f"{side}_r{g}"] = (r == g).sum(axis=1)
        st[f"{side}_nr"] = np.isnan(r).sum(axis=1)
    keep = ["chance_id", "t_to_end"] + COUNTS + ["att_nr", "dif_nr"]
    return df.merge(st[keep], on=["chance_id", "t_to_end"], how="left", validate="one_to_one")


def add_skill(df):
    """Abilita' da 3 (senza la partita) e quota di assist del portatore e dei 4 compagni."""
    head = pd.read_csv(DATA / "states.csv", nrows=0).columns
    miss = [c for c in OFF_IDS if c not in head]
    if miss:
        raise SystemExit(f"colonne assenti in states.csv: {miss}")
    st = pd.read_csv(DATA / "states.csv", usecols=["chance_id", "t_to_end"] + OFF_IDS, low_memory=False)
    st = st.merge(df[["chance_id", "t_to_end", "game_id"]], on=["chance_id", "t_to_end"], how="inner")
    season = pd.read_csv(DATA / "player_shooting.csv").set_index("player_id")
    by_game = pd.read_csv(DATA / "player_game_shooting.csv").set_index(["game_id", "player_id"])
    prior = json.loads((DATA / "player_skill_prior.json").read_text())
    stats = pd.read_csv(DATA / "player_stats.csv", usecols=["player_id", "ast_pct", "min"])
    ref = stats.loc[stats["min"] >= MIN_MINUTES, "ast_pct"]
    ast = stats.set_index("player_id")["ast_pct"].clip(ref.quantile(0.01), ref.quantile(0.99))
    game = pd.to_numeric(st["game_id"]).astype(np.int64).to_numpy()
    p = {z: [] for z in ("3", "rim", "mid")}
    a = []
    for c in OFF_IDS:
        pid = pd.to_numeric(st[c], errors="coerce").fillna(-1).astype(np.int64).to_numpy()
        idx = pd.MultiIndex.from_arrays([game, pid])
        for z in p:
            made = season[f"made{z}"].reindex(pid).fillna(0).to_numpy()
            att = season[f"att{z}"].reindex(pid).fillna(0).to_numpy()
            made = made - by_game[f"made{z}"].reindex(idx).fillna(0).to_numpy()    # senza la partita
            att = att - by_game[f"att{z}"].reindex(idx).fillna(0).to_numpy()
            p[z].append((made + prior[f"m{z}"] * prior[f"p{z}_league"]) / (att + prior[f"m{z}"]))
        a.append(ast.reindex(pid).fillna(ref.median()).to_numpy())
    p = {z: np.column_stack(v) for z, v in p.items()}
    a = np.column_stack(a)
    st["hnd_p3"], st["hnd_ast"] = p["3"][:, 0], a[:, 0]
    st["mates_p3_mean"], st["mates_p3_max"] = p["3"][:, 1:].mean(axis=1), p["3"][:, 1:].max(axis=1)
    st["mates_ast_max"] = a[:, 1:].max(axis=1)
    st["hnd_prim"], st["hnd_pmid"] = p["rim"][:, 0], p["mid"][:, 0]
    st["mates_prim_mean"], st["mates_pmid_mean"] = p["rim"][:, 1:].mean(axis=1), p["mid"][:, 1:].mean(axis=1)
    st["n_unknown"] = sum(~pd.to_numeric(st[c], errors="coerce").isin(season.index) for c in OFF_IDS)
    keep = ["chance_id", "t_to_end"] + SKILL_ALL + ["n_unknown"]
    return df.merge(st[keep], on=["chance_id", "t_to_end"], how="left", validate="one_to_one")


def cross_fit_C(d, k, A, folds):
    """C_oss della cella di ogni stato, stimato sulle partite degli altri gruppi."""
    pred = np.full(len(d), np.nan)
    for tr, te in folds:
        dtr, dte = d.iloc[tr], d.iloc[te]
        cells = Cells(dtr, "R_rf")
        P = smooth(transition_counts(dtr, k), ALPHA)
        _, C_obs, _ = evaluate_policy(cells.R_by_cell(), cells.shoot_by_cell(dtr["shot_taken"] == 1),
                                      P, A, T)
        pred[te] = C_obs[dte["tau"].to_numpy(), dte["cluster"].to_numpy()]
    return pred


def design(w, k, feats):
    """Variabili della regressione: 0/1 dei secondi e del cluster (+ conteggi)."""
    X = pd.concat([pd.get_dummies(pd.Categorical(w["tau"], categories=range(T + 1)), prefix="t"),
                   pd.get_dummies(pd.Categorical(w["cluster"], categories=range(k)), prefix="c")],
                  axis=1).astype(float)
    X.index = w.index
    if feats:
        X = pd.concat([X, w[feats].astype(float)], axis=1)
    return X


def gbm():
    return HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=1000, learning_rate=0.05,
                                         max_iter=200, l2_regularization=1.0, random_state=SEED)


def residual_models(w, k, folds_w, feats):
    """Previsioni fuori campione del residuo con i quattro modelli."""
    out = {m: np.zeros(len(w)) for m in ("lineare base", "lineare quintetti",
                                         "alberi base", "alberi quintetti")}
    Xb, Xq = design(w, k, []), design(w, k, feats)
    Gb = w[["tau", "cluster"]].astype(float)
    Gq = w[["tau", "cluster"] + feats].astype(float)
    y = w["res"].to_numpy()
    for tr, te in folds_w:
        for name, X, model in (("lineare base", Xb, Ridge(alpha=1.0)),
                               ("lineare quintetti", Xq, Ridge(alpha=1.0))):
            out[name][te] = model.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        for name, X in (("alberi base", Gb), ("alberi quintetti", Gq)):
            m = gbm()
            m.set_params(categorical_features=[1])          # il cluster e' una categoria
            out[name][te] = m.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return out


def boot_diff(sse_a, sse_b, n, n_boot, rng):
    """Bootstrap appaiato sulle partite della differenza di errore quadratico medio (a - b)."""
    out = np.empty(n_boot)
    for i in range(n_boot):
        wg = np.bincount(rng.integers(0, len(n), len(n)), minlength=len(n))
        out[i] = (wg @ (sse_a - sse_b)) / (wg @ n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-prop", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--set", default="roles", choices=["roles", "skill", "skill_all"],
                    help="roles = composizione dei quintetti; skill = abilita' da 3 e assist; "
                         "skill_all = abilita' da 3, al ferro, dalla media distanza e assist")
    ap.add_argument("--plant", type=float, default=0.0, help="solo per la prova (vedi sopra)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    df, _ = load(args.min_prop, "rf")
    v_oreb = json.loads(Path("results/phase2/oreb_value.json").read_text())["V_oreb"]
    v_pf = json.loads((P3 / "pf_value.json").read_text())["V_pf_by_tau"]
    A = absorb_table(v_pf)
    df["Y"] = df["chance_id"].map(realized_value(df, v_oreb, v_pf))
    d = with_clusters(df, df["cluster_file"].to_numpy())          # celle in uso (D)
    k = int(d["cluster"].max()) + 1
    feats = {"roles": COUNTS, "skill": SKILL, "skill_all": SKILL_ALL}[args.set]
    tag = "" if args.set == "roles" else f"_{args.set}"
    d = (add_lineups(d) if args.set == "roles" else add_skill(d)).reset_index(drop=True)
    if args.plant:
        f0 = d[feats[0]]
        d["Y"] = d["Y"] + args.plant * (f0 - f0.mean()) / f0.std()

    section("1. Ingressi")
    w_mask = (d["shot_taken"] == 0).to_numpy()
    print(f"Stati di decisione: {len(d):,}  partite: {d['game_id'].nunique()}  "
          f"stati di attesa: {w_mask.sum():,}  celle: {T + 1} secondi x {k} cluster")
    print(f"Variabili aggiunte ({args.set}): {', '.join(feats)}")
    if args.set == "roles":
        print(f"Giocatori in campo senza iper-ruolo: attacco {d['att_nr'].mean():.2f}, "
              f"difesa {d['dif_nr'].mean():.2f} su 5 (in media per stato)")
        print("\nComposizione media dei quintetti (giocatori per ruolo, stati di attesa):")
        comp = pd.DataFrame({"attacco": [d.loc[w_mask, f"att_r{g}"].mean() for g in range(N_ROLES)],
                             "difesa": [d.loc[w_mask, f"dif_r{g}"].mean() for g in range(N_ROLES)]},
                            index=[f"ruolo {g}" for g in range(N_ROLES)])
        print(comp.round(2).to_string())
    else:
        print(f"Attaccanti senza statistiche di tiro (media su 5): {d['n_unknown'].mean():.2f}")
        print("\nDistribuzione delle variabili (stati di attesa):")
        print(d.loc[w_mask, feats].describe(percentiles=[0.1, 0.5, 0.9]).T
              [["mean", "std", "10%", "50%", "90%"]].round(3).to_string())
        print("\nCorrelazioni tra le variabili:")
        print(d.loc[w_mask, feats].corr().round(2).to_string())
    if args.plant:
        print(f"\nPROVA: aggiunto a Y un effetto di {args.plant:+g} punti per deviazione standard di {feats[0]}")

    folds = list(GroupKFold(n_splits=N_FOLDS).split(d, groups=d["game_id"]))
    d["C_oss"] = cross_fit_C(d, k, A, folds)
    d["fold"] = -1
    for f, (_, te) in enumerate(folds):
        d.loc[te, "fold"] = f
    w = d[w_mask].copy()
    w["res"] = w["Y"] - w["C_oss"]
    sd_raw = w[feats].std()
    if args.set != "roles":
        # in deviazioni standard: la penalita' della ridge non deve schiacciare variabili che
        # variano poco (le percentuali da 3 hanno deviazione standard di circa 0,01)
        w[feats] = (w[feats] - w[feats].mean()) / sd_raw
    folds_w = [(np.where(w["fold"].to_numpy() != f)[0], np.where(w["fold"].to_numpy() == f)[0])
               for f in range(N_FOLDS)]
    print(f"\nResiduo (punti reali - C_oss) negli stati di attesa: media {w['res'].mean():+.4f}, "
          f"errore quadratico {np.mean(w['res'] ** 2):.4f}")

    pred = residual_models(w, k, folds_w, feats)
    print(f"(modelli stimati in {(time.time() - t0) / 60:.1f} min)")

    section(f"2. Le variabili ({args.set}) prevedono l'errore delle celle? (partite escluse)")
    games = w["game_id"].to_numpy()
    gids, gidx = np.unique(games, return_inverse=True)
    n = np.bincount(gidx).astype(float)
    sse = {"nessuna correzione": np.bincount(gidx, weights=w["res"].to_numpy() ** 2)}
    for name, p in pred.items():
        sse[name] = np.bincount(gidx, weights=(w["res"].to_numpy() - p) ** 2)
    mse = {name: s.sum() / n.sum() for name, s in sse.items()}
    rng = np.random.default_rng(SEED)
    rows = []
    for fam in ("lineare", "alberi"):
        b, q = f"{fam} base", f"{fam} quintetti"
        bd = boot_diff(sse[q], sse[b], n, args.n_boot, rng)
        lo, hi = np.percentile(bd, [2.5, 97.5])
        rows.append({"modello": fam, "errore base": mse[b], "errore con le variabili": mse[q],
                     "differenza": mse[q] - mse[b], "IC lo": lo, "IC hi": hi,
                     "differenza (% errore)": 100 * (mse[q] - mse[b]) / mse[b],
                     "semi-ampiezza IC": (hi - lo) / 2})
    t = pd.DataFrame(rows).set_index("modello")
    print(f"Errore quadratico del residuo senza correzioni: {mse['nessuna correzione']:.5f}")
    print(t.round(6).to_string())
    lin = t.loc["lineare"]
    verdict = lin["IC hi"] < 0
    print(f"\nRegola: le variabili ({args.set}) contengono informazione utile solo se l'intervallo della differenza")
    print("(modello lineare) e' tutto sotto 0 -> " + ("SI'" if verdict else "NO"))
    tr = t.loc["alberi"]
    if (tr["IC hi"] < 0) and not verdict:
        print("Nota: il controllo con gli alberi trova un miglioramento che il lineare non trova ->")
        print("effetto non lineare o di interazione: da discutere (la regola decide sul lineare).")

    section("3. Potenza: servirebbero piu' partite?")
    h = lin["semi-ampiezza IC"]
    print(f"Partite: {len(gids)}. Semi-ampiezza attuale dell'intervallo: {h:.6f}")
    for m in (2, 3):
        print(f"  con {m} volte le partite ({m * len(gids)}): circa {h / np.sqrt(m):.6f}")
    print(f"Un miglioramento si vede solo se e' piu' grande di circa la semi-ampiezza: oggi "
          f"{h:.6f} ({100 * h / lin['errore base']:.3f}% dell'errore).")
    print(f"Per confronto: le celle (k = 12 contro solo secondi) riducono l'errore di circa lo "
          f"0,13% (sensibilita' delle celle).")

    section("4. Effetti stimati (modello lineare su tutte le partite)")
    X = design(w, k, feats)
    m = Ridge(alpha=1.0).fit(X, w["res"].to_numpy())
    coef = pd.Series(m.coef_, index=X.columns)[feats]
    if args.set == "roles":
        ct = pd.DataFrame({"punti dopo l'attesa per giocatore in piu'": coef})
        ct["rispetto al ruolo 0 della stessa squadra"] = [
            coef[c] - coef[f"{c.split('_')[0]}_r0"] for c in COUNTS]
        print("Ogni conteggio e' il numero di giocatori di quel ruolo in campo; nella stessa squadra i")
        print("conteggi sommano a 5 (meno i giocatori senza ruolo), quindi conta la differenza tra")
        print("ruoli (seconda colonna: un giocatore di quel ruolo al posto di uno del ruolo 0):")
    else:
        ct = pd.DataFrame({"deviazione standard": sd_raw,
                           "punti dopo l'attesa per +1 deviazione standard": coef})
        print("Effetto di una deviazione standard in piu' di ogni variabile (le altre fisse):")
    print(ct.round(4).to_string())

    t.to_csv(OUT / f"players_waiting{tag}.csv")
    ct.to_csv(OUT / f"players_waiting{tag}_coef.csv")
    print(f"\nScritti {OUT / f'players_waiting{tag}.csv'}, {OUT / f'players_waiting{tag}_coef.csv'}  "
          f"(tempo {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
