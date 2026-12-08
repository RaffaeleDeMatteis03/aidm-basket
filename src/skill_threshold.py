"""Abilita' dei giocatori nella decisione: la soglia corretta consiglia meglio sui punti reali?

Da dove si parte
----------------
players_waiting.py --set skill_all ha trovato che l'abilita' dei giocatori in campo (percentuali
da 3, al ferro e dalla media distanza del portatore e dei compagni, quote di assist) prevede
una piccola parte dell'errore del valore di aspettare delle celle (-0,0016 di errore
quadratico, intervallo sotto 0; gli alberi non lo confermano). Qui si usa davvero:

Correzione della soglia
-----------------------
    tira se R(s) >= C(tau, cluster) + delta(s)
delta(s) = parte della regressione (ridge, come in players_waiting.py) dovuta alle 9 variabili di
abilita': quanti punti in piu' (o in meno) rende aspettare con questi giocatori in campo,
rispetto alla media della cella. Il quintetto non cambia durante un'azione, quindi delta e'
come una soglia spostata per quel quintetto. Le variabili sono in deviazioni standard;
delta e' 0 per un quintetto medio.

Tutto fuori campione: per gli stati delle 20 partite di un gruppo, celle, soglie C (Bellman,
foresta 20/5, vincolo di propensione 5%) e delta sono stimati sulle altre 80 partite
(5 gruppi, come nel confronto tra politiche).

Il giudice: i punti reali, come in real_outcomes.py
-------------------------------------
Per il consiglio senza e con delta: differenza delle differenze (DdD) negli strati A di real_outcomes.py
(fascia di secondi x quinto di propensione). DdD = quanto tirare rende di piu' (rispetto ad
aspettare) dove il modello dice tira, rispetto a dove dice aspetta. Se delta e' giusto, il
consiglio corretto separa meglio: DdD con delta > DdD senza.
Il confronto e' APPAIATO (stessi stati, stesse partite nel bootstrap), quindi la differenza
e' molto piu' precisa delle due DdD prese da sole.

Regola (fissata prima dei risultati): la correzione e' confermata dai punti reali se la
differenza DdD(con delta) - DdD(senza) e' positiva con l'intervallo al 95% tutto sopra 0.
Se l'intervallo contiene 0 i punti reali non distinguono i due consigli (come per i
modelli del tiro): la correzione resta un risultato del criterio di cells_sensitivity.py, da riportare con la
cautela dei test multipli, e il modello non cambia.

Si riportano anche: quanto vale delta (distribuzione), quante decisioni cambiano e in che
direzione, e negli stati in cui il consiglio cambia, quanto rende tirare rispetto ad aspettare
nella realta' (a parita' di strato).

--plant X (solo per la prova sui dati inventati): aggiunge X punti per deviazione standard
della percentuale da 3 media dei compagni ai punti reali degli stati in cui il giocatore ha
ASPETTATO (con buoni tiratori aspettare rende di piu'); la correzione deve trovarlo e la DdD
deve migliorare.

Uso (dalla cartella aidm-basket, ambiente attivo):
    python src/skill_threshold.py > results/blockB/skill_threshold.txt
Opzioni: --min-prop 0.05, --alpha 20, --n-boot 1000.
Scrive results/blockB/skill_threshold.csv.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

from bellman import evaluate_policy
from real_outcomes import BAND_LABELS, BANDS, did_stats, did_tensor, policy
from players_waiting import SKILL_ALL, add_skill
from solve_mdp import N_FOLDS, SEED, T, absorb_table, apply_min_prop, realized_value, solve

P3 = Path("results/phase3")
OUT = Path("results/blockB")
K = 12
FEATS = SKILL_ALL


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def dummies(d, k):
    X = pd.concat([pd.get_dummies(pd.Categorical(d["tau"], categories=range(T + 1)), prefix="t"),
                   pd.get_dummies(pd.Categorical(d["cluster"], categories=range(k)), prefix="c")],
                  axis=1).astype(float)
    X.index = d.index
    return X


def cross_fit(df, A, alpha):
    """Per ogni stato, dalle altre partite: C_ott, consiglio senza e con delta, delta, C_oss."""
    out = pd.DataFrame(index=df.index, data={"C_opt": np.nan, "C_obs": np.nan, "delta": np.nan,
                                             "adv0": False, "adv1": False, "fold": 0})
    coefs = []
    for f, (tr, te) in enumerate(GroupKFold(n_splits=N_FOLDS).split(df, groups=df["game_id"]), 1):
        dtr, dte = df.iloc[tr], df.iloc[te]
        cells, P, _, C, _ = solve(dtr, "R_rf", K, A, alpha)
        _, C_obs, _ = evaluate_policy(cells.R_by_cell(), cells.shoot_by_cell(dtr["shot_taken"] == 1),
                                      P, A, T)
        # delta: regressione del residuo (punti reali - C_oss della cella) negli stati di attesa
        # delle partite di addestramento; le 0/1 di secondi e cluster assorbono la distorsione
        # delle celle, delta e' solo la parte delle variabili di abilita'
        w = dtr[dtr["shot_taken"] == 0]
        res = w["Y"].to_numpy() - C_obs[w["tau"].to_numpy(), w["cluster"].to_numpy()]
        X = pd.concat([dummies(w, K), w[FEATS]], axis=1)
        m = Ridge(alpha=1.0).fit(X, res)
        beta = pd.Series(m.coef_, index=X.columns)[FEATS]
        coefs.append(beta.rename(f"gruppo {f}"))
        tau, cl = dte["tau"].to_numpy(), dte["cluster"].to_numpy()
        delta = dte[FEATS].to_numpy() @ beta.to_numpy()
        Cs = C[tau, cl]
        R = dte["R_rf"].where(dte["shot_available"] == 1)
        out.loc[dte.index, "C_opt"] = Cs
        out.loc[dte.index, "C_obs"] = C_obs[tau, cl]
        out.loc[dte.index, "delta"] = delta
        out.loc[dte.index, "adv0"] = policy(dte, "R_rf", C)
        out.loc[dte.index, "adv1"] = (R.notna() & (R.fillna(-np.inf) >= Cs + delta)).to_numpy()
        out.loc[dte.index, "fold"] = f
        print(f"  gruppo {f} fatto", flush=True)
    return out, pd.concat(coefs, axis=1)


def paired_did(gidx, G, stratum, ns, adv0, adv1, shot, y, n_boot, rng):
    n0, s0 = did_tensor(gidx, G, stratum, ns, adv0, shot, y)
    n1, s1 = did_tensor(gidx, G, stratum, ns, adv1, shot, y)
    p0, p1 = did_stats(n0, s0, np.ones(G)), did_stats(n1, s1, np.ones(G))
    b = []
    for _ in range(n_boot):
        wg = np.bincount(rng.integers(0, G, G), minlength=G).astype(float)
        a0, a1 = did_stats(n0, s0, wg), did_stats(n1, s1, wg)
        b.append([a0[0], a0[1], a0[2], a1[0], a1[1], a1[2], a1[2] - a0[2]])
    b = np.array(b)
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    point = [p0[0], p0[1], p0[2], p1[0], p1[1], p1[2], p1[2] - p0[2]]
    return point, lo, hi


def fmt(v, lo, hi):
    return f"{v:+.4f} [{lo:+.4f}; {hi:+.4f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-prop", type=float, default=0.05)
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--plant", type=float, default=0.0, help="solo per la prova (vedi sopra)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    t0 = time.time()

    df = pd.read_csv(P3 / f"mdp_states_k{K}.csv")
    pr = pd.read_csv(P3 / "propensity.csv", usecols=["chance_id", "t_to_end", "p_shot_rf"])
    df = df.merge(pr, on=["chance_id", "t_to_end"], how="left")
    df["prop"] = df["p_shot_rf"].fillna(0.0)
    df = apply_min_prop(df, "R_rf", df["prop"], args.min_prop)
    v_oreb = json.loads(Path("results/phase2/oreb_value.json").read_text())["V_oreb"]
    v_pf = json.loads((P3 / "pf_value.json").read_text())["V_pf_by_tau"]
    A = absorb_table(v_pf)
    df["Y"] = df["chance_id"].map(realized_value(df, v_oreb, v_pf))
    if df["Y"].isna().any():
        raise SystemExit(f"{df['Y'].isna().sum()} stati senza punti reali (chances.csv?)")
    df = add_skill(df).reset_index(drop=True)
    sd_raw = df[FEATS].std()
    df[FEATS] = (df[FEATS] - df[FEATS].mean()) / sd_raw          # deviazioni standard
    if args.plant:
        df.loc[df["shot_taken"] == 0, "Y"] += args.plant * df.loc[df["shot_taken"] == 0, "mates_p3_mean"]

    section("1. Ingressi")
    print(f"Stati di decisione: {len(df):,}  partite: {df['game_id'].nunique()}  "
          f"(celle k = {K}, alpha = {args.alpha:g}, vincolo di propensione {args.min_prop:g})")
    print(f"Variabili di abilita' ({len(FEATS)}, in deviazioni standard): {', '.join(FEATS)}")
    if args.plant:
        print(f"PROVA: aggiunti {args.plant:+g} punti per deviazione standard di mates_p3_mean "
              f"negli stati di attesa")
    print("Soglie e delta dalle altre partite (5 gruppi)...")
    cf, coefs = cross_fit(df, A, args.alpha)
    df = pd.concat([df, cf], axis=1)

    section("2. Quanto vale delta (punti di soglia in piu' per il quintetto in campo)")
    print("Coefficienti per +1 deviazione standard, stimati in ognuno dei 5 gruppi (stabilita'):")
    print(coefs.round(4).to_string())
    q = df["delta"].quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    print(f"\ndelta su tutti gli stati: media {df['delta'].mean():+.4f}, deviazione standard "
          f"{df['delta'].std():.4f}")
    print("percentili 5/25/50/75/95%: " + "  ".join(f"{v:+.4f}" for v in q))
    print(f"Per confronto: soglia media C_ott {df['C_opt'].mean():.3f}; differenza tipica |R - C_ott| "
          f"negli stati con tiro ammesso {(df['R_rf'] - df['C_opt']).abs().median():.3f} (mediana)")

    allowed = (df["R_rf"].notna() & (df["shot_available"] == 1)).to_numpy()
    a = df[allowed].copy()
    a["shot"] = (a["shot_taken"] == 1).astype(int)
    section("3. Quante decisioni cambiano (stati con tiro ammesso)")
    ch = pd.crosstab(np.where(a["adv0"], "tira", "aspetta"), np.where(a["adv1"], "tira", "aspetta"),
                     rownames=["senza delta"], colnames=["con delta"])
    print(ch.to_string())
    changed = a["adv0"] != a["adv1"]
    print(f"\nStati con tiro ammesso: {len(a):,}; consiglio diverso nel {changed.mean():.1%}")
    print(f"Il modello dice tira: senza delta {a['adv0'].mean():.1%}, con delta {a['adv1'].mean():.1%}")
    print(f"I giocatori seguono il consiglio: senza delta {(a['adv0'].astype(int) == a['shot']).mean():.1%}, "
          f"con delta {(a['adv1'].astype(int) == a['shot']).mean():.1%}")

    section("4. Il giudice dei punti reali (strati A di real_outcomes.py: fascia di secondi x quinto di propensione)")
    a["fascia"] = pd.cut(a["tau"], BANDS, labels=BAND_LABELS)
    games = a["game_id"].astype("category")
    gidx, G = games.cat.codes.to_numpy().astype(np.int64), len(games.cat.categories)
    pq = pd.qcut(a["prop"].rank(method="first"), 5, labels=False).to_numpy()
    band = a["fascia"].cat.codes.to_numpy().astype(np.int64)
    stratum, ns = band * 5 + pq, 6 * 5
    y, shot = a["Y"].to_numpy(), a["shot"].to_numpy()
    point, lo, hi = paired_did(gidx, G, stratum, ns, a["adv0"].to_numpy().astype(int),
                               a["adv1"].to_numpy().astype(int), shot, y, args.n_boot, rng)
    names = ["tira (senza delta)", "aspetta (senza delta)", "DdD senza delta",
             "tira (con delta)", "aspetta (con delta)", "DdD con delta", "DdD con - senza delta"]
    for i, nm in enumerate(names):
        print(f"   {nm:<26s}{fmt(point[i], lo[i], hi[i])}")
    ok = lo[6] > 0
    print("\nRegola: la correzione e' confermata dai punti reali se 'DdD con - senza delta' ha")
    print("l'intervallo tutto sopra 0 -> " + ("CONFERMATA" if ok else
          ("i punti reali la SMENTISCONO (intervallo sotto 0)" if hi[6] < 0 else
           "i punti reali NON distinguono i due consigli")))

    # negli stati in cui il consiglio cambia: tiro - attesa nella realta', a parita' di strato
    section("5. Dove il consiglio cambia: tirare rende piu' o meno che aspettare? (punti reali)")
    print("Effetto = punti(tiro) - punti(attesa) tra stati simili (strati A), solo negli stati indicati.")
    rows = []
    for lab, sel in [("da tira ad aspetta (delta > 0)", a["adv0"] & ~a["adv1"]),
                     ("da aspetta a tira (delta < 0)", ~a["adv0"] & a["adv1"]),
                     ("tira in entrambi", a["adv0"] & a["adv1"]),
                     ("aspetta in entrambi", ~a["adv0"] & ~a["adv1"])]:
        sel = sel.to_numpy()
        if sel.sum() == 0:
            continue
        n, s = did_tensor(gidx[sel], G, stratum[sel], ns, np.zeros(sel.sum(), int), shot[sel], y[sel])
        e = did_stats(n, s, np.ones(G))[1]                       # effetto nel gruppo "0"
        bs = [did_stats(n, s, np.bincount(rng.integers(0, G, G), minlength=G).astype(float))[1]
              for _ in range(args.n_boot)]
        rows.append({"stati": lab, "n": int(sel.sum()), "tiri veri": int(shot[sel].sum()),
                     "tiro - attesa": e, "IC lo": np.percentile(bs, 2.5), "IC hi": np.percentile(bs, 97.5)})
    t5 = pd.DataFrame(rows).set_index("stati")
    print(t5.round(4).to_string())
    print("Se delta e' giusto: dove passa ad 'aspetta' tirare rende meno che dove resta 'tira';")
    print("dove passa a 'tira' rende piu' che dove resta 'aspetta'.")

    out = pd.DataFrame({"voce": names, "valore": point, "IC lo": lo, "IC hi": hi})
    out.to_csv(OUT / "skill_threshold.csv", index=False)
    t5.to_csv(OUT / "skill_threshold_changed.csv")
    coefs.to_csv(OUT / "skill_threshold_coef.csv")
    print(f"\nScritti {OUT / 'skill_threshold.csv'}, skill_threshold_changed.csv, "
          f"skill_threshold_coef.csv  (tempo {(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
