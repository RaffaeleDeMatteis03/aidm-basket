"""Inizio azione: il modello dice "tira", il giocatore aspetta. Cosa succede davvero?

Perche' serve
-------------
Nella Tabella 14 del technical report la politica ottima tira molto piu' dei giocatori
non solo a fine azione (dove i giocatori fanno anche scadere il cronometro) ma anche
all'inizio (65% contro 46% degli stati con tiro ammesso a 20 secondi). Questo script
guarda, fascia di secondi per fascia di secondi, se a inizio azione aspettare contro
il consiglio costa davvero punti o se i giocatori hanno buone ragioni.

Tutto e' fuori campione come in real_outcomes.py: per gli stati di un gruppo di 20
partite le soglie C vengono dalle altre 80 partite, R e' gia' fuori campione per
partita. Intervalli al 95% con bootstrap sulle partite (percentili 2,5 e 97,5).

Cosa calcola (fasce di secondi rimasti: 21-24, 17-20, 13-16, 9-12, 5-8, 0-4)
-----------------------------------------------------------------------------
1. Quanto tirano modello e giocatori, quanto spesso il modello dice "tira" e il
   giocatore aspetta (disaccordo D), la propensione media e la quota di stati D al
   limite (|R - C| <= 0,05: consiglio quasi casuale).
2. La differenza delle differenze di real_outcomes.py (strati: quinto di propensione),
   fascia per fascia, con i punti reali e con quelli previsti dal modello.
   DdD vicina a zero all'inizio = aspettare era ragionevole; DdD alta = errore.
3. Dopo il PRIMO stato D di ogni azione nella fascia: punti reali dell'azione contro
   il valore di aspettare previsto (C_oss) e contro il tiro rifiutato (R); come finisce
   l'azione (tiro, palla persa, cronometro scaduto, fallo personale), dopo quanti
   secondi, e quanto vale il tiro poi preso rispetto a quello rifiutato.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/early_clock.py > results/blockB/early_clock.txt
Opzioni: --k 12, --min-prop 0.05, --alpha 20, --n-boot 1000, --band 0.05.
Scrive in results/blockB: early_clock_bands.csv, early_clock_did.csv,
early_clock_after.csv.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from real_outcomes import BANDS, BAND_LABELS, cross_fit, did_tensor, did_with_ci, fmt_ci
from solve_mdp import SEED, absorb_table, apply_min_prop

P3 = Path("results/phase3")
OUT = Path("results/blockB")
DATA = Path("data/processed")
ID = {"chance_id": str, "game_id": str}   # chance_id e' un testo: mai convertirlo in numero


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def realized(df, v_oreb, v_pf):
    """Punti reali dell'azione, stesse regole di solve_mdp.realized_value (id come testo)."""
    ch = pd.read_csv(DATA / "chances.csv", dtype=ID,
                     usecols=["chance_id", "outcome", "foul_type", "points", "oreb"])
    ch = ch[ch["chance_id"].isin(df["chance_id"].unique())].copy()
    end_tau = df.groupby("chance_id")["tau"].min()
    r = ch["points"].astype(float).to_numpy()
    r = np.where((ch["outcome"] == "shot_missed") & (ch["oreb"] == 1), v_oreb, r)
    pf = (ch["outcome"] == "foul") & (ch["foul_type"] == "personal")
    tau_pf = ch["chance_id"].map(end_tau).fillna(0).astype(int).clip(0, 24)
    r = np.where(pf, np.asarray(v_pf)[tau_pf], r)
    return pd.Series(r, index=ch["chance_id"].to_numpy())


def boot_mean(x, games, n_boot, rng):
    """Media di x con intervallo bootstrap sulle partite."""
    d = pd.DataFrame({"x": np.asarray(x, float), "g": np.asarray(games)})
    g = d.groupby("g")["x"].agg(["sum", "count"])
    S, N = g["sum"].to_numpy(), g["count"].to_numpy()
    G = len(S)
    b = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        b.append((w @ S) / max(w @ N, 1))
    lo, hi = np.percentile(b, [2.5, 97.5])
    return float(d["x"].mean()), float(lo), float(hi)


def chance_endings(df):
    """Per ogni azione: come finisce, a quanti secondi, e il valore del tiro preso."""
    last = df.loc[df.groupby("chance_id")["tau"].idxmin()].set_index("chance_id")
    shots = df[df["shot_taken"] == 1].sort_values("tau").groupby("chance_id").last()
    e = pd.DataFrame({"end_kind": last["end_kind"], "end_tau": last["tau"]})
    e["violation"] = (e["end_kind"] == "TO") & (e["end_tau"] <= 1)
    e["shot_tau"] = shots["tau"].reindex(e.index)
    e["shot_R"] = shots["R_rf"].reindex(e.index)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--min-prop", type=float, default=0.05)
    ap.add_argument("--prop", default="rf")
    ap.add_argument("--alpha", type=float, default=20.0)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--band", type=float, default=0.05, help="ampiezza della fascia 'al limite'")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)

    df = pd.read_csv(P3 / f"mdp_states_k{args.k}.csv", dtype=ID)
    pr = pd.read_csv(P3 / "propensity.csv", dtype=ID,
                     usecols=["chance_id", "t_to_end", f"p_shot_{args.prop}"])
    df = df.merge(pr, on=["chance_id", "t_to_end"], how="left")
    df["prop"] = df[f"p_shot_{args.prop}"].fillna(0.0)
    df = apply_min_prop(df, "R_rf", df["prop"], args.min_prop)
    v_oreb = json.loads(Path("results/phase2/oreb_value.json").read_text())["V_oreb"]
    v_pf = json.loads((P3 / "pf_value.json").read_text())["V_pf_by_tau"]
    A = absorb_table(v_pf)
    real = realized(df, v_oreb, v_pf)
    df["Y"] = df["chance_id"].map(real)
    if df["Y"].isna().any():
        raise SystemExit(f"{df['Y'].isna().sum()} stati senza punti reali (chances.csv?)")
    endings = chance_endings(df)

    section("Ingressi")
    print(f"Stati di decisione: {len(df):,}  azioni: {df['chance_id'].nunique():,}  "
          f"partite: {df['game_id'].nunique()}")
    print("Calcolo delle soglie sulle altre partite (5 gruppi, solo la foresta 20/5)...")
    cf = cross_fit(df, ["rf"], args.k, A, args.alpha)
    df = pd.concat([df, cf], axis=1)

    a = df[(df["R_rf"].notna() & (df["shot_available"] == 1)).to_numpy()].copy()
    a["shot"] = (a["shot_taken"] == 1).astype(int)
    a["adv"] = a["adv_rf"].astype(bool).astype(int)
    a["fascia"] = pd.cut(a["tau"], BANDS, labels=BAND_LABELS)
    a["D"] = (a["adv"] == 1) & (a["shot"] == 0)            # modello: tira; giocatore: aspetta
    a["limite"] = (a["R_rf"] - a["C_opt"]).abs() <= args.band
    order = BAND_LABELS[::-1]                               # dall'inizio alla fine dell'azione
    print(f"Stati con tiro ammesso: {len(a):,}")

    # ------------------------------------------------------------ 1
    section("1. Chi tira, fascia per fascia (stati con tiro ammesso)")
    g = a.groupby("fascia", observed=True)
    t1 = pd.DataFrame({
        "stati": g.size(),
        "il modello tira": g["adv"].mean(),
        "i giocatori tirano": g["shot"].mean(),
        "D: modello tira, giocatore aspetta": g["D"].mean(),
        "modello aspetta, giocatore tira": a.assign(m=(a["adv"] == 0) & (a["shot"] == 1))
                                             .groupby("fascia", observed=True)["m"].mean(),
        "propensione media": g["prop"].mean(),
        "propensione media negli stati D": a[a["D"]].groupby("fascia", observed=True)["prop"].mean(),
        "R - C medio negli stati D": a[a["D"]].assign(m=lambda x: x["R_rf"] - x["C_opt"])
                                       .groupby("fascia", observed=True)["m"].mean(),
        "stati D al limite": a[a["D"]].groupby("fascia", observed=True)["limite"].mean(),
    }).reindex(order)
    print(t1.round(3).T.to_string())

    # ------------------------------------------------------------ 2
    section("2. Differenza delle differenze, fascia per fascia (strati: quinto di propensione)")
    pq = pd.qcut(a["prop"].rank(method="first"), 5, labels=False).to_numpy()
    yhat = np.where(a["shot"] == 1, a["R_rf"], a["C_obs"])
    rows = []
    for lab in order:
        sel = (a["fascia"] == lab).to_numpy()
        if sel.sum() == 0:
            continue
        s = a[sel]
        games = s["game_id"].astype("category")
        gidx, G = games.cat.codes.to_numpy().astype(np.int64), len(games.cat.categories)
        for name, y in [("reali", s["Y"].to_numpy()), ("previsti", yhat[sel])]:
            n, sm = did_tensor(gidx, G, pq[sel], 5, s["adv"].to_numpy(), s["shot"].to_numpy(), y)
            (e1, e0, dd, _), lo, hi, _ = did_with_ci(n, sm, args.n_boot, rng)
            rows.append(dict(fascia=lab, punti=name, stati=int(sel.sum()),
                             eff_tira=e1, eff_tira_lo=lo[0], eff_tira_hi=hi[0],
                             eff_aspetta=e0, eff_aspetta_lo=lo[1], eff_aspetta_hi=hi[1],
                             DdD=dd, DdD_lo=lo[2], DdD_hi=hi[2]))
    did = pd.DataFrame(rows)
    for lab in order:
        r = did[(did["fascia"] == lab) & (did["punti"] == "reali")]
        p = did[(did["fascia"] == lab) & (did["punti"] == "previsti")]
        if r.empty:
            continue
        r, p = r.iloc[0], p.iloc[0]
        print(f"\nSecondi {lab} ({r['stati']:,} stati)        punti reali               previsti")
        for txt, key in [("dove dice TIRA (tiro - attesa)", "eff_tira"),
                         ("dove dice ASPETTA (tiro - attesa)", "eff_aspetta"),
                         ("differenza delle differenze", "DdD")]:
            print(f"   {txt:<34s}{fmt_ci(r[key], r[key + '_lo'], r[key + '_hi']):<26s}"
                  f"{fmt_ci(p[key], p[key + '_lo'], p[key + '_hi'])}")
    print("\nLettura: DdD reale vicina a zero in una fascia = li' il consiglio 'tira' non")
    print("riconosce gli stati in cui tirare rendeva di piu': aspettare era ragionevole.")

    # ------------------------------------------------------------ 3
    section("3. Dopo il primo stato D di ogni azione: cosa succede davvero")
    d = a[a["D"]].sort_values("tau", ascending=False)
    first = d.groupby(["chance_id", "fascia"], observed=True).head(1).copy()
    first = first.drop(columns=["end_kind"]).join(endings, on="chance_id")
    first["secondi alla fine"] = first["tau"] - first["end_tau"]
    first["dopo un tiro"] = first["end_kind"] == "shot"
    first["tiro poi preso migliore"] = first["shot_R"] > first["R_rf"]
    rows = []
    for lab in order:
        s = first[first["fascia"] == lab]
        if s.empty:
            continue
        y_c = boot_mean(s["Y"] - s["C_obs"], s["game_id"], args.n_boot, rng)
        y_r = boot_mean(s["Y"] - s["R_rf"], s["game_id"], args.n_boot, rng)
        sh = s[s["dopo un tiro"]]
        rows.append({
            "fascia": lab, "azioni": len(s),
            "R rifiutato": s["R_rf"].mean(), "C_oss previsto": s["C_obs"].mean(),
            "punti reali": s["Y"].mean(),
            "reali - C_oss": y_c[0], "IC basso (C)": y_c[1], "IC alto (C)": y_c[2],
            "reali - R rifiutato": y_r[0], "IC basso (R)": y_r[1], "IC alto (R)": y_r[2],
            "finisce con un tiro": s["dopo un tiro"].mean(),
            "palla persa": (s["end_kind"] == "TO").mean(),
            "palla persa nell'ultimo secondo": s["violation"].mean(),
            "fallo personale": (s["end_kind"] == "PF").mean(),
            "secondi alla fine (mediana)": s["secondi alla fine"].median(),
            "R del tiro poi preso": sh["shot_R"].mean(),
            "tiro poi preso migliore del rifiutato": sh["tiro poi preso migliore"].mean(),
        })
    after = pd.DataFrame(rows).set_index("fascia")
    print(after.round(3).T.to_string())
    print("\nLettura: 'reali - R rifiutato' < 0 = il tiro rifiutato valeva piu' di quanto")
    print("l'azione ha poi prodotto (errore dei giocatori); 'reali - C_oss' > 0 = aspettare e'")
    print("andato meglio di quanto il modello prevede per l'attesa (i giocatori vedono di piu').")
    print("Un'azione con disaccordi in piu' fasce conta una volta per fascia.")

    t1.to_csv(OUT / "early_clock_bands.csv")
    did.to_csv(OUT / "early_clock_did.csv", index=False)
    after.to_csv(OUT / "early_clock_after.csv")
    print(f"\nScritti in {OUT}: early_clock_bands.csv, early_clock_did.csv, early_clock_after.csv")


if __name__ == "__main__":
    main()
