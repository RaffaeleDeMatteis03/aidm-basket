"""Blocco B, punto 1: cosa cambia nel modello di decisione passando dal vecchio valore del
tiro (M0, 15 variabili) a quello finale (M2, 17 variabili con abilita' del tiratore e
secondi con la palla).

Il confronto e' "pulito": i cluster e le transizioni non dipendono da R, quindi le due
versioni condividono le stesse celle (tau, cluster) e la stessa catena. Tutte le
differenze vengono solo dal modello del tiro.

Ingressi (results/phase3), scritti da build_mdp.py e da due lanci di solve_mdp.py:
    mdp_states_k{k}.csv                 colonne R_rf (M2) e R_M0 (vecchio)
    propensity.csv                      propensione al tiro (per il vincolo)
    thresholds_k{k}_p{m}.csv            soglie C con R_rf     (solve_mdp --min-prop m)
    thresholds_k{k}_M0_p{m}.csv         soglie C con R_M0     (solve_mdp --R M0 --min-prop m)
    e4_policies_k{k}_p{m}.csv, e4_policies_k{k}_M0_p{m}.csv   risultati del confronto tra politiche
    e4_prop_sweep_k{k}.csv, e4_prop_sweep_k{k}_M0.csv         (facoltativi) sweep del vincolo

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/compare_R.py > results/blockB/compare_M0_M2.txt
Opzioni: --k 12, --min-prop 0.05, --prop rf.
Scrive in results/blockB: compare_M0_M2_thresholds.csv, compare_M0_M2_R_by_band.csv,
compare_M0_M2_decisions.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

P3 = Path("results/phase3")
OUT = Path("results/blockB")
T = 24
BANDS = [-1, 4, 8, 12, 16, 20, 24]
BAND_LABELS = ["0-4", "5-8", "9-12", "13-16", "17-20", "21-24"]


def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def tag(k, R, m):
    return f"k{k}" + ("" if R == "rf" else f"_{R}") + ("" if m == 0 else f"_p{m:g}")


def read_thresholds(path):
    C = pd.read_csv(path, index_col=0)
    return C.to_numpy()                       # righe = tau 0..24, colonne = cluster


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--min-prop", type=float, default=0.05)
    ap.add_argument("--prop", default="rf")
    args = ap.parse_args()
    k, m = args.k, args.min_prop
    OUT.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(P3 / f"mdp_states_k{k}.csv")
    for c in ["R_rf", "R_M0"]:
        if c not in df.columns:
            raise SystemExit(f"manca la colonna {c} in mdp_states_k{k}.csv: rilanciare build_mdp.py")
    pr = pd.read_csv(P3 / "propensity.csv", usecols=["chance_id", "t_to_end", f"p_shot_{args.prop}"])
    df = df.merge(pr, on=["chance_id", "t_to_end"], how="left")
    prop = df[f"p_shot_{args.prop}"].fillna(0.0)

    avail = df["R_rf"].notna() & (df["shot_available"] == 1)
    if not (avail == (df["R_M0"].notna() & (df["shot_available"] == 1))).all():
        raise SystemExit("R_rf e R_M0 non sono disponibili negli stessi stati")
    allowed = avail & ((prop >= m) | (df["shot_taken"] == 1))
    band = pd.cut(df["tau"], BANDS, labels=BAND_LABELS)

    # ------------------------------------------------------------------ 1. R
    section("1. Valore del tiro stato per stato (stati di decisione con tiro disponibile)")
    a = df[avail]
    d = a["R_rf"] - a["R_M0"]
    print(f"Stati: {len(a):,}   di cui tiri veri: {int(a['shot_taken'].sum()):,}")
    print(f"R medio:  M0 {a['R_M0'].mean():.4f}   M2 {a['R_rf'].mean():.4f}   "
          f"differenza media (M2 - M0) {d.mean():+.4f}")
    print(f"Deviazione standard di R:  M0 {a['R_M0'].std():.4f}   M2 {a['R_rf'].std():.4f}")
    print(f"Correlazione:  Pearson {a['R_rf'].corr(a['R_M0']):.4f}   "
          f"Spearman (ordine) {a['R_rf'].corr(a['R_M0'], method='spearman'):.4f}")
    q = d.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    print("Differenza M2 - M0, percentili 5/25/50/75/95: "
          + "  ".join(f"{v:+.3f}" for v in q))
    print(f"Quota di stati con |differenza| > 0,05: {(d.abs() > 0.05).mean():.1%}   "
          f"> 0,10: {(d.abs() > 0.10).mean():.1%}")
    t1 = (a.assign(diff=d, tiro=np.where(a["shot_taken"] == 1, "tiri veri", "altri stati"))
          .groupby("tiro")[["R_M0", "R_rf", "diff"]].mean())
    t1.columns = ["R M0", "R M2", "M2 - M0"]
    print("\nTiri veri contro altri stati con tiro disponibile:")
    print(t1.round(4).to_string())
    t1b = (a.assign(diff=d, fascia=band[avail])
           .groupby("fascia", observed=True)[["R_M0", "R_rf", "diff"]].mean())
    t1b.columns = ["R M0", "R M2", "M2 - M0"]
    print("\nPer secondi rimasti (tau):")
    print(t1b.round(4).to_string())

    # ------------------------------------------------------------- 2. soglie
    section(f"2. Soglie di tiro C (vincolo di propensione {m:g})")
    C_new = read_thresholds(P3 / f"thresholds_{tag(k, 'rf', m)}.csv")
    C_old = read_thresholds(P3 / f"thresholds_{tag(k, 'M0', m)}.csv")
    n_cell = np.zeros((T + 1, k))
    np.add.at(n_cell, (df["tau"].to_numpy(), df["cluster"].to_numpy()), 1)
    w = np.maximum(n_cell, 1e-9)
    rows = []
    for tau in range(1, T + 1):
        rows.append(dict(tau=tau, soglia_M0=np.average(C_old[tau], weights=w[tau]),
                         soglia_M2=np.average(C_new[tau], weights=w[tau])))
    t2 = pd.DataFrame(rows).set_index("tau")
    t2["M2 - M0"] = t2["soglia_M2"] - t2["soglia_M0"]
    print("Soglia media (pesata sugli stati di ogni cella):")
    print(t2.loc[[24, 20, 16, 12, 8, 4, 2, 1]].round(4).to_string())
    dc = np.abs(C_new[1:] - C_old[1:])
    i, j = np.unravel_index(np.argmax(dc), dc.shape)
    print(f"\nDifferenza massima su una cella: {dc.max():.4f} (tau = {i + 1}, cluster {j}); "
          f"mediana {np.median(dc):.4f}")
    mono = {name: int((np.diff(C[1:], axis=0) < -1e-9).sum()) for name, C in
            [("M0", C_old), ("M2", C_new)]}
    print(f"Monotonia, coppie (tau, cluster) in cui la soglia scende aggiungendo un secondo: "
          f"M0 {mono['M0']}, M2 {mono['M2']} su {(T - 1) * k}")

    # --------------------------------------------------------- 3. decisioni
    section("3. Decisioni della politica ottima (stati in cui il tiro e' ammesso)")
    tau_a, cl_a = df["tau"].to_numpy(), df["cluster"].to_numpy()
    shoot_new = allowed & (df["R_rf"] >= C_new[tau_a, cl_a])
    shoot_old = allowed & (df["R_M0"] >= C_old[tau_a, cl_a])
    played = df["shot_taken"] == 1
    x = pd.DataFrame({"fascia": band, "ottima M0": shoot_old, "ottima M2": shoot_new,
                      "giocatori": played})[allowed]
    x["cambia"] = x["ottima M0"] != x["ottima M2"]
    x["da tira ad aspetta"] = x["ottima M0"] & ~x["ottima M2"]
    x["da aspetta a tira"] = ~x["ottima M0"] & x["ottima M2"]
    x["accordo M0-giocatori"] = x["ottima M0"] == x["giocatori"]
    x["accordo M2-giocatori"] = x["ottima M2"] == x["giocatori"]
    print(f"Stati con tiro ammesso: {len(x):,}")
    print(f"La decisione cambia nel {x['cambia'].mean():.1%} degli stati "
          f"(da tira ad aspetta {x['da tira ad aspetta'].mean():.1%}, "
          f"da aspetta a tira {x['da aspetta a tira'].mean():.1%})")
    print("\nQuota di stati per fascia di tau (le prime tre colonne: quota in cui si tira):")
    t3 = x.groupby("fascia", observed=True)[
        ["ottima M0", "ottima M2", "giocatori", "cambia", "accordo M0-giocatori",
         "accordo M2-giocatori"]].mean()
    t3.insert(0, "stati", x.groupby("fascia", observed=True).size())
    print(t3.round(3).to_string())

    # --------------------------------------------------------------- 4. confronto
    section("4. Confronto tra politiche - punti per possesso fuori campione")
    e_new = pd.read_csv(P3 / f"e4_policies_{tag(k, 'rf', m)}.csv", index_col=0)
    e_old = pd.read_csv(P3 / f"e4_policies_{tag(k, 'M0', m)}.csv", index_col=0)
    cols = ["fuori campione", "IC 2,5%", "IC 97,5%", "ottima meno questa",
            "IC diff 2,5%", "IC diff 97,5%"]
    t4 = pd.concat({"M0": e_old[cols], "M2": e_new[cols]}, axis=1)
    print(t4.round(4).T.to_string())

    sw_new, sw_old = P3 / f"e4_prop_sweep_k{k}.csv", P3 / f"e4_prop_sweep_k{k}_M0.csv"
    if sw_new.exists() and sw_old.exists():
        section("5. Sweep del vincolo di propensione")
        s_new, s_old = pd.read_csv(sw_new, index_col=0), pd.read_csv(sw_old, index_col=0)
        keep = ["ottima", "ottima - osservata", "ottima - soglia fissa", "ottima - miope"]
        print(pd.concat({"M0": s_old[keep], "M2": s_new[keep]}, axis=1).round(4).to_string())
    elif sw_new.exists():
        print("\n(Sweep: c'e' solo quello di M2; per M0 il confronto si fa con il testo salvato "
              "in results/phase3_M0/solve_k12_sweep.txt)")

    t2.to_csv(OUT / "compare_M0_M2_thresholds.csv")
    t1b.to_csv(OUT / "compare_M0_M2_R_by_band.csv")
    t3.to_csv(OUT / "compare_M0_M2_decisions.csv")
    print(f"\nScritti in {OUT}: compare_M0_M2_thresholds.csv, compare_M0_M2_R_by_band.csv, "
          "compare_M0_M2_decisions.csv")


if __name__ == "__main__":
    main()
