"""Fase 3: valore medio di un fallo personale (V_pf), cioe' di un fallo subito mentre
l'attacco ASPETTA. Nel modello di decisione e' il valore di uno stato assorbente.

V_pf = punti segnati dall'attacco dal fallo in poi, finche' la palla non passa all'altra
squadra, in media su tutti i falli personali. Stessa regola di V_oreb (oreb_value.py):
  - difesa in bonus: contano i tiri liberi, poi la palla passa all'altra squadra;
  - nessun libero (rimessa): la palla resta all'attacco e si sommano i punti degli
    eventi successivi della stessa squadra, con le stesse regole della catena di V_oreb.

Regola dei 14 secondi (NBA 2015-16): dopo un fallo difensivo con meno di 14 s sul
cronometro dei 24, il cronometro torna a 14; con 14 s o piu' resta quello che era.
Quindi, in caso di rimessa, l'azione nuova parte con max(tau, 14) secondi: un fallo
subito a 10 s riparte da 14, uno subito a 20 s riparte da 20.
Il valore della rimessa e' modellato come funzione del cronometro di ripartenza:
    valore_rimessa(tau) = a + b * max(tau, 14)        (regressione sui falli osservati)
e il valore del fallo, per ogni tau da 0 a 24, e':
    V_pf(tau) = quota_liberi * valore_liberi + (1 - quota_liberi) * valore_rimessa(tau)

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/pf_value.py > results/phase3/pf_value.txt
Scrive results/phase3/pf_value.json (letto da solve_mdp.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from oreb_value import GAMES, PBP, chain_value, home_away
from pbp import prepare_game, read_pbp, terminal_events

CHANCES = Path("data/processed/chances.csv")
SCORED = Path("data/processed/states_scored.csv")
OUT = Path("results/phase3")
N_BOOT = 2000
SEED = 0


def foul_value(ev, k):
    """Punti dell'attacco dal fallo personale k in poi, finche' tiene la palla."""
    pts = float(ev[k]["points"])                 # tiri liberi del fallo (0 se rimessa)
    if ev[k]["ft_attempts"] == 0:                # rimessa: la palla resta all'attacco
        pts += chain_value(ev, k)[0]
    return pts


def boot_se(d, col="points", n_boot=N_BOOT):
    """Errore standard per partita: si ricampionano le partite, non i singoli falli."""
    if len(d) == 0:
        return np.nan
    per_game = d.groupby("game_id")[col].agg(["sum", "size"])
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(n_boot):
        s = per_game.sample(len(per_game), replace=True, random_state=rng.integers(1e9))
        boot.append(s["sum"].sum() / s["size"].sum())
    return float(np.std(boot))


def summary(d, label):
    return dict(group=label, n=int(len(d)), mean=round(float(d["points"].mean()), 4),
                se=round(boot_se(d), 4))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pbp = read_pbp(str(PBP))
    game_ids = sorted(pd.read_csv(GAMES, dtype={"game_id": str})["game_id"].astype(int))
    print(f"Partite: {len(game_ids)}")

    rows, skipped = [], 0
    for n_g, gid in enumerate(game_ids, 1):
        raw = pbp[pbp["GAME_ID"] == gid]
        home, away = home_away(raw)
        if home is None:
            skipped += 1
            continue
        g = prepare_game(pbp, str(gid), home, away)
        ev = terminal_events(g, home, away)
        for k, e in enumerate(ev):
            if e["outcome"] == "foul" and e["foul_type"] == "personal":
                rows.append(dict(game_id=gid, eventnum=e["eventnum"],
                                 ft_attempts=e["ft_attempts"], ft_points=e["points"],
                                 points=foul_value(ev, k)))
        if n_g % 20 == 0:
            print(f"  {n_g}/{len(game_ids)}", flush=True)
    if skipped:
        print(f"Partite saltate (squadre non riconosciute): {skipped}")
    d = pd.DataFrame(rows)

    # Cronometro dei 24 al momento del fallo: dallo stato finale dell'azione nel dataset
    # (preso prima dell'eventuale ritorno a 14). Solo per i falli agganciati al tracking.
    ch = pd.read_csv(CHANCES, usecols=["chance_id", "game_id", "pbp_eventnum", "foul_type"])
    ch = ch[ch["foul_type"] == "personal"]
    sc = pd.read_csv(SCORED, usecols=["chance_id", "t_to_end", "shot_clock_clean"])
    sc = sc[sc["t_to_end"] == 0][["chance_id", "shot_clock_clean"]]
    ch = ch.merge(sc, on="chance_id", how="left")
    d = d.merge(ch.rename(columns={"pbp_eventnum": "eventnum"})[
        ["game_id", "eventnum", "shot_clock_clean"]], on=["game_id", "eventnum"], how="left")

    def line(title):
        print("\n" + "=" * 64 + f"\n{title}\n" + "=" * 64)

    line("VALORE DI UN FALLO PERSONALE (V_pf)")
    overall = summary(d, "tutti")
    print(f"Falli personali nel play-by-play: {len(d):,}")
    print(f"V_pf = {overall['mean']:.3f} punti  (errore standard per partita {overall['se']:.3f})")

    line("Per tipo: tiri liberi (bonus) o rimessa")
    d["tipo"] = np.where(d["ft_attempts"] > 0, "liberi", "rimessa")
    by_type = [summary(d[d["tipo"] == t], t) for t in ["liberi", "rimessa"]]
    for r in by_type:
        print(f"  {r['group']:8s}  n = {r['n']:5,}  quota = {r['n'] / len(d):.1%}  "
              f"valore = {r['mean']:.3f}  (es {r['se']:.3f})")
    ft = d[d["tipo"] == "liberi"]
    if len(ft):
        print(f"  liberi segnati per fallo con liberi: {ft['ft_points'].mean():.3f}")

    line("Regola dei 14 secondi (falli agganciati al tracking)")
    m = d[d["shot_clock_clean"].notna()].copy()
    print(f"Falli con cronometro noto: {len(m):,} di {len(d):,}")
    m["fascia"] = np.where(m["shot_clock_clean"] < 14, "< 14 s", ">= 14 s")
    by_clock = []
    for t in ["rimessa", "liberi"]:
        for f in ["< 14 s", ">= 14 s"]:
            r = summary(m[(m["tipo"] == t) & (m["fascia"] == f)], f"{t}, {f}")
            by_clock.append(r)
            print(f"  {r['group']:20s}  n = {r['n']:5,}  valore = {r['mean']:.3f}  (es {r['se']:.3f})")
    fine = pd.cut(m["shot_clock_clean"], [0, 7, 14, 19, 24.01], right=False)
    print("\nSolo rimesse, fasce piu' fini del cronometro al fallo:")
    print(m[m["tipo"] == "rimessa"].groupby(fine, observed=True)["points"]
          .agg(["size", "mean"]).round(3).to_string())
    # ---- Valore in funzione del cronometro (regola dei 14 secondi) --------------
    line("Valore del fallo per ogni tau (regola dei 14 secondi)")
    r = m[m["tipo"] == "rimessa"].copy()
    r["restart"] = np.maximum(r["shot_clock_clean"], 14.0)

    def fit(df):
        X = np.column_stack([np.ones(len(df)), df["restart"].to_numpy()])
        return np.linalg.lstsq(X, df["points"].to_numpy(), rcond=None)[0]

    a, b = (float(x) for x in fit(r))
    # errore standard della pendenza per partita (si ricampionano le partite)
    rng = np.random.default_rng(SEED)
    games = r["game_id"].unique()
    by_game = r.set_index("game_id")
    slopes = [fit(by_game.loc[rng.choice(games, len(games), replace=True)])[1]
              for _ in range(N_BOOT)]
    b_se = float(np.std(slopes))
    print(f"Rimesse con cronometro noto: {len(r):,}")
    print(f"valore_rimessa = {a:.3f} + {b:.4f} * max(tau, 14)   "
          f"(pendenza: errore standard per partita {b_se:.4f})")
    print(f"Guadagno di valore tra ripartire da 14 s e da 24 s: {10 * b:+.3f} punti")

    share_ft = float((d["tipo"] == "liberi").mean())
    v_ft = float(d.loc[d["tipo"] == "liberi", "points"].mean())
    taus = np.arange(25)
    v_rim = a + b * np.maximum(taus, 14)
    v_pf = share_ft * v_ft + (1 - share_ft) * v_rim
    print(f"Quota di falli con liberi = {share_ft:.3f}, valore con liberi = {v_ft:.3f}")
    print("\n tau   rimessa   V_pf(tau)")
    for t in [0, 5, 10, 13, 14, 16, 18, 20, 22, 24]:
        print(f"{t:4d}   {v_rim[t]:7.3f}   {v_pf[t]:9.3f}")

    print("\nControllo: rimesse, media osservata contro modello, per fascia di cronometro")
    for lo, hi in [(0, 14), (14, 19), (19, 24.01)]:
        sel = r[(r["shot_clock_clean"] >= lo) & (r["shot_clock_clean"] < hi)]
        if len(sel):
            print(f"  {lo:>2}-{hi:<5} s: n = {len(sel):4d}  osservato {sel['points'].mean():.3f}"
                  f"  modello {(a + b * sel['restart']).mean():.3f}")

    res = {"V_pf": overall["mean"], "se": overall["se"], "n": overall["n"],
           "share_ft": round(share_ft, 4), "value_ft": round(v_ft, 4),
           "restart_a": round(a, 4), "restart_b": round(b, 4), "restart_b_se": round(b_se, 4),
           "n_restart_fit": int(len(r)),
           "V_pf_by_tau": [round(float(v), 4) for v in v_pf],
           "by_type": by_type, "by_clock": by_clock, "games": len(game_ids)}
    (OUT / "pf_value.json").write_text(json.dumps(res, indent=2))
    d.to_csv(OUT / "pf_chains.csv", index=False)
    print(f"\nScritto {OUT / 'pf_value.json'}")


if __name__ == "__main__":
    main()
