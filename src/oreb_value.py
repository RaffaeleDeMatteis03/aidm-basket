"""Fase 2: valore medio di un rimbalzo offensivo (V_oreb).

V_oreb = punti segnati dall'attacco dal rimbalzo offensivo finche' la palla non passa
all'altra squadra, in media su tutti i rimbalzi offensivi.

Si calcola dal play-by-play, non dalle azioni del dataset: molte azioni dopo un
rimbalzo offensivo (spesso tap-in) non sono agganciate al tracking, e usarle sole
sottostimerebbe il valore.

Catena dopo un rimbalzo offensivo (eventi finali di pbp.terminal_events, in ordine):
  - si sommano i punti degli eventi successivi della stessa squadra, liberi compresi;
  - si continua dopo un altro errore con rimbalzo offensivo e dopo un fallo personale
    senza liberi (la palla resta all'attacco);
  - ci si ferma dopo un canestro, una palla persa, un fallo con liberi, un errore con
    rimbalzo difensivo o senza rimbalzo, un evento dell'altra squadra o la fine del periodo.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/oreb_value.py                 # le 100 partite del campione
    python src/oreb_value.py --season        # tutta la stagione (piu' lento)
Scrive results/phase2/oreb_value.json (letto da shot_model.py) e stampa un riepilogo.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pbp import prepare_game, read_pbp, terminal_events

PBP = Path("data/raw/pbp/2015-16_pbp.csv")
GAMES = Path("data/raw/games_used.csv")
STATES = Path("data/processed/states.csv")
CHANCES = Path("data/processed/chances.csv")
OUT = Path("results/phase2")


def home_away(g):
    """Id delle due squadre: la casa e' quella delle righe con solo HOMEDESCRIPTION."""
    t = pd.to_numeric(g["PLAYER1_TEAM_ID"], errors="coerce")
    home_rows = g["HOMEDESCRIPTION"].notna() & g["VISITORDESCRIPTION"].isna()
    away_rows = g["VISITORDESCRIPTION"].notna() & g["HOMEDESCRIPTION"].isna()
    home = t[home_rows].mode()
    away = t[away_rows].mode()
    if home.empty or away.empty:
        return None, None
    return int(home.iloc[0]), int(away.iloc[0])


def chain_value(ev, k):
    """Punti dell'attacco dopo il rimbalzo offensivo dell'errore k, e lunghezza della catena."""
    off, per = ev[k]["off_team"], ev[k]["period"]
    pts, n = 0.0, 0
    j = k + 1
    while j < len(ev) and ev[j]["period"] == per and ev[j]["off_team"] == off:
        e = ev[j]
        pts += e["points"]
        n += 1
        keeps_ball = ((e["outcome"] == "shot_missed" and e.get("oreb") == 1)
                      or (e["outcome"] == "foul" and e["foul_type"] == "personal"
                          and e["ft_attempts"] == 0))
        if not keeps_ball:
            break
        j += 1
    return pts, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="store_true", help="tutta la stagione")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    pbp = read_pbp(str(PBP))
    if args.season:
        game_ids = sorted(pbp["GAME_ID"].dropna().unique().astype(int))
    else:
        game_ids = sorted(pd.read_csv(GAMES, dtype={"game_id": str})["game_id"].astype(int))
    print(f"Partite: {len(game_ids)}  ({'stagione' if args.season else 'campione'})")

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
            if e["outcome"] == "shot_missed" and e.get("oreb") == 1:
                pts, n = chain_value(ev, k)
                rows.append(dict(game_id=gid, team_rebound=e.get("team_rebound"),
                                 shot_value=e["shot_value"], points=pts, events=n))
        if n_g % 20 == 0:
            print(f"  {n_g}/{len(game_ids)}", flush=True)
    if skipped:
        print(f"Partite saltate (squadre non riconosciute): {skipped}")

    d = pd.DataFrame(rows)
    # errore standard per partita (i rimbalzi della stessa partita non sono indipendenti)
    per_game = d.groupby("game_id")["points"].agg(["sum", "size"])
    boot = []
    rng = np.random.default_rng(0)
    for _ in range(2000):
        s = per_game.sample(len(per_game), replace=True, random_state=rng.integers(1e9))
        boot.append(s["sum"].sum() / s["size"].sum())
    v, se = d["points"].mean(), float(np.std(boot))

    print("\n" + "=" * 60)
    print("VALORE DI UN RIMBALZO OFFENSIVO")
    print("=" * 60)
    print(f"Rimbalzi offensivi: {len(d):,}")
    print(f"V_oreb = {v:.3f} punti  (errore standard per partita {se:.3f})")
    print(f"Catene vuote (nessun evento finale dopo il rimbalzo): {(d['events'] == 0).sum()}")
    print("\nPer tipo di rimbalzo:")
    print(d.groupby(d["team_rebound"].map({0: "giocatore", 1: "di squadra"}))["points"]
          .agg(["size", "mean"]).round(3).to_string())
    print("\nPer valore del tiro sbagliato:")
    print(d.groupby("shot_value")["points"].agg(["size", "mean"]).round(3).to_string())
    print("\nDistribuzione dei punti della catena:")
    print(d["points"].value_counts().sort_index().to_string())

    # Controllo: con che cronometro riparte l'azione dopo un rimbalzo offensivo?
    if STATES.exists() and CHANCES.exists():
        c = pd.read_csv(CHANCES, usecols=["chance_id", "after_oreb"])
        s = pd.read_csv(STATES, usecols=["chance_id", "t_to_end", "shot_clock_clean"])
        first = s.loc[s.groupby("chance_id")["t_to_end"].idxmax()]
        first = first.merge(c, on="chance_id")
        print("\nCronometro al primo stato dell'azione (shot_clock_clean), mediana:")
        print(first.groupby("after_oreb")["shot_clock_clean"].describe()
              [["count", "25%", "50%", "75%"]].round(1).to_string())

    res = {"V_oreb": round(float(v), 4), "se": round(se, 4), "n": int(len(d)),
           "games": len(game_ids), "scope": "season" if args.season else "sample"}
    (OUT / "oreb_value.json").write_text(json.dumps(res, indent=2))
    d.to_csv(OUT / "oreb_chains.csv", index=False)
    print(f"\nScritto {OUT / 'oreb_value.json'}: {res}")


if __name__ == "__main__":
    main()
