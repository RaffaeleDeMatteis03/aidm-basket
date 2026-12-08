"""Blocco A, passo 2: statistiche di stagione di ogni giocatore (2015-16).

Servono per gli iper-ruoli (player_roles.py). Due fonti:

* Play-by-play della stagione (1.230 partite): tiri da 2 e da 3, tiri al ferro, tiri
  liberi, assist, rimbalzi, palle perse, recuperi, stoppate, falli e i MINUTI giocati.
  I minuti non sono scritti nel play-by-play: si ricostruiscono dalle sostituzioni.
  Per ogni periodo di ogni partita:
    1. chi e' in campo all'inizio del periodo? Un giocatore e' "titolare del periodo"
       se compare in un evento (tiro, rimbalzo, fallo, ...) prima di essere fatto entrare,
       oppure se la sua prima sostituzione nel periodo e' un'uscita;
    2. si scorrono le sostituzioni: chi esce accumula il tempo dal suo ingresso;
    3. a fine periodo chi e' in campo accumula il tempo rimasto.
  Un giocatore che resta in campo per tutto un periodo senza comparire in nessun evento
  non viene visto: il controllo "5 giocatori per squadra a inizio periodo" e la somma dei
  minuti di squadra (5 x durata della partita) dicono quanto spesso succede.

* Kaggle all_seasons.csv: altezza (cm), peso (kg), eta', partite giocate e alcune
  percentuali gia' calcolate dalla NBA "per possesso" (usg_pct, ast_pct, oreb_pct,
  dreb_pct, ts_pct). Il file non ha l'id NBA: aggancio per nome (vedi norm_name in
  inspect_players.py) piu' le correzioni a mano in MANUAL.

Controllo dell'aggancio: partite giocate, punti, rimbalzi e assist a partita calcolati
dal play-by-play devono coincidere con quelli del file Kaggle.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/player_stats.py > results/players/player_stats.txt
Scrive data/processed/player_stats.csv (una riga per giocatore).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from inspect_players import is_player, norm_name

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MADE, MISSED, FREE_THROW, REBOUND, TURNOVER, FOUL, SUB, JUMP_BALL = 1, 2, 3, 4, 5, 6, 8, 10
# eventi in cui chi compare e' sicuramente in campo
ON_COURT_TYPES = {MADE, MISSED, FREE_THROW, REBOUND, TURNOVER, FOUL, JUMP_BALL}
RIM_WORDS = re.compile(r"LAYUP|DUNK|TIP|FINGER ROLL|ALLEY OOP|PUTBACK")
DIST = re.compile(r"(\d+)'")
REB_COUNTS = re.compile(r"\(OFF:\s*(\d+)\s+DEF:\s*(\d+)\)")
TECHNICAL = re.compile(r"T\.FOUL|TECHNICAL|DOUBLE TECH")
RIM_FT = 3                       # un tiro con distanza scritta <= 3 piedi e' "al ferro"
# id NBA -> nome in all_seasons.csv, per i nomi che la normalizzazione non aggancia
MANUAL = {101236: "Chuck Hayes"}


def clock_sec(s) -> float:
    try:
        m, sec = str(s).split(":")
        return int(m) * 60 + float(sec)
    except ValueError:
        return np.nan


def period_length(period: int) -> float:
    return 720.0 if period <= 4 else 300.0


# --------------------------------------------------------------------------- lettura
def read_pbp(path: Path) -> pd.DataFrame:
    cols = ["GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "PERIOD", "PCTIMESTRING",
            "HOMEDESCRIPTION", "VISITORDESCRIPTION", "NEUTRALDESCRIPTION"]
    for k in (1, 2, 3):
        cols += [f"PLAYER{k}_ID", f"PLAYER{k}_NAME", f"PLAYER{k}_TEAM_ID"]
    head = pd.read_csv(path, nrows=0).columns
    cols = [c for c in cols if c in head]
    text = {c: "string" for c in cols if c.endswith("DESCRIPTION") or c.endswith("_NAME")}
    p = pd.read_csv(path, usecols=cols, low_memory=False, dtype=text)
    p["desc"] = ""
    for c in ["HOMEDESCRIPTION", "VISITORDESCRIPTION", "NEUTRALDESCRIPTION"]:
        if c in p:
            p["desc"] = p["desc"] + " " + p[c].fillna("")
    p["desc"] = p["desc"].str.upper().astype(object)
    p["type"] = pd.to_numeric(p["EVENTMSGTYPE"], errors="coerce").fillna(-1).astype(int)
    p["clock"] = p["PCTIMESTRING"].map(clock_sec)
    p["game_id"] = pd.to_numeric(p["GAME_ID"], errors="coerce").astype(np.int64)
    for k in (1, 2, 3):
        ok = is_player(p[f"PLAYER{k}_ID"])
        p[f"p{k}"] = np.where(ok, pd.to_numeric(p[f"PLAYER{k}_ID"], errors="coerce"), -1).astype(np.int64)
        p[f"t{k}"] = pd.to_numeric(p[f"PLAYER{k}_TEAM_ID"], errors="coerce").fillna(-1).astype(np.int64)
    p = p.dropna(subset=["clock"])
    # ordine cronologico: periodo, cronometro che scende, poi numero dell'evento
    p = p.sort_values(["game_id", "PERIOD", "clock", "EVENTNUM"],
                      ascending=[True, True, False, True], kind="stable").reset_index(drop=True)
    return p


def season_players(p: pd.DataFrame) -> set[int]:
    """Giocatori veri: chi tira, prende un rimbalzo o entra/esce con una sostituzione.
    Esclude allenatori e id spuri che compaiono solo in falli tecnici o eventi simili."""
    a = p.loc[p["type"].isin([MADE, MISSED, FREE_THROW, REBOUND]), "p1"]
    b = p.loc[p["type"] == SUB, ["p1", "p2"]].to_numpy().ravel()
    ids = set(a[a > 0]) | set(b[b > 0])
    return {int(i) for i in ids}


# --------------------------------------------------------------------------- minuti
def on_court_players(row, players: set[int]) -> list[tuple[int, int]]:
    """(giocatore, squadra) sicuramente in campo in un evento non di sostituzione."""
    t, d = row.type, row.desc
    if t not in ON_COURT_TYPES:
        return []
    if t == FOUL and TECHNICAL.search(d):        # tecnici: possono riguardare la panchina
        return []
    out = []
    for k in (1, 2, 3):
        pid, team = getattr(row, f"p{k}"), getattr(row, f"t{k}")
        if pid in players and team > 0:
            out.append((pid, team))
    return out


def minutes_one_period(ev: pd.DataFrame, players: set[int], plen: float,
                       qc: dict) -> tuple[dict, dict]:
    """Secondi giocati e squadra di ogni giocatore in un periodo."""
    state: dict[int, str] = {}                   # 'start' in campo all'inizio, 'bench' no
    team_of: dict[int, int] = {}
    for r in ev.itertuples(index=False):
        if r.type == SUB:
            out_p, in_p = r.p1, r.p2
            if out_p in players:
                state.setdefault(out_p, "start")
                team_of.setdefault(out_p, r.t1)
            if in_p in players:
                state.setdefault(in_p, "bench")
                team_of.setdefault(in_p, r.t1 if r.t2 <= 0 else r.t2)
        else:
            for pid, team in on_court_players(r, players):
                state.setdefault(pid, "start")
                team_of.setdefault(pid, team)

    starters = [p for p, s in state.items() if s == "start"]
    n_by_team = defaultdict(int)
    for pl in starters:
        n_by_team[team_of[pl]] += 1
    for n in n_by_team.values():
        qc["team_periods"] += 1
        qc["starters_5"] += int(n == 5)
        qc["starters_less"] += int(n < 5)
        qc["starters_more"] += int(n > 5)

    entry = {pl: plen for pl in starters}         # cronometro all'ingresso in campo
    secs: dict[int, float] = defaultdict(float)
    for r in ev[ev["type"] == SUB].itertuples(index=False):
        out_p, in_p, c = r.p1, r.p2, r.clock
        if out_p in entry:
            secs[out_p] += entry.pop(out_p) - c
        elif out_p in players:
            qc["sub_out_not_on_court"] += 1
        if in_p in players:
            if in_p in entry:
                qc["sub_in_already_on_court"] += 1
            else:
                entry[in_p] = c
    for pl, c in entry.items():                   # fine periodo
        secs[pl] += c
    return secs, team_of


def season_minutes(p: pd.DataFrame, players: set[int]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Minuti per giocatore e partita; minuti totali per squadra e partita (controllo)."""
    qc = defaultdict(int)
    rows = []
    for (g, per), ev in p.groupby(["game_id", "PERIOD"], sort=False):
        secs, team_of = minutes_one_period(ev, players, period_length(int(per)), qc)
        for pl, s in secs.items():
            rows.append((g, int(per), pl, team_of.get(pl, -1), s))
    m = pd.DataFrame(rows, columns=["game_id", "period", "player_id", "team_id", "sec"])
    by_game = m.groupby(["game_id", "player_id"], as_index=False).agg(
        sec=("sec", "sum"), team_id=("team_id", "first"))
    # controllo: per squadra e partita i minuti devono sommare a 5 x durata della partita
    n_per = p.groupby("game_id")["PERIOD"].max()
    length = n_per.map(lambda n: 4 * 720 + max(int(n) - 4, 0) * 300)
    team = m.groupby(["game_id", "team_id"], as_index=False)["sec"].sum()
    team["expected"] = 5 * team["game_id"].map(length)
    team["diff_min"] = (team["sec"] - team["expected"]) / 60
    return by_game, team, qc


# --------------------------------------------------------------------------- conteggi
def season_counts(p: pd.DataFrame, players: set[int]) -> pd.DataFrame:
    c: dict[str, dict[int, float]] = defaultdict(lambda: defaultdict(float))
    games: dict[int, set] = defaultdict(set)

    def add(key, pid, v=1.0):
        if pid in players:
            c[key][pid] += v

    shots = p[p["type"].isin([MADE, MISSED])]
    for r in shots.itertuples(index=False):
        made = r.type == MADE
        three = "3PT" in r.desc
        m = DIST.search(r.desc)
        rim = bool(RIM_WORDS.search(r.desc)) or (m is not None and int(m.group(1)) <= RIM_FT)
        z = "3" if three else "2"
        add(f"fga{z}", r.p1)
        add(f"fgm{z}", r.p1, float(made))
        if rim and not three:
            add("rim_fga", r.p1)
            add("rim_fgm", r.p1, float(made))
        if made:
            add("ast", r.p2)                     # assist: PLAYER2 dei canestri
        elif "BLOCK" in r.desc:
            add("blk", r.p3)                     # stoppata: PLAYER3 dei tiri sbagliati
    ft = p[p["type"] == FREE_THROW]
    for r in ft.itertuples(index=False):
        if "TECHNICAL" in r.desc:
            continue
        add("fta", r.p1)
        add("ftm", r.p1, float("MISS" not in r.desc))
    for r in p[p["type"] == TURNOVER].itertuples(index=False):
        add("tov", r.p1)
        if "STEAL" in r.desc:
            add("stl", r.p2)                     # recupero: PLAYER2 delle palle perse
    for r in p[p["type"] == FOUL].itertuples(index=False):
        if not TECHNICAL.search(r.desc):
            add("pf", r.p1)
    # rimbalzi: la descrizione ha i totali progressivi "(Off:2 Def:5)": si prende il
    # massimo per giocatore e partita
    reb = p[(p["type"] == REBOUND) & (p["p1"] > 0)]
    oc = reb["desc"].str.extract(REB_COUNTS).astype(float)
    reb = reb.assign(o=oc[0], d=oc[1]).dropna(subset=["o"])
    rg = reb.groupby(["game_id", "p1"])[["o", "d"]].max().groupby("p1").sum()
    for pid, r in rg.iterrows():
        add("oreb", int(pid), r["o"])
        add("dreb", int(pid), r["d"])
    # punti (per il controllo con Kaggle)
    out = pd.DataFrame({k: pd.Series(v) for k, v in c.items()}).fillna(0)
    out.index.name = "player_id"
    for k in ["fga2", "fgm2", "fga3", "fgm3", "rim_fga", "rim_fgm", "fta", "ftm", "ast", "blk",
              "tov", "stl", "pf", "oreb", "dreb"]:
        if k not in out:
            out[k] = 0.0
    out["pts"] = 2 * out["fgm2"] + 3 * out["fgm3"] + out["ftm"]
    return out.reset_index()


# --------------------------------------------------------------------------- nomi e Kaggle
def player_names(p: pd.DataFrame) -> pd.Series:
    parts = []
    for k in (1, 2, 3):
        n = f"PLAYER{k}_NAME"
        if n in p:
            d = p.loc[(p[f"p{k}"] > 0) & p[n].notna(), [f"p{k}", n]]
            parts.append(d.set_axis(["player_id", "name"], axis=1))
    d = pd.concat(parts)
    return d.groupby("player_id")["name"].agg(lambda s: s.value_counts().index[0])


def join_kaggle(st: pd.DataFrame, kaggle_path: Path, season: str) -> pd.DataFrame:
    kg = pd.read_csv(kaggle_path)
    kg = kg[kg["season"] == season].copy()
    kg["key"] = kg["player_name"].map(norm_name)
    st = st.copy()
    st["key"] = st["name"].fillna("").map(norm_name)
    st["kaggle_name"] = st["key"].map(dict(zip(kg["key"], kg["player_name"])))
    for pid, nm in MANUAL.items():
        st.loc[st["player_id"] == pid, "kaggle_name"] = nm
    # un nome Kaggle a due id: lo tiene chi ha giocato piu' minuti
    st = st.sort_values("min", ascending=False)
    dup = st["kaggle_name"].notna() & st["kaggle_name"].duplicated()
    if dup.any():
        print("Nomi Kaggle assegnati a piu' id (tenuto quello con piu' minuti):")
        print(st.loc[st["kaggle_name"].isin(st.loc[dup, "kaggle_name"]),
                     ["player_id", "name", "kaggle_name", "min"]].to_string(index=False))
        st.loc[dup, "kaggle_name"] = np.nan
    keep = ["player_name", "team_abbreviation", "age", "player_height", "player_weight", "gp",
            "pts", "reb", "ast", "usg_pct", "ast_pct", "oreb_pct", "dreb_pct", "ts_pct"]
    k = kg[keep].rename(columns={"player_name": "kaggle_name", "team_abbreviation": "kg_team",
                                 "player_height": "height_cm", "player_weight": "weight_kg",
                                 "gp": "kg_gp", "pts": "kg_pts", "reb": "kg_reb", "ast": "kg_ast"})
    out = st.merge(k, on="kaggle_name", how="left").drop(columns="key")
    unused = sorted(set(kg["player_name"]) - set(out["kaggle_name"].dropna()))
    print(f"Giocatori Kaggle {season} non agganciati: {len(unused)}"
          + (f" ({', '.join(unused[:30])}{', ...' if len(unused) > 30 else ''})" if unused else ""))
    return out.sort_values("player_id").reset_index(drop=True)


# --------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pbp", default="data/raw/pbp/2015-16_pbp.csv")
    ap.add_argument("--kaggle", default="data/raw/external/all_seasons.csv")
    ap.add_argument("--tracking-players", default="data/processed/players_tracking.csv")
    ap.add_argument("--states", default="data/processed/states.csv")
    ap.add_argument("--season", default="2015-16")
    ap.add_argument("--out", default="data/processed/player_stats.csv")
    a = ap.parse_args(argv)

    print("=" * 72 + "\nSTATISTICHE DEI GIOCATORI, STAGIONE " + a.season + "\n" + "=" * 72)
    p = read_pbp(Path(a.pbp))
    players = season_players(p)
    print(f"Eventi: {len(p):,}   partite: {p['game_id'].nunique():,}   giocatori: {len(players):,}")

    # controllo dell'ipotesi sulle sostituzioni: "SUB: X FOR Y", X = PLAYER2 entra
    subs = p[(p["type"] == SUB) & (p["p2"] > 0)]
    if "PLAYER2_NAME" in subs:
        last = subs["PLAYER2_NAME"].fillna("").str.split().str[-1].str.upper()
        before_for = subs["desc"].str.extract(r"SUB:\s*(.*?)\s+FOR\s", expand=False).fillna("")
        ok = [l in b for l, b in zip(last, before_for)]
        print(f"Sostituzioni in cui PLAYER2 e' chi entra (nome prima di \"FOR\"): {np.mean(ok):.1%}")

    # ---- minuti
    print("\n--- Minuti ricostruiti dalle sostituzioni ---")
    by_game, team, qc = season_minutes(p, players)
    tp = max(qc["team_periods"], 1)
    print(f"Periodi-squadra: {qc['team_periods']:,}; con 5 titolari del periodo trovati: "
          f"{qc['starters_5'] / tp:.1%}; meno di 5: {qc['starters_less'] / tp:.2%}; "
          f"piu' di 5: {qc['starters_more'] / tp:.2%}")
    print(f"Uscite di giocatori che non risultavano in campo: {qc['sub_out_not_on_court']}; "
          f"ingressi di giocatori gia' in campo: {qc['sub_in_already_on_court']}")
    d = team["diff_min"]
    print(f"Minuti di squadra per partita meno 5 x durata (atteso 0), su {len(team):,} squadre-partita:")
    print(f"   esattamente 0 (entro 0,1 min): {(d.abs() <= 0.1).mean():.1%};  entro 1 min: "
          f"{(d.abs() <= 1).mean():.1%};  entro 12 min (un giocatore per un quarto): "
          f"{(d.abs() <= 12).mean():.1%}")
    print(f"   mediana {d.median():+.2f}, 1-esimo percentile {d.quantile(.01):+.1f}, "
          f"99-esimo {d.quantile(.99):+.1f}")
    neg = by_game["sec"] < 0
    if neg.any():
        print(f"   ATTENZIONE: {neg.sum()} righe giocatore-partita con tempo negativo")

    season = by_game.groupby("player_id").agg(min=("sec", lambda s: s.sum() / 60),
                                              games=("sec", lambda s: int((s > 0).sum())))
    season = season.reset_index()

    # ---- conteggi
    cnt = season_counts(p, players)
    st = pd.DataFrame({"player_id": sorted(players)})
    st = st.merge(player_names(p).rename("name"), left_on="player_id", right_index=True, how="left")
    st = st.merge(season, on="player_id", how="left").merge(cnt, on="player_id", how="left")
    st[["min", "games"]] = st[["min", "games"]].fillna(0)
    st = st.fillna({c: 0 for c in cnt.columns if c != "player_id"})

    # ruolo dichiarato nel tracking (solo per i giocatori delle nostre 100 partite)
    tp_path = Path(a.tracking_players)
    if tp_path.exists():
        tr = pd.read_csv(tp_path, usecols=["player_id", "position"])
        tr["pos3"] = tr["position"].fillna("").str[0].replace("", np.nan)
        st = st.merge(tr, on="player_id", how="left")

    # ---- tassi (per 36 minuti e quote sui tiri)
    fga = st["fga2"] + st["fga3"]
    m36 = st["min"].where(st["min"] > 0) / 36
    st["fga"] = fga
    for k in ["ast", "stl", "blk", "tov", "pf", "oreb", "dreb", "fga", "pts"]:
        st[f"{k}36"] = st[k] / m36
    st["three_rate"] = st["fga3"] / fga.where(fga > 0)      # quota di tiri da 3
    st["rim_rate"] = st["rim_fga"] / fga.where(fga > 0)     # quota di tiri al ferro
    st["ft_rate"] = st["fta"] / fga.where(fga > 0)          # liberi per tiro dal campo

    # ---- Kaggle
    print("\n--- Aggancio con all_seasons.csv ---")
    st = join_kaggle(st, Path(a.kaggle), a.season)
    ok = st["kaggle_name"].notna()
    print(f"Giocatori del play-by-play agganciati: {ok.sum()} su {len(st)}; "
          f"minuti coperti: {st.loc[ok, 'min'].sum() / st['min'].sum():.2%}")
    miss = st[~ok & (st["min"] > 0)].sort_values("min", ascending=False)
    if len(miss):
        print("Non agganciati con minuti giocati:")
        print(miss[["player_id", "name", "min", "games"]].head(20).round(1).to_string(index=False))

    # ---- controllo: le statistiche del play-by-play coincidono con Kaggle?
    print("\n--- Controllo: play-by-play contro Kaggle (giocatori agganciati) ---")
    k = st[ok & (st["games"] > 0)].copy()
    k["pbp_pts"] = k["pts"] / k["games"]
    k["pbp_reb"] = (k["oreb"] + k["dreb"]) / k["games"]
    k["pbp_ast"] = k["ast"] / k["games"]
    rows = []
    for lab, a_, b_ in [("partite giocate", "games", "kg_gp"), ("punti a partita", "pbp_pts", "kg_pts"),
                        ("rimbalzi a partita", "pbp_reb", "kg_reb"), ("assist a partita", "pbp_ast", "kg_ast")]:
        dd = (k[a_] - k[b_]).abs()
        rows.append((lab, dd.median(), (dd <= (1 if lab == "partite giocate" else 0.15)).mean(),
                     dd.quantile(.95), dd.max()))
    print(f"   {'statistica':<20}{'diff. mediana':>14}{'entro tolleranza':>18}{'95-esimo perc.':>16}{'massima':>10}")
    for r in rows:
        print(f"   {r[0]:<20}{r[1]:>14.2f}{r[2]:>17.1%}{r[3]:>16.2f}{r[4]:>10.2f}")
    print("   (tolleranza: 1 partita; 0,15 a partita per punti, rimbalzi, assist: Kaggle arrotonda a 0,1)")
    k["bad"] = ((k["games"] - k["kg_gp"]).abs() > 2) | ((k["pbp_pts"] - k["kg_pts"]).abs() > 1)
    if k["bad"].any():
        print("Giocatori con differenze grandi (piu' di 2 partite o di 1 punto a partita):")
        cols = ["player_id", "name", "kaggle_name", "games", "kg_gp", "pbp_pts", "kg_pts", "min"]
        print(k.loc[k["bad"], cols].sort_values("min", ascending=False).head(25)
              .round(1).to_string(index=False))

    # ---- giocatori del campione
    sp = Path(a.states)
    if sp.exists():
        s = pd.read_csv(sp, usecols=["t_to_end", "outcome", "foul_type", "handler_id", "def1_id"])
        shot = (s["t_to_end"] == 0) & (s["outcome"].isin(["shot_made", "shot_missed"])
                                       | ((s["outcome"] == "foul") & (s["foul_type"] == "shooting")))
        s = s[shot]
        print("\n--- Giocatori dei nostri tiri ---")
        for c, lab in [("handler_id", "tiratori"), ("def1_id", "difensori piu' vicini")]:
            x = s[c].astype(np.int64).map(st.set_index("player_id")["min"])
            print(f"   {lab}: tiri con il giocatore nelle statistiche {x.notna().mean():.1%}; "
                  f"con almeno 300 minuti in stagione {(x >= 300).mean():.1%}; "
                  f"con almeno 500 {(x >= 500).mean():.1%}")

    # ---- uno sguardo ai valori (giocatori con almeno 1000 minuti)
    big = st[st["min"] >= 1000]
    print(f"\n--- Valori piu' alti e piu' bassi, giocatori con almeno 1000 minuti ({len(big)}) ---")
    for c in ["ast36", "blk36", "stl36", "oreb36", "three_rate", "rim_rate", "ft_rate", "usg_pct",
              "height_cm"]:
        if c not in big:
            continue
        b = big.dropna(subset=[c]).sort_values(c)
        hi = ", ".join(f"{r['name']} {r[c]:.2f}" for _, r in b.tail(3).iloc[::-1].iterrows())
        lo = ", ".join(f"{r['name']} {r[c]:.2f}" for _, r in b.head(2).iterrows())
        print(f"   {c:<11} piu' alti: {hi}\n   {'':<11} piu' bassi: {lo}")
    print("\nDistribuzione dei minuti in stagione: "
          + ", ".join(f">= {t}: {(st['min'] >= t).sum()}" for t in [1, 100, 300, 500, 1000, 2000]))

    st.to_csv(a.out, index=False)
    print(f"\nScritto {a.out}: {len(st)} giocatori, {st.shape[1]} colonne")


if __name__ == "__main__":
    main()
