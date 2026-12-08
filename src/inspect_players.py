"""Blocco A, passo 1: controlli sui dati dei giocatori, prima di calcolare statistiche e iper-ruoli.

Lo script non modifica nessun file esistente. Risponde a quattro domande:

1. Play-by-play: quali colonne ci sono? Le colonne PLAYER2 / PLAYER3 sono piene dove
   devono esserlo (assist sui canestri, stoppate sui tiri sbagliati, recuperi sulle palle
   perse, giocatore che entra nelle sostituzioni)? Il tipo di tiro (EVENTMSGACTIONTYPE)
   permette di riconoscere i tiri al ferro (layup, schiacciate)?
2. Tracking: nome, cognome e ruolo (G/F/C) di ogni giocatore, letti dall'inizio dei file
   JSON (non serve leggerli interi). Scrive data/processed/players_tracking.csv.
3. Campione: quanti giocatori diversi tirano e difendono (difensore piu' vicino) nei
   nostri stati, e quanti tiri riguardano.
4. Prima prova di aggancio per nome con data/raw/external/all_seasons.csv (Kaggle):
   quanti giocatori si agganciano subito e quali no, con i nomi piu' simili.
   Scrive data/processed/player_name_match.csv.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/inspect_players.py > results/players/inspect_players.txt
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

# stampa di nomi con accenti anche quando l'output e' rediretto su file (Windows)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

MADE, MISSED, FREE_THROW, REBOUND, TURNOVER, FOUL, VIOLATION, SUB = 1, 2, 3, 4, 5, 6, 7, 8
TEAM_ID_MIN, TEAM_ID_MAX = 1610612737, 1610612766       # gli id delle 30 squadre NBA
SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
SHOT_OUTCOMES = ["shot_made", "shot_missed"]


def line(title=""):
    print("\n" + "=" * 72 + ("\n" + title + "\n" + "=" * 72 if title else ""))


# --------------------------------------------------------------------------- 1. play-by-play
def is_player(s: pd.Series) -> pd.Series:
    """Id valido di un giocatore: numero > 0 che non sia l'id di una squadra."""
    v = pd.to_numeric(s, errors="coerce")
    return v.notna() & (v > 0) & ~v.between(TEAM_ID_MIN, TEAM_ID_MAX)


def check_pbp(path: Path) -> pd.DataFrame | None:
    line("1. PLAY-BY-PLAY: COLONNE E CONTENUTO")
    if not path.exists():
        print(f"File non trovato: {path}")
        return None
    head = list(pd.read_csv(path, nrows=0).columns)
    print(f"File: {path}\nColonne ({len(head)}):")
    for i in range(0, len(head), 4):
        print("   " + ", ".join(head[i:i + 4]))

    want = ["GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "EVENTMSGACTIONTYPE", "PERIOD", "PCTIMESTRING",
            "HOMEDESCRIPTION", "VISITORDESCRIPTION", "NEUTRALDESCRIPTION"]
    for k in (1, 2, 3):
        want += [f"PLAYER{k}_ID", f"PLAYER{k}_NAME", f"PLAYER{k}_TEAM_ID", f"PERSON{k}TYPE"]
    cols = [c for c in want if c in head]
    missing = [c for c in want if c not in head]
    print(f"\nColonne utili assenti: {', '.join(missing) if missing else 'nessuna'}")

    # le descrizioni come testo anche quando una colonna e' tutta vuota
    text_cols = {c: "string" for c in cols if c.endswith("DESCRIPTION") or c.endswith("_NAME")}
    pbp = pd.read_csv(path, usecols=cols, low_memory=False, dtype=text_cols)
    pbp["desc"] = ""
    for c in ["HOMEDESCRIPTION", "VISITORDESCRIPTION", "NEUTRALDESCRIPTION"]:
        if c in pbp:
            pbp["desc"] = pbp["desc"] + " " + pbp[c].fillna("").astype(str)
    pbp["desc"] = pbp["desc"].str.upper()
    typ = pd.to_numeric(pbp["EVENTMSGTYPE"], errors="coerce")
    print(f"\nRighe: {len(pbp):,}   partite: {pbp['GAME_ID'].nunique():,}")
    names = {1: "canestro", 2: "tiro sbagliato", 3: "tiro libero", 4: "rimbalzo",
             5: "palla persa", 6: "fallo", 7: "violazione", 8: "sostituzione",
             9: "timeout", 10: "palla a due", 12: "inizio periodo", 13: "fine periodo"}
    vc = typ.value_counts().sort_index()
    print("Eventi per tipo: " + ", ".join(f"{int(k)} {names.get(int(k), '?')} {v:,}"
                                          for k, v in vc.items()))

    # controlli: il testo dice che c'e' un secondo/terzo giocatore -> la colonna e' piena?
    print("\nControllo delle colonne PLAYER2 / PLAYER3 "
          "(\"testo\" = la descrizione nomina l'azione):")
    checks = [
        ("Assist sui canestri", MADE, r"\d+ AST\)", 2),
        ("Stoppate sui tiri sbagliati", MISSED, r"BLOCK", 3),
        ("Recuperi sulle palle perse", TURNOVER, r"STEAL", 2),
        ("Giocatore che entra (sostituzioni)", SUB, r"SUB", 2),
        ("Giocatore che subisce il fallo", FOUL, r"FOUL", 2),
    ]
    print(f"   {'azione':<36}{'eventi':>9}{'con testo':>11}{'colonna piena':>15}"
          f"{'testo e colonna':>17}{'colonna senza testo':>21}")
    for label, t, pattern, k in checks:
        ev = pbp[typ == t]
        col = f"PLAYER{k}_ID"
        if col not in ev:
            print(f"   {label:<36}{len(ev):>9,}   colonna {col} assente")
            continue
        text = ev["desc"].str.contains(pattern, regex=True)
        full = is_player(ev[col])
        both = (text & full).sum() / max(text.sum(), 1)
        only_col = (full & ~text).sum()
        print(f"   {label:<36}{len(ev):>9,}{text.sum():>11,}{full.sum():>15,}"
              f"{both:>16.1%}{only_col:>21,}")
    print("   (\"testo e colonna\" = quota degli eventi con il testo che hanno anche la colonna piena:"
          " deve essere vicina al 100%)")

    # nomi dei giocatori nel play-by-play
    if "PLAYER1_NAME" in pbp:
        n_named = is_player(pbp["PLAYER1_ID"]) & pbp["PLAYER1_NAME"].notna()
        print(f"\nPLAYER1_NAME presente: {n_named.sum():,} righe con id e nome del giocatore")

    # tipo di tiro: serve per riconoscere i tiri al ferro
    print("\nTipo di tiro (EVENTMSGACTIONTYPE) su canestri e tiri sbagliati, i 25 piu' frequenti:")
    if "EVENTMSGACTIONTYPE" not in pbp:
        print("   colonna assente: i tiri al ferro andranno riconosciuti dal testo")
    else:
        sh = pbp[typ.isin([MADE, MISSED])].copy()
        sh["act"] = pd.to_numeric(sh["EVENTMSGACTIONTYPE"], errors="coerce")
        g = sh.groupby("act")
        tab = pd.DataFrame({"tiri": g.size(), "esempio": g["desc"].first()})
        tab = tab.sort_values("tiri", ascending=False).head(25)
        for act, r in tab.iterrows():
            ex = re.sub(r"\s+", " ", r["esempio"]).strip()[:70]
            print(f"   {int(act):>4}  {r['tiri']:>7,}  {ex}")
    # distanza scritta nel testo (es. "25' 3PT Jump Shot")
    sh = pbp[typ.isin([MADE, MISSED])]
    has_ft = sh["desc"].str.contains(r"\d+'", regex=True)
    print(f"\nTiri con la distanza scritta nel testo (es. 25'): {has_ft.mean():.1%}")

    # quanti giocatori diversi
    ids = pd.concat([pbp.loc[is_player(pbp[c]), c] for c in
                     ["PLAYER1_ID", "PLAYER2_ID", "PLAYER3_ID"] if c in pbp])
    print(f"Giocatori diversi nel play-by-play: {pd.to_numeric(ids).nunique():,}")
    return pbp


def pbp_names(pbp: pd.DataFrame | None) -> pd.DataFrame:
    """Nome piu' frequente di ogni id nel play-by-play (se ci sono le colonne dei nomi)."""
    if pbp is None:
        return pd.DataFrame(columns=["player_id", "pbp_name"])
    parts = []
    for k in (1, 2, 3):
        i, n = f"PLAYER{k}_ID", f"PLAYER{k}_NAME"
        if i in pbp and n in pbp:
            d = pbp.loc[is_player(pbp[i]) & pbp[n].notna(), [i, n]]
            parts.append(d.set_axis(["player_id", "pbp_name"], axis=1))
    if not parts:
        return pd.DataFrame(columns=["player_id", "pbp_name"])
    d = pd.concat(parts)
    d["player_id"] = pd.to_numeric(d["player_id"]).astype(np.int64)
    return (d.groupby("player_id")["pbp_name"].agg(lambda s: s.value_counts().index[0])
            .reset_index())


# --------------------------------------------------------------------------- 2. tracking
def roster_from_json(path: Path, chunk: int = 1 << 20, max_bytes: int = 64 << 20) -> list[dict]:
    """Squadre e giocatori di una partita, dall'inizio del file JSON.

    I file pesano circa 100 MB, ma l'elenco dei giocatori e' nel primo evento: si legge
    il file un pezzo alla volta finche' si riescono a decodificare gli oggetti "visitor"
    e "home" (il resto del file non serve)."""
    dec = json.JSONDecoder()
    text = ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            more = f.read(chunk)
            text += more
            out = []
            for side in ("visitor", "home"):
                m = re.search(r'"%s"\s*:\s*\{' % side, text)
                if not m:
                    break
                try:
                    obj, _ = dec.raw_decode(text, m.end() - 1)
                except json.JSONDecodeError:
                    break
                for p in obj.get("players", []):
                    out.append(dict(player_id=int(p["playerid"]),
                                    first_name=str(p.get("firstname", "")),
                                    last_name=str(p.get("lastname", "")),
                                    position=str(p.get("position", "")),
                                    jersey=str(p.get("jersey", "")),
                                    team_id=int(obj["teamid"]),
                                    team=str(obj.get("abbreviation", "")),
                                    side=side))
            else:
                return out
            if not more or len(text) > max_bytes:
                raise ValueError(f"{path}: elenco dei giocatori non trovato")


def check_tracking(track_dir: Path, out_csv: Path) -> pd.DataFrame:
    line("2. TRACKING: NOMI E RUOLI DEI GIOCATORI")
    files = sorted(track_dir.glob("*.json"))
    print(f"File JSON in {track_dir}: {len(files)}")
    rows, bad = [], []
    for fp in files:
        try:
            for r in roster_from_json(fp):
                r["game_id"] = int(fp.stem)
                rows.append(r)
        except Exception as e:                      # noqa: BLE001
            bad.append(f"{fp.name}: {e}")
    if bad:
        print("Problemi:\n   " + "\n   ".join(bad))
    if not rows:
        return pd.DataFrame()
    r = pd.DataFrame(rows)
    # un giocatore puo' cambiare squadra (scambi): si tengono tutte le squadre viste
    pl = (r.groupby("player_id")
          .agg(first_name=("first_name", "first"), last_name=("last_name", "first"),
               position=("position", lambda s: s.value_counts().index[0]),
               n_positions=("position", "nunique"),
               teams=("team", lambda s: "/".join(sorted(set(s)))),
               games_in_roster=("game_id", "nunique"))
          .reset_index())
    pl.to_csv(out_csv, index=False)
    print(f"Giocatori diversi negli elenchi delle squadre: {len(pl):,}  -> scritto {out_csv}")
    print("Ruoli dichiarati: " + ", ".join(f"{k or '(vuoto)'} {v}"
                                           for k, v in pl["position"].value_counts().items()))
    print(f"Giocatori con piu' di un ruolo dichiarato tra le partite: {(pl['n_positions'] > 1).sum()}")
    print(f"Giocatori in piu' di una squadra (scambiati): {pl['teams'].str.contains('/').sum()}")
    return pl


# --------------------------------------------------------------------------- 3. campione
def check_sample(states_path: Path) -> pd.DataFrame:
    line("3. CAMPIONE: TIRATORI E DIFENSORI PIU' VICINI")
    if not states_path.exists():
        print(f"File non trovato: {states_path}")
        return pd.DataFrame(columns=["player_id", "shots", "shots_defended", "states_with_ball"])
    use = ["game_id", "t_to_end", "outcome", "foul_type", "handler_id", "def1_id", "has_ball"]
    st = pd.read_csv(states_path, usecols=use, low_memory=False)
    shot = (st["t_to_end"] == 0) & (st["outcome"].isin(SHOT_OUTCOMES)
                                    | ((st["outcome"] == "foul") & (st["foul_type"] == "shooting")))
    sh = st[shot]
    print(f"Stati: {len(st):,}   tiri (compresi i falli su tiro): {len(sh):,}")
    for c in ["handler_id", "def1_id"]:
        miss = sh[c].isna() | (pd.to_numeric(sh[c], errors="coerce") <= 0)
        print(f"   {c}: mancante in {miss.sum()} tiri")
    print(f"Tiratori diversi: {sh['handler_id'].nunique():,}   "
          f"difensori piu' vicini diversi: {sh['def1_id'].nunique():,}")
    a = sh["handler_id"].value_counts().rename("shots")
    b = sh["def1_id"].value_counts().rename("shots_defended")
    c = st.loc[st["has_ball"] == 1, "handler_id"].value_counts().rename("states_with_ball")
    s = pd.concat([a, b, c], axis=1).fillna(0).astype(int)
    s.index = s.index.astype(np.int64)
    s = s.rename_axis("player_id").reset_index()
    q = s.loc[s["shots"] > 0, "shots"]
    print(f"Tiri per tiratore: mediana {q.median():.0f}, 90-esimo percentile {q.quantile(.9):.0f}, "
          f"massimo {q.max()}")
    return s


# --------------------------------------------------------------------------- 4. aggancio
def norm_name(s: str) -> str:
    """Nome confrontabile: senza accenti, minuscolo, senza punteggiatura e suffissi."""
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace("-", " ")
    s = re.sub(r"[^a-z ]", "", s)
    toks = [t for t in s.split() if t not in SUFFIXES]
    return " ".join(toks)


def check_match(kaggle_path: Path, season: str, track: pd.DataFrame, names_pbp: pd.DataFrame,
                sample: pd.DataFrame, out_csv: Path):
    line("4. PRIMA PROVA DI AGGANCIO PER NOME CON all_seasons.csv")
    if not kaggle_path.exists():
        print(f"File non trovato: {kaggle_path}")
        return
    kg = pd.read_csv(kaggle_path)
    kg = kg[kg["season"] == season].copy()
    print(f"Righe della stagione {season}: {len(kg)}   nomi ripetuti: "
          f"{kg['player_name'].duplicated().sum()}")
    kg["key"] = kg["player_name"].map(norm_name)
    dup_k = kg["key"].duplicated(keep=False)
    if dup_k.any():
        print("Nomi Kaggle uguali dopo la normalizzazione: "
              + ", ".join(kg.loc[dup_k, "player_name"]))

    # nome di ogni id: dal play-by-play se c'e', altrimenti dal tracking
    pl = pd.DataFrame({"player_id": pd.concat([names_pbp["player_id"],
                                               track.get("player_id", pd.Series(dtype=int))])
                       .drop_duplicates().astype(np.int64)})
    pl = pl.merge(names_pbp, on="player_id", how="left")
    if len(track):
        t = track.assign(track_name=track["first_name"] + " " + track["last_name"])
        pl = pl.merge(t[["player_id", "track_name", "position"]], on="player_id", how="left")
    else:
        pl["track_name"], pl["position"] = np.nan, np.nan
    pl["name"] = pl["pbp_name"].fillna(pl["track_name"])
    pl = pl.dropna(subset=["name"])
    pl["key"] = pl["name"].map(norm_name)
    # se i due nomi (play-by-play e tracking) sono diversi si prova anche il secondo
    pl["key2"] = pl["track_name"].fillna("").map(norm_name)
    pl = pl.merge(sample, on="player_id", how="left").fillna(
        {"shots": 0, "shots_defended": 0, "states_with_ball": 0})

    k2name = dict(zip(kg["key"], kg["player_name"]))
    pl["kaggle_name"] = pl["key"].map(k2name)
    alt = pl["kaggle_name"].isna() & pl["key2"].isin(k2name)
    pl.loc[alt, "kaggle_name"] = pl.loc[alt, "key2"].map(k2name)
    print(f"Agganciati usando il nome del tracking dove quello del play-by-play non bastava: "
          f"{int(alt.sum())}")

    used = set(pl["kaggle_name"].dropna())
    dup = pl["kaggle_name"].dropna().duplicated(keep=False)
    if dup.any():
        print("ATTENZIONE, nomi Kaggle agganciati a piu' id:\n"
              + pl.loc[pl["kaggle_name"].notna() & dup, ["player_id", "name", "kaggle_name"]]
              .to_string(index=False))

    ok = pl["kaggle_name"].notna()
    in_sample = (pl["shots"] + pl["shots_defended"]) > 0
    print(f"\nGiocatori con un nome: {len(pl):,}; agganciati subito: {ok.sum():,} ({ok.mean():.1%})")
    print(f"Solo quelli presenti nei nostri tiri (come tiratori o difensori): "
          f"{(ok & in_sample).sum():,} su {in_sample.sum():,}")
    tot_s, tot_d = pl["shots"].sum(), pl["shots_defended"].sum()
    print(f"Quota dei tiri del campione con il tiratore agganciato: "
          f"{pl.loc[ok, 'shots'].sum() / max(tot_s, 1):.1%}")
    print(f"Quota dei tiri del campione con il difensore piu' vicino agganciato: "
          f"{pl.loc[ok, 'shots_defended'].sum() / max(tot_d, 1):.1%}")
    if len(sample):
        no_name = sample[~sample["player_id"].isin(pl["player_id"])]
        print(f"Id del campione senza nessun nome: {len(no_name)} "
              f"({int(no_name['shots'].sum())} tiri, {int(no_name['shots_defended'].sum())} difesi)")

    free = sorted(set(kg["player_name"]) - used)
    free_keys = {norm_name(n): n for n in free}
    miss = pl[~ok].sort_values(["shots", "shots_defended", "states_with_ball"], ascending=False)
    print(f"\nNon agganciati: {len(miss)} (prima quelli con piu' tiri nel campione).")
    print("Per ognuno, i 3 nomi Kaggle ancora liberi piu' simili:")
    for _, r in miss.iterrows():
        cand = difflib.get_close_matches(r["key"], list(free_keys), n=3, cutoff=0.5)
        cs = "; ".join(free_keys[c] for c in cand) or "-"
        tn = r["track_name"] if isinstance(r["track_name"], str) and r["track_name"] != r["name"] else ""
        print(f"   {int(r['player_id']):>8}  {r['name']:<26}{('[' + tn + ']') if tn else '':<22}"
              f"tiri {int(r['shots']):>4}  difesi {int(r['shots_defended']):>4}  ->  {cs}")
    print(f"\nNomi Kaggle {season} non usati: {len(free)}")
    print("   " + "\n   ".join(", ".join(free[i:i + 6]) for i in range(0, len(free), 6)))

    cols = ["player_id", "name", "pbp_name", "track_name", "position", "kaggle_name",
            "shots", "shots_defended", "states_with_ball"]
    pl[cols].sort_values("player_id").to_csv(out_csv, index=False)
    print(f"\nScritto {out_csv}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pbp", default="data/raw/pbp/2015-16_pbp.csv")
    ap.add_argument("--tracking-dir", default="data/raw/tracking")
    ap.add_argument("--states", default="data/processed/states.csv")
    ap.add_argument("--kaggle", default="data/raw/external/all_seasons.csv")
    ap.add_argument("--season", default="2015-16")
    ap.add_argument("--out-dir", default="data/processed")
    a = ap.parse_args(argv)
    out = Path(a.out_dir)

    pbp = check_pbp(Path(a.pbp))
    names = pbp_names(pbp)
    track = check_tracking(Path(a.tracking_dir), out / "players_tracking.csv")
    sample = check_sample(Path(a.states))
    check_match(Path(a.kaggle), a.season, track, names, sample, out / "player_name_match.csv")
    line()


if __name__ == "__main__":
    main()
