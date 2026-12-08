"""Blocco C: percentuali al tiro per zona dei giocatori di una stagione recente, scaricate dal
sito ufficiale della NBA (stats.nba.com) con il pacchetto nba_api, per lo strumento.

Uso (dalla cartella aidm-basket, con l'ambiente attivato; serve internet):
    pip install nba_api
    python src/tool_online.py                 stagione in corso (da ottobre: quella che inizia)
    python src/tool_online.py --season 2024-25
Scrive results/tool/players_<stagione>.csv; l'app (tool_app.py) li carica tutti all'avvio e
mette i giocatori nel menu come "Nome (SQUADRA, stagione)".

Da dove vengono i numeri
------------------------
Tabella "Player Shooting by Shot Location" (endpoint leaguedashplayershotlocations, zone
"By Zone", totali della regular season): per ogni giocatore canestri (FGM) e tentativi (FGA)
in Restricted Area, In The Paint (Non-RA), Mid-Range, Left/Right Corner 3, Above the Break 3,
Backcourt. Le nostre tre zone (player_skill.py):
    ferro          = Restricted Area (entro 4 ft; da noi layup/schiacciate/tap-in o <= 3 ft)
    altri tiri da 2 = In The Paint (Non-RA) + Mid-Range
    da 3           = Left Corner 3 + Right Corner 3 + Above the Break 3 (Backcourt escluso)
Correzione per chi tira poco (bayesiana empirica, come nel report):
    p = (segnati + m * p_lega) / (tentati + m)
con la stessa forza m della stagione 2015-16 (player_skill_prior.json) ma con p_lega = media
della stagione scaricata (tiri totali della lega in quella zona): il gioco e' cambiato (piu'
tiri da 3), e un giocatore con pochi tiri va avvicinato alla lega di OGGI.
Limite da dire: il modello del tiro e' addestrato sul 2015-16; le percentuali di oggi entrano
come abilita' del tiratore, ma il resto (difese, spaziature) e' quello di allora.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import pandas as pd

OUT = Path("results/tool")
PRIOR = Path("data/processed/player_skill_prior.json")
ZONES = {   # nostra zona -> parole che identificano le colonne del sito
    "rim": ["restricted area"],
    "mid": ["in the paint (non-ra)", "mid-range"],
    "3": ["left corner 3", "right corner 3", "above the break 3"],
}


def current_season(today=None):
    """Da ottobre la stagione che inizia, prima quella in corso: "2026-27"."""
    d = today or dt.date.today()
    y = d.year if d.month >= 10 else d.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


def download(season, timeout=60):
    """Risposta grezza (dizionario JSON) del sito NBA."""
    try:
        from nba_api.stats.endpoints import leaguedashplayershotlocations as ep
    except ImportError:
        sys.exit("Manca il pacchetto nba_api: pip install nba_api")
    try:
        r = ep.LeagueDashPlayerShotLocations(season=season, timeout=timeout)
        return r.get_dict()
    except Exception as e:                                  # rete, blocco del sito, formato
        sys.exit(f"Scaricamento non riuscito ({type(e).__name__}: {e}).\n"
                 "Il sito stats.nba.com a volte rifiuta o rallenta le richieste: riprovare tra "
                 "qualche minuto. In alternativa nell'app si possono inserire le percentuali a mano.")


def to_table(raw):
    """Dalla risposta del sito a una tabella con colonne "ZONA|FGM", "ZONA|FGA" piu' quelle
    del giocatore. Il sito usa intestazioni su due livelli: una riga con le zone
    (SHOT_CATEGORY, con columnsToSkip e columnSpan) e una con le colonne."""
    rs = raw["resultSets"]
    rs = rs[0] if isinstance(rs, list) else rs
    headers, rows = rs["headers"], rs["rowSet"]
    if headers and isinstance(headers[0], dict):            # due livelli
        top = next(h for h in headers if h.get("name") == "SHOT_CATEGORY")
        cols = next(h for h in headers if h.get("name") == "columns")["columnNames"]
        skip, span = int(top.get("columnsToSkip", 0)), int(top.get("columnSpan", 3))
        names = list(cols[:skip])
        for i, zone in enumerate(top["columnNames"]):
            names += [f"{zone}|{c}" for c in cols[skip + i * span: skip + (i + 1) * span]]
    else:                                                   # un solo livello (gia' appiattito)
        names = list(headers)
    if len(names) != len(rows[0]):
        sys.exit(f"Formato inatteso: {len(names)} nomi di colonna per righe di {len(rows[0])} valori")
    return pd.DataFrame(rows, columns=names)


def zone_totals(df):
    """Canestri e tentativi per le nostre tre zone."""
    out = pd.DataFrame({
        "player_id": df["PLAYER_ID"].astype(int),
        "name": df["PLAYER_NAME"].astype(str),
        "teams": df["TEAM_ABBREVIATION"].astype(str) if "TEAM_ABBREVIATION" in df else ""})
    found = {}
    for z, keys in ZONES.items():
        made = att = 0
        found[z] = []
        for c in df.columns:
            zone, _, stat = c.rpartition("|")
            if zone.strip().lower() in keys and stat in ("FGM", "FGA"):
                v = pd.to_numeric(df[c], errors="coerce").fillna(0)
                if stat == "FGM":
                    made = made + v
                else:
                    att = att + v
                    found[z].append(zone)
        if z == "3" and not any("corner" in f.lower() for f in found[z]):
            for c in df.columns:                            # solo "Corner 3" complessivo
                zone, _, stat = c.rpartition("|")
                if zone.strip().lower() == "corner 3" and stat in ("FGM", "FGA"):
                    v = pd.to_numeric(df[c], errors="coerce").fillna(0)
                    if stat == "FGM":
                        made = made + v
                    else:
                        att = att + v
                        found[z].append(zone)
            out[f"made{z}"], out[f"att{z}"] = made, att
        if not found[z]:
            sys.exit(f"Nella risposta mancano le colonne della zona {z} ({', '.join(keys)}).")
        out[f"made{z}"], out[f"att{z}"] = made, att
    return out, found


def correct(tab, prior):
    """Percentuali corrette verso la media della lega della stagione scaricata."""
    league = {}
    for z in ZONES:
        p0 = tab[f"made{z}"].sum() / max(tab[f"att{z}"].sum(), 1)
        m = prior[f"m{z}"]
        tab[f"p_{z}"] = (tab[f"made{z}"] + m * p0) / (tab[f"att{z}"] + m)
        league[z] = p0
    return tab, league


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default=current_season(), help='es. "2025-26"')
    ap.add_argument("--from-json", help="(prove) legge una risposta salvata invece di scaricare")
    args = ap.parse_args()
    raw = json.loads(Path(args.from_json).read_text()) if args.from_json else download(args.season)
    tab, found = zone_totals(to_table(raw))
    prior = json.loads(PRIOR.read_text())
    tab, league = correct(tab, prior)
    tab = tab[(tab[[f"att{z}" for z in ZONES]].sum(axis=1)) > 0].sort_values("name")
    tab["season"] = args.season
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"players_{args.season}.csv"
    tab.to_csv(path, index=False)
    print(f"Stagione {args.season}: {len(tab)} giocatori con almeno un tiro.")
    for z, label in (("rim", "al ferro"), ("mid", "altri tiri da 2"), ("3", "da 3")):
        print(f"  {label:<16} colonne del sito: {', '.join(found[z])}; media della lega {league[z]:.3f} "
              f"(2015-16: {prior[f'p{z}_league']:.3f}); tentativi {int(tab[f'att{z}'].sum()):,}")
    best = tab[tab["att3"] >= 100].nlargest(5, "p_3")[["name", "teams", "made3", "att3", "p_3"]]
    if len(best):
        print("\nControllo a occhio, migliori da 3 (almeno 100 tentativi):")
        print(best.round(3).to_string(index=False))
    print(f"\nScritto {path}: riaprire l'app per vederli nel menu.")


if __name__ == "__main__":
    main()
