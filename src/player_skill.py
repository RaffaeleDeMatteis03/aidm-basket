"""Blocco A: abilita' al tiro di ogni giocatore, dal play-by-play della stagione.

Il modello del tiro, senza questa informazione, stima il valore di un tiro per un
tiratore NBA "medio". Qui si calcolano, per ogni giocatore, le sue percentuali nella
stagione 2015-16 in tre zone:
    rim  tiri da 2 al ferro (layup, schiacciate, tap-in, o distanza scritta <= 3 piedi:
         stessa regola di player_stats.py);
    mid  gli altri tiri da 2;
    3    tiri da 3.
La percentuale da 2 complessiva mescola "quanto bene tira" con "da dove tira" (un centro
che schiaccia ha il 70%): la divisione al ferro / non al ferro separa le due cose.

Due accorgimenti:
1. Senza la partita valutata ("leave one game out"). Per uno stato della partita g si
   usano i tiri del giocatore in tutte le altre partite: la variabile entra nel modello
   che deve prevedere l'esito dei tiri di g, quindi non deve contenere quei tiri.
2. Correzione per chi tira poco (stima "bayesiana empirica"):
       p_corretta = (segnati + m * p_lega) / (tentati + m)
   si aggiungono m tiri "medi della lega"; m si stima dai dati (metodo dei momenti) ed e'
   grande se i giocatori differiscono poco tra loro rispetto al caso.

Zona di un tiro ipotetico negli stati (serve a shooter_p_zone): da 3 se three_zone = 1;
altrimenti "al ferro" se dist_basket <= rim_zone_ft. La soglia rim_zone_ft si sceglie dai
dati: e' la distanza (tracking, al rilascio) che separa meglio i tiri del campione che il
play-by-play chiama "al ferro" dagli altri tiri da 2.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/player_skill.py > results/players/player_skill.txt
Scrive data/processed/player_shooting.csv (totali della stagione per giocatore),
data/processed/player_game_shooting.csv (tiri per giocatore e partita) e
data/processed/player_skill_prior.json (medie della lega, m, soglia della zona al ferro).
Le variabili per il modello si ottengono con attach_skill().
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pbp import MADE, MISSED, read_pbp
from player_stats import DIST, RIM_FT, RIM_WORDS

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PBP = Path("data/raw/pbp/2015-16_pbp.csv")
DATA = Path("data/processed")
SEASON = DATA / "player_shooting.csv"
BY_GAME = DATA / "player_game_shooting.csv"
PRIOR = DATA / "player_skill_prior.json"
ZONES = ["2", "3", "rim", "mid"]          # "2" = tutti i tiri da 2 (rim + mid)
SKILL_FEATURES = ["shooter_p2", "shooter_p3", "shooter_p_own",
                  "shooter_p_rim", "shooter_p_mid", "shooter_p_zone"]
MIN_ATT_FOR_M = 100      # giocatori usati per stimare m
ZONE_GRID = np.arange(2.0, 10.01, 0.5)


def classify_shots(pbp):
    """Un tiro dal campo per riga: partita, evento, giocatore, da 3, al ferro, segnato."""
    s = pbp[pbp["EVENTMSGTYPE"].isin([MADE, MISSED])].copy()
    desc = (s["HOMEDESCRIPTION"].fillna("").astype(str) + " "
            + s["VISITORDESCRIPTION"].fillna("").astype(str)).str.upper()
    s["three"] = desc.str.contains("3PT")
    dist = desc.str.extract(DIST, expand=False).astype(float)
    s["rim"] = ~s["three"] & (desc.str.contains(RIM_WORDS) | (dist <= RIM_FT))
    s["made"] = s["EVENTMSGTYPE"] == MADE
    s["player_id"] = pd.to_numeric(s["PLAYER1_ID"], errors="coerce")
    s = s.dropna(subset=["player_id", "GAME_ID"])
    s["player_id"] = s["player_id"].astype(np.int64)
    s["game_id"] = s["GAME_ID"].astype(np.int64)
    s["eventnum"] = pd.to_numeric(s["EVENTNUM"], errors="coerce")
    return s[["game_id", "eventnum", "player_id", "three", "rim", "made"]]


def shots_by_player_game(s):
    """Tiri segnati e tentati per giocatore e partita, nelle quattro zone."""
    zone = {"2": ~s["three"], "3": s["three"], "rim": s["rim"], "mid": ~s["three"] & ~s["rim"]}
    d = s[["game_id", "player_id"]].copy()
    for z, m in zone.items():
        d[f"att{z}"] = m.astype(int)
        d[f"made{z}"] = (m & s["made"]).astype(int)
    cols = [c for z in ZONES for c in (f"made{z}", f"att{z}")]
    return d.groupby(["game_id", "player_id"])[cols].sum().reset_index()


def estimate_m(made, att, p_lg):
    """Numero di tiri "fittizi" m con il metodo dei momenti (distribuzione beta).

    Varianza osservata delle percentuali = varianza vera tra giocatori + rumore
    binomiale. Se la varianza vera e' v, la beta ha m = p(1-p)/v - 1."""
    keep = att >= MIN_ATT_FOR_M
    p = made[keep] / att[keep]
    w = att[keep]
    var_obs = np.average((p - p_lg) ** 2, weights=w)
    noise = np.average(p_lg * (1 - p_lg) / att[keep], weights=w)
    var_true = max(var_obs - noise, 1e-6)
    return float(p_lg * (1 - p_lg) / var_true - 1), int(keep.sum()), float(np.sqrt(var_true))


def adjusted(made, att, p_lg, m):
    return (made + m * p_lg) / (att + m)


def attach_skill(df, game_col="game_id", player_col="handler_id", zone_col="three_zone",
                 dist_col="dist_basket", loo=True):
    """Aggiunge a df le variabili sull'abilita' del giocatore con la palla:
    shooter_p2, shooter_p3, shooter_p_rim, shooter_p_mid (corrette con m; senza la partita
    stessa se loo=True), shooter_p_own (da 3 se zone_col = 1, altrimenti da 2) e
    shooter_p_zone (da 3, al ferro o non al ferro secondo zona e distanza dal canestro)."""
    season = pd.read_csv(SEASON)
    by_game = pd.read_csv(BY_GAME)
    prior = json.loads(PRIOR.read_text())
    out = df.copy()
    key = pd.DataFrame({"game_id": pd.to_numeric(out[game_col]).astype(np.int64).to_numpy(),
                        "player_id": pd.to_numeric(out[player_col], errors="coerce")
                        .fillna(-1).astype(np.int64).to_numpy()})
    tot = key.merge(season, on="player_id", how="left")
    gm = key.merge(by_game, on=["game_id", "player_id"], how="left")
    for z in ZONES:
        made = tot[f"made{z}"].fillna(0).to_numpy()
        att = tot[f"att{z}"].fillna(0).to_numpy()
        if loo:
            made = made - gm[f"made{z}"].fillna(0).to_numpy()
            att = att - gm[f"att{z}"].fillna(0).to_numpy()
        out[f"shooter_p{z if z in ('2', '3') else '_' + z}"] = adjusted(
            made, att, prior[f"p{z}_league"], prior[f"m{z}"])
    three = out[zone_col].to_numpy() == 1
    out["shooter_p_own"] = np.where(three, out["shooter_p3"], out["shooter_p2"])
    if dist_col in out:
        rim = out[dist_col].to_numpy() <= prior["rim_zone_ft"]
        out["shooter_p_zone"] = np.where(three, out["shooter_p3"],
                                         np.where(rim, out["shooter_p_rim"], out["shooter_p_mid"]))
    return out


def choose_rim_zone(shots, chances_path):
    """Soglia di distanza (tracking) che separa meglio i tiri da 2 al ferro dagli altri."""
    if not chances_path.exists():
        return None
    ch = pd.read_csv(chances_path, usecols=["game_id", "pbp_eventnum", "outcome", "shot_value",
                                            "end_dist_basket"])
    ch = ch[ch["outcome"].isin(["shot_made", "shot_missed"]) & (ch["shot_value"] == 2)]
    ch = ch.rename(columns={"pbp_eventnum": "eventnum"})
    ch["game_id"] = pd.to_numeric(ch["game_id"]).astype(np.int64)
    d = ch.merge(shots[["game_id", "eventnum", "rim"]], on=["game_id", "eventnum"], how="inner")
    d = d.dropna(subset=["end_dist_basket"])
    acc = [((d["end_dist_basket"] <= t) == d["rim"]).mean() for t in ZONE_GRID]
    best = float(ZONE_GRID[int(np.argmax(acc))])
    print(f"\nZona al ferro per i tiri ipotetici: {len(d):,} tiri da 2 del campione agganciati")
    print(f"   distanza dal canestro al rilascio (tracking), mediana: al ferro "
          f"{d.loc[d['rim'], 'end_dist_basket'].median():.1f} ft, altri tiri da 2 "
          f"{d.loc[~d['rim'], 'end_dist_basket'].median():.1f} ft")
    print("   soglia (ft) -> quota di tiri classificati come il play-by-play: "
          + ", ".join(f"{t:.0f}: {a:.3f}" for t, a in zip(ZONE_GRID, acc) if t == int(t)))
    print(f"   soglia scelta: {best:.1f} ft (accordo {max(acc):.1%})")
    return best


def main():
    pbp = read_pbp(str(PBP))
    shots = classify_shots(pbp)
    g = shots_by_player_game(shots)
    cols = [c for c in g.columns if c not in ("game_id", "player_id")]
    season = g.groupby("player_id")[cols].sum().reset_index()

    print("=" * 64 + "\nABILITA' AL TIRO DEI GIOCATORI (stagione 2015-16)\n" + "=" * 64)
    print(f"Partite nel play-by-play: {g['game_id'].nunique():,}   giocatori: {len(season):,}")
    names = {"2": "da 2 (tutti)", "3": "da 3", "rim": "da 2 al ferro", "mid": "da 2 non al ferro"}
    prior = {}
    for z in ZONES:
        made, att = season[f"made{z}"].to_numpy(float), season[f"att{z}"].to_numpy(float)
        p_lg = made.sum() / att.sum()
        m, n_used, sd = estimate_m(made, att, p_lg)
        prior.update({f"p{z}_league": p_lg, f"m{z}": m})
        adj = adjusted(made, att, p_lg, m)
        print(f"\nTiri {names[z]}: {int(att.sum()):,} tentati, media della lega {p_lg:.3f}")
        print(f"  differenza vera tra giocatori (dev. standard): {sd:.3f}  "
              f"(stimata su {n_used} giocatori con almeno {MIN_ATT_FOR_M} tiri)")
        print(f"  m = {m:.0f} tiri 'medi' aggiunti a ogni giocatore")
        big = season[f"att{z}"] >= 200
        if big.any():
            print(f"  percentuale corretta, giocatori con almeno 200 tiri: "
                  f"da {adj[big].min():.3f} a {adj[big].max():.3f}")
            top = season.assign(adj=adj)[big].sort_values("adj", ascending=False)
            print("  esempi (id giocatore, tentati, % osservata, % corretta):")
            for _, r in pd.concat([top.head(3), top.tail(3)]).iterrows():
                print(f"    {int(r['player_id']):>8}  {int(r[f'att{z}']):5d}  "
                      f"{r[f'made{z}'] / r[f'att{z}']:.3f}  {r['adj']:.3f}")
    rim_share = season["attrim"].sum() / season["att2"].sum()
    print(f"\nQuota dei tiri da 2 che sono al ferro: {rim_share:.1%}")

    zone_ft = choose_rim_zone(shots, DATA / "chances.csv")
    prior["rim_zone_ft"] = zone_ft if zone_ft is not None else 4.0
    season.to_csv(SEASON, index=False)
    g.to_csv(BY_GAME, index=False)
    PRIOR.write_text(json.dumps(prior, indent=2))
    print(f"\nScritti {SEASON}, {BY_GAME}, {PRIOR}")

    # Controllo sui tiri del campione: la variabile deve "spiegare" un po' l'esito
    states = DATA / "states.csv"
    if states.exists():
        st = pd.read_csv(states, usecols=["game_id", "t_to_end", "outcome", "shot_value",
                                          "handler_id", "dist_basket"])
        sh = st[(st["t_to_end"] == 0) & st["outcome"].isin(["shot_made", "shot_missed"])].copy()
        sh["is3"] = (sh["shot_value"] == 3).astype(int)
        sh = attach_skill(sh, zone_col="is3")
        sh["made"] = sh["outcome"] == "shot_made"
        sh["zone"] = np.where(sh["is3"] == 1, "3",
                              np.where(sh["dist_basket"] <= prior["rim_zone_ft"], "rim", "mid"))
        print("\nControllo sui tiri del campione: tiratori divisi in 5 gruppi per abilita' nella "
              "zona del tiro (shooter_p_zone)")
        for z in ["rim", "mid", "3"]:
            d = sh[sh["zone"] == z]
            q = pd.qcut(d["shooter_p_zone"], 5, duplicates="drop")
            t = d.groupby(q, observed=True).agg(tiri=("made", "size"),
                                                abilita=("shooter_p_zone", "mean"),
                                                segnati=("made", "mean"))
            print(f"\nZona {names[z]}:")
            print(t.round(3).to_string())
        # quanto pesa togliere la partita: differenza tra le due versioni della variabile
        full = attach_skill(sh[["game_id", "handler_id", "is3", "dist_basket"]],
                            zone_col="is3", loo=False)
        diff = (full["shooter_p_zone"] - sh["shooter_p_zone"]).to_numpy()
        made = sh["made"].to_numpy()
        print("\nCon o senza la partita valutata (shooter_p_zone, tiri del campione):")
        print(f"   differenza media (con - senza): tiri segnati {diff[made].mean() * 100:+.2f}, "
              f"tiri sbagliati {diff[~made].mean() * 100:+.2f} punti percentuali")
        print("   (con la partita, chi segna riceve una percentuale un po' piu' alta proprio "
              "per quei tiri: e' la fuga di informazione evitata)")


if __name__ == "__main__":
    main()
