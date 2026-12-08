"""Blocco A: secondi con la palla del giocatore che la tiene, in ogni stato.

Definizione. touch_sec(s) e' il numero di secondi consecutivi PRIMA di s in cui il
portatore di s (l'attaccante piu' vicino alla palla) aveva gia' la palla in mano:
    touch_sec(s) = run(stato precedente) + 1   se lo stato precedente (1 secondo prima,
                                               stessa azione) ha lo stesso portatore
                                               con has_ball = 1;
                 = 0                           altrimenti;
dove run(s) e' la stessa quantita' calcolata solo sugli stati con has_ball = 1 (0 se nello
stato s nessuno ha la palla in mano). Quindi 0 = ha appena ricevuto (per un tiro:
"ricezione e tiro"); 4 = la tiene da circa 4 secondi (per un tiro: dopo palleggio).

Non si richiede che il portatore abbia la palla in mano nello stato s stesso. Negli stati
in cui il tiro e' disponibile (has_ball = 1, gli unici in cui il modello calcola R) non
cambia nulla. Cambia nell'istante finale dei falli su tiro senza canestro: quell'istante
e' trovato come ultimo momento in cui l'attacco controlla la palla prima del fischio, e
nel 19% dei casi la palla e' gia' vagante (has_ball = 0). Con touch_sec = 0 in quei casi
la variabile segnalerebbe il metodo con cui e' trovato l'istante, non il gioco
(check_touch.py); cosi' invece conta i secondi in cui il giocatore l'aveva tenuta.

Precisione: 1 secondo, il passo degli stati. Esempio: un giocatore che riceve 0,6 s prima
del rilascio ha touch_sec = 0 (un secondo prima la palla l'aveva un compagno); uno che la
riceve 1,4 s prima ha touch_sec = 1. Contare al venticinquesimo di secondo richiederebbe di
rileggere tutto il tracking. Il conteggio riparte da 0 all'inizio di ogni azione.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/touch_time.py > results/players/touch_time.txt
Scrive data/processed/touch_time.csv: chance_id, t_to_end, touch_sec, una riga per stato
nello stesso ordine di states.csv (si aggancia con chance_id e t_to_end).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def touch_seconds(st: pd.DataFrame) -> pd.Series:
    """touch_sec per ogni riga di st (colonne chance_id, t_to_end, handler_id, has_ball),
    restituito nell'ordine delle righe di st."""
    s = st[["chance_id", "t_to_end", "handler_id", "has_ball"]].copy()
    s["_row"] = np.arange(len(s))
    s = s.sort_values(["chance_id", "t_to_end"], ascending=[True, False], kind="stable")
    same_chance = s["chance_id"].eq(s["chance_id"].shift())
    one_sec = (s["t_to_end"].shift() - s["t_to_end"]).round(6).eq(1.0)
    same_handler = s["handler_id"].eq(s["handler_id"].shift())
    held_now = s["has_ball"].eq(1)
    held_before = s["has_ball"].shift().eq(1)
    link = same_chance & one_sec & same_handler & held_before   # lo aveva un secondo prima
    cont = link & held_now
    block = (~cont).cumsum()                       # ogni interruzione apre un nuovo blocco
    run = s.groupby(block).cumcount()              # 0 alla prima riga del blocco, poi 1, 2, ...
    run = run.where(held_now, 0)                   # secondi con la palla negli stati "in mano"
    touch = (run.shift() + 1).where(link, 0)       # secondi PRIMA di s, palla in mano o no in s
    touch = touch.fillna(0)
    out = pd.Series(touch.to_numpy(), index=s["_row"].to_numpy()).sort_index()
    return out.astype(int)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--states", default="data/processed/states.csv")
    ap.add_argument("--out", default="data/processed/touch_time.csv")
    a = ap.parse_args(argv)

    use = ["game_id", "chance_id", "t_to_end", "handler_id", "has_ball", "outcome",
           "shot_value", "foul_type"]
    st = pd.read_csv(a.states, usecols=use, low_memory=False)
    print("=" * 72 + "\nSECONDI CON LA PALLA (touch_sec)\n" + "=" * 72)
    frac = (st["t_to_end"] - st["t_to_end"].round()).abs()
    print(f"Stati: {len(st):,}; t_to_end non intero: {(frac > 1e-6).sum()} "
          f"(atteso 0: gli stati sono a 1 secondo l'uno dall'altro)")
    st["touch_sec"] = touch_seconds(st).to_numpy()
    print("touch_sec conta i secondi in cui il portatore aveva la palla PRIMA dello stato "
          "(non serve che l'abbia nello stato stesso)")

    hb = st[st["has_ball"] == 1]
    print(f"Stati con la palla in mano (has_ball = 1): {len(hb):,} ({len(hb) / len(st):.1%})")
    print("touch_sec negli stati con la palla in mano: "
          + ", ".join(f"{k}: {v:.1%}" for k, v in
                      hb["touch_sec"].clip(upper=8).value_counts(normalize=True).sort_index().items())
          + "  (8 = 8 o piu')")

    shot = (st["t_to_end"] == 0) & (st["outcome"].isin(["shot_made", "shot_missed"])
                                    | ((st["outcome"] == "foul") & (st["foul_type"] == "shooting")))
    sh = st[shot].copy()
    print(f"\nTiri (compresi i falli su tiro): {len(sh):,}; con has_ball = 1 all'istante finale: "
          f"{(sh['has_ball'] == 1).mean():.1%}")
    nb = sh[sh["has_ball"] == 0]
    print(f"   senza palla in mano all'istante finale: {len(nb):,} (falli su tiro: "
          f"{(nb['outcome'] == 'foul').mean():.0%}); touch_sec medio in questi: "
          f"{nb['touch_sec'].mean():.2f}")
    fg = sh[sh["outcome"].isin(["shot_made", "shot_missed"])].copy()
    fg["made"] = fg["outcome"] == "shot_made"
    bins = [-1, 0, 1, 2, 4, 6, 99]
    labels = ["0 (ricezione e tiro)", "1", "2", "3-4", "5-6", "7 o piu'"]
    fg["gruppo"] = pd.cut(fg["touch_sec"], bins=bins, labels=labels)
    print("\nTiri dal campo per secondi con la palla prima del tiro (percentuale realizzata):")
    for v in [2, 3]:
        d = fg[fg["shot_value"] == v]
        t = d.groupby("gruppo", observed=False).agg(tiri=("made", "size"), segnati=("made", "mean"))
        t["quota"] = t["tiri"] / t["tiri"].sum()
        print(f"\nDa {v}:")
        print(t[["tiri", "quota", "segnati"]].round(3).to_string())

    st[["chance_id", "t_to_end", "touch_sec"]].to_csv(a.out, index=False)
    print(f"\nScritto {a.out} ({len(st):,} righe, stesso ordine di {a.states})")


if __name__ == "__main__":
    main()
