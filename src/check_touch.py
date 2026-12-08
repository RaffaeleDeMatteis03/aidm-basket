"""Blocco A: i secondi con la palla prevedono davvero i falli, o e' un effetto del dataset?

Nel modello del tiro i secondi con la palla (touch_sec) migliorano soprattutto la
previsione dei falli. Ma l'istante finale non e' trovato allo stesso modo per tutti:
  - tiri (segnati, sbagliati) e and-one: istante del rilascio, dalla traiettoria della palla;
  - falli su tiro senza canestro: ultimo istante in cui l'attacco controlla la palla prima
    del fischio (non c'e' una traiettoria verso il canestro).
Se touch_sec distinguesse solo il METODO, il guadagno sarebbe finto.

Controlli:
1. touch_sec per esito: and-one (metodo dei tiri) e falli senza canestro (altro metodo)
   devono somigliarsi tra loro piu' che ai tiri senza fallo, se l'effetto e' reale.
2. Solo tra i tiri localizzati con la traiettoria: la quota di and-one tra i canestri cresce
   con touch_sec? (stesso metodo per tutti: nessun effetto del metodo possibile)
   Separatamente vicino al canestro (<= 6 ft) e lontano, perche' le penetrazioni sono vicine.
3. AUC di touch_sec da solo per "and-one contro canestro senza fallo".

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/check_touch.py > results/players/check_touch.txt
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from shot_model import AND1, FOUL, MADE, MISS_D, MISS_O, clean_features, load_shots

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

NAMES = {MISS_D: "sbagliato, rimb. difesa", MISS_O: "sbagliato, rimb. attacco",
         MADE: "canestro senza fallo", AND1: "and-one", FOUL: "fallo senza canestro"}
BINS = [-1, 0, 1, 2, 4, 99]
LABELS = ["0", "1", "2", "3-4", "5+"]


def main():
    df = clean_features(load_shots(), [])
    df["esito"] = df["y"].map(NAMES)
    df["metodo"] = np.where(df["release_method"].isin(["rim", "fallback"]),
                            "traiettoria", "controllo palla")
    df["touch_g"] = pd.cut(df["touch_sec"], BINS, labels=LABELS)

    print("=" * 72 + "\nSECONDI CON LA PALLA E FALLI: CONTROLLO\n" + "=" * 72)
    print("\n1. touch_sec per esito (e metodo con cui e' trovato l'istante finale)")
    t = df.groupby("esito").agg(tiri=("y", "size"), touch_medio=("touch_sec", "mean"),
                                quota_0=("touch_sec", lambda s: (s == 0).mean()),
                                quota_3piu=("touch_sec", lambda s: (s >= 3).mean()),
                                palla_in_mano=("has_ball", "mean"),
                                dist_media=("dist_basket", "mean"))
    t["metodo_traiettoria"] = df.groupby("esito")["metodo"].apply(lambda s: (s == "traiettoria").mean())
    print(t.round(3).to_string())

    made = df[df["y"].isin([MADE, AND1]) & (df["metodo"] == "traiettoria")].copy()
    made["and1"] = (made["y"] == AND1).astype(int)
    print("\n2. Solo canestri localizzati con la traiettoria (stesso metodo per tutti):")
    print("   quota di and-one per secondi con la palla")
    for lab, d in [("tutti", made), ("vicino al canestro (<= 6 ft)", made[made["dist_basket"] <= 6]),
                   ("lontano (> 6 ft)", made[made["dist_basket"] > 6])]:
        q = d.groupby("touch_g", observed=False)["and1"].agg(["size", "mean"])
        print(f"\n   {lab}: {len(d):,} canestri, {d['and1'].sum()} and-one")
        print("   secondi:  " + "  ".join(f"{i:>6}" for i in q.index))
        print("   canestri: " + "  ".join(f"{int(n):>6}" for n in q["size"]))
        print("   and-one:  " + "  ".join(f"{m:>6.1%}" for m in q["mean"].fillna(0)))

    print("\n3. AUC di touch_sec da solo (0,5 = nessuna informazione):")
    for lab, d in [("and-one contro canestro senza fallo (traiettoria)", made),
                   ("  ... solo vicino al canestro", made[made["dist_basket"] <= 6])]:
        if d["and1"].nunique() == 2:
            print(f"   {lab:<52} {roc_auc_score(d['and1'], d['touch_sec']):.3f}")
    nf = df[df["y"].isin([MISS_D, MISS_O, MADE, FOUL])]
    print(f"   {'fallo senza canestro contro tiri senza fallo':<52} "
          f"{roc_auc_score(nf['y'] == FOUL, nf['touch_sec']):.3f}  (metodi diversi)")


if __name__ == "__main__":
    main()
