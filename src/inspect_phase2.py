"""Fase 2, passo 1: controllo dei dati prima del modello del tiro.

Uso (dalla cartella aidm-basket, con l'ambiente attivato):
    python src/inspect_phase2.py
Non modifica nessun file: stampa solo un riepilogo da incollare in chat.
"""
import sys
from pathlib import Path

import pandas as pd

DATA = Path("data/processed")


def section(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def main():
    states = pd.read_csv(DATA / "states.csv", low_memory=False)
    chances = pd.read_csv(DATA / "chances.csv", low_memory=False)

    section("1. Dimensioni e colonne")
    print(f"states.csv:  {states.shape[0]:,} righe, {states.shape[1]} colonne")
    print(f"chances.csv: {chances.shape[0]:,} righe, {chances.shape[1]} colonne")
    print("\nColonne di states.csv:")
    print(", ".join(states.columns))
    print("\nColonne di chances.csv:")
    print(", ".join(chances.columns))

    game_cols = [c for c in states.columns if "game" in c.lower()]
    print(f"\nColonne con 'game' nel nome (per lo split per partita): {game_cols}")

    if "t_to_end" not in states.columns:
        print("\n!! Colonna t_to_end non trovata: mi fermo qui.")
        sys.exit(0)

    term = states[states["t_to_end"] == 0].copy()
    section("2. Stati terminali (t_to_end == 0)")
    print(f"Righe: {len(term):,}  (chance distinte: {term['chance_id'].nunique():,})")

    for col in ["outcome", "foul_type", "and_one", "shot_value", "ft_attempts",
                "release_method"]:
        if col in term.columns:
            print(f"\n-- {col} --")
            print(term[col].value_counts(dropna=False).to_string())
        else:
            print(f"\n-- {col}: COLONNA ASSENTE --")

    section("3. Incroci utili")
    if {"outcome", "foul_type"} <= set(term.columns):
        print(pd.crosstab(term["outcome"], term["foul_type"].fillna("none"),
                          margins=True).to_string())
    if {"outcome", "and_one"} <= set(term.columns):
        print()
        print(pd.crosstab(term["outcome"], term["and_one"], margins=True).to_string())
    if {"foul_type", "ft_attempts"} <= set(term.columns):
        print()
        print(pd.crosstab(term["foul_type"].fillna("none"), term["ft_attempts"],
                          margins=True).to_string())
    if {"foul_type", "shot_value"} <= set(term.columns):
        print("\nshot_value sui falli (deve esserci per i falli su tiro):")
        print(pd.crosstab(term["foul_type"].fillna("none"),
                          term["shot_value"].fillna(-1), margins=True).to_string())
    if {"outcome", "points"} <= set(term.columns):
        print("\nPunti medi per esito:")
        print(term.groupby("outcome")["points"].agg(["count", "mean"]).to_string())

    section("4. Feature candidate: valori mancanti e intervallo")
    feats = ["dist_basket", "angle", "three_zone", "def_dist1", "def_dist2",
             "mate_open_best", "shot_clock_clean", "score_margin", "sec_remaining"]
    extra = [c for c in states.columns
             if any(k in c.lower() for k in ["speed", "def_closer", "n_def", "mate_open"])]
    for c in extra:
        if c not in feats:
            feats.append(c)
    rows = []
    for c in feats:
        if c not in states.columns:
            rows.append((c, "ASSENTE", "", "", ""))
            continue
        s_all, s_term = states[c], term[c]
        rows.append((c, f"{s_all.isna().mean():.2%}", f"{s_term.isna().mean():.2%}",
                     f"{s_all.min():.2f}" if pd.api.types.is_numeric_dtype(s_all) else "-",
                     f"{s_all.max():.2f}" if pd.api.types.is_numeric_dtype(s_all) else "-"))
    print(pd.DataFrame(rows, columns=["feature", "NaN tutti", "NaN terminali",
                                      "min", "max"]).to_string(index=False))

    section("5. Stati in eccesso a inizio azione")
    if "shot_clock_clean" in states.columns:
        at24 = states["shot_clock_clean"] >= 24
        print(f"Stati con shot_clock_clean = 24: {at24.sum():,} "
              f"({at24.mean():.1%} del totale)")
        per_chance = states[at24].groupby("chance_id").size()
        print("Quanti per azione:")
        print(per_chance.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
