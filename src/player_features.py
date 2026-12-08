"""Blocco A: variabili dei giocatori per il modello del tiro.

Aggiunge a una tabella di stati (o di tiri) le informazioni sul giocatore con la palla
(handler_id) e sul difensore piu' vicino a lui (def1_id), raccolte in blocchi:

    skill      shooter_p_zone: abilita' al tiro del portatore nella zona del tiro che
               prenderebbe adesso (da 3, al ferro, altro tiro da 2), senza la partita
               dello stato (player_skill.py)
    skill_own  shooter_p_own: la stessa, ma con la percentuale da 2 complessiva invece
               della divisione al ferro / non al ferro (solo per il confronto)
    touch      touch_sec: secondi consecutivi con la palla (touch_time.py)
    size       shooter_height, def_height, height_diff = difensore - portatore (cm)
    roles<k>   iper-ruolo del portatore e del difensore con k gruppi, come variabili 0/1
               (sh_role_k4_0 ... sh_role_k4_3, df_role_k4_0 ... df_role_k4_3)
    pos        ruolo tradizionale G/F/C del portatore e del difensore, variabili 0/1
               (solo per il confronto con gli iper-ruoli)

Un giocatore senza dati (id mancante) riceve la media della lega per l'abilita', la
mediana per l'altezza e 0 in tutte le variabili 0/1 dei ruoli.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from player_skill import attach_skill

DATA = Path("data/processed")
ROLE_KS = (3, 4, 5, 6)
POSITIONS = ("G", "F", "C")


def attach_touch(states: pd.DataFrame, path: Path = DATA / "touch_time.csv") -> pd.DataFrame:
    """Aggiunge touch_sec a states.csv letto per intero (stesso ordine delle righe)."""
    t = pd.read_csv(path)
    if len(t) != len(states) or not (t["chance_id"].to_numpy() == states["chance_id"].to_numpy()).all():
        raise ValueError(f"{path} non corrisponde a states.csv: rilanciare python src/touch_time.py")
    out = states.copy()
    out["touch_sec"] = t["touch_sec"].to_numpy()
    return out


def role_columns(k: int) -> list[str]:
    return [f"{who}_role_k{k}_{g}" for who in ("sh", "df") for g in range(k)]


def pos_columns() -> list[str]:
    return [f"{who}_pos_{p}" for who in ("sh", "df") for p in POSITIONS]


BLOCKS = {
    "skill": ["shooter_p_zone"],
    "skill_own": ["shooter_p_own"],
    "touch": ["touch_sec"],
    "size": ["shooter_height", "def_height", "height_diff"],
    "pos": pos_columns(),
    **{f"roles{k}": role_columns(k) for k in ROLE_KS},
}


def block_features(blocks) -> list[str]:
    """Nomi delle variabili di una lista di blocchi, es. ["skill", "touch", "roles4"]."""
    out = []
    for b in blocks:
        if b not in BLOCKS:
            raise ValueError(f"blocco sconosciuto: {b} (possibili: {', '.join(BLOCKS)})")
        out += BLOCKS[b]
    return out


def _ids(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").fillna(-1).astype(np.int64)


def add_player_features(df: pd.DataFrame, loo: bool = True) -> pd.DataFrame:
    """Aggiunge a df (colonne game_id, handler_id, def1_id, three_zone, dist_basket e,
    se c'e', touch_sec) tutte le variabili dei blocchi."""
    out = attach_skill(df, game_col="game_id", player_col="handler_id",
                       zone_col="three_zone", dist_col="dist_basket", loo=loo)
    if "touch_sec" not in out:
        out["touch_sec"] = np.nan

    stats = pd.read_csv(DATA / "player_stats.csv", usecols=["player_id", "height_cm", "pos3"])
    roles = pd.read_csv(DATA / "player_roles.csv")
    height = stats.set_index("player_id")["height_cm"]
    pos = stats.set_index("player_id")["pos3"]
    h_med = float(height.median())
    sh, de = _ids(out["handler_id"]), _ids(out["def1_id"])

    out["shooter_height"] = sh.map(height).fillna(h_med).to_numpy()
    out["def_height"] = de.map(height).fillna(h_med).to_numpy()
    out["height_diff"] = out["def_height"] - out["shooter_height"]

    for who, ids in (("sh", sh), ("df", de)):
        p = ids.map(pos)
        for q in POSITIONS:
            out[f"{who}_pos_{q}"] = (p == q).astype(int).to_numpy()
        for k in ROLE_KS:
            r = ids.map(roles.set_index("player_id")[f"role_k{k}"])
            for g in range(k):
                out[f"{who}_role_k{k}_{g}"] = (r == g).astype(int).to_numpy()
    return out


def describe(df: pd.DataFrame) -> str:
    """Breve controllo di copertura, da stampare."""
    lines = []
    has_role = df[[c for c in df if c.startswith("sh_role_k4_")]].sum(axis=1) == 1
    has_def_role = df[[c for c in df if c.startswith("df_role_k4_")]].sum(axis=1) == 1
    lines.append(f"Righe con iper-ruolo del portatore: {has_role.mean():.1%}; "
                 f"del difensore: {has_def_role.mean():.1%}")
    lines.append(f"shooter_p_zone: media {df['shooter_p_zone'].mean():.3f}, "
                 f"da {df['shooter_p_zone'].min():.3f} a {df['shooter_p_zone'].max():.3f}")
    lines.append(f"touch_sec: media {df['touch_sec'].mean():.2f}, mancanti {df['touch_sec'].isna().sum()}")
    lines.append(f"height_diff (cm): media {df['height_diff'].mean():+.1f}, "
                 f"10%-90%: {df['height_diff'].quantile(.1):+.1f} / {df['height_diff'].quantile(.9):+.1f}")
    return "\n".join(lines)
