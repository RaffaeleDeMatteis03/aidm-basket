"""Quality check of one tracking log, used to build a sample of usable games.

A game is usable if
  - the log can be read and contains all four periods;
  - the tracking covers at least MIN_COVERAGE of the 48 minutes of play;
  - the shot clock is present in at least MIN_SHOT_CLOCK of the live frames
    (without it chances cannot be delimited);
  - the game is in the play-by-play.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sportvu import load_game

FPS = 25
REGULATION_S = 48 * 60
MIN_COVERAGE = 0.85
MIN_SHOT_CLOCK = 0.90


def archive_key(path: str | Path) -> str:
    """Name of the source archive of an extracted log, rebuilt from its
    content: 'MM.DD.YYYY.VIS.at.HOME.7z' (the naming of the source repo)."""
    with open(path, "r") as f:
        data = json.load(f)
    y, m, d = str(data["gamedate"]).split("-")
    ev = data["events"][0]
    return f"{m}.{d}.{y}.{ev['visitor']['abbreviation']}.at.{ev['home']['abbreviation']}.7z"


def check_game(path: str | Path, pbp_game_ids: set[int] | None = None) -> dict:
    """Return {'ok': bool, 'reason': str, 'game_id', 'coverage', 'shot_clock'}."""
    out = dict(ok=False, reason="", game_id="", coverage=np.nan, shot_clock=np.nan)
    try:
        g = load_game(path)
    except Exception as e:                       # unreadable or empty log
        out["reason"] = f"unreadable ({type(e).__name__})"
        return out
    out["game_id"] = g.game_id
    out["coverage"] = round(len(g) / (REGULATION_S * FPS), 3)
    # the loader fills a missing shot clock with the game clock when the latter
    # is below 24 s: count only frames where the shot clock was really recorded
    real_sc = ~np.isnan(g.sc) & ~np.isclose(g.sc, g.gc)
    out["shot_clock"] = round(float(real_sc.mean()), 3)
    if not {1, 2, 3, 4} <= set(np.unique(g.quarter).tolist()):
        out["reason"] = "missing periods"
    elif out["coverage"] < MIN_COVERAGE:
        out["reason"] = f"tracking covers {out['coverage']:.0%} of the game"
    elif out["shot_clock"] < MIN_SHOT_CLOCK:
        out["reason"] = f"shot clock in {out['shot_clock']:.0%} of frames"
    elif pbp_game_ids is not None and int(g.game_id) not in pbp_game_ids:
        out["reason"] = "not in the play-by-play"
    else:
        out["ok"] = True
    return out
