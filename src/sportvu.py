"""Loading and cleaning of raw SportVU tracking logs (NBA 2015-16).

Raw format (one JSON per game):
    {"gameid": "0021500492", "gamedate": "...",
     "events": [{"eventId": "1", "visitor": {...}, "home": {...},
                 "moments": [[quarter, unix_ms, game_clock, shot_clock, None,
                              [[team_id, player_id, x, y, z], ...]], ...]}]}
The first entity of every moment is the ball (team_id = player_id = -1),
followed by the 10 players. Coordinates are in feet on a 94 x 50 court.

Consecutive events overlap in time, so the same moment appears several times:
we rebuild ONE timeline per game, de-duplicated on the unix timestamp, and
keep only "live" frames, i.e. frames where the game clock is actually running.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

COURT_X, COURT_Y = 94.0, 50.0
HOOP_LEFT = np.array([5.25, 25.0, 10.0])
HOOP_RIGHT = np.array([88.75, 25.0, 10.0])
SHOT_CLOCK_MAX = 24.0


@dataclass
class Game:
    game_id: str
    home_id: int
    away_id: int
    quarter: np.ndarray   # (T,)   int
    ts: np.ndarray        # (T,)   unix ms
    gc: np.ndarray        # (T,)   game clock, seconds left in the period
    sc: np.ndarray        # (T,)   shot clock (NaN if missing)
    ball: np.ndarray      # (T,3)  x, y, z
    team: np.ndarray      # (T,10) team id of each player
    pid: np.ndarray       # (T,10) player id
    xy: np.ndarray        # (T,10,2)
    n_raw: int = 0        # moments read before cleaning
    n_dedup: int = 0      # after de-duplication

    def __len__(self) -> int:
        return len(self.gc)

    def quarter_slice(self, q: int) -> tuple[int, int]:
        """[start, stop) indices of the live frames of period q."""
        lo = int(np.searchsorted(self.quarter, q, side="left"))
        hi = int(np.searchsorted(self.quarter, q, side="right"))
        return lo, hi

    def frame_at(self, q: int, clock: float, tol: float = 0.2) -> int | None:
        """Index of the live frame of period q closest to `clock`."""
        lo, hi = self.quarter_slice(q)
        if hi <= lo:
            return None
        g = self.gc[lo:hi]                      # strictly decreasing
        j = int(np.searchsorted(-g, -clock))
        best, best_d = None, tol
        for k in (j - 1, j):
            if 0 <= k < len(g) and abs(g[k] - clock) <= best_d:
                best, best_d = lo + k, abs(g[k] - clock)
        return best

    def window(self, q: int, clock_hi: float, clock_lo: float) -> np.ndarray:
        """Indices of live frames of period q with clock_lo <= gc <= clock_hi."""
        lo, hi = self.quarter_slice(q)
        g = self.gc[lo:hi]
        a = int(np.searchsorted(-g, -clock_hi, side="left"))
        b = int(np.searchsorted(-g, -clock_lo, side="right"))
        return np.arange(lo + a, lo + b)


def _live_mask(quarter, ts, gc) -> np.ndarray:
    """Keep frames where the clock runs: within a period the game clock must
    strictly decrease, and never faster than real time (this rejects glitches
    without letting a single bad value wipe out the rest of the period)."""
    keep = np.zeros(len(gc), dtype=bool)
    last_q, last_gc, last_ts = None, np.inf, 0
    for i in range(len(gc)):
        if quarter[i] != last_q:
            last_q, last_gc, last_ts = quarter[i], gc[i], ts[i]
            keep[i] = True
            continue
        drop = last_gc - gc[i]
        if drop > 0 and drop <= (ts[i] - last_ts) / 1000.0 + 1.0:
            keep[i] = True
            last_gc, last_ts = gc[i], ts[i]
    return keep


def load_game(path: str | Path) -> Game:
    with open(path, "r") as f:
        data = json.load(f)

    events = data["events"]
    if not events:
        raise ValueError(f"{path}: no events")
    home_id = int(events[0]["home"]["teamid"])
    away_id = int(events[0]["visitor"]["teamid"])

    seen: set[tuple[int, int]] = set()
    quarter, ts, gc, sc, ball, team, pid, xy = [], [], [], [], [], [], [], []
    n_raw = 0
    for ev in events:
        for m in ev["moments"]:
            n_raw += 1
            if len(m) < 6 or m[2] is None:
                continue
            ents = m[5]
            # need the ball first and exactly 10 players
            if len(ents) != 11 or ents[0][0] != -1:
                continue
            key = (m[0], m[1])
            if key in seen:
                continue
            seen.add(key)
            quarter.append(m[0])
            ts.append(m[1])
            gc.append(m[2])
            sc.append(np.nan if m[3] is None else m[3])
            ball.append(ents[0][2:5])
            team.append([e[0] for e in ents[1:]])
            pid.append([e[1] for e in ents[1:]])
            xy.append([e[2:4] for e in ents[1:]])

    if not gc:
        raise ValueError(f"{path}: no usable moments")

    quarter = np.asarray(quarter, dtype=np.int64)
    ts = np.asarray(ts, dtype=np.int64)
    order = np.lexsort((ts, quarter))
    quarter, ts = quarter[order], ts[order]
    gc = np.asarray(gc, dtype=float)[order]
    sc = np.asarray(sc, dtype=float)[order]
    ball = np.asarray(ball, dtype=float)[order]
    team = np.asarray(team, dtype=np.int64)[order]
    pid = np.asarray(pid, dtype=np.int64)[order]
    xy = np.asarray(xy, dtype=float)[order]
    n_dedup = len(gc)

    keep = _live_mask(quarter, ts, gc)
    quarter, ts, gc, sc = quarter[keep], ts[keep], gc[keep], sc[keep]
    ball, team, pid, xy = ball[keep], team[keep], pid[keep], xy[keep]

    # The shot clock is switched off (None) when it exceeds the game clock:
    # in that case the game clock is the effective deadline.
    off = np.isnan(sc) & (gc <= SHOT_CLOCK_MAX + 0.5)
    sc[off] = gc[off]

    return Game(str(data["gameid"]), home_id, away_id, quarter, ts, gc, sc,
                ball, team, pid, xy, n_raw=n_raw, n_dedup=n_dedup)
