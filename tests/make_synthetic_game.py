"""Generate a synthetic game in the exact SportVU + play-by-play layout, with
a known ground truth, to validate the pipeline before touching real data.

It reproduces the nuisances of the real logs: overlapping events (duplicated
moments), dead-ball frames with the clock stopped, shot clock resets,
play-by-play times truncated to the second, teams switching sides.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FPS, DT = 25, 0.04
HOME, AWAY = 1610612761, 1610612766
HOME_P = [101, 102, 103, 104, 105]
AWAY_P = [201, 202, 203, 204, 205]
BASKET = np.array([5.25, 25.0])
SPOTS = np.array([[27.0, 25.0], [21.0, 7.0], [21.0, 43.0], [7.0, 3.5], [11.0, 33.0]])
GAME_ID = "0021599999"


def _to_court(xy, right):
    xy = np.asarray(xy, dtype=float).copy()
    if right:
        xy[..., 0] = 94 - xy[..., 0]
        xy[..., 1] = 50 - xy[..., 1]
    return xy


def _mmss(clock):
    c = int(clock)
    return f"{c // 60}:{c % 60:02d}"


def make_game(seed=0, n_chances=16, periods=(1, 3), reset14=False, and_one=0.0):
    """reset14: on fouls with < 14 s on the shot clock, the clock is set back
    to 14 a few tenths of a second before the game clock stops (as in the
    real logs).
    and_one: probability that a made shot is also fouled (one free throw)."""
    rng = np.random.default_rng(seed)
    frames, pbp, truth = [], [], []
    ts = 1_450_000_000_000
    score = {HOME: 0, AWAY: 0}
    evnum = 0

    def add_pbp(period, clock, typ, team=None, player=None, home_desc="", away_desc="",
                scored=False):
        nonlocal evnum
        evnum += 1
        pbp.append(dict(
            GAME_ID=int(GAME_ID), EVENTNUM=evnum, EVENTMSGTYPE=typ,
            EVENTMSGACTIONTYPE=1, PERIOD=period, PCTIMESTRING=_mmss(clock),
            HOMEDESCRIPTION=home_desc or None, VISITORDESCRIPTION=away_desc or None,
            SCORE=f"{score[AWAY]} - {score[HOME]}" if scored else None,
            PLAYER1_ID=player, PLAYER1_TEAM_ID=team))

    def desc(team, text):
        return dict(home_desc=text) if team == HOME else dict(away_desc=text)

    def add_frame(period, gc, sc, off_team, right, off_hc, def_hc, ball_hc, ball_z):
        nonlocal ts
        ts += 40
        off_xy, def_xy = _to_court(off_hc, right), _to_court(def_hc, right)
        b = _to_court(ball_hc, right)
        home_xy, away_xy = (off_xy, def_xy) if off_team == HOME else (def_xy, off_xy)
        ents = [[-1, -1, float(b[0]), float(b[1]), float(ball_z)]]
        ents += [[HOME, p, float(x), float(y), 0.0] for p, (x, y) in zip(HOME_P, home_xy)]
        ents += [[AWAY, p, float(x), float(y), 0.0] for p, (x, y) in zip(AWAY_P, away_xy)]
        frames.append([period, ts, round(float(gc), 2),
                       None if sc is None else round(float(sc), 2), None, ents])

    for period in periods:
        gc = 720.0
        add_pbp(period, gc, 12)
        off_team = HOME
        for _ in range(n_chances):
            def_team = AWAY if off_team == HOME else HOME
            off_ids = HOME_P if off_team == HOME else AWAY_P
            right = (off_team == HOME) == (period <= 2)   # home attacks right in 1st half
            kind = rng.choice(["made", "missed", "turnover", "foul"], p=[.35, .35, .15, .15])
            dur = float(rng.uniform(6.0, 16.0))
            spots = SPOTS + rng.normal(0, 0.8, SPOTS.shape)
            gaps = rng.uniform(2.5, 8.0, 5)
            h0 = int(rng.integers(5))
            h1 = int(rng.choice([m for m in range(5) if m != h0]))
            t_pass, pass_len = dur * 0.5, 0.6
            phase = rng.uniform(0, 6.28, (5, 2))

            def config(t):
                off = spots + 0.6 * np.sin(0.8 * t + phase)
                to_b = BASKET - off
                to_b /= np.linalg.norm(to_b, axis=1, keepdims=True)
                return off, off + to_b * gaps[:, None]

            def ball_at(t, off):
                if t < t_pass:
                    return off[h0] + [0.5, 0.0], 4.0
                if t < t_pass + pass_len:
                    u = (t - t_pass) / pass_len
                    return (1 - u) * off[h0] + u * off[h1], 5.0
                return off[h1] + [0.5, 0.0], 4.0

            n_live = int(round(dur * FPS))
            for f in range(n_live + 1):
                t = f * DT
                off, deff = config(t)
                b, z = ball_at(t, off)
                add_frame(period, gc - t, 24 - t, off_team, right, off, deff, b, z)
            t_end = n_live * DT
            off, deff = config(t_end)
            shooter = off_ids[h1]
            rec = dict(period=period, off_team=off_team, kind=kind,
                       end_clock=gc - t_end, shot_clock=24 - t_end,
                       dist=float(np.linalg.norm(off[h1] - BASKET)),
                       def_dist=float(np.linalg.norm(deff - off[h1], axis=1).min()), shooter=shooter, right=right, points=0)
            elapsed = t_end

            if kind in ("made", "missed"):
                value = 3 if (np.linalg.norm(off[h1] - BASKET) >= 23.75
                              or (off[h1, 0] <= 14 and abs(off[h1, 1] - 25) >= 22)) else 2
                target = BASKET if kind == "made" else BASKET + [1.3, 0.9]
                start = off[h1] + [0.5, 0.0]
                for f in range(1, FPS + 1):                  # 1 s of ball flight
                    u = f / FPS
                    b = (1 - u) * start + u * target
                    z = 8 + 2 * u + 16 * u * (1 - u)
                    add_frame(period, gc - t_end - f * DT, 24 - t_end - f * DT,
                              off_team, right, off, deff, b, z)
                elapsed += 1.0
                rim_clock = gc - elapsed
                tag = "3PT Jump Shot" if value == 3 else "Jump Shot"
                if kind == "made":
                    score[off_team] += value
                    rec["points"] = value
                    add_pbp(period, rim_clock, 1, off_team, shooter, scored=True,
                            **desc(off_team, f"Player {tag} ({value} PTS)"))
                    rec["and_one"] = 0
                    if and_one > 0 and rng.random() < and_one:   # fouled on the make
                        rec["and_one"] = 1
                        fouler = (AWAY_P if def_team == AWAY else HOME_P)[h1]
                        add_pbp(period, rim_clock, 6, def_team, fouler,
                                **desc(def_team, "Player S.FOUL (P1.T1)"))
                        if rng.random() < 0.75:
                            score[off_team] += 1
                            rec["points"] = value + 1
                            add_pbp(period, rim_clock, 3, off_team, shooter, scored=True,
                                    **desc(off_team, "Player Free Throw 1 of 1 (1 PTS)"))
                        else:
                            add_pbp(period, rim_clock, 3, off_team, shooter,
                                    **desc(off_team, "MISS Player Free Throw 1 of 1"))
                else:
                    add_pbp(period, rim_clock, 2, off_team, shooter,
                            **desc(off_team, f"MISS Player {tag}"))
                    add_pbp(period, rim_clock - 1, 4, def_team,
                            (AWAY_P if def_team == AWAY else HOME_P)[0],
                            **desc(def_team, "Player REBOUND"))
                rec["value"] = value
            elif kind == "turnover":
                for f in range(1, 11):                       # steal: 0.4 s
                    u = f / 10
                    b = (1 - u) * (off[h1] + [0.5, 0]) + u * deff[h1]
                    add_frame(period, gc - t_end - f * DT, 24 - t_end - f * DT,
                              off_team, right, off, deff, b, 3.0)
                elapsed += 0.4
                add_pbp(period, gc - elapsed, 5, off_team, shooter,
                        **desc(off_team, "Player Bad Pass Turnover (P1.T1)"))
            else:                                            # shooting foul, 1 of 2
                stop_sc = 24 - t_end
                if reset14 and 24 - t_end < 14:
                    for f in range(1, 11):                   # 0.4 s: clock already at 14
                        add_frame(period, gc - t_end - f * DT, 14.0 - f * DT, off_team,
                                  right, off, deff, off[h1] + [0.5, 0], 4.0)
                    elapsed += 0.4
                    stop_sc = 14.0 - 0.4
                for f in range(50):                          # clock stopped
                    add_frame(period, gc - elapsed, stop_sc, off_team, right,
                              off, deff, off[h1], 4.0)
                fouler = (AWAY_P if def_team == AWAY else HOME_P)[h1]
                add_pbp(period, gc - elapsed, 6, def_team, fouler,
                        **desc(def_team, "Player S.FOUL (P1.T1)"))
                score[off_team] += 1
                rec["points"] = 1
                add_pbp(period, gc - elapsed, 3, off_team, shooter, scored=True,
                        **desc(off_team, "Player Free Throw 1 of 2 (1 PTS)"))
                add_pbp(period, gc - elapsed, 3, off_team, shooter,
                        **desc(off_team, "MISS Player Free Throw 2 of 2"))

            # transition: clock runs, shot clock reset and frozen at 24
            for f in range(1, int(1.5 * FPS) + 1):
                add_frame(period, gc - elapsed - f * DT, 24.0, def_team, not right,
                          spots + [30, 0], spots + [28, 0], spots[0] + [30, 0], 4.0)
            elapsed += 1.5
            truth.append(rec)
            gc -= elapsed
            off_team = def_team

    # split into overlapping events, as in the real logs
    players = lambda ids: [dict(lastname=f"P{p}", firstname="X", playerid=p,
                                jersey=str(p % 100), position="G") for p in ids]
    meta = dict(visitor=dict(name="Away", teamid=AWAY, abbreviation="AWY", players=players(AWAY_P)),
                home=dict(name="Home", teamid=HOME, abbreviation="HOM", players=players(HOME_P)))
    events, chunk, overlap = [], 600, 120
    for k, s in enumerate(range(0, len(frames), chunk), 1):
        events.append(dict(eventId=str(k), moments=frames[max(0, s - overlap): s + chunk], **meta))
    game = dict(gameid=GAME_ID, gamedate="2016-01-01", events=events)
    return game, pd.DataFrame(pbp), pd.DataFrame(truth)


def write(out_dir, **kw):
    out = Path(out_dir)
    (out / "tracking").mkdir(parents=True, exist_ok=True)
    game, pbp, truth = make_game(**kw)
    with open(out / "tracking" / f"{GAME_ID}.json", "w") as f:
        json.dump(game, f)
    pbp.to_csv(out / "pbp.csv", index=False)
    truth.to_csv(out / "truth.csv", index=False)
    return out


if __name__ == "__main__":
    import sys
    print(write(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic"))
