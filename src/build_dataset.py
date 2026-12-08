"""Build the state dataset: tracking + play-by-play -> chances sampled at 1 s.

Usage:
    python src/build_dataset.py --tracking-dir data/raw/tracking \
        --pbp data/raw/pbp/2015-16_pbp.csv --out data/processed

Outputs (in --out):
    states.csv    one row per sampled second of each chance
    chances.csv   one row per chance (terminal event, outcome, points)
    qc.json       counts of matched / dropped events and why
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import pbp as pbpmod
from features import frame_features
from sportvu import HOOP_LEFT, HOOP_RIGHT, Game, load_game

STEP = 1.0             # seconds between sampled states
MAX_STEPS = 30         # a chance cannot be longer than this many steps
SC_TOL = 0.5           # s: tolerated mismatch between shot clock and game clock per step
SHOT_CLOCK_FULL = 23.5  # s: a shot clock frozen above this has not started yet
PBP_LAG = 2.5          # s: play-by-play times lag the tracking by up to this much
RESET14_LOOKBACK = 1.5  # s: search window for a 14-second reset before a foul
# a shot whose position at the release is incompatible with its value
# (the shooter is in the air and moving at the release: a few feet are normal)
POS_MAX_TWO = 26.0      # ft: a two-point shot from farther than this
POS_MIN_THREE = 20.0    # ft: a three-point shot from closer than this
HOLE_TOL = 0.6          # s: a missing frame is replaced by the closest live one within this
RIM_DIST = 3.0         # ft: the ball "reaches the rim" within this 3-D distance
SHOT_WIN_BEFORE = 8.0  # s of play searched before the play-by-play time...
SHOT_WIN_AFTER = 3.0   # ...and after it (play-by-play times are approximate)
RELEASE_LOOKBACK = 3.5  # s searched before the rim for the release
SHOOTER_DIST = 3.5     # ft: the ball is in the shooter's hands
NONSHOT_OFFSET = 1.0   # s before the recorded time, for turnovers and fouls


# ---------------------------------------------------------------- shots
def _find_release(game: Game, ev: dict):
    """Locate the release of a field-goal attempt in the tracking.

    Returns (frame index, attacks_right, method) or (None, None, reason)."""
    q, c = ev["period"], ev["pbp_clock"]
    w = game.window(q, c + SHOT_WIN_BEFORE, c - SHOT_WIN_AFTER)
    if len(w) == 0:
        return None, None, "no_tracking"
    ball = game.ball[w]
    d_l = np.linalg.norm(ball - HOOP_LEFT, axis=1)
    d_r = np.linalg.norm(ball - HOOP_RIGHT, axis=1)
    d = np.minimum(d_l, d_r)

    cand = np.where(d < RIM_DIST)[0]
    if len(cand) == 0:
        return _release_fallback(game, ev, w)

    # contiguous visits of the ball to a rim; take the one closest in time
    groups = np.split(cand, np.where(np.diff(cand) > 12)[0] + 1)
    best, best_gap = None, np.inf
    for gr in groups:
        k = gr[np.argmin(d[gr])]
        gap = abs(game.gc[w[k]] - (c + 0.5))
        if gap < best_gap:
            best, best_gap = k, gap
    rim = w[best]
    right = bool(d_r[best] < d_l[best])

    # walk back from the rim to the last frame with the ball in the shooter's hands
    is_off = game.team[rim] == ev["off_team"]
    f = rim
    while f >= w[0] and game.gc[f] - game.gc[rim] <= RELEASE_LOOKBACK:
        if game.ball[f, 2] < 10.5:
            pids, xy = game.pid[f], game.xy[f]
            k = np.where(pids == ev["player"])[0]
            if len(k):
                dist = np.hypot(*(xy[k[0]] - game.ball[f, :2]))
            else:   # shooter id not in the tracking: any attacker
                o = game.team[f] == ev["off_team"]
                dist = np.hypot(*(xy[o] - game.ball[f, :2]).T).min() if o.any() else np.inf
            if dist < SHOOTER_DIST:
                return int(f), right, "rim"
        f -= 1
    return None, None, "no_release" if is_off.any() else "no_offence"


def _release_fallback(game: Game, ev: dict, w: np.ndarray):
    """Blocked shots / air balls never reach the rim: use the last frame near
    the recorded time in which the shooter holds the ball."""
    c = ev["pbp_clock"]
    for f in w[::-1]:                      # latest frame first
        if game.gc[f] < c - 1.0:
            continue
        k = np.where(game.pid[f] == ev["player"])[0]
        if len(k) and game.ball[f, 2] < 10.5:
            if np.hypot(*(game.xy[f][k[0]] - game.ball[f, :2])) < SHOOTER_DIST:
                return int(f), None, "fallback"
    return None, None, "no_rim"


def _locate_nonshot(game: Game, ev: dict):
    """Turnovers and fouls: the play-by-play time lags the action. Take the
    LAST live frame, within the lag window, in which the offence still
    controls the ball (an attacker is the player closest to it) and the shot
    clock is running. After a foul the clock stops, so the last live frame
    is the foul itself."""
    q, c = ev["period"], ev["pbp_clock"]
    w = game.window(q, c + PBP_LAG + 1.0, c - 0.5)
    for f in w[::-1]:                                  # latest first
        sc = game.sc[f]
        if not np.isnan(sc) and sc >= SHOT_CLOCK_FULL:
            continue
        d = np.hypot(*(game.xy[f] - game.ball[f, :2]).T)
        if game.team[f][int(np.argmin(d))] == ev["off_team"]:
            if ev["outcome"] == "foul":
                f, moved = _before_foul_reset(game, int(f))
                return f, "tracking_reset14" if moved else "tracking"
            return int(f), "tracking"
    f = game.frame_at(q, c + NONSHOT_OFFSET, tol=0.5)
    return f, "pbp_time"


def _before_foul_reset(game: Game, f: int) -> tuple[int, bool]:
    """NBA rule (2015-16): after a defensive foul with less than 14 s on the
    shot clock, the shot clock is set back to 14. In the tracking the new
    value often appears a few tenths of a second BEFORE the game clock stops,
    so the last live frame shows the clock already reset (13.x s). Going back
    from f, if the shot clock jumps DOWN within RESET14_LOOKBACK seconds, the
    foul happened just before that jump: return the last frame before it."""
    # only a clock that reads just below 14 can have been reset to 14
    if np.isnan(game.sc[f]) or not (14.0 - RESET14_LOOKBACK - SC_TOL
                                    <= game.sc[f] <= 14.0 + SC_TOL):
        return f, False
    j = f
    while j - 1 >= 0 and game.quarter[j - 1] == game.quarter[f] \
            and game.gc[j - 1] - game.gc[f] <= RESET14_LOOKBACK:
        prev, cur = game.sc[j - 1], game.sc[j]
        if not (np.isnan(prev) or np.isnan(cur)) and prev < cur - SC_TOL:
            # the rule applies only below 14: otherwise this is not our reset
            return (j - 1, True) if prev < 14.0 else (f, False)
        j -= 1
    return f, False


def _frame_with_shot_clock(game: Game, q: int, clock: float, prev_gc: float):
    """Closest live frame to `clock` (within HOLE_TOL) that has a shot clock
    and is genuinely earlier than the previous state; None if there is none."""
    w = game.window(q, clock + HOLE_TOL, clock - HOLE_TOL)
    best, best_d = None, np.inf
    for f in w:
        if np.isnan(game.sc[f]) or game.gc[f] <= prev_gc + 0.2:
            continue
        d = abs(game.gc[f] - clock)
        if d < best_d:
            best, best_d = int(f), d
    return best


# ---------------------------------------------------------------- sides
def _vote_sides(game: Game, located: list[tuple[dict, int, bool | None]]):
    """Which basket each team attacks in each half (teams switch at half-time).
    Shots vote with the rim they reached; if a team has no shot in a half we
    fall back on where its players stand at the end of its chances."""
    votes: dict[tuple[int, int], list[bool]] = {}
    weak: dict[tuple[int, int], list[bool]] = {}
    for ev, f, right in located:
        key = (ev["off_team"], int(ev["period"] > 2))
        if right is not None:
            votes.setdefault(key, []).append(right)
        else:
            o = game.team[f] == ev["off_team"]
            if o.any():
                weak.setdefault(key, []).append(bool(game.xy[f][o, 0].mean() > 47))
    sides = {}
    for key in set(votes) | set(weak):
        v = votes.get(key) or weak[key]
        sides[key] = bool(np.mean(v) > 0.5)
    return sides


# ---------------------------------------------------------------- one game
def process_game(game: Game, pbp_game: pd.DataFrame):
    qc = Counter()
    events = pbpmod.terminal_events(pbp_game, game.home_id, game.away_id, qc)
    qc["pbp_terminal_events"] = len(events)

    # 1) locate each terminal event in the tracking
    located = []
    for ev in events:
        if ev["outcome"].startswith("shot"):
            f, right, how = _find_release(game, ev)
            if f is None:
                qc[f"drop_{how}"] += 1
                continue
            ev["release_method"] = how
        else:
            f, how = _locate_nonshot(game, ev)
            right = None
            if f is None:
                qc["drop_no_tracking"] += 1
                continue
            ev["release_method"] = how
        located.append((ev, f, right))

    sides = _vote_sides(game, located)

    # 2) build each chance by walking back in time from its terminal frame
    states, chances = [], []
    last_end_clock: dict[int, float] = {}
    for ev, f, right in located:
        q = ev["period"]
        flip = sides.get((ev["off_team"], int(q > 2)))
        if flip is None:
            qc["drop_no_side"] += 1
            continue
        if right is not None and right != flip:
            qc["drop_wrong_basket"] += 1     # ball reached the other rim: bad match
            continue
        end_clock = float(game.gc[f])
        prev_end = last_end_clock.get(q, np.inf)
        if end_clock >= prev_end:
            qc["drop_overlap"] += 1
            continue
        # play-by-play times lag the tracking by a couple of seconds: the
        # previous event really happened a bit earlier than recorded. The
        # previous chance's end, located in the tracking, stays a hard limit.
        cap = min(ev["start_cap"] + PBP_LAG, prev_end - 1e-6)

        shooter = ev["player"] if ev["outcome"].startswith("shot") else None
        rows, last_sc, last_fi = [], None, None    # last frame with a valid shot clock
        stop, stop_gap = "max_steps", np.nan
        for k in range(MAX_STEPS + 1):
            clock = end_clock + k * STEP
            if k > 0 and clock > cap:
                stop = "pbp_previous_event"
                break
            fi = f if k == 0 else game.frame_at(q, clock)
            if fi is None and k > 0:
                # short hole in the tracking: take the closest live frame
                # within HOLE_TOL, if it is genuinely earlier than the last one
                fi = game.frame_at(q, clock, tol=HOLE_TOL)
                if fi is not None and game.gc[fi] <= game.gc[prev_fi] + 0.2:
                    fi = None
                if fi is not None:
                    qc["tracking_holes_bridged"] += 1
            if fi is None:
                stop = "no_live_frame"
                break
            sc = game.sc[fi]
            if k > 0 and np.isnan(sc):
                # short gap in the shot clock feed: closest frame with a valid
                # shot clock within HOLE_TOL
                alt = _frame_with_shot_clock(game, q, clock, game.gc[prev_fi])
                if alt is not None:
                    fi, sc = alt, game.sc[alt]
                    qc["shot_clock_gaps_bridged"] += 1
            # Going back one step the shot clock should grow by one step.
            #  - it gets SMALLER: the clock was reset -> the chance starts here;
            #  - it does not grow and reads ~24: the possession had not started;
            #  - it stalls or jumps somewhere else: a glitch of the shot clock
            #    feed (frequent in SportVU), the game clock still runs -> go on.
            if k > 0 and np.isnan(sc):
                stop = "shot_clock_missing"
                break
            if k > 0 and last_sc is not None:
                growth = sc - last_sc
                dt = float(game.gc[fi] - game.gc[last_fi])   # ~STEP (more across a hole)
                el = float(game.gc[fi]) - end_clock           # seconds before the end
                # expected value if the clock had run regularly since the end
                # (two estimates: the median over the chance so far, and the
                # terminal value alone; a reset must fall below both lines)
                anchor = np.nanmin([np.nanmedian([r[2] - (game.gc[r[1]] - end_clock)
                                                  for r in rows]), rows[0][2]])
                below = sc < anchor + el - SC_TOL
                # a drop that brings the clock back on its expected line is the
                # end of a glitch, not a reset
                if growth < -SC_TOL and below:
                    stop, stop_gap = "shot_clock_reset", round(float(growth), 2)
                    break
                if growth < dt - SC_TOL and sc >= SHOT_CLOCK_FULL:
                    stop, stop_gap = "possession_start", round(float(growth), 2)
                    break
                if abs(growth - dt) > SC_TOL:
                    qc["shot_clock_glitch_steps"] += 1
            feat = frame_features(game, fi, ev["off_team"], flip,
                                  handler_id=shooter if k == 0 else None)
            if feat is None:
                stop = "not_5v5"
                if k == 0:
                    rows = []
                break
            if not np.isnan(sc):
                last_sc, last_fi = sc, fi
            prev_fi = fi
            rows.append((k, fi, sc, feat))
        if not rows:
            qc["drop_bad_terminal_frame"] += 1
            continue

        last_end_clock[q] = end_clock
        # no shot clock anywhere in the chance (the feed is missing for a whole
        # possession in a few games): its start and its time state are unknown
        if not np.isfinite([r[2] for r in rows]).any():
            qc["drop_no_shot_clock"] += 1
            continue
        qc[f"stop_{stop}"] += 1
        cid = f"{game.game_id}_{len(chances):04d}"
        common = dict(
            game_id=game.game_id, chance_id=cid, period=q,
            off_team=ev["off_team"], def_team=ev["def_team"],
            off_is_home=ev["off_is_home"], score_margin=ev["score_margin"],
            outcome=ev["outcome"], shot_value=ev["shot_value"],
            points=ev["points"], foul_type=ev["foul_type"],
            ft_attempts=ev["ft_attempts"], and_one=ev["and_one"],
            oreb=ev["oreb"],
        )
        # glitch-free shot clock: the game clock runs, so sc = a + elapsed;
        # the offset a is the median over the chance (robust to glitches)
        els = np.array([game.gc[r[1]] - end_clock for r in rows], dtype=float)
        scs = np.array([r[2] for r in rows], dtype=float)
        a = float(np.nanmedian(scs - els))
        # states before the possession started: the rebuilt clock is already
        # at 24 there. Keep only the last of them (the true start).
        full = [r[0] for r, e in zip(rows, els) if a + e >= 24.0]
        if len(full) > 1:
            qc["states_before_possession_dropped"] += len(full) - 1
            rows = [r for r in rows if r[0] <= min(full)]
        # shooting fouls: value of the fouled shot (from the free throws)
        # against the position of the shooter at the foul
        if ev["foul_type"] == "shooting" and ev["shot_value"] in (2, 3):
            agree = (ev["shot_value"] == 3) == bool(rows[0][3]["three_zone"])
            qc["shooting_foul_zone_" + ("agrees" if agree else "disagrees")] += 1
        # Shots and shooting fouls: at the release the shooter is in the air
        # and drifting, so the zone measured there is unreliable near the line.
        # The terminal state takes the zone from the value of the shot (official
        # record); the measured one is kept in three_zone_release.
        is_shot = (ev["outcome"].startswith("shot")
                   or (ev["foul_type"] == "shooting" and ev["shot_value"] in (2, 3)))
        zone_release = rows[0][3]["three_zone"] if is_shot else np.nan
        pos_incompatible = 0
        if is_shot:
            k0, f0, sc0, feat0 = rows[0]
            feat0 = dict(feat0, three_zone=int(ev["shot_value"] == 3))
            rows[0] = (k0, f0, sc0, feat0)
            d = feat0["dist_basket"]
            pos_incompatible = int((ev["shot_value"] == 2 and d > POS_MAX_TWO)
                                   or (ev["shot_value"] == 3 and d < POS_MIN_THREE))
            qc["shots_zone_changed"] += int(feat0["three_zone"] != zone_release)
            qc["shots_pos_incompatible"] += pos_incompatible
        for k, fi, sc, feat in rows[::-1]:           # chronological order
            gc = float(game.gc[fi])
            states.append(dict(
                common, t_to_end=k, is_terminal=int(k == 0), game_clock=gc,
                shot_clock=sc,
                shot_clock_clean=float(np.clip(a + (gc - end_clock), 0.0, 24.0)),
                sec_remaining=gc + max(4 - q, 0) * 720.0,
                three_zone_release=zone_release if k == 0 else np.nan,
                **feat))
        first = rows[-1]
        chances.append(dict(
            common, pbp_eventnum=ev["eventnum"], pbp_clock=ev["pbp_clock"],
            end_clock=end_clock, start_clock=float(game.gc[first[1]]),
            n_states=len(rows), end_shot_clock=rows[0][2],
            shooter_id=ev["player"], release_method=ev["release_method"],
            end_dist_basket=rows[0][3]["dist_basket"],
            end_three_zone=rows[0][3]["three_zone"],
            end_three_zone_release=zone_release,
            pos_incompatible=pos_incompatible,
            stop_reason=stop, stop_sc_growth=stop_gap,
            team_rebound=ev["team_rebound"], after_oreb=ev["after_oreb"],
            prev_eventnum=ev["prev_eventnum"],
        ))
        qc[f"ok_{ev['outcome']}"] += 1

    link_previous(chances)
    qc["chances"] = len(chances)
    qc["states"] = len(states)
    return states, chances, qc


def link_previous(chances: list[dict]) -> None:
    """prev_chance_id: for a chance that starts with an offensive rebound,
    the id of the missed shot it follows (NaN if that miss was not kept as a
    chance). Chances of one game, in place."""
    by_event = {c["pbp_eventnum"]: c["chance_id"] for c in chances}
    for c in chances:
        prev = c.pop("prev_eventnum", None)
        c["prev_chance_id"] = by_event.get(prev, np.nan) if prev is not None else np.nan


# ---------------------------------------------------------------- driver
_PBP = None


def _init(pbp_path):
    global _PBP
    _PBP = pbpmod.read_pbp(pbp_path)


def _run(path):
    try:
        game = load_game(path)
        # safety net: download_data.py already sets aside games without shot
        # clock, but a log added by hand is checked here too
        real_sc = ~np.isnan(game.sc) & ~np.isclose(game.sc, game.gc)
        if real_sc.mean() < 0.9:
            return path.name, [], [], Counter(games_excluded_no_shot_clock=1)
        g = pbpmod.prepare_game(_PBP, game.game_id, game.home_id, game.away_id)
        if g.empty:
            return path.name, [], [], Counter(games_without_pbp=1)
        s, c, qc = process_game(game, g)
        qc["games_ok"] += 1
        qc["frames_raw"] += game.n_raw
        qc["frames_live"] += len(game)
        return path.name, s, c, qc
    except Exception as e:                       # one bad file must not stop the run
        return path.name, [], [], Counter({f"games_failed:{type(e).__name__}": 1})


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracking-dir", required=True, help="folder with the game .json files")
    ap.add_argument("--pbp", required=True, help="season play-by-play csv")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--max-games", type=int, default=None)
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()

    files = sorted(Path(a.tracking_dir).glob("*.json"))[: a.max_games]
    if not files:
        raise SystemExit(f"no .json files in {a.tracking_dir}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    states, chances, qc = [], [], Counter()
    with Pool(a.jobs, initializer=_init, initargs=(a.pbp,)) as pool:
        for n, (name, s, c, q) in enumerate(pool.imap(_run, files), 1):
            states += s
            chances += c
            qc.update(q)
            print(f"[{n}/{len(files)}] {name}: {len(c)} chances, {len(s)} states", flush=True)

    pd.DataFrame(states).to_csv(out / "states.csv", index=False)
    pd.DataFrame(chances).to_csv(out / "chances.csv", index=False)
    with open(out / "qc.json", "w") as f:
        json.dump(dict(sorted(qc.items())), f, indent=2)
    print(json.dumps(dict(sorted(qc.items())), indent=2))


if __name__ == "__main__":
    main()
