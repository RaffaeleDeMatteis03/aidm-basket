"""State features of one tracking frame, from the offence's point of view.

All coordinates are mirrored so that the offence always attacks the LEFT
basket, located at (5.25, 25) ft.
"""
from __future__ import annotations

import numpy as np

from sportvu import COURT_X, COURT_Y, Game

BASKET = np.array([5.25, 25.0])
THREE_RADIUS = 23.75      # ft, above the break
CORNER_Y = 22.0           # ft from the basket axis: corner three line
CORNER_X = 14.0           # ft from the baseline: where the arc takes over
HAS_BALL_DIST = 4.0       # ft, ball-to-player distance to "have" the ball
HAS_BALL_Z = 11.0         # ft


def mirror_xy(xy: np.ndarray, flip: bool) -> np.ndarray:
    if not flip:
        return xy.copy()
    out = xy.copy()
    out[..., 0] = COURT_X - out[..., 0]
    out[..., 1] = COURT_Y - out[..., 1]
    return out


SPEED_WINDOW = 5          # frame-to-frame steps used (0.2 s at 25 Hz)
SPEED_MAX = 35.0          # ft/s: faster than any sprint, i.e. a tracking error


def handler_speed(game: Game, i: int, pid: int) -> float:
    """Speed (ft/s) of player `pid` over the 0.2 s before frame i.

    Robust version: speeds are computed step by step between consecutive
    frames, with the time from the frame timestamps (the game clock moves in
    irregular jumps and gave near-zero time steps), and the MEDIAN is taken,
    so a single corrupted frame does not matter. Steps faster than SPEED_MAX
    are tracking errors and are discarded; with fewer than 3 valid steps the
    speed is unknown (NaN)."""
    steps = []
    for j in range(i, max(i - SPEED_WINDOW, 0), -1):
        if game.quarter[j - 1] != game.quarter[i]:
            break
        dt = (game.ts[j] - game.ts[j - 1]) / 1000.0
        if not 0.0 < dt <= 0.1:              # a gap in the live frames
            break
        a = np.where(game.pid[j] == pid)[0]
        b = np.where(game.pid[j - 1] == pid)[0]
        if not (len(a) and len(b)):
            break
        v = float(np.hypot(*(game.xy[j][a[0]] - game.xy[j - 1][b[0]]))) / dt
        if v <= SPEED_MAX:
            steps.append(v)
    return float(np.median(steps)) if len(steps) >= 3 else np.nan


def is_three(x: float, y: float) -> bool:
    dy = abs(y - BASKET[1])
    if x <= CORNER_X:
        return dy >= CORNER_Y
    return float(np.hypot(x - BASKET[0], dy)) >= THREE_RADIUS


def frame_features(game: Game, i: int, off_team: int, flip: bool,
                   handler_id: int | None = None) -> dict | None:
    """Features of live frame i. Returns None if the frame does not contain
    exactly 5 attackers and 5 defenders.

    handler_id forces the reference player (used at the release of a shot,
    where the shooter is known from the play-by-play)."""
    is_off = game.team[i] == off_team
    if is_off.sum() != 5:
        return None
    xy = mirror_xy(game.xy[i], flip)
    ball = game.ball[i].copy()
    ball[:2] = mirror_xy(ball[:2], flip)
    off, deff = xy[is_off], xy[~is_off]
    off_id, def_id = game.pid[i][is_off], game.pid[i][~is_off]

    d_ball = np.hypot(*(off - ball[:2]).T)
    h = int(np.argmin(d_ball))
    if handler_id is not None and handler_id in off_id:
        h = int(np.where(off_id == handler_id)[0][0])
    hp = off[h]
    has_ball = bool(d_ball[h] < HAS_BALL_DIST and ball[2] < HAS_BALL_Z)

    d_basket = float(np.hypot(*(hp - BASKET)))
    angle = float(np.degrees(np.arctan2(abs(hp[1] - BASKET[1]),
                                        max(hp[0] - BASKET[0], 1e-6))))
    d_def = np.hypot(*(deff - hp).T)
    d_order = np.argsort(d_def)
    def_basket = np.hypot(*(deff - BASKET).T)

    speed = handler_speed(game, i, int(off_id[h]))

    # team-mates: how open they are and how far from the basket
    mates = [m for m in range(5) if m != h]
    m_open = np.array([np.hypot(*(deff - off[m]).T).min() for m in mates])
    m_dist = np.array([np.hypot(*(off[m] - BASKET)) for m in mates])
    in_range = m_dist <= 28.0
    if in_range.any():
        b = int(np.argmax(np.where(in_range, m_open, -1.0)))
        best_open, best_dist = float(m_open[b]), float(m_dist[b])
        best_three = int(is_three(*off[mates[b]]))
    else:
        best_open, best_dist, best_three = np.nan, np.nan, 0

    feat = dict(
        handler_id=int(off_id[h]),
        has_ball=int(has_ball),
        ball_handler_dist=float(d_ball[h]),
        handler_x=float(hp[0]), handler_y=float(hp[1]),
        dist_basket=d_basket, angle=angle,
        three_zone=int(is_three(hp[0], hp[1])),
        frontcourt=int(ball[0] < COURT_X / 2),
        handler_speed=speed,
        def_dist1=float(d_def[d_order[0]]),
        def_dist2=float(d_def[d_order[1]]),
        n_def_closer_to_basket=int((def_basket < d_basket).sum()),
        mate_open_best=best_open,
        mate_best_dist_basket=best_dist,
        mate_best_three=best_three,
        mate_open_mean=float(m_open.mean()),
        ball_x=float(ball[0]), ball_y=float(ball[1]), ball_z=float(ball[2]),
    )
    # raw mirrored positions: attackers ordered handler first, then by distance
    # from the ball; defenders ordered by distance from the handler
    o_order = [h] + [m for m in np.argsort(d_ball) if m != h]
    for k, m in enumerate(o_order, 1):
        feat[f"off{k}_id"] = int(off_id[m])
        feat[f"off{k}_x"] = float(off[m, 0])
        feat[f"off{k}_y"] = float(off[m, 1])
    for k, m in enumerate(d_order, 1):
        feat[f"def{k}_id"] = int(def_id[m])
        feat[f"def{k}_x"] = float(deff[m, 0])
        feat[f"def{k}_y"] = float(deff[m, 1])
    return feat
