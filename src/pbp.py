"""Play-by-play (stats.nba.com "playbyplayv2" layout) -> terminal events.

A *terminal event* ends an offensive "chance" (a stretch of play governed by
one shot clock): field-goal attempt, turnover, or defensive foul.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

REQUIRED = ["GAME_ID", "EVENTNUM", "EVENTMSGTYPE", "PERIOD", "PCTIMESTRING",
            "HOMEDESCRIPTION", "VISITORDESCRIPTION", "SCORE",
            "PLAYER1_ID", "PLAYER1_TEAM_ID"]
OPTIONAL = ["EVENTMSGACTIONTYPE"]

MADE, MISSED, FREE_THROW, REBOUND, TURNOVER, FOUL = 1, 2, 3, 4, 5, 6
VIOLATION, JUMP_BALL, PERIOD_START = 7, 10, 12
# events that (may) start a new chance: used as an upper bound on its start
BOUNDARY = {MADE, MISSED, FREE_THROW, REBOUND, TURNOVER, FOUL, VIOLATION,
            JUMP_BALL, PERIOD_START}

_DEF_FOUL = re.compile(r"S\.FOUL|P\.FOUL|Shooting Block|Personal Block", re.I)
_SHOOTING_FOUL = re.compile(r"S\.FOUL|Shooting Block", re.I)
_OFF_FOUL = re.compile(r"OFF\.?\s?Foul|Offensive", re.I)


def read_pbp(path: str) -> pd.DataFrame:
    """Read the season file once (it is large: only the needed columns)."""
    head = pd.read_csv(path, nrows=0).columns
    missing = [c for c in REQUIRED if c not in head]
    if missing:
        raise ValueError(
            f"{path}: missing play-by-play columns {missing}. The pipeline "
            "expects the stats.nba.com playbyplayv2 layout.")
    cols = REQUIRED + [c for c in OPTIONAL if c in head]
    df = pd.read_csv(path, usecols=cols, low_memory=False)
    df["GAME_ID"] = pd.to_numeric(df["GAME_ID"], errors="coerce").astype("Int64")
    return df


def _clock_to_sec(s) -> float:
    try:
        m, sec = str(s).split(":")
        return int(m) * 60 + float(sec)
    except Exception:
        return np.nan


def prepare_game(pbp: pd.DataFrame, game_id: str, home_id: int,
                 away_id: int) -> pd.DataFrame:
    """Rows of one game, chronologically ordered, with clock in seconds and
    the score *before* each event."""
    g = pbp[pbp["GAME_ID"] == int(game_id)].copy()
    if g.empty:
        return g
    g["clock"] = g["PCTIMESTRING"].map(_clock_to_sec)
    g = g.dropna(subset=["clock"])
    g["_ord"] = np.arange(len(g))
    g = g.sort_values(["PERIOD", "clock", "_ord"],
                      ascending=[True, False, True], kind="stable")
    g = g.reset_index(drop=True)

    # SCORE is "visitor - home", filled only on scoring plays
    sc = g["SCORE"].astype(str).str.extract(r"(\d+)\s*-\s*(\d+)").astype(float)
    away_after = sc[0].ffill().fillna(0)
    home_after = sc[1].ffill().fillna(0)
    g["away_before"] = away_after.shift(1).fillna(0)
    g["home_before"] = home_after.shift(1).fillna(0)

    g["desc"] = (g["HOMEDESCRIPTION"].fillna("").astype(str) + " "
                 + g["VISITORDESCRIPTION"].fillna("").astype(str))

    # team of the acting player; for team events PLAYER1_ID is the team id
    t = pd.to_numeric(g["PLAYER1_TEAM_ID"], errors="coerce")
    p = pd.to_numeric(g["PLAYER1_ID"], errors="coerce")
    is_team = p.isin([home_id, away_id])
    g["team1"] = t.where(t.isin([home_id, away_id]), p.where(is_team))
    g["player1"] = p.fillna(-1).astype(np.int64)
    return g


_FT_OF = re.compile(r"(\d)\s*of\s*(\d)", re.I)


def _ft_after(g: pd.DataFrame, i: int, team: int) -> tuple[int, int]:
    """Free throws (awarded, made) to `team` for the foul or shot at row i.

    Only the free-throw sequence that follows row i at the same period and
    clock is considered. Technical free throws ("Free Throw Technical") are
    separate events and are ignored. The number AWARDED is read from the
    "k of N" text of the first free throw, so a free throw that was awarded
    but not recorded (e.g. after a lane violation) is still counted."""
    awarded, made, seen = 0, 0, 0
    per, clk = g.at[i, "PERIOD"], g.at[i, "clock"]
    j = i + 1
    while j < len(g) and g.at[j, "PERIOD"] == per and g.at[j, "clock"] == clk:
        d = g.at[j, "desc"]
        if (g.at[j, "EVENTMSGTYPE"] == FREE_THROW and g.at[j, "team1"] == team
                and "TECHNICAL" not in d.upper()):
            m = _FT_OF.search(d)
            k, n = (int(m.group(1)), int(m.group(2))) if m else (seen + 1, 1)
            if seen and k == 1:          # a new sequence: another foul
                break
            awarded = max(awarded, n)
            seen += 1
            if "MISS" not in d.upper():
                made += 1
            if seen >= awarded:
                break
        j += 1
    return awarded, made


def _ft_points_after(g: pd.DataFrame, i: int, team: int) -> int:
    return _ft_after(g, i, team)[1]


# events that end the search for the rebound of a missed shot: the ball is
# already in play again (field goal, turnover) or the period is over
_REB_STOP = {MADE, MISSED, TURNOVER, JUMP_BALL, PERIOD_START, 13}


def _rebound_after(g: pd.DataFrame, i: int, off: int, home_id: int,
                   away_id: int, used: set | None = None) -> tuple[float, int, int]:
    """Who rebounded the missed shot at row i?

    Returns (oreb, team_rebound, out_of_order):
      oreb          1 if the first rebound after the shot belongs to the
                    offence `off`, 0 if to the defence, NaN if there is no
                    rebound before the ball is in play again or the period
                    ends (typically a miss at the buzzer);
      team_rebound  1 if that rebound is credited to the team, not to a
                    player (e.g. the ball goes out of bounds after a block);
      out_of_order  1 for put-backs recorded before their own rebound.
    Events are taken in play-by-play order: by clock, then by EVENTNUM,
    because the shot and its rebound often share the same second.
    `used` holds the rebounds already assigned to earlier misses: each
    rebound belongs to one miss only (a put-back recorded before its rebound
    must not lend that rebound to the put-back itself). It is updated."""
    used = set() if used is None else used
    per, clk, num = g.at[i, "PERIOD"], g.at[i, "clock"], g.at[i, "EVENTNUM"]
    later = g[(g["PERIOD"] == per)
              & ((g["clock"] < clk) | ((g["clock"] == clk) & (g["EVENTNUM"] > num)))]
    later = later.assign(_c=-later["clock"]).sort_values(["_c", "EVENTNUM"], kind="stable")
    teams = (home_id, away_id)
    for j in later.index:
        typ = int(later.at[j, "EVENTMSGTYPE"])
        if typ == REBOUND:
            team = later.at[j, "team1"]
            if team not in teams or later.at[j, "EVENTNUM"] in used:
                continue
            used.add(later.at[j, "EVENTNUM"])
            is_team = int(later.at[j, "player1"] in teams
                          or pd.isna(later.at[j, "PLAYER1_TEAM_ID"]))
            return float(team == off), is_team, 0
        if typ in (MADE, MISSED):
            # put-back recorded before its rebound: a field goal and, in the
            # same second, a rebound by the same team
            fg_team, fg_clk = later.at[j, "team1"], later.at[j, "clock"]
            same = later[(later["clock"] == fg_clk) & (later["EVENTNUM"] > later.at[j, "EVENTNUM"])
                         & (later["EVENTMSGTYPE"] == REBOUND) & (later["team1"] == fg_team)
                         & ~later["EVENTNUM"].isin(used)]
            if len(same):
                k = same.index[0]
                used.add(same.at[k, "EVENTNUM"])
                is_team = int(same.at[k, "player1"] in teams or pd.isna(same.at[k, "PLAYER1_TEAM_ID"]))
                return float(fg_team == off), is_team, 1
            return np.nan, 0, 0
        if typ in _REB_STOP:
            return np.nan, 0, 0
    return np.nan, 0, 0                     # end of the play-by-play of the period


def _made_fg_same_time(g: pd.DataFrame, i: int, team: int) -> bool:
    """A made field goal by `team` in the same period within 1 s of row i:
    a shooting foul there is an and-one, part of that shot."""
    per, clk = g.at[i, "PERIOD"], g.at[i, "clock"]
    lo = max(i - 6, 0)
    for j in range(lo, min(i + 7, len(g))):
        if (j != i and g.at[j, "PERIOD"] == per and abs(g.at[j, "clock"] - clk) <= 1.0
                and g.at[j, "EVENTMSGTYPE"] == MADE and g.at[j, "team1"] == team):
            return True
    return False


def terminal_events(g: pd.DataFrame, home_id: int, away_id: int,
                    qc: dict | None = None) -> list[dict]:
    """One dict per chance-ending event, in chronological order.

    Fouls are split into `shooting` (the player had decided to shoot: the
    foul is an outcome of SHOOT) and `personal` (non-shooting: an outcome of
    WAIT). Missed shots carry `oreb` (who got the rebound, see
    _rebound_after); every event carries `after_oreb` and `prev_eventnum`
    (the miss it follows, for chains of offensive rebounds). For a shooting foul `shot_value` is the value of the fouled shot,
    read from the number of free throws (2 or 3). A shooting foul on a MADE
    field goal (and-one) is not a separate chance: its free throw is already
    counted in the points of the shot. Technical free throws are ignored."""
    qc = {} if qc is None else qc
    used_rebounds: set = set()
    other = {home_id: away_id, away_id: home_id}
    out = []
    prev_boundary_clock: dict[int, float] = {}
    for i in range(len(g)):
        typ = int(g.at[i, "EVENTMSGTYPE"])
        per = int(g.at[i, "PERIOD"])
        clk = float(g.at[i, "clock"])
        desc = g.at[i, "desc"]
        team1 = g.at[i, "team1"]
        ev = None

        if typ in (MADE, MISSED) and team1 in other:
            value = 3 if "3PT" in desc.upper() else 2
            made = typ == MADE
            ft_att, ft_pts = _ft_after(g, i, int(team1)) if made else (0, 0)
            ev = dict(outcome="shot_made" if made else "shot_missed",
                      off_team=int(team1), shot_value=value,
                      points=(value + ft_pts) if made else 0,
                      player=int(g.at[i, "player1"]), foul_type="",
                      ft_attempts=ft_att, and_one=int(made and ft_att > 0))
            if not made:
                oreb, is_team, ooo = _rebound_after(g, i, int(team1), home_id, away_id,
                                                    used_rebounds)
                ev.update(oreb=oreb, team_rebound=is_team if oreb == oreb else np.nan)
                key = ("miss_no_rebound" if oreb != oreb else
                       "miss_oreb" if oreb == 1 else "miss_dreb")
                qc[key] = qc.get(key, 0) + 1
                qc["miss_team_rebound"] = qc.get("miss_team_rebound", 0) + int(oreb == oreb and is_team)
                qc["miss_oreb_putback_out_of_order"] = qc.get("miss_oreb_putback_out_of_order", 0) + ooo
        elif typ == TURNOVER and team1 in other:
            ev = dict(outcome="turnover", off_team=int(team1), shot_value=0,
                      points=0, player=int(g.at[i, "player1"]), foul_type="",
                      ft_attempts=0, and_one=0)
        elif (typ == FOUL and team1 in other and _DEF_FOUL.search(desc)
              and not _OFF_FOUL.search(desc)):
            off = other[int(team1)]
            ft_att, ft_pts = _ft_after(g, i, off)
            shooting = bool(_SHOOTING_FOUL.search(desc))
            # three free throws can only come from a foul on a three-point
            # attempt: a few are labelled P.FOUL in the play-by-play
            if not shooting and ft_att == 3:
                shooting = True
                qc["fouls_relabelled_shooting"] = qc.get("fouls_relabelled_shooting", 0) + 1
            # a foul on a made field goal with one free throw is an and-one,
            # whatever its label: part of that shot, not a separate chance
            if (shooting or ft_att == 1) and _made_fg_same_time(g, i, off):
                qc["and_one_fouls_merged"] = qc.get("and_one_fouls_merged", 0) + 1
            else:
                ev = dict(outcome="foul", off_team=off,
                          # value of the shot that was fouled: 2 or 3 free throws
                          shot_value=ft_att if shooting and ft_att in (2, 3) else 0,
                          points=ft_pts, player=-1,
                          foul_type="shooting" if shooting else "personal",
                          ft_attempts=ft_att, and_one=0)

        if ev is not None:
            off = ev["off_team"]
            hb, ab = g.at[i, "home_before"], g.at[i, "away_before"]
            ev.update(
                period=per, pbp_clock=clk, eventnum=int(g.at[i, "EVENTNUM"]),
                def_team=other[off], off_is_home=int(off == home_id),
                score_margin=float(hb - ab if off == home_id else ab - hb),
                # the chance cannot start before the previous boundary event
                start_cap=prev_boundary_clock.get(per, np.inf),
            )
            out.append(ev)

        if typ in BOUNDARY:
            prev_boundary_clock[per] = clk

    # chains of offensive rebounds: a chance that starts with an offensive
    # rebound follows a miss of the same team, rebounded by that team
    for k, ev in enumerate(out):
        ev.setdefault("oreb", np.nan)
        ev.setdefault("team_rebound", np.nan)
        prev = out[k - 1] if k > 0 and out[k - 1]["period"] == ev["period"] else None
        chained = (prev is not None and prev["outcome"] == "shot_missed"
                   and prev.get("oreb") == 1 and prev["off_team"] == ev["off_team"])
        ev["after_oreb"] = int(chained)
        ev["prev_eventnum"] = prev["eventnum"] if chained else None
    return out
