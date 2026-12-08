"""End-to-end check of the pipeline on a synthetic game with known truth.

Run:  python tests/test_pipeline.py      (or: pytest tests)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import pbp as pbpmod                      # noqa: E402
from build_dataset import process_game    # noqa: E402
from make_synthetic_game import make_game, write  # noqa: E402
from sportvu import load_game             # noqa: E402

KIND = {"made": "shot_made", "missed": "shot_missed",
        "turnover": "turnover", "foul": "foul"}


def run(seed=0):
    tmp = Path(tempfile.mkdtemp())
    write(tmp, seed=seed)
    game = load_game(next((tmp / "tracking").glob("*.json")))
    pbp = pbpmod.read_pbp(tmp / "pbp.csv")
    g = pbpmod.prepare_game(pbp, game.game_id, game.home_id, game.away_id)
    states, chances, qc = process_game(game, g)
    return (game, pd.DataFrame(states), pd.DataFrame(chances), qc,
            pd.read_csv(tmp / "truth.csv"))


def test_pipeline():
    for seed in range(5):
        game, S, C, qc, T = run(seed)

        # de-duplication and live-clock filter
        assert game.n_dedup < game.n_raw, "overlapping events must be de-duplicated"
        for q in np.unique(game.quarter):
            lo, hi = game.quarter_slice(q)
            assert np.all(np.diff(game.gc[lo:hi]) < 0), "live clock must decrease"

        # every chance is recovered, in order, with the right label
        assert len(C) == len(T), (len(C), len(T), dict(qc))
        assert list(C.outcome) == [KIND[k] for k in T.kind]
        assert list(C.off_team) == list(T.off_team)
        assert list(C.points) == list(T.points)

        shots = T.kind.isin(["made", "missed"]).values
        # release located within 0.2 s; other events within ~1.5 s
        err = np.abs(C.end_clock.values - T.end_clock.values)
        assert err[shots].max() < 0.2, err[shots].max()
        assert err[~shots].max() < 1.6, err[~shots].max()
        # shot value and geometry at release (this also checks the mirroring)
        assert list(C.shot_value[shots]) == list(T.value[shots].astype(int))
        assert np.abs(C.end_dist_basket.values - T.dist.values)[shots].max() < 0.5
        term = S[S.is_terminal == 1].reset_index(drop=True)
        assert list(term.handler_id[shots]) == list(T.shooter[shots])
        assert np.abs(term.def_dist1.values - T.def_dist.values)[shots].max() < 0.5
        assert np.abs(term.shot_clock.values - T.shot_clock.values)[shots].max() < 0.2

        # states: 1 s apart, shot clock consistent, attack always to the left
        for _, s in S.groupby("chance_id"):
            assert list(s.t_to_end) == list(range(len(s) - 1, -1, -1))
            if len(s) > 1:
                g = np.diff(s.game_clock)
                assert np.allclose(g[1:], -1, atol=0.05)
                # the first step may bridge to the first frame of the period
                assert abs(g[0] + 1) <= 0.6
                d = np.diff(s.shot_clock)
                assert np.allclose(d, -1, atol=0.5)        # tolerance SC_TOL
                assert np.allclose(d[1:], -1, atol=0.16)   # only the reset instant is off
        # (the only backcourt states are the instants of the shot clock reset,
        # which the generator places in the backcourt, and they are flagged)
        back = S.frontcourt == 0
        assert (S.handler_x[~back] < 47).all()
        assert (S.shot_clock[back] == 24).all() and back.mean() < 0.06
        # the whole 24-second chance is recovered, not just its tail
        dur = (T.end_clock * 0 + 24 - T.shot_clock).values
        assert np.abs(C.n_states.values - 1 - np.floor(dur))[shots].max() <= 1

        # score margin seen by the offence before the event
        home, away, exp = 0, 0, []
        for _, t in T.iterrows():
            is_home = t.off_team == game.home_id
            exp.append(home - away if is_home else away - home)
            home, away = (home + t.points, away) if is_home else (home, away + t.points)
        assert list(C.score_margin) == exp
    print("all synthetic-game checks passed")


def test_real_data_glitches():
    """Shot clock stalls/jumps and a lagging play-by-play (both seen in the
    real logs) must not cut chances short."""
    import json
    import random
    from make_synthetic_game import make_game
    for seed in range(5):
        game, pbp, truth = make_game(seed=seed, reset14=True)
        r = random.Random(seed)
        # stall the shot clock for 1.2 s, or make it jump by 2 s, a few times per period
        moments = [m for ev in game["events"] for m in ev["moments"]]
        for start in r.sample(range(0, len(moments) - 40, 60), 12):
            if moments[start][3] is None or moments[start][3] > 23:
                continue
            frozen = moments[start][3]
            mode = r.choice(["stall", "jump"])
            for m in moments[start:start + 30]:
                if m[3] is not None and m[3] < 23.5:
                    m[3] = frozen if mode == "stall" else m[3] + 2.0
        # play-by-play recorded 2 s late
        def later(s):
            mm, ss = s.split(":")
            t = max(int(mm) * 60 + int(ss) - 2, 0)
            return f"{t // 60}:{t % 60:02d}"
        pbp["PCTIMESTRING"] = pbp["PCTIMESTRING"].map(later)

        tmp = Path(tempfile.mkdtemp())
        (tmp / "g.json").write_text(json.dumps(game))
        pbp.to_csv(tmp / "p.csv", index=False)
        g = load_game(tmp / "g.json")
        pg = pbpmod.prepare_game(pbpmod.read_pbp(tmp / "p.csv"), g.game_id, g.home_id, g.away_id)
        states, chances, qc = process_game(g, pg)
        C, S = pd.DataFrame(chances), pd.DataFrame(states)
        T = truth
        assert len(C) == len(T), (len(C), len(T), dict(qc))
        dur = (24 - T.shot_clock).values
        # full chances recovered despite glitches and lag (turnovers and fouls
        # included). A glitch exactly at the terminal frame cannot be told
        # apart from a reset: at most one chance per game may be cut short.
        off = np.abs(C.n_states.values - 1 - np.floor(dur))
        assert (off > 1).sum() <= 1, (C.n_states.values, np.floor(dur))
        assert np.abs(C.end_clock.values - T.end_clock.values).max() < 1.6
        # fouls with the 14-second reset: the state is taken before the reset
        fouls = (T.kind == "foul").values
        # (compare the rebuilt clock: the recorded one carries injected glitches)
        term = S[S.is_terminal == 1].set_index("chance_id").loc[C.chance_id]
        clean = term.shot_clock_clean.values
        # (same allowance as above: a glitch exactly at the foul frame)
        bad = np.abs(clean - T.shot_clock.values)[fouls] >= 0.3
        assert bad.sum() <= 1, (clean[fouls], T.shot_clock.values[fouls])
        n_reset = int((fouls & (T.shot_clock.values < 14)).sum())
        assert (C.release_method == "tracking_reset14").sum() >= n_reset - int(bad.sum())
        # the clean shot clock ignores the glitches
        for _, s in S.groupby("chance_id"):
            if len(s) > 2:
                assert np.allclose(np.diff(s.shot_clock_clean.values[1:]), -1, atol=0.16)
    print("glitch checks passed")


def test_and_one_and_holes():
    """And-one fouls are merged into the made shot (free throw counted once);
    fouls carry their type; short holes in the tracking do not cut chances."""
    import json
    import random
    from make_synthetic_game import make_game
    bridged = 0
    for seed in range(5):
        game, pbp, truth = make_game(seed=seed, and_one=0.5)
        # remove 0.8 s of tracking in a few places, inside chances
        r = random.Random(seed)
        ts_all = sorted({m[1] for ev in game["events"] for m in ev["moments"]})
        holes = set()
        for start in r.sample(range(100, len(ts_all) - 100, 50), 8):
            holes.update(ts_all[start:start + 20])
        for ev in game["events"]:
            ev["moments"] = [m for m in ev["moments"] if m[1] not in holes]

        tmp = Path(tempfile.mkdtemp())
        (tmp / "g.json").write_text(json.dumps(game))
        pbp.to_csv(tmp / "p.csv", index=False)
        g = load_game(tmp / "g.json")
        pg = pbpmod.prepare_game(pbpmod.read_pbp(tmp / "p.csv"), g.game_id, g.home_id, g.away_id)
        states, chances, qc = process_game(g, pg)
        C, T = pd.DataFrame(chances), truth
        # one chance per true chance: and-one fouls are not separate chances
        assert len(C) == len(T), (len(C), len(T), dict(qc))
        assert qc.get("and_one_fouls_merged", 0) == int(T.and_one.fillna(0).sum())
        assert list(C.points) == list(T.points)              # free throw counted once
        assert list(C.and_one) == [int(x) if x == x else 0 for x in T.and_one]
        # the synthetic fouls are shooting fouls with two free throws
        fouls = C.outcome == "foul"
        assert (C.foul_type[fouls] == "shooting").all() and (C.ft_attempts[fouls] == 2).all()
        # holes are bridged: chances keep their full length
        dur = (24 - T.shot_clock).values
        assert (np.abs(C.n_states.values - 1 - np.floor(dur)) > 1).sum() == 0, \
            (C.n_states.values, np.floor(dur))
        bridged += qc.get("tracking_holes_bridged", 0)
    assert bridged > 0
    print(f"and-one and hole checks passed ({bridged} holes bridged)")



def test_check_game():
    """The quality check accepts a complete game and rejects one without shot
    clock or with missing periods."""
    import json
    import check_game as cg
    from make_synthetic_game import make_game
    tmp = Path(tempfile.mkdtemp())
    cg_cov = cg.MIN_COVERAGE
    cg.MIN_COVERAGE = 0.0          # synthetic games are much shorter than 48 min
    try:
        game, _, _ = make_game(seed=0, n_chances=4, periods=(1, 2, 3, 4))
        (tmp / "ok.json").write_text(json.dumps(game))
        r = cg.check_game(tmp / "ok.json", {int(game["gameid"])})
        assert r["ok"], r
        assert cg.archive_key(tmp / "ok.json") == "01.01.2016.AWY.at.HOM.7z"
        assert not cg.check_game(tmp / "ok.json", {123})["ok"]           # not in pbp
        for ev in game["events"]:
            for m in ev["moments"]:
                m[3] = None                                              # no shot clock
        (tmp / "nosc.json").write_text(json.dumps(game))
        r = cg.check_game(tmp / "nosc.json", None)
        assert not r["ok"] and "shot clock" in r["reason"], r
        game, _, _ = make_game(seed=0, n_chances=4, periods=(1, 3))
        (tmp / "half.json").write_text(json.dumps(game))
        assert cg.check_game(tmp / "half.json", None)["reason"] == "missing periods"
    finally:
        cg.MIN_COVERAGE = cg_cov
    print("game quality checks passed")


def test_phase2_fixes():
    """Corrections made at the start of phase 2: value of shooting fouls,
    technical free throws ignored, P.FOUL with 3 free throws relabelled,
    robust speed, chances without shot clock dropped, short shot clock gaps
    bridged, states before the start of the possession removed."""
    import json
    from make_synthetic_game import make_game
    game, pbp, truth = make_game(seed=1)
    pbp = pbp.copy()
    fouls = pbp.index[pbp.EVENTMSGTYPE == 6].tolist()
    assert len(fouls) >= 2
    # (a) a technical free throw right after the first foul: to be ignored
    f0 = fouls[0]
    tech = pbp.loc[f0].copy()
    tech["EVENTMSGTYPE"], tech["EVENTNUM"] = 3, 9000
    off_team = pbp.loc[f0 + 1, "PLAYER1_TEAM_ID"]
    tech["PLAYER1_TEAM_ID"], tech["PLAYER1_ID"] = off_team, pbp.loc[f0 + 1, "PLAYER1_ID"]
    tech["HOMEDESCRIPTION"] = tech["VISITORDESCRIPTION"] = None
    col = "HOMEDESCRIPTION" if pd.notna(pbp.loc[f0 + 1, "HOMEDESCRIPTION"]) else "VISITORDESCRIPTION"
    tech[col] = "Player Free Throw Technical (9 PTS)"
    # (b) the second foul labelled P.FOUL, with three free throws
    f1 = fouls[1]
    for c in ("HOMEDESCRIPTION", "VISITORDESCRIPTION"):
        if pd.notna(pbp.loc[f1, c]):
            pbp.loc[f1, c] = pbp.loc[f1, c].replace("S.FOUL", "P.FOUL")
        for j in (f1 + 1, f1 + 2):
            if pd.notna(pbp.loc[j, c]):
                pbp.loc[j, c] = pbp.loc[j, c].replace("of 2", "of 3")
    third = pbp.loc[f1 + 2].copy()
    third["EVENTNUM"] = 9001
    for c in ("HOMEDESCRIPTION", "VISITORDESCRIPTION"):
        if pd.notna(third[c]):
            third[c] = "MISS Player Free Throw 3 of 3"
    third["SCORE"] = None
    pbp = pd.concat([pbp.loc[:f0 + 2], tech.to_frame().T, pbp.loc[f0 + 3:f1 + 2],
                     third.to_frame().T, pbp.loc[f1 + 3:]], ignore_index=True)

    # (c) a corrupted frame: one player teleported for one frame
    moments = sorted({m[1]: m for ev in game["events"] for m in ev["moments"]}.items())
    ts_bad = moments[300][0]
    # (d) a short gap in the shot clock feed (0.3 s), 3 s before the end of
    # the fourth chance, exactly where a state is sampled
    t4 = truth.iloc[3]
    # (e) no shot clock at all during the third chance
    t3 = truth.iloc[2]
    t3_start = t3.end_clock + (24 - t3.shot_clock)
    for ev in game["events"]:
        for m in ev["moments"]:
            if m[1] == ts_bad:
                m[5][1][2] += 30.0
            if m[0] == t4.period and abs(m[2] - (t4.end_clock + 3.0)) <= 0.15:
                m[3] = None
            if m[0] == t3.period and t3.end_clock - 0.5 <= m[2] <= t3_start + 0.5:
                m[3] = None
    tmp = Path(tempfile.mkdtemp())
    (tmp / "g.json").write_text(json.dumps(game))
    pbp.to_csv(tmp / "p.csv", index=False)
    g = load_game(tmp / "g.json")
    pg = pbpmod.prepare_game(pbpmod.read_pbp(tmp / "p.csv"), g.game_id, g.home_id, g.away_id)
    states, chances, qc = process_game(g, pg)
    C, S = pd.DataFrame(chances), pd.DataFrame(states)

    assert qc.get("drop_no_shot_clock", 0) == 1, dict(qc)        # (e)
    assert len(C) == len(truth) - 1
    assert "stop_shot_clock_missing" not in qc, dict(qc)
    assert qc.get("shot_clock_gaps_bridged", 0) >= 1, dict(qc)    # (d)
    F = C[C.outcome == "foul"]
    assert (F.foul_type == "shooting").all()
    assert set(F.shot_value) <= {2, 3} and set(F.ft_attempts) <= {2, 3}
    assert qc.get("fouls_relabelled_shooting", 0) == 1             # (b)
    assert (F.ft_attempts == 3).sum() == 1 and (F.shot_value == 3).sum() == 1
    assert F.points.max() <= 2                                     # (a): technical ignored
    assert S.handler_speed.max() <= 35                             # (c)
    # (f) at most one state per chance with the rebuilt clock at 24
    assert (S[S.shot_clock_clean >= 24].groupby("chance_id").size() <= 1).all()
    assert S.shot_clock_clean.notna().all()
    print("phase-2 fixes checks passed")


def test_three_zone_at_release():
    """Shots and shooting fouls: three_zone of the terminal state follows the
    shot value, the measured zone is kept in three_zone_release, and shots
    whose position is incompatible with their value are flagged (not removed)."""
    import json
    from features import is_three
    game, pbp, truth = make_game(seed=2)
    pbp = pbp.copy()
    # relabel every made two-pointer as a three: those taken close to the
    # basket become "incompatible"
    for c in ("HOMEDESCRIPTION", "VISITORDESCRIPTION"):
        m = (pbp.EVENTMSGTYPE == 1) & pbp[c].notna() & ~pbp[c].fillna("").str.contains("3PT")
        pbp.loc[m, c] = pbp.loc[m, c].str.replace("Jump Shot", "3PT Jump Shot")
    tmp = Path(tempfile.mkdtemp())
    (tmp / "g.json").write_text(json.dumps(game))
    pbp.to_csv(tmp / "p.csv", index=False)
    g = load_game(tmp / "g.json")
    pg = pbpmod.prepare_game(pbpmod.read_pbp(tmp / "p.csv"), g.game_id, g.home_id, g.away_id)
    states, chances, qc = process_game(g, pg)
    C, S = pd.DataFrame(chances), pd.DataFrame(states)
    assert len(C) == len(truth)                        # nothing removed
    shot = C.outcome.str.startswith("shot") | ((C.foul_type == "shooting") & C.shot_value.isin([2, 3]))
    T = S[S.is_terminal == 1].set_index("chance_id").loc[C.chance_id]
    # terminal three_zone follows the value: perfectly diagonal
    assert (T.three_zone.values[shot.values] == (C.shot_value[shot] == 3).astype(int).values).all()
    # the measured zone is kept, and is the geometric one
    meas = [int(is_three(x, y)) for x, y in zip(T.handler_x[shot.values], T.handler_y[shot.values])]
    assert list(T.three_zone_release.values[shot.values].astype(int)) == meas
    assert S[S.is_terminal == 0].three_zone_release.isna().all()
    assert T.three_zone_release.values[~shot.values].astype(float).tolist() == [] or \
        np.isnan(T.three_zone_release.values[~shot.values].astype(float)).all()
    # incompatible positions flagged with the stated rule, and some exist here
    rule = shot & (((C.shot_value == 2) & (C.end_dist_basket > 26))
                   | ((C.shot_value == 3) & (C.end_dist_basket < 20)))
    assert (C.pos_incompatible == rule.astype(int)).all()
    assert C.pos_incompatible.sum() > 0 and qc["shots_pos_incompatible"] == C.pos_incompatible.sum()
    print("three-zone-at-release checks passed")


def test_offensive_rebounds():
    """oreb after a missed shot: offensive, defensive, team rebound, no rebound
    (miss at the buzzer), put-back recorded before its rebound; chains of
    offensive rebounds (after_oreb, prev_chance_id)."""
    import json
    from make_synthetic_game import HOME, AWAY, HOME_P, AWAY_P, GAME_ID
    # --- 1. play-by-play built by hand
    rows = []
    def ev(num, clock, typ, team, player, desc, score=None, period=1):
        side = "HOMEDESCRIPTION" if team == HOME else "VISITORDESCRIPTION"
        r = dict(GAME_ID=int(GAME_ID), EVENTNUM=num, EVENTMSGTYPE=typ, EVENTMSGACTIONTYPE=1,
                 PERIOD=period, PCTIMESTRING=clock, HOMEDESCRIPTION=None,
                 VISITORDESCRIPTION=None, SCORE=score, PLAYER1_ID=player,
                 PLAYER1_TEAM_ID=team)
        r[side] = desc
        rows.append(r)
    ev(1, "11:50", 2, HOME, HOME_P[0], "MISS A Jump Shot")
    ev(2, "11:50", 4, HOME, HOME_P[1], "B REBOUND (Off:1 Def:0)")          # offensive
    ev(3, "11:45", 2, HOME, HOME_P[1], "MISS B Layup")
    ev(4, "11:45", 4, None, HOME, "Home Rebound")                           # team, offensive
    rows[-1]["PLAYER1_TEAM_ID"] = None
    ev(5, "11:40", 1, HOME, HOME_P[1], "B Tip Layup (2 PTS)", score="0 - 2")
    ev(6, "11:30", 2, AWAY, AWAY_P[0], "MISS C Jump Shot")
    ev(7, "11:30", 4, HOME, HOME_P[2], "D REBOUND (Off:0 Def:1)")          # defensive
    ev(8, "11:20", 2, HOME, HOME_P[2], "MISS D Jump Shot")
    ev(9, "11:19", 1, HOME, HOME_P[3], "E Tip Dunk (2 PTS)", score="0 - 4")  # put-back first...
    ev(10, "11:19", 4, HOME, HOME_P[3], "E REBOUND (Off:1 Def:0)")         # ...then its rebound
    # a missed put-back recorded before the rebound that led to it: rebound 15
    # belongs to miss 13, the put-back 14 is rebounded by the defence (16)
    ev(13, "10:10", 2, HOME, HOME_P[0], "MISS A Jump Shot")
    ev(14, "10:09", 2, HOME, HOME_P[0], "MISS A Putback Dunk")
    ev(15, "10:09", 4, HOME, HOME_P[0], "A REBOUND (Off:2 Def:0)")
    ev(16, "10:08", 4, AWAY, AWAY_P[1], "F REBOUND (Off:0 Def:1)")
    ev(11, "0:01", 2, AWAY, AWAY_P[0], "MISS C 3PT Jump Shot")
    ev(12, "0:00", 13, None, None, "End of 1st Period")                    # no rebound
    tmp = Path(tempfile.mkdtemp())
    pd.DataFrame(rows).to_csv(tmp / "p.csv", index=False)
    g = pbpmod.prepare_game(pbpmod.read_pbp(tmp / "p.csv"), GAME_ID, HOME, AWAY)
    E = pd.DataFrame(pbpmod.terminal_events(g, HOME, AWAY)).set_index("eventnum")
    assert E.loc[1, "oreb"] == 1 and E.loc[1, "team_rebound"] == 0
    assert E.loc[3, "oreb"] == 1 and E.loc[3, "team_rebound"] == 1
    assert E.loc[6, "oreb"] == 0
    assert E.loc[8, "oreb"] == 1                       # put-back recorded out of order
    assert np.isnan(E.loc[11, "oreb"])                 # miss at the buzzer
    assert E.loc[13, "oreb"] == 1 and E.loc[14, "oreb"] == 0   # each rebound used once
    assert np.isnan(E.loc[5, "oreb"]) and np.isnan(E.loc[9, "oreb"])   # not misses
    # chains: 1 -> 3 -> 5 (two offensive rebounds in a row), 8 -> 9
    assert list(E.after_oreb) == [0, 1, 1, 0, 0, 1, 0, 1, 0]
    assert E.loc[3, "prev_eventnum"] == 1 and E.loc[5, "prev_eventnum"] == 3
    assert E.loc[9, "prev_eventnum"] == 8 and pd.isna(E.loc[6, "prev_eventnum"])

    # --- 2. full pipeline on a synthetic game
    game, pbp, truth = make_game(seed=0)
    pbp = pbp.copy()
    misses = pbp.index[pbp.EVENTMSGTYPE == 2].tolist()
    assert len(misses) >= 4
    def rebound_row(i):
        r = i + 1
        assert pbp.loc[r, "EVENTMSGTYPE"] == 4
        return r
    off_of = lambda i: int(pbp.loc[i, "PLAYER1_TEAM_ID"])
    # miss 0: rebound by an attacker; miss 1: team rebound of the attack;
    # miss 2: no rebound recorded; the others stay defensive
    r0, r1, r2 = rebound_row(misses[0]), rebound_row(misses[1]), rebound_row(misses[2])
    o0, o1 = off_of(misses[0]), off_of(misses[1])
    pbp.loc[r0, "PLAYER1_TEAM_ID"] = o0
    pbp.loc[r0, "PLAYER1_ID"] = (HOME_P if o0 == HOME else AWAY_P)[1]
    pbp.loc[r1, "PLAYER1_TEAM_ID"] = None
    pbp.loc[r1, "PLAYER1_ID"] = o1
    pbp = pbp.drop(index=r2)
    tmp = Path(tempfile.mkdtemp())
    (tmp / "g.json").write_text(json.dumps(game))
    pbp.to_csv(tmp / "p.csv", index=False)
    gm = load_game(tmp / "g.json")
    pg = pbpmod.prepare_game(pbpmod.read_pbp(tmp / "p.csv"), gm.game_id, gm.home_id, gm.away_id)
    states, chances, qc = process_game(gm, pg)
    C, S = pd.DataFrame(chances), pd.DataFrame(states)
    assert len(C) == len(truth)
    M = C[C.outcome == "shot_missed"].reset_index(drop=True)
    assert M.oreb[0] == 1 and M.team_rebound[0] == 0
    assert M.oreb[1] == 1 and M.team_rebound[1] == 1
    assert np.isnan(M.oreb[2])
    assert (M.oreb[3:] == 0).all()
    assert C[C.outcome != "shot_missed"].oreb.isna().all()
    # same value on every state of the chance
    per_chance = S.groupby("chance_id").oreb.agg(lambda x: x.nunique(dropna=False))
    assert (per_chance == 1).all()
    assert S.set_index("chance_id").oreb.groupby(level=0).first().reindex(C.chance_id).equals(
        C.set_index("chance_id").oreb)
    # here the next chance always belongs to the other team: no chains
    assert (C.after_oreb == 0).all() and C.prev_chance_id.isna().all()
    assert qc["miss_oreb"] == 2 and qc["miss_team_rebound"] >= 1 and qc["miss_no_rebound"] == 1

    # --- 3. linking: a dropped miss leaves prev_chance_id empty
    from build_dataset import link_previous
    ch = [dict(pbp_eventnum=1, chance_id="g_0000", prev_eventnum=None),
          dict(pbp_eventnum=3, chance_id="g_0001", prev_eventnum=1),
          dict(pbp_eventnum=9, chance_id="g_0002", prev_eventnum=8)]   # 8 was dropped
    link_previous(ch)
    assert np.isnan(ch[0]["prev_chance_id"]) and ch[1]["prev_chance_id"] == "g_0000"
    assert np.isnan(ch[2]["prev_chance_id"]) and "prev_eventnum" not in ch[1]
    print("offensive-rebound checks passed")


if __name__ == "__main__":
    test_pipeline()
    test_real_data_glitches()
    test_and_one_and_holes()
    test_check_game()
    test_phase2_fixes()
    test_three_zone_at_release()
    test_offensive_rebounds()
