"""Checks of the offensive-rebound columns (oreb, team_rebound, after_oreb,
prev_chance_id) on the processed dataset. Reads only, changes nothing.

Usage:
    python src/check_oreb.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

P = Path("data/processed")


def main():
    C = pd.read_csv(P / "chances.csv")
    S = pd.read_csv(P / "states.csv", usecols=["chance_id", "oreb"])
    qc = json.loads((P / "qc.json").read_text())

    print("== Dataset size (must be unchanged: 21351 chances, 227357 states, 15736 shots)")
    shots = C[C.outcome.str.startswith("shot")]
    fg = lambda v: 100 * (shots[shots.shot_value == v].outcome == "shot_made").mean()
    print(f"chances {len(C)}   states {len(S)}   shots {len(shots)}   "
          f"FG 2-pt {fg(2):.2f}%   FG 3-pt {fg(3):.2f}%")

    print("\n== Rebounds after a missed shot (play-by-play, all matched and unmatched misses)")
    for k in ("miss_oreb", "miss_dreb", "miss_no_rebound", "miss_team_rebound",
              "miss_oreb_putback_out_of_order"):
        print(f"  {k:32s} {qc.get(k, 0)}")

    M = C[C.outcome == "shot_missed"]
    has = M.oreb.notna()
    print(f"\n== Missed shots in the dataset: {len(M)}")
    print(f"  with a rebound {has.sum()}   oreb = 1: {int((M.oreb == 1).sum())} "
          f"({100 * M.oreb[has].mean():.1f}% of those with a rebound)   NaN: {(~has).sum()}")
    print(f"  team rebounds {int(M.team_rebound.sum())}   "
          f"(offensive {int(((M.oreb == 1) & (M.team_rebound == 1)).sum())}, "
          f"defensive {int(((M.oreb == 0) & (M.team_rebound == 1)).sum())})")
    pl = M[has & (M.team_rebound == 0)]
    print(f"  oreb share counting player rebounds only: {100 * pl.oreb.mean():.1f}%")
    other = C[C.outcome != "shot_missed"].oreb.notna().sum()
    print(f"  oreb filled on other outcomes (must be 0): {other}")
    per_chance = S.groupby("chance_id").oreb.nunique(dropna=False)
    print(f"  chances whose states disagree on oreb (must be 0): {(per_chance > 1).sum()}")

    print("\n== Coherence with the next chance in the dataset (same game and period)")
    D = C.sort_values(["game_id", "period", "end_clock"], ascending=[True, True, False])
    nxt = D.groupby(["game_id", "period"]).off_team.shift(-1)
    for v, want in ((1, "same"), (0, "other")):
        m = D[(D.outcome == "shot_missed") & (D.oreb == v)]
        n = nxt[m.index]
        ok = (n == m.off_team) if want == "same" else (n != m.off_team) & n.notna()
        print(f"  oreb = {v}: next chance of the {want} team in {ok.sum()} / {len(m)} "
              f"({100 * ok.mean():.1f}%); no next chance in the period: {n.isna().sum()}")
    linked = set(C.prev_chance_id.dropna())
    o = C[(C.outcome == "shot_missed") & (C.oreb == 1)]
    print(f"  oreb = 1 misses followed by their chance (prev_chance_id points to them): "
          f"{o.chance_id.isin(linked).sum()} / {len(o)}")
    print(f"  chances with after_oreb = 1: {int(C.after_oreb.sum())}   "
          f"of which with prev_chance_id: {C[C.after_oreb == 1].prev_chance_id.notna().sum()}")

    print("\n== oreb share by distance of the shot (misses with a rebound)")
    b = pd.cut(M.end_dist_basket[has], [0, 6, 16, 23, np.inf],
               labels=["0-6 ft", "6-16 ft", "16-23 ft", "> 23 ft"])
    t = M[has].groupby(b, observed=False).oreb.agg(["mean", "count"])
    for lab, r in t.iterrows():
        print(f"  {lab:9s} {100 * r['mean']:5.1f}%   ({int(r['count'])} misses)")


if __name__ == "__main__":
    main()
