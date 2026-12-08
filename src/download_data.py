"""Download a reproducible sample of N USABLE SportVU games and the 2015-16
play-by-play file.

The games are taken in a random order fixed by --seed. Each one is checked
(src/check_game.py); an unusable game (unreadable, incomplete tracking, no
shot clock, missing from the play-by-play) is set aside with its reason and
replaced by the next game in the same random order, until N usable games are
collected. Games already on disk are reused.

Usage:
    python src/download_data.py --n-games 100 --seed 0

Outputs (in data/raw):
    tracking/            the N usable games (.json), and nothing else
    rejected/            games set aside, with games_rejected.csv
    games_used.csv       the N games: archive, game id, coverage, shot clock
    manifest.csv         every game checked so far (cache of the checks)

Sources (public GitHub repositories, not an official NBA release):
    tracking  github.com/linouk23/NBA-Player-Movements
    pbp       github.com/sumitrodatta/nba-alt-awards
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

from check_game import archive_key, check_game

API = ("https://api.github.com/repos/linouk23/NBA-Player-Movements/contents/"
       "data/2016.NBA.Raw.SportVU.Game.Logs")
BASE = ("https://github.com/linouk23/NBA-Player-Movements/raw/master/data/"
        "2016.NBA.Raw.SportVU.Game.Logs/")
PBP_URL = ("https://github.com/sumitrodatta/nba-alt-awards/raw/main/Historical/"
           "PBP%20Data/2015-16_pbp.csv")


def _get(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        return
    req = urllib.request.Request(url, headers={"User-Agent": "aidm-basket"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)


def _extract(archive: Path, dest: Path):
    try:
        import py7zr
        with py7zr.SevenZipFile(archive) as z:
            z.extractall(dest)
        return
    except ImportError:
        pass
    exe = shutil.which("7z") or shutil.which("7za") or shutil.which("7zr")
    if exe is None:
        raise SystemExit("install py7zr (pip install py7zr) or the 7z program")
    subprocess.run([exe, "x", "-y", f"-o{dest}", str(archive)], check=True,
                   stdout=subprocess.DEVNULL)


def _fetch_game(name: str, arch: Path, track: Path) -> Path | None:
    """Download and extract one archive; return the path of its .json."""
    dest = arch / name
    _get(BASE + urllib.parse.quote(name), dest)
    with tempfile.TemporaryDirectory(dir=track.parent) as tmp:
        _extract(dest, Path(tmp))
        found = sorted(Path(tmp).rglob("*.json"))
        if not found:
            return None
        target = track / found[0].name
        shutil.move(str(found[0]), target)
    return target


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-games", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw-dir", default="data/raw")
    a = ap.parse_args()

    raw = Path(a.raw_dir)
    arch, track, pbp_dir, rej = (raw / "archives", raw / "tracking",
                                 raw / "pbp", raw / "rejected")
    for d in (arch, track, pbp_dir, rej):
        d.mkdir(parents=True, exist_ok=True)

    print("play-by-play ...")
    pbp_path = pbp_dir / "2015-16_pbp.csv"
    _get(PBP_URL, pbp_path)
    pbp_ids = set(pd.to_numeric(pd.read_csv(pbp_path, usecols=["GAME_ID"]).GAME_ID,
                                errors="coerce").dropna().astype(int))

    req = urllib.request.Request(API, headers={"User-Agent": "aidm-basket"})
    with urllib.request.urlopen(req) as r:
        listing = json.load(r)
    names = sorted(x["name"] for x in listing if x["name"].endswith(".7z"))
    print(f"{len(names)} games available")
    random.Random(a.seed).shuffle(names)

    # cache of the checks already made
    man_path = raw / "manifest.csv"
    manifest = (pd.read_csv(man_path, dtype={"game_id": str}).set_index("archive")
                .to_dict("index") if man_path.exists() else {})

    # games already on disk (from earlier runs), matched to their archive
    on_disk = {}
    for folder in (track, rej):
        for p in folder.glob("*.json"):
            if not any(m.get("json") == p.name for m in manifest.values()):
                try:
                    on_disk[archive_key(p)] = p
                except Exception:
                    pass

    used, n_checked = [], 0
    for name in names:
        if len(used) == a.n_games:
            break
        n_checked += 1
        m = manifest.get(name)
        if m is None:
            path = on_disk.get(name)
            if path is None:
                print(f"[{len(used) + 1}/{a.n_games}] downloading {name}")
                try:
                    path = _fetch_game(name, arch, track)
                except Exception as e:
                    m = dict(json="", ok=False, reason=f"download/extract failed ({type(e).__name__})",
                             game_id="", coverage=None, shot_clock=None)
            if m is None:
                if path is None:
                    m = dict(json="", ok=False, reason="no .json in the archive",
                             game_id="", coverage=None, shot_clock=None)
                else:
                    c = check_game(path, pbp_ids)
                    m = dict(json=path.name, **c)
            manifest[name] = m
            pd.DataFrame.from_dict(manifest, orient="index").rename_axis("archive") \
                .to_csv(man_path)
        # keep usable games in tracking/, move the others to rejected/
        js = m.get("json")
        js = js if isinstance(js, str) else ""      # empty cells are read as NaN
        if js:
            src = next((f / js for f in (track, rej) if (f / js).exists()), None)
            dst = (track if m["ok"] else rej) / js
            if src is not None and src != dst:
                shutil.move(str(src), dst)
        if m["ok"]:
            used.append(dict(archive=name, game_id=m["game_id"], json=js,
                             coverage=m["coverage"], shot_clock=m["shot_clock"]))
        else:
            print(f"    rejected {name}: {m['reason']}")

    # anything else in tracking/ is not part of the sample
    keep = {u["json"] for u in used}
    for p in track.glob("*.json"):
        if p.name not in keep:
            shutil.move(str(p), rej / p.name)

    pd.DataFrame(used).to_csv(raw / "games_used.csv", index=False)
    rejected = [dict(archive=k, **v) for k, v in manifest.items() if not v["ok"]]
    pd.DataFrame(rejected).to_csv(rej / "games_rejected.csv", index=False)
    print(f"\n{len(used)} usable games in {track} "
          f"({n_checked} checked, {n_checked - len(used)} rejected)")
    if len(used) < a.n_games:
        print("WARNING: not enough usable games in the repository")


if __name__ == "__main__":
    main()
