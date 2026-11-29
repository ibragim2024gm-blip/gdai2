"""
Offline benchmark: classic backtracker vs. the new search, on the mock game.

    python tools/bench.py                 # all levels
    python tools/bench.py ship wave       # selected levels
    python tools/bench.py --budget 4000000 --seconds 90

"game seconds" = what the real game would need at --search-speed 10 (replays at 3x that),
which is the number that matters on a real machine.  "wall" is just Python time.
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sim import LEVELS, MockMod  # noqa: E402
from naive import NaiveBacktracker  # noqa: E402
from pathfinder import Config, Pathfinder  # noqa: E402
from protocol import LevelInfo  # noqa: E402

SEARCH_X, REPLAY_X = 10.0, 30.0


def run(args):
    level_name, algo, budget, seconds = args
    lv = LEVELS[level_name]()
    if algo == "naive":
        bot = NaiveBacktracker()
        mod = MockMod(lv, bot, snapshots=False, max_ticks=budget, max_seconds=seconds)
    else:
        cp = algo == "new+snap"
        cfg = Config(use_cp=cp, log_every=1e9)
        bot = Pathfinder(cfg, LevelInfo(level_id=1, name=lv.name), None, log=lambda s: None, fresh=True)
        mod = MockMod(lv, bot, snapshots=cp, max_ticks=budget, max_seconds=seconds)
    res = mod.run()
    replay = bot.replay_ticks if algo == "naive" else bot.stats.replay_ticks
    if algo == "naive":
        deaths = bot.deaths
    else:
        deaths = bot.stats.deaths
    ticks = res["game_ticks"]
    gs = (ticks - replay) / (240 * SEARCH_X) + replay / (240 * REPLAY_X)
    pct = bot.best_pct
    ok = res["result"] in ("complete", "idle") or (algo != "naive" and bot.plan is not None)
    return dict(level=level_name, algo=algo, ok=ok, ticks=ticks, deaths=deaths, replay=replay,
                gsec=gs, wall=res["wall"], pct=100.0 if ok else pct)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("levels", nargs="*", default=list(LEVELS))
    ap.add_argument("--budget", type=int, default=3_000_000, help="max game ticks per run")
    ap.add_argument("--seconds", type=float, default=60.0, help="max wall seconds per run")
    a = ap.parse_args()
    jobs = [(lv, algo, a.budget, a.seconds) for lv in a.levels for algo in ("naive", "new", "new+snap")]
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(run, jobs))
    print(f"\n{'level':8} {'algorithm':10} {'solved':7} {'best%':>6} {'game ticks':>11} {'deaths':>7} "
          f"{'replay ticks':>13} {'game sec@10x':>13} {'wall s':>7}")
    for r in rows:
        print(f"{r['level']:8} {r['algo']:10} {'yes' if r['ok'] else 'NO':7} {r['pct']:6.1f} {r['ticks']:11d} "
              f"{r['deaths']:7d} {r['replay']:13d} {r['gsec']:13.1f} {r['wall']:7.1f}")
    print(f"\n(total wall {time.time() - t0:.0f}s; budget {a.budget} ticks / {a.seconds:.0f}s per run)")


if __name__ == "__main__":
    main()
