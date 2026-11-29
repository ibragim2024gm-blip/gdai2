"""
Offline tests (no Geometry Dash needed):  python -m unittest discover -s tests -v
"""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

import protocol as P  # noqa: E402
from gd_bot import Bot, serve  # noqa: E402
from mock_mod import level_hash, serve_once  # noqa: E402
from pathfinder import Config, PathStore, Pathfinder, Plan  # noqa: E402
from sim import LEVELS, MockMod  # noqa: E402

QUIET = lambda s: None  # noqa: E731


def solve(level_name, snapshots=True, corrupt=0.0, store=None, fresh=True, max_ticks=3_000_000):
    lv = LEVELS[level_name]()
    info = P.LevelInfo(level_id=7, name=lv.name, level_hash=level_hash(lv))
    pf = Pathfinder(Config(use_cp=snapshots, log_every=1e9), info, store, QUIET, fresh=fresh)
    mod = MockMod(lv, pf, snapshots=snapshots, max_ticks=max_ticks, max_seconds=90)
    mod.corrupt = corrupt
    return pf, mod.run()


class ProtocolTests(unittest.TestCase):
    def test_state_roundtrip(self):
        objs = np.zeros(5, P.OBJ_DTYPE)
        objs["x0"], objs["y1"], objs["id"], objs["type"] = [1, 2, 3, 4, 5], 9.5, 123, P.OT_HAZARD
        st = P.State(tick=77, attempt=3, x=10.5, y=20.25, yvel=-3.5, speed=0.9, size=1.0, percent=12.5,
                     hit_w=27, hit_h=27, mode=P.MODE_SHIP, flags=P.F_UPSIDE | P.F_HELD, reason=P.R_EVENT,
                     status=P.S_OK, y2=1.0, yvel2=2.0, x2=3.0, mode2=1, flags2=2, objs=objs)
        frame = P.encode_state(st)
        mtype, length = P.HEADER.unpack(frame[:P.HEADER.size])[2], P.HEADER.unpack(frame[:P.HEADER.size])[4]
        self.assertEqual(mtype, P.MSG_STATE)
        self.assertEqual(length, len(frame) - P.HEADER.size)
        out = P.decode_state(frame[P.HEADER.size:])
        self.assertEqual((out.tick, out.attempt, out.mode, out.flags, out.reason), (77, 3, 1, 0x21, 1))
        self.assertAlmostEqual(out.y, 20.25)
        self.assertEqual(len(out.objs), 5)
        self.assertEqual(int(out.objs["id"][2]), 123)

    def test_reply_roundtrip(self):
        r = P.Reply(jump=True, phase=P.PH_SEARCH, cmd=P.CMD_SAVE | P.CMD_FREE, interval=48,
                    progress=42.42, speed=10.0, cp_id=17, free_id=3)
        out = P.decode_reply(r.pack()[P.HEADER.size:])
        self.assertEqual((out.jump, out.cmd, out.interval, out.cp_id, out.free_id), (True, 9, 48, 17, 3))
        self.assertAlmostEqual(out.progress, 42.42, places=1)

    def test_struct_sizes(self):
        self.assertEqual(P.HEADER.size, 12)
        self.assertEqual(P.OBJ_DTYPE.itemsize, 20)
        self.assertEqual(P._REPLY.size, 20)
        self.assertEqual(P._STATE.size, 60)


class SearchTests(unittest.TestCase):
    def test_levels_with_snapshots(self):
        for name in ("cube", "ship", "wave", "mixed"):
            with self.subTest(level=name):
                pf, res = solve(name)
                self.assertEqual(res["result"], "complete", name)
                self.assertIsNotNone(pf.plan)

    def test_restart_only_mode(self):
        pf, res = solve("cube", snapshots=False)
        self.assertEqual(res["result"], "complete")
        self.assertEqual(pf.stats.loads, 0)

    def test_hold_modes_are_not_forced_to_12_tick_minimum(self):
        pf, res = solve("ship_tight")
        self.assertEqual(res["result"], "complete")
        self.assertTrue(any(p.dur < 12 for p in pf.plan.prims), "micro adjustments expected on a tight corridor")

    def test_unfaithful_snapshots_trigger_repair(self):
        pf, res = solve("ship", corrupt=0.9)
        self.assertEqual(res["result"], "complete", res)
        print(f"  (repairs: {pf.repairs}, desyncs: {pf.stats.desyncs}, cp enabled at end: {pf.use_cp})")

    def test_saved_route_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            lv = LEVELS["ship"]()
            info = P.LevelInfo(level_id=7, name=lv.name, level_hash=level_hash(lv))
            store = PathStore(d, info, QUIET)
            pf, res = solve("ship", store=store)
            self.assertEqual(res["result"], "complete")
            doc = json.loads(store.path.read_text())
            self.assertTrue(doc["complete"] and doc["plan"])
            # a new process plays it instantly, without a single death
            pf2 = Pathfinder(Config(), info, PathStore(d, info, QUIET), QUIET)
            self.assertEqual(pf2.phase, P.PH_PLAY)
            mod = MockMod(lv, pf2, snapshots=True, max_ticks=100000)
            r = mod.run()
            self.assertEqual(r["result"], "complete")
            self.assertLess(r["game_ticks"], pf2.plan.total + 200)
            # edited level -> invalidated
            info2 = P.LevelInfo(level_id=7, name=lv.name, level_hash=level_hash(lv, 99))
            pf3 = Pathfinder(Config(), info2, PathStore(d, info2, QUIET), QUIET)
            self.assertEqual(pf3.phase, P.PH_SEARCH)

    def test_search_tree_resume(self):
        with tempfile.TemporaryDirectory() as d:
            lv = LEVELS["ship_scatter"]()
            info = P.LevelInfo(level_id=8, name=lv.name, level_hash=level_hash(lv))
            store = PathStore(d, info, QUIET)
            pf = Pathfinder(Config(log_every=1e9, save_every=0), info, store, QUIET, fresh=True)
            MockMod(lv, pf, snapshots=True, max_ticks=15000).run()      # interrupted early
            pf.on_bye()
            self.assertFalse(json.loads(store.path.read_text())["complete"])
            pf2 = Pathfinder(Config(log_every=1e9), info, PathStore(d, info, QUIET), QUIET)
            self.assertGreater(len(pf2.nodes), 10)
            res = MockMod(lv, pf2, snapshots=True, max_ticks=3_000_000, max_seconds=60).run()
            self.assertEqual(res["result"], "complete")

    def test_plan_run_length(self):
        plan = Plan([__import__("candidates").Prim(True, 4), __import__("candidates").Prim(True, 8),
                     __import__("candidates").Prim(False, 4)])
        self.assertEqual(plan.total, 16)
        self.assertEqual(plan.at(0), (True, 12))
        self.assertEqual(plan.at(11), (True, 1))
        self.assertEqual(plan.at(12), (False, 4))


class TcpTests(unittest.TestCase):
    def test_full_stack_over_tcp(self):
        with tempfile.TemporaryDirectory() as d:
            srv = socket.socket()
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            out: dict = {}
            t = threading.Thread(target=serve_once, args=(LEVELS["mixed"](), srv),
                                 kwargs={"out": out}, daemon=True)
            t.start()
            bot = Bot(Config(log_every=1e9), d, fresh=True, log=QUIET)

            def run_bot():
                serve("127.0.0.1", port, bot)

            bt = threading.Thread(target=run_bot, daemon=True)
            bt.start()
            t.join(120)
            bot.stop.set()
            bt.join(5)
            srv.close()
            self.assertEqual(out.get("result"), "complete", out)
            files = list(Path(d).glob("*.json"))
            self.assertEqual(len(files), 1)
            self.assertTrue(json.loads(files[0].read_text())["complete"])


if __name__ == "__main__":
    unittest.main()
