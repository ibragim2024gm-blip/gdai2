#!/usr/bin/env python3
"""
gd_bot.py - pure auto-play bot for the GD AI Bridge Geode mod.

    1. Start Geometry Dash with the mod loaded.
    2. python gd_bot.py            (it connects to the mod's TCP server on port 47635)
    3. Open a level, press the "AI Path" button.

The bot treats the running game as the simulator: no screen capture, no OCR, no
re-implementation of physics.  Routes are stored per level as JSON, so the second run of
a level plays instantly.  Press F8 (Windows) or Ctrl+C to stop cleanly and save.

Only numpy is required.
"""
from __future__ import annotations

import argparse
import select
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import protocol as P  # noqa: E402
from pathfinder import Config, PathStore, Pathfinder  # noqa: E402


def stamp(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Bot:
    """Message handler: owns the Pathfinder of the current level."""

    def __init__(self, cfg: Config, data_dir: str, fresh: bool = False, log=stamp) -> None:
        self.cfg = cfg
        self.data_dir = data_dir
        self.fresh = fresh
        self.log = log
        self.pf: Optional[Pathfinder] = None
        self.info: Optional[P.LevelInfo] = None
        self.unsupported = False
        self.stop = threading.Event()
        self._dual_noted = False

    # ------------------------------------------------------------------------------
    def handle(self, mtype: int, payload: bytes) -> Optional[bytes]:
        if mtype == P.MSG_LEVEL:
            self._on_level(P.decode_level(payload))
            return None
        if mtype == P.MSG_BYE:
            if self.pf:
                self.pf.on_bye()
            self.log("level closed - progress saved")
            return None
        if mtype not in (P.MSG_STATE, P.MSG_DEATH, P.MSG_COMPLETE):
            return None

        if self.stop.is_set() or self.pf is None:
            if self.stop.is_set() and self.pf:
                self.pf.on_bye()
            phase = P.PH_FAILED if self.unsupported else P.PH_IDLE
            return P.Reply(phase=phase, speed=1.0).pack()

        if mtype == P.MSG_STATE:
            st = P.decode_state(payload)
            if st.flags & P.F_DUAL and not self._dual_noted:
                self._dual_noted = True
                self.log("dual mode detected: only the shared jump input is controlled (player 1 button)")
            return self.pf.on_state(st).pack()
        if mtype == P.MSG_DEATH:
            return self.pf.on_death(P.decode_death(payload)).pack()
        return self.pf.on_complete(P.decode_complete(payload)).pack()

    def _on_level(self, info: P.LevelInfo) -> None:
        if info.proto != P.VERSION:
            self.log(f"WARNING: mod protocol {info.proto} != bot protocol {P.VERSION}")
        self._dual_noted = False
        same = (self.info is not None and self.pf is not None and
                (self.info.level_id, self.info.kind, self.info.name, self.info.level_hash) ==
                (info.level_id, info.kind, info.name, info.level_hash))
        if same:
            self.log(f"level '{info.name}' re-entered - continuing")
            self.pf.reset_session()
            return
        if self.pf:
            self.pf.on_bye()
        self.info = info
        self.unsupported = info.platformer
        kind = "editor" if info.kind else "online/saved"
        self.log(f"level '{info.name}' (id {info.level_id}, {kind}, hash {info.level_hash & 0xFFFFFFFF:08x})")
        if info.platformer:
            self.log("platformer levels are NOT supported - the bot stays idle for this level")
            self.pf = None
            return
        store = PathStore(self.data_dir, info, self.log)
        self.pf = Pathfinder(self.cfg, info, store, self.log, fresh=self.fresh)


# ---------------------------------------------------------------------------------
def watch_f8(stop: threading.Event) -> None:
    """Global F8 hotkey on Windows (works while the game window has focus)."""
    try:
        import ctypes
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
    except Exception:  # noqa: BLE001
        return
    while not stop.is_set():
        if user32.GetAsyncKeyState(0x77) & 0x8000:
            stamp("F8 pressed - stopping and saving")
            stop.set()
            return
        time.sleep(0.05)


def serve(host: str, port: int, bot: Bot) -> None:
    while not bot.stop.is_set():
        try:
            sock = socket.create_connection((host, port), timeout=2.0)
        except OSError:
            stamp(f"waiting for the mod on {host}:{port} (is Geometry Dash running with GD AI Bridge?) ...")
            for _ in range(10):
                if bot.stop.is_set():
                    return
                time.sleep(0.2)
            continue
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        stamp("connected to the mod")
        try:
            while not bot.stop.is_set():
                ready, _, _ = select.select([sock], [], [], 0.25)
                if not ready:
                    continue
                mtype, payload = P.read_frame(sock)
                out = bot.handle(mtype, payload)
                if out is not None:
                    sock.sendall(out)
        except (ConnectionError, OSError, ValueError) as e:
            stamp(f"connection lost: {e}")
            if bot.pf:
                bot.pf.on_bye()
        finally:
            sock.close()
        time.sleep(0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description="GD AI Bridge auto-play bot")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=P.PORT)
    ap.add_argument("--ticks", type=int, default=4,
                    help="base decision granularity in physics ticks (240 TPS). 4 = 60 Hz. "
                         "Use 2 only if a level needs it; micro-adjustments are automatic.")
    ap.add_argument("--search-speed", type=float, default=10.0, help="game speed while searching")
    ap.add_argument("--play-speed", type=float, default=1.0, help="game speed when playing the found route")
    ap.add_argument("--replay-mult", type=float, default=3.0,
                    help="scripted prefix replays run this many times faster than exploration")
    ap.add_argument("--data", default="gd_paths", help="directory for per-level route files (JSON)")
    ap.add_argument("--no-checkpoints", action="store_true",
                    help="never use mod snapshots (restart + replay only; slower but always faithful)")
    ap.add_argument("--cp-budget", type=int, default=256, help="max live snapshots")
    ap.add_argument("--horizon", type=int, default=64, help="longest single hold/release segment (ticks)")
    ap.add_argument("--retries", type=int, default=2, help="replays of the same prefix before backtracking")
    ap.add_argument("--fresh", action="store_true", help="ignore saved routes / search trees")
    a = ap.parse_args()

    cfg = Config(ticks=a.ticks, search_speed=a.search_speed, play_speed=a.play_speed,
                 replay_mult=a.replay_mult, use_cp=not a.no_checkpoints, cp_budget=a.cp_budget,
                 horizon=a.horizon, max_retries=a.retries)
    bot = Bot(cfg, a.data, fresh=a.fresh)
    threading.Thread(target=watch_f8, args=(bot.stop,), daemon=True).start()
    stamp(f"GD AI bridge bot | ticks={cfg.ticks} search x{cfg.search_speed:g} play x{cfg.play_speed:g} "
          f"snapshots={'on' if cfg.use_cp else 'off'} | data: {a.data} | F8 = stop & save")
    try:
        serve(a.host, a.port, bot)
    except KeyboardInterrupt:
        stamp("Ctrl+C - saving")
    finally:
        bot.stop.set()
        if bot.pf:
            bot.pf.on_bye()
    stamp("bye")


if __name__ == "__main__":
    main()
