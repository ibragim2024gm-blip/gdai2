"""
Fake Geode mod: serves the mock game over the real TCP protocol (port 47635 by default).

Use it to try the whole pipeline without Geometry Dash:

    terminal 1:  python tools/mock_mod.py ship
    terminal 2:  python gd_bot.py --data /tmp/gd_paths

Also used by tests/test_e2e.py.
"""
from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import protocol as P  # noqa: E402
from sim import LEVELS, MockMod, SimLevel  # noqa: E402


class TcpBot:
    """Looks like a Pathfinder to MockMod, but every call goes over the wire."""

    def __init__(self, conn: socket.socket, info: P.LevelInfo) -> None:
        self.conn = conn
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.sendall(P.encode_level(info))

    def _rt(self, data: bytes) -> P.Reply:
        self.conn.sendall(data)
        mtype, payload = P.read_frame(self.conn)
        assert mtype == P.MSG_REPLY, mtype
        return P.decode_reply(payload)

    def on_state(self, st: P.State) -> P.Reply:
        return self._rt(P.encode_state(st))

    def on_death(self, d: P.Death) -> P.Reply:
        return self._rt(P.encode_death(d))

    def on_complete(self, c: P.Complete) -> P.Reply:
        return self._rt(P.encode_complete(c))

    def bye(self) -> None:
        self.conn.sendall(P.encode_bye())


def level_hash(lv: SimLevel, salt: int = 0) -> int:
    return (hash((lv.name, len(lv.objs), salt)) & 0xFFFFFFFFFFFFFFFF) or 1


def serve_once(level: SimLevel, srv: socket.socket, snapshots: bool = True, corrupt: float = 0.0,
               hash_salt: int = 0, max_ticks: int = 6_000_000, max_seconds: float = 120.0,
               out: Optional[dict] = None) -> dict:
    conn, _ = srv.accept()
    with conn:
        info = P.LevelInfo(level_id=424242, level_hash=level_hash(level, hash_salt), name=level.name,
                           length=level.end_x)
        bot = TcpBot(conn, info)
        mod = MockMod(level, bot, snapshots=snapshots, max_ticks=max_ticks, max_seconds=max_seconds)
        mod.corrupt = corrupt
        res = mod.run()
        try:
            bot.bye()
        except OSError:
            pass
    if out is not None:
        out.update(res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("level", choices=sorted(LEVELS), nargs="?", default="ship")
    ap.add_argument("--port", type=int, default=P.PORT)
    ap.add_argument("--no-snapshots", action="store_true")
    a = ap.parse_args()
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", a.port))
    srv.listen(1)
    print(f"mock mod listening on 127.0.0.1:{a.port} (level '{a.level}'); start gd_bot.py now")
    res = serve_once(LEVELS[a.level](), srv, snapshots=not a.no_snapshots)
    print("finished:", res)


if __name__ == "__main__":
    main()
