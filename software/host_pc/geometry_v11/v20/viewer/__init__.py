"""Full-resolution, latest-only, loopback display. No board controls.

The stream is one-way, with diagnostic acknowledgements only. No capture,
camera setup, socket rebinding or change of measurement state. Synthetic and
physical inputs use distinct paths. Never transports dimensions alone as
evidence of a current observation.
"""

from __future__ import annotations
from collections import Counter, deque
import asyncio
from dataclasses import dataclass
import json
import math
from pathlib import Path
import secrets
import struct
from threading import Thread, Lock, Event
from time import perf_counter

import numpy as np
from aiohttp import web, WSMsgType

from ...panels import need
from .. import wire
from ..cadence.evidence import LiveView

W, H = 1280, 720
AGE = 0.120
HEAD = struct.Struct("<4sIIIQQdIII")
HOST = "127.0.0.1"


@dataclass(frozen=True)
class _Image:
    seq: int
    tick: int
    complete: float
    q: np.ndarray
    mask: np.ndarray
    gray: np.ndarray
    supported: bool
    group: bool
    replay: bool
    calibrating: bool = False


def encode(f, bank, gray=False):
    """Visually lossless Turbo + trust bit. This transport is display-only.

    Q6 stays in the receiver for all computations. Color index 0 is legal
    for tiny positive disparities and cannot double as the untrusted signal.
    """
    import cv2

    need(
        all(
            type(a) is np.ndarray
            and a.dtype == t
            and a.shape == (H, W)
            and a.flags.c_contiguous
            and not a.flags.writeable
            for a, t in ((f.q, np.uint16), (f.mask, np.bool_), (f.gray, np.uint8))
        ),
        "immutable_HD_required",
    )
    need(not f.group or f.supported, "stale_model")
    flags = (
        int(f.supported)
        | int(f.group) << 1
        | int(f.replay) << 2
        | int(gray) << 3
        | int(f.calibrating) << 4
    )
    count = W * H
    code = 1 if gray else 9
    n = HEAD.size + count + (0 if gray else count // 8)
    need(len(bank) >= n, "short_texture")
    dst = np.frombuffer(bank, np.uint8, count=count, offset=HEAD.size).reshape(H, W)
    if gray:
        dst[:] = f.gray
    else:
        cv2.convertScaleAbs(f.q, dst=dst, alpha=255.0 / 6144.0)
        np.frombuffer(bank, np.uint8, count=count // 8, offset=HEAD.size + count)[:] = np.packbits(
            f.mask, bitorder="little"
        )
    HEAD.pack_into(bank, 0, b"OP20", W, H, f.seq, f.tick, 0, f.complete, flags, code, count)
    return memoryview(bank)[:n]


def _levels():
    import cv2

    raw = np.arange(256, dtype=np.uint8)[:, None]
    rgba = np.full((256, 4), 255, np.uint8)
    rgba[:, :3] = cv2.applyColorMap(raw, cv2.COLORMAP_TURBO)[:, 0, ::-1]
    return rgba.tobytes()


def palette():
    """RGBA uses the same Turbo levels as the native BGRX surface."""
    import cv2

    gray = cv2.convertScaleAbs(np.arange(6144, dtype=np.uint16)[:, None], alpha=255.0 / 6144.0)
    out = np.zeros((6144, 4), "u1")
    out[:, 3] = 255
    out[1:, :3] = cv2.applyColorMap(gray[1:], cv2.COLORMAP_TURBO)[:, 0, ::-1]
    return out.tobytes()


class Latest:
    """One slot shared between the validated producer and the local display."""

    def __init__(self, synthetic=False, *, audit=False):
        need(type(synthetic) is bool and type(audit) is bool, "origin")
        self._synthetic = synthetic
        self.connected = Event()
        self._ready = Event()
        self._lock = Lock()
        self._thread = None
        self._latest = None
        self._error = None
        self._binding = None
        self._ticks = None
        self._client = None
        self._root = "/" + secrets.token_urlsafe(20)
        self.events = Counter()
        self.records = deque(maxlen=4096 if audit else 30)
        self._palette = _levels()
        self._gray = False

    def _put(self, v, profile):
        need(
            v.replay == self._synthetic
            and 0 <= v.seq <= wire.MASK32
            and 0 <= v.tick <= wire.MASK64
            and math.isfinite(v.complete),
            "origin_changed",
        )
        if self._binding is None:
            self._binding = profile
        need(self._binding == profile, "profile_changed")
        if self._ticks is not None:
            need(wire.forward(self._ticks, v.tick, wire.MASK64) > 0, "replayed_exposure")
        self._ticks = v.tick
        self.events["published"] += 1
        if not self.connected.is_set():
            self.events["no_viewer"] += 1
            return
        with self._lock:
            if self._latest is not None:
                self.events["overwritten"] += 1
            self._latest = v
        self._loop.call_soon_threadsafe(self._event.set)

    def live(self, v):
        """Consume a *new* immutable LiveStream.latest() on the same receiver."""
        need(
            type(v) is LiveView
            and v.source in ("live", "preview")
            and v.profile.peer[0] != HOST
            and v.calibrated == (v.source == "live")
            and (v.calibrated or not v.confirmed),
            "source_required",
        )
        self._put(
            _Image(
                v.seq,
                v.tick,
                v.complete_s,
                v.q6,
                v.trusted,
                v.gray4x17,
                v.confirmed,
                False,
                False,
                not v.calibrated,
            ),
            v.profile,
        )

    def simulation(self, f, supported=False, selected=False):
        need(
            type(f) is wire.Frame
            and not f.full
            and f.profile.peer[0] == HOST
            and type(supported) is bool
            and type(selected) is bool,
            "loopback_only",
        )
        self._put(
            _Image(f.seq, f.tick, f.complete_s, f.q, f.trusted, f.preview, supported, selected, True),
            f.profile,
        )

    def _dispatch(self, req):
        if req.host != self._addr or req.remote != HOST or req.query_string:
            raise web.HTTPNotFound()

    async def _page(self, req):
        self._dispatch(req)
        page = Path(__file__).with_name("scan.html").read_text("utf-8")
        return web.Response(
            text=page,
            content_type="text/html",
            headers={
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
                "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src ws://"
                + self._addr,
            },
        )

    async def _transmit(self, ws, pending):
        banks = [bytearray(HEAD.size + W * H * 9 // 8) for _ in range(2)]
        while not ws.closed:
            await self._event.wait()
            self._event.clear()
            # Up to two simultaneous presentation opportunities, no long queue.
            if len(pending) >= 2:
                continue
            with self._lock:
                v, self._latest = self._latest, None
            if v is None:
                continue
            begin = perf_counter()
            if not 0.0 <= begin - v.complete <= AGE:
                self.events["expired"] += 1
                continue
            # TCP send completion alone is not permission to overwrite a buffer.
            bank = next(i for i in range(2) if all(old[4] != i for old in pending.values()))
            packet = encode(v, banks[bank], self._gray)
            now = perf_counter()
            if now - v.complete > AGE:
                self.events["expired"] += 1
                continue
            pending[v.seq] = (v.tick, v.complete, begin, now, bank)
            await ws.send_bytes(packet)
            self.events["sent"] += 1

    async def _serve(self, req):
        self._dispatch(req)
        if req.headers.get("Origin") != "http://" + self._addr or self._client is not None:
            raise web.HTTPForbidden()
        ws = web.WebSocketResponse(compress=False, max_msg_size=512, heartbeat=6)
        self._client = ws
        pending = {}
        t = None
        try:
            await ws.prepare(req)
            await ws.send_json(dict(synthetic=self._synthetic, age_ms=AGE * 1000.0))
            await ws.send_bytes(self._palette)
            async for msg in ws:
                now = perf_counter()
                if msg.type != WSMsgType.TEXT:
                    break
                v = json.loads(msg.data)
                if v == ["sync"]:
                    await ws.send_json([now])
                elif v == ["ready"] and t is None:
                    self._gray = False
                    t = asyncio.create_task(self._transmit(ws, pending))
                    t.add_done_callback(
                        lambda task: asyncio.create_task(ws.close()) if not ws.closed else None
                    )
                    self.connected.set()
                elif v in (["gray"], ["color"]):
                    self._gray = v == ["gray"]
                elif (
                    isinstance(v, list)
                    and len(v) == 5
                    and type(v[0]) is int
                    and v[0] in pending
                    and v[1] in ("late", "draw", "lost", "hidden")
                    and all(type(x) in (int, float) and math.isfinite(x) for x in v[2:])
                ):
                    k, status, arrived, called, drawn = v
                    tick, complete, opened, sent, _ = pending.pop(k)
                    self.events[status] += 1
                    self.records.append(
                        dict(
                            seq=k,
                            tick=tick,
                            status=status,
                            complete=complete,
                            opened=opened,
                            sent=sent,
                            ack=now,
                            browser_read=arrived,
                            browser_call=called,
                            browser_done=drawn,
                        )
                    )
                    if self._latest is not None:
                        self._event.set()
                else:
                    break
        except (ConnectionResetError, json.JSONDecodeError, asyncio.CancelledError):
            pass
        finally:
            self.connected.clear()
            with self._lock:
                self._latest = None
            if t is not None:
                t.cancel()
                (got,) = await asyncio.gather(t, return_exceptions=True)
                if isinstance(got, Exception) and not isinstance(got, ConnectionError):
                    self._error = got
            self._client = None
            if ws.prepared:
                await ws.close()
        return ws

    async def _run(self):
        self._loop = asyncio.get_running_loop()
        self._event = asyncio.Event()
        self._stop = asyncio.Event()
        app = web.Application(client_max_size=1024)
        app.router.add_get(self._root + "/", self._page)
        app.router.add_get(self._root + "/screen", self._serve)
        runner = web.AppRunner(app, access_log=None, shutdown_timeout=1.0)
        await runner.setup()
        try:
            server = web.TCPSite(runner, HOST, 0)
            await server.start()
            self._addr = HOST + ":" + str(runner.addresses[0][1])
            self.url = "http://" + self._addr + self._root + "/"
            self._ready.set()
            await self._stop.wait()
            if self._client is not None:
                await self._client.close()
        finally:
            await runner.cleanup()

    def _main(self):
        try:
            # Isolated local loop. Selector has no proactor shutdown race
            # when the viewer closes a connection during a large transfer.
            with asyncio.Runner(loop_factory=asyncio.SelectorEventLoop) as runner:
                runner.run(self._run())
        except BaseException as exc:
            self._error = exc
        finally:
            self._ready.set()

    def __enter__(self):
        if self._thread is not None:
            raise RuntimeError("single_session")
        self._thread = Thread(target=self._main, daemon=True)
        self._thread.start()
        if not self._ready.wait(8):
            raise TimeoutError("local_display")
        if self._error is not None:
            raise self._error
        return self

    def __exit__(self, typ, val, trace):
        if self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(5)
        if self._thread.is_alive():
            raise RuntimeError("display_shutdown")
        if typ is None and self._error is not None:
            raise self._error
