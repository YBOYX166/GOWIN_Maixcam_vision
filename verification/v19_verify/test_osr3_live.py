"""Synthetic OSR3 frames across the real Win64 spawn and XYZ slot boundary.

Substitute only the socket pump in a child process. Never bind a port, read
a stored pair, or change the selected station. The real C++ unpacker, E99
validation, IPC, acknowledgement, stale checks and teardown all stay active.
"""
import ctypes as ct
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

from dev_roll import require, np
import test_osr3_input as source
from geometry_v11.v19 import osr3_live as relay

ring = relay.cloud_input


def fixture():
    geom, grid = source.ref.fixture()
    geom.cam = dict(fx=620., fy=620., baseline_mm=30., cx=315., cy=251., d_cx=0.)
    geom.capture_class = 42
    return geom, grid


def offline_worker(link, memory, stop, spec, grid, reader):
    """Runs in a fresh process, so relay._collect here is unpatched."""
    def forbid(*a, **kw):
        raise AssertionError("unexpected network operation")

    def inject(rx, stopping, binder, bound):
        require(binder is forbid, "socket pump still active")
        g = SimpleNamespace(wire=spec)
        packets, _, _, _ = source.sample(g, grid, 23, 900000)
        follow, _, _, _ = source.sample(g, grid, 24, 1542513)
        bound()
        source.ref.submit(rx, packets, time.perf_counter()-.04, step=137)
        source.ref.submit(rx, follow, time.perf_counter()-.04, step=123)
        if not stopping.wait(12.):
            raise TimeoutError("parent did not release reader")
        return 0

    with patch.object(relay.original, "bound_socket", forbid), patch.object(relay.original, "pump", inject):
        relay._collect(link, memory, stop, spec, grid, reader)


def check_spawn():
    geom, grid = fixture()
    refs = [source.sample(geom, grid, *args)[1:3] for args in ((23, 900000), (24, 1542513))]
    rows = []
    ready = threading.Event()
    def admit(f):
        rows.append((f["frame_id"], f["raw"], f["xyz8"]))
        if len(rows) >= 2:
            ready.set()
    with patch.object(relay, "_collect", offline_worker):
        with relay.live(geom, grid, reader="iocp", transport="OSR3", on_frame=admit) as rx:
            require(ready.wait(10.), "OSR3 relay missing or late frames: "+str(rx.failure))
            require(rows == [(23+i, *r) for i, r in enumerate(refs)], "cross-slot content")
    details = rx.details()
    require(rx.closed and not rx.failure and rx.dec.validated == rx.shown == 2 and not rx.ring,
            "spawn teardown: "+str(rx.failure))
    require(details["relay"]["omitted"] == 0 and details["readers"] == relay.versions("iocp", "OSR3")
            and details["format"] == "OSR3", "queue receipt")
    require(not np.ctypeslib.as_array(rx.memory).any(), "stale data in recycled shared memory")


def check_local():
    geom, grid = fixture()
    for mode, conf in (("OSR3", SimpleNamespace(wire=None)), ("OSR4", geom), ("",geom)):
        try:
            with relay.live(conf, grid, transport=mode):
                raise AssertionError("invalid mode or wire accepted")
        except ValueError:
            pass
    packets, raw, xyz, _ = source.sample(geom, grid, 10, 900000)
    for hit in ("clean","tag","xyz","image","late"):
        rx = source.new(geom, grid)
        delivery = rx.delivery
        view = ring.View(geom, delivery.memory)
        published = []
        view.on_frame = lambda f: published.append(f["frame_id"])
        source.ref.submit(rx, packets, time.perf_counter()-(1. if hit=="late" else .04), step=128)
        msg = delivery.link.data.popleft()
        ptr = ring.address(delivery.memory, msg[3])
        if hit=="tag":
            ct.c_uint8.from_address(ptr).value ^= 2
        elif hit=="xyz":
            ct.c_uint8.from_address(ptr+ring.TAG.size+200).value ^= 1
        elif hit=="image":
            ct.c_uint8.from_address(ct.addressof(delivery.memory)+msg[3]*relay.original.SIZE+33).value ^= 4
        try:
            view.ingest_frame(msg, delivery.link)
        except ValueError:
            require(hit in ("tag","xyz","image") and not view.ring and not published, "unexpected corruption")
        else:
            if hit=="late":
                require(view.slow == 1 and not published and not view.ring, "late frame shown")
            else:
                require(hit=="clean" and published==[10] and view.ring[-1]["raw"]==raw
                        and view.ring[-1]["xyz8"]==xyz, "corruption passed or source mismatch")


if __name__ == "__main__":
    check_local()
    check_spawn()
    print("PASS OSR3 IPC, two consecutive frames, cleared slots, rejected mode/epoch, tag, XYZ, pixels, expiry")
