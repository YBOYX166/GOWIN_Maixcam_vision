"""In-RAM E99 discontinuities before assembly, without a socket or a station.

The pristine branch checks every synthetic frame before a complete datagram
is omitted. The experimental branch enters the native batch ABI at accept(),
including both real shared-memory planes and the receiver's message loop.
No camera, kernel scheduling, rendering or model FPS is measured here.
"""
import argparse
from collections import deque
import ctypes as ct
from hashlib import sha256
import json
import struct
import time
from types import SimpleNamespace
import zlib

from dev_roll import np, require
from exercise_chain import Fixture, Binding, rays, cloud_profile, TICK, PERIOD, mi, w
from geometry_v11.quality import cloud_input
from geometry_v11.v19 import compact, osr3_input, osr3_live, ready3
from test_xyz_slots import Local

MASK32 = (1 << 32) - 1
MASK64 = (1 << 64) - 1
PACKETS = {"OSR2": 1280, "OSR3": 1067}
SLOT = {"OSR2": 2160 / 125e6, "OSR3": 2592 / 125e6}


class Source:
    """One analytic scene, fresh per-eye samples and a nonidentity Q4 map."""
    def __init__(self, mode):
        scene = rays.Scene()
        wire = cloud_profile.CloudWire(calib_id=0x74657374, epoch=99,
                                       constants=cloud_profile.coefficients(scene.cam))
        self.geom = Binding(SimpleNamespace(wire=wire, cam=scene.cam))
        self.geom.wire = wire
        self.geom.capture_class = 42
        self.grid = rays.grid(left=16, right=-16)
        self.left = scene.render()
        self.mode = mode

    def records(self, step, seq, tick):
        # Seed synthetic counters before either branch sees the inputs. The
        # timestamp is in the terminal certificate, outside the raw CRC.
        block = Fixture.make(self, step+1, "place")
        block[:, 20:24].view(">u4")[:, 0] = seq
        struct.pack_into(">Q", block[-1], 16+32, tick)
        return block


class InMemory:
    """Drive the actual View.receive loop, including reset, ACK, end and close."""
    def __init__(self, events, link):
        self.events, self.link = events, link
        self.done = self.closed = False

    def recv(self):
        return next(self.events)

    def send(self, msg):
        require(not self.done and not self.closed, "notification after stop")
        if msg == "done":
            self.done = True
        else:
            self.link.send(msg)

    def close(self):
        self.closed = True


def identity(frame):
    return (frame["frame_id"], frame["certificate"]["tick"], frame["crc32"],
            frame["xyz_crc"], frame["xyz_count"], sha256(frame["raw"]).digest(),
            sha256(frame["xyz8"]).digest())


def verify_source(dec, block, step, seq, tick):
    """Scalar ingestion checks the pristine input, including the removed row."""
    n = dec.length
    require(block.shape == (dec.blocks, mi.STRIDE), "native input shape")
    for i, row in enumerate(block):
        _, size, peer = mi.HEADER.unpack_from(row)
        require(size == n and peer == 1 and struct.unpack_from(">IH", row, 20) == (seq, i),
                "unexpected packet identity")
        frame = dec.push(row[16:16+n].tobytes(), w.SOURCE, 2.+step*PERIOD+i*SLOT[dec.mode])
        require((frame is not None) == (i == len(block)-1), "invalid pristine exposure")
    require(frame["certificate"]["tick"] == tick and dec.counts == {"complete": step+1},
            "pristine discontinuity")
    return identity(frame)


def windows(trace):
    """Hardware tick distance within each new generation, never a model result."""
    result, segment = [], []
    for row in trace:
        if row["event"] == "reset":
            segment = []
            continue
        if row["event"] != "frame":
            continue
        if not segment:
            result.append(dict(view_gen=row["view_gen"], first=row["id"], received=0))
        current = result[-1]
        segment.append(row)
        current["received"] += 1
        n = len(segment)
        if n in (8, 10):
            key = "window8" if n == 8 else "ten_fresh"
            elapsed = (row["tick"]-segment[0]["tick"]) & MASK64
            require(elapsed == (n-1)*TICK and row["ring"] == 8, "cross-generation window")
            current[key] = dict(id=row["id"], tick_ms=round(elapsed*1000/w.CLOCK, 4),
                                offline_ms=round(row["at_ms"]-segment[0]["at_ms"], 4))
    return result


def run(mode, count, holes, *, batch=256, boundary="single", first_id=1, first_tick=TICK,
        expire=False, observe=None):
    """Run a fresh chain. holes maps zero-based exposure steps to missing ordinals.

    An empty tuple means that the whole exposure was withheld. "mixed" hands
    the last surviving row of an impaired frame and the next frame's first
    row to one actual native batch. "single" isolates the first surviving row.
    observe(event, view, geom, grid) is synchronous after each actual event.
    Its run time is deliberately excluded from packet-service measurements.
    """
    require(mode in PACKETS and type(count) is int and 1 <= count <= 500, "mode/count")
    require(type(batch) is int and 1 <= batch <= mi.BATCH and boundary in ("single", "mixed")
            and (boundary != "mixed" or batch >= 2), "native batch")
    require(type(first_id) is int and 0 <= first_id <= MASK32 and type(first_tick) is int
            and 0 <= first_tick <= MASK64 and type(expire) is bool, "clock")
    parts = PACKETS[mode]
    require(type(holes) is dict and all(type(i) is int and 0 <= i < count and
            isinstance(row, (tuple, list)) and len(row) < parts and len(set(row)) == len(row)
            and all(type(k) is int and 0 <= k < parts for k in row) for i,row in holes.items()),
            "invalid injections")
    require(not expire or bool(holes.get(count-1)), "no partial at stop")
    engine = Source(mode)
    geom, grid = engine.geom, engine.grid
    key = sha256(grid).hexdigest()
    if mode == "OSR3":
        rx = osr3_live.publisher(geom.wire, grid, key, "iocp")
        require(str(ready3.DLL) == rx.lib._name, "unexpected OSR3 library")
        pristine = osr3_input.Decoder(geom.wire, grid, key)
    else:
        rx = compact.publisher(geom.wire, grid, key, "iocp", mode)
        pristine = compact.Decoder(geom.wire, grid, key, mode)
    require(type(rx).accept is compact.Publisher.accept and rx.mode == "iocp"
            and rx.dec.mode == mode and rx.dec.blocks == parts, "reader changed")
    # Generate and validate outside the timed phase. Rendering or reference
    # unpacking on a loaded CPU can itself exceed the 145 ms packet timeout.
    # Compress only synthetic RAM buffers, then consume each buffer once.
    cached = deque()
    packed_bytes = 0
    for i in range(count):
        seq, tick = (first_id+i)&MASK32, (first_tick+i*TICK)&MASK64
        block = engine.records(i, seq, tick)
        original = verify_source(pristine, block, i, seq, tick)
        packed = zlib.compress(memoryview(block).cast("B"), 1)
        packed_bytes += len(packed)
        require(packed_bytes <= 28*1024**2, "synthetic cache budget exceeded")
        cached.append((packed, original))
        del packed, block
    verified = pristine.validated
    del pristine, engine
    memory = (ct.c_uint8 * cloud_input.LENGTH)()
    link = Local()
    view = cloud_input.View(geom, memory)
    rx.delivery = cloud_input.Delivery(memory, link)
    ticks, times, trace, callbacks, mixed = [], [], [], [], []
    view.on_frame = lambda f: callbacks.append(f["frame_id"])
    start = time.perf_counter()

    def flush(step, label, target):
        while link.data:
            msg = link.data.popleft()
            kind, generation, omitted = msg[:3]
            require(kind in ("frame", "reset") and omitted == 0, "unexpected relay message")
            calls = len(callbacks)
            view.frame_ready.clear()
            yield msg
            rx.delivery.poll()
            require(view.epoch == (generation, 0) and view.frame_ready.is_set(),
                    "relay notification did not wake or change generation")
            entry = dict(event=kind, trigger=step, at=label, source_gen=generation, view_gen=view.gen,
                         batch_number=len(ticks),
                         ring=len(view.ring), at_ms=round(1000*(time.perf_counter()-start), 4))
            if kind == "reset":
                require(not view.ring and view.previous is None and not view.times
                        and not view.hw and len(callbacks) == calls, "stale slot after reset")
            else:
                f = view.ring[-1]
                require(identity(f) == target and view.previous is msg[5] and
                        callbacks[calls:] == [target[0]] and msg[3] not in rx.delivery.pending,
                        "wrong relay data or unacknowledged frame")
                require(all(x["generation"] == f["generation"] for x in view.ring),
                        "mixed decoder generation")
                entry.update(id=target[0], tick=target[1], decoder_gen=f["generation"],
                             received_ms=round(1000*(f["seconds"]-start), 4))
            trace.append(entry)
            if observe is not None:
                observe(dict(entry), view, geom, grid)

    def events():
        carry = None
        due = time.perf_counter()
        for i in range(count):
            packed, original = cached.popleft()
            block = np.frombuffer(bytearray(zlib.decompress(packed)), "u1").reshape(parts, mi.STRIDE)
            del packed
            # Keep each original arrival offset before omission. A slow
            # producer cannot backdate the wall clock or compress a hole.
            delay = due-time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            previous = time.perf_counter()
            due = previous+PERIOD
            block[:, :8].view("<f8")[:, 0] = previous+np.arange(1-parts, 1)*SLOT[mode]
            if i in holes:
                if not holes[i]:
                    continue
                keep = np.ones(parts, dtype=bool)
                keep[list(holes[i])] = False
                block = block[keep]
            if carry is not None:
                block = np.concatenate((carry, block))
                carry = None
            if boundary == "mixed" and i in holes and i+1 < count and holes.get(i+1, (0,)):
                carry, block = block[-1:].copy(), block[:-1]
            begun = 0
            while begun < len(block):
                limit = 1 if not begun and boundary == "single" else batch
                group = block[begun:begun+limit]
                if group[0,20:24].tobytes() != group[-1,20:24].tobytes():
                    mixed.append(len(ticks)+1)
                t0 = time.perf_counter()
                rx.raw[:group.nbytes] = memoryview(group).cast("B")
                rx.accept(len(group))
                times.append((time.perf_counter()-t0)*1000)
                ticks.append(len(group))
                begun += len(group)
                label = "finish" if begun == len(block) else "open"
                yield from flush(i, label, original)
        require(carry is None, "unsubmitted record")
        if expire:
            require(rx.dec.current is not None, "last frame already retired")
            rx.ingest(None, None, rx.dec.t0+rx.dec.timeout+.0001)
            yield from flush(count-1, "timeout", None)
        require(not link.data and not link.ack and not rx.delivery.pending, "outstanding slot")
        yield ("end", dict(rx.dec.counts), rx.dec.validated, rx.high_water,
               dict(relay=rx.delivery.detail()), rx.failure, {})

    endpoint = InMemory(events(), link)
    try:
        view.receive(endpoint)
        require(not view.failure, view.failure or "receive failed")
        require(view.closed and not view.ring and endpoint.done and endpoint.closed
                and rx.dec.validated == view.shown == rx.delivery.total == count-len(holes)
                and view.slow == rx.delivery.relay_loss == 0, "delivery or shutdown error")
        require(callbacks == [(first_id+i)&MASK32 for i in range(count) if i not in holes],
                "lost or invented frame")
        omitted = sum(len(v) or parts for v in holes.values())
        require(sum(ticks) == count*parts-omitted, "datagram accounting")
        return dict(mode=mode, synthetic=True, hardware=False, socket=False, batch=batch,
                    model_measured=False, period_ticks=TICK, hz=w.CLOCK, first_id=first_id,
                    first_tick=first_tick, omissions=[[i, list(holes[i])] for i in sorted(holes)],
                    mixed_batches=mixed, expire=expire, grid_sha256=key,
                    boundary=boundary, input_frames=count, clean_control=verified,
                    omitted_packets=omitted, received_packets=sum(ticks), fast_packets=rx.fast_count,
                    counts=dict(rx.dec.counts), fragment_gaps=dict(rx.dec.gaps.totals),
                    pending_at_stop=rx.dec.current is not None, shutdown_gen=view.gen,
                    closed=view.closed, relay=rx.delivery.detail(), trace=trace, segments=windows(trace),
                    accept_ms=round(sum(times), 4), offline_ms=round((time.perf_counter()-start)*1000, 4))
    finally:
        endpoint.events.close()
        ct.memset(ct.addressof(memory), 0, cloud_input.LENGTH)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(PACKETS), required=True)
    parser.add_argument("--losses", type=int, choices=(1, 2, 3, 5), default=1)
    parser.add_argument("--ordinal", type=int, default=256)
    parser.add_argument("--boundary", choices=("single", "mixed"), default="single")
    args = parser.parse_args()
    result = run(args.mode, 12+args.losses, {2+k: (args.ordinal,) for k in range(args.losses)},
                 boundary=args.boundary)
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
