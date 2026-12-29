"""Software OSH4 + OLX1 ingress for the analytic 720p walk.

No sockets, FPGA, line-rate simulation or recorded images. The sender builds
one whole exposure in a reusable Win64 receive layout. Surviving packets get
real host timestamps immediately before their batch is consumed. In paced
mode walk.run also charges projection, packet construction, repair and audit
to the current slot. Only LIVE uses packets. History remains walk.History.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from struct import Struct
import sys
from time import perf_counter as clock
from zlib import crc32

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analytic_walk"))
from motion_rig import PROFILE, PERIOD, np, wire as w
from packed_camera import ProjectedPayload
from qualify import check
from walk import describe, require, room, run
from geometry_v11.v20 import live_repair as repair, wire_native as native


TOTAL = w.LIVE + repair.COLUMNS
BODY = w.HEAD.size + w.PAYLOAD
TAIL = Struct(">4I")
SEED = 811
# The fourth burst removes the terminal and the first 29 repair packets.
EDGES = ((0, 30), (885, 30), (1770, 30), (1799, 30))
SHORT = len(EDGES) + repair.COLUMNS


def losses(seed):
    """One burst per exposure. Independent of the projection noise stream."""
    yield from EDGES
    rng = Random(seed)
    widths = list(range(1, repair.COLUMNS + 1))
    while True:
        rng.shuffle(widths)
        for n in widths:
            yield rng.randrange(w.LIVE), n


class Sender:
    """Build even the packets that will be erased, including their CRCs."""

    def __init__(self):
        self.storage = bytearray(TOTAL * native.STRIDE)
        rows = np.frombuffer(self.storage, np.uint8).reshape(TOTAL, native.STRIDE)
        rows[:, :native.ABI.size] = np.frombuffer(native.ABI.pack(0., w.LENGTH, 1), np.uint8)
        self.packets = rows[:, native.ABI.size:native.ABI.size + w.LENGTH]
        self.times = np.ndarray((TOTAL,), "<f8", self.storage, strides=(native.STRIDE,))
        self.indices = np.arange(w.LIVE, dtype=">u2").view("u1").reshape(w.LIVE, 2)

    def originals(self, seq, packed, certificate):
        require(packed.dtype == w.PAIR and packed.shape == (w.HEIGHT, w.WIDTH//2)
                and packed.flags.c_contiguous, "packed_layout")
        prefix = (w.LIVE, w.WIDTH, w.HEIGHT, PROFILE.calib_id, PROFILE.cfg_epoch,
                  round(seq * PERIOD), PROFILE.session_id, 0, 865, 865)
        flags = int(PROFILE.swap) << 2
        head = w.HEAD.pack(b"OSH4", seq, 0, *prefix, flags, 6, 20, 1, 0, 0, 0, 0)
        data = self.packets[:w.LIVE]
        data[:, :w.HEAD.size] = np.frombuffer(head, np.uint8)
        data[:, 8:10] = self.indices
        w.HEAD.pack_into(data[-1], 0, b"OSH4", seq, w.LIVE-1, *prefix,
                         flags | 1, 6, 20, 1, *certificate, 550123)
        data[:, w.HEAD.size:BODY] = np.frombuffer(packed, np.uint8).reshape(w.LIVE, w.PAYLOAD)
        for packet in data:
            w.CRC.pack_into(packet, BODY, crc32(packet[:BODY]))
        return data[-1].tobytes()

    def trailer(self, packed, terminal):
        for row, packet in zip(self.packets[w.LIVE:], repair.redundancy(packed, terminal),
                               strict=True):
            row[:] = np.frombuffer(packet, np.uint8)

    def transmit(self, decoder, start, width):
        require(0 <= start < w.LIVE and 1 <= width <= repair.COLUMNS, "burst_range")
        stop = start + width
        self.packets[start:stop] = 0
        frames, sent, batch_s = [], 0, 0.
        for lo, hi in ((0, start), (stop, TOTAL)):
            while lo < hi:
                end = min(lo + native.BATCH, hi)
                # A native Buffer always spans 256 entries. For the final
                # short slice, skip its prefix via the real start_index ABI.
                base = min(lo, TOTAL - native.BATCH)
                buf = native.Buffer.from_buffer(self.storage, base * native.STRIDE)
                for k in range(lo, end):
                    self.times[k] = clock()
                t = clock()
                out = decoder.batch(buf, end-base, lo-base)
                batch_s += clock()-t
                frames.extend(out)
                sent += end-lo
                lo = end
        require(sent == TOTAL-width and len(frames) == 1, "native_delivery")
        return frames[0], batch_s


class Observed(repair.NativeDecoder):
    """Borrow the validated bytearray for audit until decode() returns.

    No source pixels or expected repair positions enter the receiver.
    Parsing, repair, CRCs, point counts, SIMD restore and batch are unchanged.
    """
    verified = None

    def _restore(self, full, invalid, excluded):
        planes = super()._restore(full, invalid, excluded)
        self.verified = self.data
        return planes


@dataclass(frozen=True)
class Sample:
    receipt: repair.Receipt
    start: int
    width: int
    fast: int
    original_s: float
    parity_s: float
    dispatch_s: float
    batch_s: float
    first_s: float
    complete_s: float
    returned_s: float
    audit_s: float


class Ledger:
    """Scalar evidence only. No retained cameras, buffers or frames."""

    def __init__(self):
        self.samples = []
        self.timings = []
        self.counts = {}

    def report(self, expected):
        entries = self.samples
        lost = sum(s.width for s in entries)
        fixed = sum(len(s.receipt.recovered) for s in entries)
        require(len(entries) == len(self.timings) == expected
                and self.counts.get("live") == self.counts.get("repaired_frames") == expected
                and self.counts.get("repaired_packets") == fixed
                and self.counts.get("fast_packets") == sum(s.fast for s in entries)
                and not self.counts.get("aborted"), "ledger_counts")
        require(all(a.returned_s <= b.first_s for a, b in zip(entries, entries[1:])),
                "overlapping_exposures")
        marks = [dict(start=s.start, width=s.width, **asdict(s.receipt)) for s in entries]
        ms = dict(projection=[a for a, _ in self.timings],
                  originals=[s.original_s for s in entries],
                  redundancy=[s.parity_s for s in entries],
                  dispatch_including_batch=[s.dispatch_s for s in entries],
                  native_batch=[s.batch_s for s in entries],
                  first_to_deciding_packet=[s.complete_s-s.first_s for s in entries],
                  deciding_packet_to_return=[s.returned_s-s.complete_s for s in entries],
                  audit=[s.audit_s for s in entries],
                  packet_path=[b for _, b in self.timings],
                  projection_and_packet_path=[a+b for a, b in self.timings])
        return dict(software_packets=True, socket=False, wire_pacing=False,
                    history_packets=False, exposures=expected, loss_seed=SEED,
                    original_per_frame=w.LIVE, parity_per_frame=repair.COLUMNS,
                    generated=TOTAL*expected, received=TOTAL*expected-lost,
                    lost_original=fixed, lost_parity=lost-fixed,
                    burst_histogram=dict(sorted(Counter(s.width for s in entries).items())),
                    decoder=self.counts, minimum_fast_packets=min(s.fast for s in entries),
                    exact_packed_bytes=expected*w.LIVE*w.PAYLOAD, exact_tail_bytes=expected*TAIL.size,
                    receipts_sha256=sha256(json.dumps(marks, separators=(",", ":"),
                                                     sort_keys=True).encode()).hexdigest(),
                    receipt_examples=marks[:len(EDGES)] + marks[-1:],
                    ms_p50_p95_max={k: describe([v*1000 for v in values]) for k, values in ms.items()})


class PacketCamera(ProjectedPayload):
    def __init__(self, seed, ledger):
        super().__init__(seed)
        receiver = Observed(PROFILE)
        receiver.lib = self.decoder.lib  # same SSSE3 restore; native osh4_span unchanged
        self.decoder = receiver
        self.sender = Sender()
        self.bursts = losses(SEED)
        self.ledger = ledger
        self.timings = ledger.timings

    def decode(self, seq, segment, certificate):
        tx, d = self.sender, self.decoder
        require(seq == len(self.ledger.samples)+1 and d.active is None
                and d.verified is None, "exposure_order")
        start, width = next(self.bursts)
        fast = d.counts["fast_packets"]
        t = clock()
        terminal = tx.originals(seq, self.packed, certificate)
        coded = clock()
        tx.trailer(self.packed, terminal)
        ready = clock()
        frame, batch_s = tx.transmit(d, start, width)
        returned = clock()
        packed, d.verified = d.verified, None
        require(packed == memoryview(self.packed).cast("B"), "packed_mismatch")
        proof = TAIL.pack(frame.crc, frame.invalid, frame.excluded, frame.commit_ticks)
        require(proof == terminal[w.HEAD.size-TAIL.size:w.HEAD.size]
                and proof == TAIL.pack(*certificate, 550123), "terminal_mismatch")
        holes = tuple(range(start, min(w.LIVE, start+width)))
        deciding = w.LIVE + max(k % repair.COLUMNS for k in holes)
        first = 0 if start else width
        require(d.last_delivery == repair.Receipt(seq, round(seq*PERIOD), certificate[0],
                                                   segment, holes)
                and frame.profile == PROFILE and not frame.full
                and (frame.dt, frame.line_l, frame.line_r) == (0, 865, 865)
                and d.active is None and d.data is None, "delivery_receipt")
        require(ready <= frame.first_s == tx.times[first] <= frame.complete_s ==
                tx.times[deciding] <= d.last_time == tx.times[-1] <= returned, "packet_clock")
        fast = d.counts["fast_packets"]-fast
        require(fast > 1700, "native_span_missing")
        self.ledger.samples.append(Sample(d.last_delivery, start, width, fast, coded-t,
                                          ready-coded, returned-ready, batch_s, frame.first_s,
                                          frame.complete_s, returned, clock()-returned))
        self.ledger.counts = dict(d.counts)
        return frame


def short():
    """A small, unpaced bench. Independent plane oracle outside capture timing."""
    room()
    ledger = Ledger()
    camera = PacketCamera(SEED, ledger)
    poses = [(a, 0) for a in camera.left.angles] + [(None, 0)]
    camera.templates(poses)
    room()
    oracle = []
    for i in range(SHORT):
        if (i+1) % 16 == 0:
            room()
        frame, _ = camera.capture(i+1, poses[i % len(poses)], False)
        t = clock()
        planes = w.unpack(camera.packed, False)
        for actual, expected in zip((frame.q, frame.conf, frame.trusted, frame.preview),
                                    planes[:4], strict=True):
            require(not actual.flags.writeable and actual.dtype == expected.dtype
                    and np.array_equal(actual, expected), "plane_mismatch")
        oracle.append(1000*(clock()-t))
        del frame, planes, actual, expected
    return dict(analytic_only=True, firmware=False, device=False, display=False, paced=False,
                history=False, independent_plane_checks=SHORT,
                oracle_outside_capture_ms=describe(oracle), packets=ledger.report(SHORT),
                peak_mib=room())


def paced():
    ledger = Ledger()
    result = run("turn", seed=SEED, overlap=True, hold=True, offload=True, staged=True,
                 packed=True, paced=True, rebin=True,
                 camera_factory=lambda seed: PacketCamera(seed, ledger))
    result["packets"] = ledger.report(576)
    result["history_service"] = "analytic_walk.History (simulated)"
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--paced", action="store_true", help="576 held-turn slots, seed 811")
    args = parser.parse_args()
    result = paced() if args.paced else short()
    print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
    if args.paced:
        print("CHECK", json.dumps(check("held", result), sort_keys=True))
