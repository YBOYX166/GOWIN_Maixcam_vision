"""Synthetic mixed OSH4/OLX1 + OHX1 through the real ExpressDuplex batch path.

This checks bytes, ordering and control gates. No sockets, board, speed claim
or application-level measurement. The short probe intentionally seals early
after one complete history image. --full exercises all eight and native Join.

V20_BURST documents zero credit at a LIVE frame boundary, with two bankable.
The default initial=2 is an additional precharged stress case. No credit for
an OLX1 packet. The first replay carrier holds off OHX1 for 26 originals to
exercise a full bank at phase eight.
"""
from argparse import ArgumentParser
from collections import Counter, deque
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import sys
from time import perf_counter
from zlib import crc32

import history_order as order
from packet_walk import Observed, PERIOD, PROFILE, TOTAL, Sender, native, np, require, room, w
from geometry_v11.v20.calibration import warp
from geometry_v11.v20.compact import codec
from geometry_v11.v20.express.duplex import ExpressDuplex

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compact"))
from reference import live, codewords


FIRST, SLOTS, QUOTA = 2, 8, 192
REPLAY = FIRST + SLOTS
HISTORY = SLOTS * codec.TOTAL
PERIODS = (HISTORY+QUOTA-1)//QUOTA
CASES = ("mixed", "same_history", "same_live", "live_crc", "long", "header", "poison")


@lru_cache(maxsize=12)
def schedule(quota, initial, hold=0):
    """Indices >= 0 are LIVE then OLX1. ~i denotes local OHX1 ordinal i."""
    require(0 <= quota <= QUOTA and 0 <= initial <= 2 and 0 <= hold <= w.LIVE, "quota")
    credit, sent, result = initial, 0, []
    for i in range(w.LIVE+1):
        while i >= hold and credit and sent < quota:
            result.append(~sent)
            sent += 1
            credit -= 1
        if i < w.LIVE:
            result.append(i)
            if (i+1) % 9 == 0:
                credit = min(2, credit+1)
    require(sent == quota, "unearned_history")
    result.extend(range(w.LIVE, TOTAL))
    return tuple(result)


def carrier(k, initial):
    quota = min(QUOTA, HISTORY-k*QUOTA) if 0 <= k < PERIODS else 0
    return schedule(quota, initial, 26 if k == 0 else 0)


def sweep(initial=2):
    """All 30-wire-datagram windows, including both quota transitions."""
    window = deque()
    active = set()
    windows = count = peak = 0
    for k in range(-1, PERIODS+1):
        for index in carrier(k, initial):
            if index >= 0:
                key = ("live", k, index % 30)
            else:
                n, pos = divmod(k*QUOTA + (~index), codec.TOTAL)
                key = ("history", n, order.ordinal(pos)//codec.N)
            if len(window) == 30:
                old = window.popleft()
                active.remove(old)
                count -= old[0] == "history"
            require(key not in active, "twice_hit_repair_group")
            window.append(key)
            active.add(key)
            count += key[0] == "history"
            peak = max(peak, count)
            windows += len(window) == 30
    require(peak == order.mixed_bound(30)["wire_window_ohx1_max"]
            and windows == (PERIODS+2)*TOTAL+HISTORY-29, "coverage")
    return dict(initial=initial, windows=windows, maximum_ohx1=peak)


def damage(case, k, wire):
    """Return positions in the merged wire order. Flip means CRC left bad."""
    if k < 0:
        return (), (), ()
    if case == "mixed":
        if k == 2:
            return range(len(wire)-11, len(wire)), (), ()
        if k == 3:
            return range(19), (), ()
        if k == 4:
            return (wire.index(23), wire.index(106)), (), ()
        if k == 5:
            return (), (wire.index(~2), wire.index(~21)), ()
        # k=10 erases history position 1979 and crosses to the next image.
        # k=20 erases position 1973 (actual terminal data) of image two.
        starts = {0: ~0, 1: 1785, 7: 218, 8: 1799, 10: ~59, 20: ~113}
        if k in starts:
            at = wire.index(starts[k])
            require(at+30 <= len(wire), "window_end")
            return range(at, at+30), (), ()
    elif k == 0:
        if case == "same_history":
            return (), (wire.index(~0), wire.index(~6)), ()
        if case == "same_live":
            return (wire.index(23), wire.index(53)), (), ()
        if case == "live_crc":
            return (), (wire.index(23), wire.index(106)), ()
        if case == "long":
            at = wire.index(1770)
            return range(at, at+31), (), ()
        if case in ("header", "poison"):
            return (), (), (wire.index(~0),)
    return (), (), ()


def control(seq, done):
    """Synthetic OHA4 status or history receipt for the diagnostic peer."""
    body = pack(">4sBBBBIIIIHHBBBBII", b"OHA4", 0 if done else 3, 0, 2,
                0x77 if done else 0x3e, PROFILE.session_id, PROFILE.cfg_epoch,
                PROFILE.calib_id, 0xc0000201, ExpressDuplex.diagnostic[1], 0, 0,
                8 if done else 0, 8 if done else 0, 0, seq, int(done))
    return body + w.CRC.pack(crc32(body))


def prepare_history(pool, count):
    """Narrow a verified unused loopback reservation before any packet.

    Keep the original preflight (including the non-writable map backing for
    several turns). Copy only unused bookkeeping; do not copy image planes
    or allow an active stream to enter this adapter.
    """
    from copy import deepcopy
    from geometry_v11.v20.requested.reserve import preflight
    from geometry_v11.v20.live_repair.history import RollingHistory

    preflight(pool, count)
    for i, slot in enumerate(tuple(pool)):
        shared = {id(a): a for pair in slot.maps.tables for a in pair}
        # All metadata comes directly from History.synthetic via the checked
        # reserve. The fresh receiver has no worker, proof or packet.
        target = RollingHistory.__new__(RollingHistory)
        vars(target).update(deepcopy(vars(slot), shared))
        pool[i] = target
        slot.close()


def duplex():
    grid = np.repeat(np.stack([warp.X*16, warp.Y*16], axis=-1)[:, :, None],
                     2, axis=2).astype("<i2").tobytes()
    d = ExpressDuplex(PROFILE, grid, sha256(grid).hexdigest(), visits=1)
    prepare_history(d.reserve, 1)
    # Stock ExpressDuplex has no OLX1 support. Opt in on this instance only,
    # retaining the same native span, SIMD restore, timeouts and stable split.
    receiver = Observed(PROFILE, timeout=d.live.timeout)
    receiver.lib = d.live.lib
    d.live = receiver
    return d, crc32(grid)


class Images:
    """Regenerate one 12-row band from its ID. Retain no history images."""
    def __init__(self, grid):
        self.grid = grid
        self.tx = Sender()
        self.packed = np.empty((w.HEIGHT, w.WIDTH//2), w.PAIR)
        self.noise = np.random.default_rng(571).integers(0, 256, (2, 12, w.WIDTH), dtype="u1")
        self.proofs = {}

    def band(self, seq, stripe):
        a = np.empty((12, w.WIDTH), w.DTYPE)
        for eye, name in enumerate(("left", "right")):
            a["raw_"+name] = self.noise[eye] ^ ((seq*19+stripe*11+eye) & 255)
            a[name] = a["raw_"+name]
            # Identity grid still rejects the outermost 2x2 footprint.
            a[name][:, -1] = 0
            if stripe == codec.STRIPES-1:
                a[name][-1] = 0
        a["disp_q"] = 1500 + seq*61 + stripe
        a["conf"] = (a["raw_right"] & 0x6d) | 0x82
        a["disp_q"][0, 0] = 65535
        a["conf"][0, 1] = 0x10
        return a

    def prepare(self, seq):
        if FIRST <= seq < REPLAY:
            full = 0
            for i in range(codec.STRIPES):
                part = self.band(seq, i)
                full = crc32(part, full)
                memoryview(self.packed[12*i:12*(i+1)]).cast("B")[:] = live(part)
            proof = crc32(self.packed), 60, 120
            self.proofs[seq] = (full, 60, 120, 550123, proof[0])
        else:
            # Independent filler carriers have no STILL or model role.
            self.packed["words"].fill(0xa000 | (1100+seq))
            self.packed["display"].fill(seq & 255)
            proof = crc32(self.packed), 0, 0
        end = self.tx.originals(seq, self.packed, proof)
        self.tx.trailer(self.packed, end)
        return (*proof, 550123)

    def packets(self, seq):
        proof = self.proofs[seq]
        for stripe in range(codec.STRIPES):
            data = codewords(self.band(seq, stripe))[0]
            for col in range(codec.N):
                i = stripe*codec.N + col
                tail, parity = i >= codec.TOTAL-2, col == codec.K
                flags = 2 | int(tail) | (int(parity) << 3)
                head = w.HEAD.pack(b"OHX1", seq, i, codec.TOTAL, w.WIDTH, w.HEIGHT,
                                   PROFILE.calib_id, PROFILE.cfg_epoch, round(seq*PERIOD),
                                   PROFILE.session_id, 0, 865, 865, flags, 6, 21, 1,
                                   *(proof[:4] if tail else (0,)*4))
                extra = codec.EXTRA.pack(self.grid, 1, FIRST, seq-FIRST, SLOTS, 0,
                                         proof[-1] if tail else 0)
                word = np.bitwise_xor.reduce(data, axis=0) if parity else data[col]
                body = head + extra + word.tobytes()
                yield body + w.CRC.pack(crc32(body))

    def history(self):
        for seq in range(FIRST, REPLAY):
            yield from order.transmit(self.packets(seq))

    def check_slot(self, slot, seq):
        require(slot.job is not None and not slot.left and slot.tail == self.proofs[seq],
                "history_not_restored")
        words = np.frombuffer(slot.data, "u1").reshape(codec.STRIPES, codec.N, codec.BODY)
        for stripe, row in enumerate(words):
            expected = codewords(self.band(seq, stripe))[0]
            require(np.array_equal(row[:-1], expected) and
                    np.array_equal(row[-1], np.bitwise_xor.reduce(expected, axis=0)),
                    "restored_codeword")

    def check_pixels(self, frame, seq):
        require(frame.full and frame.seq == seq and not frame.pixels.flags.writeable
                and (frame.crc, frame.invalid, frame.excluded, frame.commit_ticks)
                == self.proofs[seq][:4], "still_proof")
        for i in range(codec.STRIPES):
            require(frame.pixels[12*i:12*(i+1)].tobytes() == self.band(seq, i).tobytes(),
                    "restored_pixel")


class Probe:
    """One simulated visit. Never accumulate a batch of sender images."""
    def __init__(self, initial, case):
        require(initial in (0, 2) and case in CASES, "scenario")
        self.initial, self.case = initial, case
        self.d, grid = duplex()
        self.images = Images(grid)
        self.history = self.images.history()
        self.buf = native.Buffer()
        self.raw = memoryview(self.buf).cast("B")
        self.lost = Counter()
        self.data_holes = Counter()
        self.sent_ohx = self.slots = self.outputs = self.live = 0
        self.sealing = False

    def _flush(self, n):
        for frame in self.d.batch(self.buf, n):
            if frame.full:
                require(self.sealing and not self.d.failure and self.d.staged["verified"] == 1
                        and self.d.records[0]["join"] == dict(live=8, matched=8, complete=1),
                        "premature_still")
                self.images.check_pixels(frame, FIRST+self.outputs)
                self.outputs += 1
            elif not self.d.failure:
                require(self.d.live.verified == memoryview(self.images.packed).cast("B"),
                        "live_bytes")
                self.d.live.verified = None
                require(frame.seq == self.seq and frame.profile == PROFILE and frame.segment == 0
                        and (frame.crc, frame.invalid, frame.excluded, frame.commit_ticks) == self.proof
                        and self.d.live.last_delivery.recovered == tuple(self.holes), "live_proof")
                self.live += 1

    def command(self, done):
        self.sealing = done
        data = control(self.seq, done)
        native.ABI.pack_into(self.raw, 0, perf_counter(), len(data), 1)
        self.raw[native.ABI.size:native.ABI.size+len(data)] = data
        self._flush(1)

    def send(self, seq):
        self.seq, self.proof, self.holes = seq, self.images.prepare(seq), []
        k = seq - REPLAY
        wire = carrier(k, self.initial)
        erased, flipped, edited = damage(self.case, k, wire)
        before, n = self.live, 0
        for pos, index in enumerate(wire):
            if index < 0:
                packet = next(self.history)
                slot, at = divmod(self.sent_ohx, codec.TOTAL)
                original = order.ordinal(at)
                require(self.sent_ohx == k*QUOTA+(~index)
                        and w.HEAD.unpack_from(packet)[1:3] == (FIRST+slot, original), "history_order")
                self.sent_ohx += 1
                if pos in erased or pos in flipped:
                    self.lost["history_crc" if pos in flipped else "history"] += 1
                    self.data_holes[slot] += int(original % codec.N != codec.K)
            else:
                packet = self.images.tx.packets[index]
                if pos in erased:
                    if index < w.LIVE:
                        self.holes.append(index)
                    self.lost["original" if index < w.LIVE else "parity"] += 1
                if pos in flipped:
                    self.lost["live_crc"] += 1
            if pos in erased:
                continue
            offset = n*native.STRIDE
            start = offset + native.ABI.size
            row = self.raw[start:start+w.LENGTH]
            row[:] = packet
            if pos in flipped:
                row[-1] ^= 1
            elif pos in edited:
                if self.case == "header":
                    row[8:10] = codec.TOTAL.to_bytes(2, "big")
                else:
                    row[codec.PREFIX] ^= 1
                w.CRC.pack_into(row, w.LENGTH-4, crc32(row[:-4]))
            native.ABI.pack_into(self.raw, offset, perf_counter(), w.LENGTH, 1)
            n += 1
            if n == native.BATCH:
                self._flush(n)
                n = 0
                if self.d.failure:
                    return
        if n:
            self._flush(n)
        if self.d.failure:
            return
        missed = k == 0 and self.case in ("same_live", "live_crc", "long")
        require(self.live-before == int(not missed), "unexpected_live_delivery")
        if not self.sealing and self.sent_ohx >= (self.slots+1)*codec.TOTAL:
            slot = self.d.history.pending[self.slots]
            if self.case == "same_history":
                require(slot.left == 1 and slot.job is None, "unrecoverable_history_admitted")
            else:
                self.images.check_slot(slot, FIRST+self.slots)
                require(self.d.history.bound[self.slots] is None, "live_buffer_retained")
                self.slots += 1

    def drive(self, full):
        self.send(FIRST-1)
        self.command(False)
        d = self.d
        require(not d.failure and d.staged["begun"] == 1, "arm_failed")
        h = d.history
        inspected = 0
        for seq in range(FIRST, REPLAY+PERIODS+80):
            if seq % 8 == 0:
                room()
            self.send(seq)
            if d.failure or self.outputs == SLOTS:
                break
            if self.sealing:
                continue
            require(not self.outputs and not d.still.counts["still"], "early_publication")
            if full:
                if self.sent_ohx < HISTORY:
                    continue
                require(next(self.history, None) is None and self.slots == SLOTS, "unfinished_source")
            elif self.sent_ohx < codec.TOTAL:
                continue
            elif self.case == "mixed":
                # Inspect the private result only. The incomplete batch must
                # still be rejected and may not publish a single STILL.
                job = h.pending[0].job
                require(seq < REPLAY+20 and job is not None, "late_private_restore")
                if not job.done():
                    continue
                self.images.check_pixels(job.result()[0], FIRST)
                inspected = 1
            self.command(True)
            if d.failure or not full:
                break
        expected = {"same_live": "discontinuous_live", "long": "discontinuous_live",
                    "live_crc": "discontinuous_live", "header": "header",
                    "poison": "inconsistent_parity", "same_history": "incomplete"}.get(
                        self.case, None if full else "incomplete")
        require(d.failure == expected and self.outputs == (SLOTS if expected is None else 0),
                ("wrong_commit", self.case, d.failure, self.outputs))
        require(d.still.counts["still"] == self.outputs and d.staged["verified"] == int(full),
                "unexpected_release")
        if self.case == "mixed":
            require(d.mixed > 0 and not d.live.counts["aborted"]
                    and d.live.counts["repaired_packets"] == self.lost["original"]
                    and h.stats["erasure"] == self.lost["history_crc"] == 2
                    and h.stats["recovered"] == sum(self.data_holes[i] for i in range(self.slots))
                    and d.staged["ohx_datagrams"] == self.sent_ohx-self.lost["history"],
                    "loss_accounting")
        if full:
            require(h.phase == "completed" and d.staged["sealed"] == 1
                    and len(d.ends) == 8 and not d._release and self.sent_ohx == HISTORY,
                    "full_join")
            receipt, = d.records
            require((receipt["generation"], receipt["fence"], receipt["first"], receipt["last"])
                    == (1, FIRST-1, FIRST, REPLAY-1)
                    and receipt["crc"] == [self.images.proofs[i][0] for i in range(FIRST, REPLAY)]
                    and receipt["arm_s"] <= receipt["first_packet_s"] <= receipt["wire_end_s"]
                    <= receipt["seal_s"] <= receipt["decoded_s"] <= d.ends[0][-1]
                    and d.ends[-1][-1] == receipt["released_s"]
                    and all(b[-1]-a[-1] >= .005 for a, b in zip(d.ends, d.ends[1:])),
                    "release_receipt")
        else:
            require(h.phase == "rejected" and not d.ends and not d._release, "failed_open")
        return dict(software_only=True, device=False, socket=False, initial=self.initial,
                    history_first=FIRST, case=self.case, error=d.failure, live=self.live,
                    mixed_batches=d.mixed, losses=dict(self.lost), history_sent=self.sent_ohx,
                    decoder=dict(d.live.counts), history_fec=dict(h.stats), exact_slots=self.slots,
                    private_images_checked=inspected, released_images_checked=self.outputs,
                    join=d.records[0].get("join"), peak_mib=room())


def run(case="mixed", *, initial=2, full=False):
    require(not full or case == "mixed", "full_positive_only")
    room()
    p = Probe(initial, case)
    try:
        room()
        return p.drive(full)
    finally:
        p.d.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="8 complete images and real native Join")
    parser.add_argument("--initial", type=int, choices=(0, 2), default=2)
    parser.add_argument("--case", choices=CASES, default="mixed")
    args = parser.parse_args()
    print(json.dumps(dict(coverage=sweep(args.initial), result=run(**vars(args))), allow_nan=False))
