"""Synthetic 720p source for three online reservations.

No transport, timing, receiver or session here. The caller owns ABI stamps
and consumes emit() before the next prepare(). DirectCamera is an independent
decoded control with the same pinhole optics and real identity-grid aperture.
"""
from collections import Counter, deque
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from queue import Queue, Empty
from struct import pack_into
from threading import Lock
from zlib import crc32

from mixed import (PERIODS, QUOTA, SLOTS, PROFILE, PERIOD, TOTAL, carrier,
                   codec, control, np, order, require, w, warp)
from packet_walk import SEED, losses
from motion_rig import Projector
from packed_camera import ProjectedPayload
from geometry_v11.v20.auto_pose.timeline import LAG, CLOSE, DRAIN


AGE = 550123
CONTRACT = "synthetic-pinhole-raw-q4-identity-aperture-v1"
_FLAGS = np.array([((i & 1) << 1) | ((i & 2) << 3) | ((i & 4) << 5)
                   for i in range(8)], dtype="u1")
_FLAGS.flags.writeable = False


@lru_cache(maxsize=1)
def identity():
    """Prove the cheap aperture rule once. Keep no expanded source maps."""
    grid = np.repeat(np.stack([warp.X*16, warp.Y*16], axis=-1)[:, :, None],
                     2, axis=2).astype("<i2").tobytes()
    digest = sha256(grid).hexdigest()
    maps = codec.Maps(grid, digest)
    x = np.arange(w.WIDTH-1, dtype="i2")
    y = np.arange(w.HEIGHT-1, dtype="i2")[:, None]
    probe = np.random.default_rng(8401).integers(1, 256, (w.HEIGHT, w.WIDTH), dtype="u1")
    expected = probe.copy()
    expected[-1] = expected[:, -1] = 0
    for eye, (integer, fraction) in enumerate(maps.tables):
        require(not fraction.any() and np.all(integer[:-1, :-1, 0] == x)
                and np.all(integer[:-1, :-1, 1] == y)
                and np.all(integer[-1] == -2) and np.all(integer[:, -1] == -2)
                and np.array_equal(maps.render(eye, probe), expected), "identity_aperture")
    return grid, digest, maps.grid_crc


class _Optics(ProjectedPayload):
    """Use the same pinhole projection and packed source without a decoder."""
    def __init__(self, seed):
        self.grid, self.grid_sha, self.grid_crc = identity()
        Projector.__init__(self, seed)
        self.seed = seed
        self._field = self._placement = None
        self._captures = 0

    def templates(self, poses):
        size = super().templates(poses)
        # Only the high nibble of the last pair belongs to x=1279.
        display = self.background["display"]
        display[-1] = 0
        display[:, -1] &= 15
        require(all(0 <= x < r <= w.WIDTH-2 and 0 <= y < b <= w.HEIGHT-1
                    for _, _, (x, y, r, b) in self.prepared.values()), "left_at_aperture")
        require(np.all(self.left.trusted == 0x82)
                and w.reliable(self.left.floor, self.left.trusted).all(), "fixture_floor")
        return size

    def _pixels(self, seq, pose, left, live=None):
        """Reuse one seven-byte array. Only moving crops change between stills.

        The wire path uses source words before any erasures. The direct control
        supplies its own immutable LIVE for its optional asynchronous worker.
        """
        if self._field is None or self._placement != pose:
            self.second = self.right.project(pose[0], other=pose[1])
            self._placement = pose
            if self._field is None:
                self._field = np.empty((w.HEIGHT, w.WIDTH), w.DTYPE)
            field = self._field
            field["disp_q"], field["conf"] = self.left.floor, self.left.trusted
            for name, raw in (("left", left), ("right", self.second[0])):
                field["raw_"+name] = raw
                field[name] = raw
                field[name][-1] = field[name][:, -1] = 0
        out = self._field
        x, y, r, b = self.prepared[pose][2]
        near, far = x & ~1, (r+1) & ~1
        area = np.s_[y:b, near:far]
        out["raw_left"][area] = out["left"][area] = left[area]
        if live is None:
            words = self.packed["words"][y:b, near//2:far//2].reshape(b-y, far-near)
            q = words & 0x1fff
            require(q.max() <= 6144, "source_disparity")
            q[q == 6144] = 65535
            out["disp_q"][area] = q
            out["conf"][area] = _FLAGS[words >> 13]
        else:
            out["disp_q"][area], out["conf"][area] = live.q[area], live.conf[area]
        right, _, _, (x, y, r, b) = self.second
        require(0 <= x < r < w.WIDTH and 0 <= y < b < w.HEIGHT, "right_at_aperture")
        area = np.s_[y:b, x:r]
        stream = np.random.default_rng(290008+seq)
        noise = stream.integers(-4, 5, (b-y, r-x), dtype="i2")
        eye = np.clip(right[area]+noise, 0, 255)
        out["raw_right"][area] = out["right"][area] = eye
        return out


class DirectCamera(_Optics):
    """Decoded control only. Host clock and history service belong to its driver."""
    def __init__(self, seed):
        super().__init__(seed)
        self._native = sha256()
        self.decoder = None

    def receiver(self):
        """Opt in to the existing OSH4 decoder for a complete LIVE payload."""
        from geometry_v11.v20 import wire_native
        self.decoder = wire_native.Decoder(PROFILE)
        return self

    @property
    def native_sha256(self):
        """Read after the single history worker drains all authorized exposures."""
        return self._native.hexdigest()

    def capture(self, seq, placement, history, *, worker=None, segment=0):
        check, invalid, excluded, left = self.payload(placement, history)
        if self.decoder is None:
            f = w.Frame(PROFILE, seq, round(seq*PERIOD), 0, 865, 865, check, invalid,
                        excluded, AGE, 0., 0., segment, *w.unpack(self.packed, False))
        else:
            f = self.decode(seq, segment, (check, invalid, excluded))
            require(f.crc == check and f.seq == seq and f.profile == PROFILE and not f.full
                    and (f.invalid,f.excluded,f.commit_ticks) == (invalid,excluded,AGE),
                    "native_mismatch")
        if not history:
            return f, None
        if worker is not None:
            return f, worker.submit(self._direct, f, placement, left)
        return f, self._direct(f, placement, left)

    def _direct(self, frame, pose, left):
        data = self._pixels(frame.seq, pose, left, frame).tobytes()
        self._native.update(sha256(data).digest())
        self._captures += 1
        if self._captures % SLOTS == 0:
            self._field = self.second = None
        q, c, trusted, preview, pixels = w.unpack(data, True)
        return replace(frame, crc=crc32(data), q=q, conf=c, trusted=trusted,
                       preview=preview, pixels=pixels)


@dataclass(frozen=True, eq=False)
class Carrier:
    seq: int
    rows: np.ndarray             # Borrowed OSH4 + OLX1 until next prepare
    control: bytes               # Send separately AFTER the final data row
    proof: tuple                 # LIVE CRC, invalid, excluded, commit_ticks
    holes: tuple                 # Omitted original LIVE ordinals
    still: tuple | None          # STILL CRC, invalid, excluded, commit_ticks, LIVE CRC
    wire: tuple                  # ~j denotes OHX1 opportunity j within this carrier
    drops: tuple                 # Positions in wire
    generation: int
    first: int
    replay: int                  # 0..82, or -1 outside service


@dataclass
class _Compact:
    seq: int
    proof: tuple
    data: np.ndarray
    parity: np.ndarray


def _compact(seq, pixels, proof):
    # This source emits 0x82 or 0x10. All five OHX1 confidence bits are
    # zero. This shortcut must never silently discard other input bits.
    require(not np.any(pixels["conf"] & (255 ^ w.CONF_LIVE)), "nonzero_confidence_residue")
    words = np.zeros((w.COUNT//8, 21), "u1")
    words[:, :16:2] = pixels["raw_left"].reshape(-1, 8)
    words[:, 1:16:2] = pixels["raw_right"].reshape(-1, 8)
    data = words.reshape(codec.STRIPES, codec.K, codec.BODY)
    return _Compact(seq, proof, data, np.bitwise_xor.reduce(data, axis=1))


def _reply(seq, generation, done):
    packet = bytearray(control(seq, done))
    pack_into(">I", packet, 36, generation if done else generation-1)
    w.CRC.pack_into(packet, 40, crc32(packet[:40]))
    return bytes(packet)


@lru_cache(maxsize=8)
def _indices(wire):
    live = tuple(i for i, v in enumerate(wire) if v >= 0)
    hist = tuple(i for i, v in enumerate(wire) if v < 0)
    require(tuple(wire[i] for i in live) == tuple(range(TOTAL))
            and tuple(~wire[i] for i in hist) == tuple(range(len(hist))), "carrier_order")
    return live, hist


def _loss(fault, replay, wire, draw):
    live, hist = _indices(wire)
    if fault == "double" and replay == 0:
        # Transmission positions 0 and 6 are data 0 and 1 of the same stripe.
        return hist[0], hist[6]
    if fault != "burst":
        return ()
    if replay == 0:
        # Replace, never add to, this exposure's normal LIVE-only burst.
        return tuple(range(hist[0], hist[0]+30))
    start, width = draw
    return live[start:start+width]


class TripleSource:
    """Single-owner encoder with a bounded cross-thread authorization inbox.

    authorize() may run on the observer. prepare(), emit() and check_live()
    execute in order on one prefetch worker. Only scalar proofs and hashes
    are retained for post-delivery verification.
    """
    def __init__(self, seed=SEED, *, fault="burst", sender=None):
        require(fault in ("clean", "burst", "double") and LAG == 4
                and SLOTS+PERIODS-1 == CLOSE, "scenario")
        self.optics = _Optics(seed)
        self.cam, self.left = self.optics.cam, self.optics.left
        self.grid, self.grid_sha, self.grid_crc = identity()
        if sender is None:
            from native_source import NativeSender
            sender = NativeSender()
        self.tx, self.fault, self.seed = sender, fault, seed
        self._losses = losses(seed)
        self._out = np.empty((TOTAL+QUOTA, w.LENGTH), "u1")
        self._guard, self._inbox = Lock(), Queue(maxsize=1)
        self._cursor = self._sent = self._checked = self._peak = 0
        self._current = self._request = None
        self._slots = deque()
        self._past = 0
        self.commands, self.events = [], []
        self.live_crc, self.native_crc, self.proofs = {}, {}, {}
        self._originals, self._inspected = {}, []
        self._live_digest, self._still_digest = sha256(), sha256()
        self._release_digest, self._source_digest = sha256(), sha256()
        self._schedule = sha256()
        self.counts = Counter()
        self._uses, self._retired = Counter(), {}

    def templates(self, poses):
        # Preserve first-occurrence order, including for one-shot iterators.
        # Only this encoder owns these crops. DirectCamera's asynchronous
        # history worker can still need one after its LIVE has been returned.
        uses = Counter(iter(poses))
        size = self.optics.templates(uses)
        self._uses = uses
        return size

    def _reuse_template(self, pose):
        # Some short probes supply a catalogue (e.g. [pose]) and repeat it.
        # Rebuild an exhausted entry once and keep it for such callers. This
        # clean projection consumes no sample noise or history reservation.
        mono, q, conf, bounds = self.left.project(pose[0], other=pose[1])
        require(conf is self.left.trusted and bounds == self._retired[pose],
                "changed_projection")
        x, y, r, b = bounds
        self.optics.prepared[pose] = mono[y:b, x:r].copy(), q[y:b, x:r].copy(), bounds
        del self._retired[pose]

    def authorize(self, generation, issued):
        with self._guard:
            require(type(generation) is int and type(issued) is int
                    and 1 <= issued <= self._sent <= self._cursor <= issued+LAG-2
                    and 1 <= generation == len(self.commands)+1 <= 3
                    and (not self.commands or issued >= self.commands[-1][1]+LAG+CLOSE+DRAIN)
                    and self._inbox.empty(), "late_duplicate_or_overlapping_request")
            self._inbox.put_nowait((generation, issued+LAG))
            self.commands.append((generation, issued))

    def _advance(self, seq):
        with self._guard:
            require(type(seq) is int and self._cursor+1 == seq
                    and self._sent == self._cursor, "unconsumed_or_reordered_carrier")
            self._cursor = seq
            try:
                request = self._inbox.get_nowait()
            except Empty:
                return
            require(self._request is None and not self._slots and seq < request[1],
                    "unclosed_or_late_arm")
            self._request = request
            self._past = 0

    def _capture(self, seq, pose, left, proof):
        pixels = self.optics._pixels(seq, pose, left)
        full = (crc32(pixels), *proof[1:], proof[0])
        digest = sha256(pixels).digest()
        self.native_crc[seq] = full[0]
        self.proofs[seq] = full
        self._originals[seq] = digest
        self._source_digest.update(digest)
        self._still_digest.update(full[0].to_bytes(4, "big"))
        require(len(self._slots) < SLOTS, "source_queue_overflow")
        self._slots.append(_compact(seq, pixels, full))
        self._peak = max(self._peak, len(self._slots))
        if len(self._slots) == SLOTS:
            self.optics._field = self.optics.second = None
        return full

    def prepare(self, seq, pose):
        self._advance(seq)
        generation, first = self._request or (0, 0)
        # Prefetch may observe a request at n+1, n+2 or n+3. No frame
        # before the fence carries any evidence of the pending generation.
        if seq < first-1:
            generation = first = 0
        offset = seq-first if generation else -2
        replay = offset-SLOTS if SLOTS <= offset <= CLOSE else -1
        grab = 0 <= offset < SLOTS
        if pose in self._retired:
            self._reuse_template(pose)
        check, invalid, excluded, left = self.optics.payload(pose, grab)
        proof = check, invalid, excluded, AGE
        still = self._capture(seq, pose, left, proof) if grab else None
        # _pixels reads the crop bounds during _capture. After that, only
        # the independent packed image and owned compact codewords are used.
        if self._uses[pose]:
            self._uses[pose] -= 1
            if not self._uses[pose]:
                self._retired[pose] = self.optics.prepared.pop(pose)[2]
        self.live_crc[seq] = check
        self._live_digest.update(check.to_bytes(4, "big"))
        terminal = self.tx.originals(seq, self.optics.packed, proof[:3])
        self.tx.trailer(self.optics.packed, terminal)
        wire = carrier(replay, 0)
        drops = _loss(self.fault, replay, wire, next(self._losses))
        holes = tuple(wire[i] for i in drops if 0 <= wire[i] < w.LIVE)
        reply = _reply(seq, generation, offset == CLOSE) if offset in (-1, CLOSE) else b""
        self._current = Carrier(seq, self.tx.packets, reply, proof, holes, still, wire,
                                drops, generation, first, replay)
        return self._current

    def _history(self, row, c, local):
        n, at = divmod(self._past, codec.TOTAL)
        require(self._past == c.replay*QUOTA+local and self._slots
                and self._slots[0].seq == c.first+n, "history_order")
        src = self._slots[0]
        index = order.ordinal(at)
        stripe, col = divmod(index, codec.N)
        parity, tail = col == codec.K, index >= codec.TOTAL-2
        flags = 2 | (int(PROFILE.swap) << 2) | (int(parity) << 3) | int(tail)
        data = memoryview(row)
        w.HEAD.pack_into(data, 0, b"OHX1", src.seq, index, codec.TOTAL, w.WIDTH, w.HEIGHT,
                         PROFILE.calib_id, PROFILE.cfg_epoch, round(src.seq*PERIOD),
                         PROFILE.session_id, 0, 865, 865, flags, 6, 21, 1,
                         *(src.proof[:4] if tail else (0,)*4))
        codec.EXTRA.pack_into(data, w.HEAD.size, self.grid_crc, c.generation, c.first,
                              n, SLOTS, 0, src.proof[4] if tail else 0)
        data[codec.PREFIX:-4] = src.parity[stripe] if parity else src.data[stripe, col]
        w.CRC.pack_into(data, w.LENGTH-4, crc32(data[:-4]))
        self._past += 1
        if at == codec.TOTAL-1:
            self._slots.popleft()

    def emit(self, c):
        """Return leased contiguous data rows. No ABI stamps or control here."""
        require(c is self._current and self._cursor == self._sent+1 == c.seq, "stale_carrier")
        wire, out = c.wire, self._out
        _, hist = _indices(wire)
        dropped = set(c.drops)
        source = dest = 0
        # Copy spans directly from the strided original packet store without
        # allocating an intermediate merged or advanced-indexed frame.
        for pos in sorted(dropped.union(hist)) + [len(wire)]:
            if source < pos:
                start = wire[source]
                end = dest + pos-source
                out[dest:end] = c.rows[start:start+pos-source]
                dest = end
            if pos < len(wire) and wire[pos] < 0:
                self._history(out[dest], c, ~wire[pos])
                dest += int(pos not in dropped)
            source = pos+1
        require(dest == len(wire)-len(c.drops), "packet_accounting")
        if c.replay == PERIODS-1:
            require(not self._slots and self._past == SLOTS*codec.TOTAL and c.control,
                    "incomplete_service")
            self._request = None
        lost_history = tuple(~wire[i] for i in c.drops if wire[i] < 0)
        lost_parity = tuple(wire[i]-w.LIVE for i in c.drops if wire[i] >= w.LIVE)
        self.counts.update(data_sent=dest, controls=int(bool(c.control)), ohx1=len(hist),
                           lost_history=len(lost_history), lost_original=len(c.holes),
                           lost_parity=len(lost_parity))
        event = dict(seq=c.seq, generation=c.generation, first=c.first, replay=c.replay,
                     live=c.proof, still=c.still, drops=c.drops, missing_live=c.holes,
                     missing_parity=lost_parity, missing_history=lost_history,
                     sent=dest, control=c.control[4] if c.control else None)
        self.events.append(event)
        self._schedule.update(repr(event).encode("ascii"))
        self._sent = c.seq
        return out[:dest]

    def check_live(self, seq, packed, receipt):
        """Post-delivery oracle only. Compare before the next prepare()."""
        c = self._current
        require(c is not None and c.seq == self._sent == seq and self._checked < seq
                and packed is not None and packed == memoryview(self.optics.packed).cast("B")
                and receipt is not None and
                (receipt.seq, receipt.tick, receipt.crc, receipt.segment, receipt.recovered)
                == (seq, round(seq*PERIOD), c.proof[0], 0, c.holes), "live_byte_or_proof")
        self._checked = seq
        self.counts["checked_live"] += 1
        return True

    def check_still(self, frame, *, profile=PROFILE):
        """Verify a disclosed image without retaining a receiver-owned array."""
        seq = frame.seq
        require(len(self._inspected) < len(self.proofs)
                and seq == tuple(self.proofs)[len(self._inspected)]
                and frame.full and frame.profile == profile and frame.segment == 0
                and (frame.tick, frame.dt, frame.line_l, frame.line_r)
                == (round(seq*PERIOD), 0, 865, 865)
                and (frame.crc, frame.invalid, frame.excluded, frame.commit_ticks)
                == self.proofs[seq][:4] and frame.pixels.dtype == w.DTYPE
                and frame.pixels.shape == (w.HEIGHT, w.WIDTH) and not frame.pixels.flags.writeable,
                "disclosed_history_proof")
        digest = sha256(frame.pixels).digest()
        require(digest == self._originals[seq], "disclosed_history_bytes")
        self._release_digest.update(digest)
        self._inspected.append(seq)
        return True

    def report(self):
        missing = []
        for event in self.events:
            for local in event["missing_history"]:
                slot, at = divmod(event["replay"]*QUOTA + local, codec.TOTAL)
                missing.append([event["generation"], event["first"]+slot, order.ordinal(at)])
        return dict(contract=CONTRACT, seed=self.seed, grid_sha=self.grid_sha,
                    grid_crc=self.grid_crc, fault=self.fault, commands=list(self.commands),
                    carriers=self._sent, counts=dict(self.counts), peak_slots=self._peak,
                    missing_ohx1=missing,
                    peak_codeword_bytes=self._peak*codec.TOTAL*codec.BODY,
                    queued_slots=len(self._slots), captures=len(self.proofs),
                    inspected=list(self._inspected), schedule_sha256=self._schedule.hexdigest(),
                    live_digest=self._live_digest.hexdigest(), history_digest=self._still_digest.hexdigest(),
                    native_sha256=self._source_digest.hexdigest(),
                    released_sha256=self._release_digest.hexdigest())
