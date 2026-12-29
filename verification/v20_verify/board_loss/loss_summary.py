"""Header-only OSR3/E99 loss diagnostics. No hardware or image dependencies."""
from collections import Counter
import struct


HEAD = struct.Struct(">4sIHHHHIHhIBBBB")
SIZE, COUNT, MASK = 1424, 1067, 0xffffffff
MAX_SPAN = 8192  # More than 120 s at 42 Hz. Never iterate an arbitrary uint32 gap.


class Frame:
    __slots__ = ("bits", "skew", "terminal_crc")

    def __init__(self, skew):
        self.bits = 0
        self.skew = skew
        self.terminal_crc = None


class Headers:
    """Only the first 32 bytes are read. Keep ordinal occupancy and header identity."""

    def __init__(self, calibration, flags):
        if (type(calibration) is not int or not 0 < calibration <= MASK
                or type(flags) is not int or flags not in (14, 30)):
            raise ValueError("bad E99 identity")
        self.calibration, self.flags = calibration, flags
        self.frames, self.conflicts = {}, set()
        self.first = self.last = self.previous = None
        self.counts = Counter()

    def push(self, data, size, source_ok):
        if not source_ok:
            self.counts["foreign_source"] += 1
            return
        if size < HEAD.size or len(data) < HEAD.size:
            self.counts["unidentified_short"] += 1
            return
        tag, fid, i, n, w, h, cal, ep, skew, crc, flags, frac, step, ver = HEAD.unpack_from(data)
        tail = i == COUNT - 1
        if (size != SIZE or i >= COUNT or abs(skew) > 1 or (not tail and crc)
                or flags != (self.flags | tail)
                or (tag, n, w, h, cal, ep, frac, step, ver) !=
                   (b"OSR3", COUNT, 640, 480, self.calibration, 99, 6, 9, 5)):
            self.counts["invalid_header"] += 1
            self.conflicts.add(fid)
        else:
            frame = self.frames.get(fid)
            if frame is None:
                self.frames[fid] = frame = Frame(skew)
            if frame.skew != skew or (tail and frame.terminal_crc not in (None, crc)):
                self.conflicts.add(fid)
                self.counts["header_conflict"] += 1
            else:
                if self.first is None:
                    self.first = self.last = fid
                elif fid != self.previous:
                    if ((fid - self.previous) & MASK) > MASK // 2:
                        self.counts["backward_id_transitions"] += 1
                    # A late datagram cannot retreat the upper boundary.
                    offset = (fid - self.first) & MASK
                    if MAX_SPAN <= offset <= (MASK + 1) - MAX_SPAN:
                        raise ValueError("ambiguous UDP window")
                    if offset < MAX_SPAN and offset > ((self.last - self.first) & MASK):
                        self.last = fid
                self.previous = fid
                if tail:
                    frame.terminal_crc = crc
                bit = 1 << i
                if frame.bits & bit:
                    self.counts["duplicate_header"] += 1
                else:
                    if i < frame.bits.bit_length():
                        self.counts["reordered_ordinal"] += 1
                    frame.bits |= bit
                    self.counts["unique_header"] += 1
        if len(self.frames) > MAX_SPAN or len(self.conflicts) > MAX_SPAN:
            raise ValueError("excess distinct frame IDs")


def _serial_index(rows, pairs=False):
    """Unlike UDP, each individual COM9 stream must be strictly increasing."""
    index, previous = {}, None
    errors = Counter()
    for row in rows:
        if pairs:
            if (len(row) != 7 or any(type(x) is not int for x in row)
                    or not -(1 << 31) <= row[1] < 1 << 31 or not -32768 <= row[2] < 32768
                    or not 0 <= row[3] <= 65535 or not 0 <= row[4] <= MASK
                    or any(not 0 <= x <= 255 for x in row[5:])):
                raise ValueError("invalid A539 row")
            fid = row[0]
        else:
            fid = row
        if type(fid) is not int or not 0 <= fid <= MASK:
            raise ValueError("invalid UART ID")
        if fid in index:
            errors["duplicate" if index[fid] == row else "conflict"] += 1
        elif previous is not None and ((fid - previous) & MASK) > MASK // 2:
            errors["reversed"] += 1
        index[fid] = row
        previous = fid
    return index, dict(errors)


def _healthy(row):
    # Same physical ranges as status_osc9_v9.unpack, plus link and pipeline ready.
    _, dt, lines, _, _, led, init = row
    return (not init and led & 0x88 == 0x88 and led & 0x60 != 0x60
            and led & 7 in (0, 1, 2, 4, 6) and abs(dt) <= 450000 and lines * dt >= 0
            and (abs(dt) + 32767) // 65535 <= abs(lines) <= min(1, (abs(dt) + 8) // 16))


def _shape(frame, gaps, affected):
    if frame is None:
        gaps["absent_frame_slots"] += COUNT
        return "missing_frame"
    bits = frame.bits
    end, unique = bits.bit_length(), bits.bit_count()
    if unique == COUNT:
        return "complete"
    leading = (bits & -bits).bit_length() - 1
    for name, count in (("leading", leading), ("internal", end - unique - leading),
                        ("trailing", COUNT - end)):
        if count:
            gaps[name] += count
            affected[name] += 1
    if end == unique:
        return "pure_prefix"
    return "holes_with_tail" if end == COUNT else "holes_without_tail"


def cut_columns(lengths):
    """Possible common first suppressed x if each prefix ends mid-raster.

    A complete but uncommitted last block can also be suppressed. Include
    row-end x=0 for that possibility rather than implying an exact cause.
    """
    if not lengths:
        return []
    allowed = set(range(640))
    for n in lengths:
        if type(n) is not int or not 1 <= n < COUNT:
            raise ValueError("not a prefix")
        start = n * 288
        stop = min(start + 288, 640*480 + 1)
        allowed.intersection_update(i % 640 for i in range(start, stop))
    ranges = []
    for x in sorted(allowed):
        if not ranges or x != ranges[-1][1] + 1:
            ranges.append([x, x])
        else:
            ranges[-1][1] = x
    return ranges


def summarize(udp, pairs, c1, d1, uart_counts=None):
    """Compare i to i+1 only. No extrapolation outside the open UDP interval."""
    a, ae = _serial_index(pairs, pairs=True)
    c, ce = _serial_index(c1)
    d, de = _serial_index(d1)
    serial_errors = {k: v for k, v in (("a539", ae), ("c1", ce), ("d1", de)) if v}
    # Without byte-level timestamps the affected UART interval cannot be isolated.
    uart_faults = sum(v for k, v in (uart_counts or {}).items() if k not in ("snapshots", "unscored"))
    span = 0 if udp.first is None else (udp.last - udp.first) & MASK
    if span >= MAX_SPAN:
        raise ValueError("ambiguous UDP window")
    interior = max(0, span - 1)
    out = dict(diagnostic_only=True, qualified=False, frames=interior, udp=dict(udp.counts),
               excluded_udp_ids=sum(not 0 < ((i - udp.first) & MASK) < span for i in udp.frames),
               serial_errors=serial_errors, uart_faults=uart_faults,
               scope="interior" if interior else "insufficient_window")
    shapes, outcomes, reasons, gaps, edges = (Counter() for _ in range(5))
    lengths, cuts, affected, witness_counts = (Counter() for _ in range(4))
    by_shape = {}
    both = [((i - udp.first) & MASK) for i in c.keys() & d.keys()] if interior else []
    anchors = [k for k in both if k <= span]
    lo, hi = min(anchors, default=0), max(anchors, default=0)
    for k in range(1, span):
        fid = (udp.first + k) & MASK
        frame = udp.frames.get(fid)
        shape = "conflict" if fid in udp.conflicts else _shape(frame, gaps, affected)
        shapes[shape] += 1
        if shape == "pure_prefix":
            lengths[frame.bits.bit_length()] += 1
        here, following = a.get(fid), a.get((fid + 1) & MASK)
        witnesses = int(fid in c) + int(fid in d)
        witness_counts[("none", "one", "both")[witnesses]] += 1
        if here and following:
            lost = (following[4] - here[4]) & MASK
            stale = (following[3] - here[3]) & 65535
            edges["lost_flat" if lost == 0 else "lost_one" if lost == 1 else "lost_jump"] += 1
            edges["stale_changed"] += int(stale != 0)
        else:
            edges["missing_pair"] += 1

        reason = None
        if shape == "conflict" or udp.counts["unidentified_short"]:
            reason = "udp_identity"
        elif serial_errors or uart_faults:
            reason = "uart_integrity"
        elif not here or not following:
            reason = "missing_pair"
        elif not _healthy(here) or not _healthy(following):
            reason = "pair_health"
        elif frame and here[2] != frame.skew:
            reason = "skew_mismatch"
        elif lost > 1 or stale:
            reason = "counter_ambiguity"
        elif witnesses == 1:
            reason = "one_witness"
        elif witnesses == 2 and lost == 0:
            outcome = "complete" if shape == "complete" else "host_path_suspect"
        elif witnesses == 0 and lost == 1 and shape == "pure_prefix" and lo < k < hi:
            outcome = "board_abort_pattern"
            cuts[frame.bits.bit_length()] += 1
        else:
            reason = "insufficient_or_contradictory"
        if reason:
            outcome = "unassigned"
            reasons[reason] += 1
        outcomes[outcome] += 1
        by_shape.setdefault(shape, Counter())[outcome] += 1
    return dict(out, shapes=dict(shapes), outcomes=dict(outcomes), unassigned_reasons=dict(reasons),
                outcomes_by_shape={key: dict(value) for key, value in by_shape.items()},
                missing_slots=dict(gaps), partial_frames_by_gap=dict(affected),
                witnesses=dict(witness_counts), a539_edges=dict(edges),
                prefix_lengths=dict(lengths), board_prefix_lengths=dict(cuts),
                possible_common_cut_x=cut_columns(cuts))
