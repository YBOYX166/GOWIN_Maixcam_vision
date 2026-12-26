"""RS81 v1. Offline erasure experiment on closed, single-exposure OSR3 copies.

The original header, the terminal and every surviving packet are immutable.
This module has no listener, peer emulation, packet injector or station state.
The public observer returns digests and counts only after a full scalar replay.
"""
from dataclasses import dataclass
from hashlib import sha256
import struct
import zlib

import osr3_codec as osr


MAGIC = b"RS81"
STRIPES = 8
EPOCH = 99
HEAD = struct.Struct(">4sIIHhBBBBHHQII")
CRC = struct.Struct(">I")
SIZE = HEAD.size + osr.LENGTH + CRC.size
INTERIOR = range(1, osr.LAST)
MASK32 = (1 << 32)-1
MASK64 = (1 << 64)-1
if (HEAD.size, SIZE, osr.HEADER.size, osr.LENGTH, osr.COUNT, osr.VERSION) != (40, 1468, 32, 1424, 1067, 5):
    raise RuntimeError("unexpected RS81 or OSR3 wire layout")


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def stripe(index):
    _require(type(index) is int and index in INTERIOR, "unprotected_ordinal")
    return (index-1) % STRIPES


def opportunities(absent, *, parity_absent=()):
    """Per-exposure upper bounds on *ordinal* losses, no claim of recovery.

    Contiguous control: first 134, then seven runs of 133. Interleaving uses
    the same eight parity packets. This function never reads traces or data.
    """
    def positions(values, limit):
        found = set()
        for i in values:
            _require(type(i) is int and 0 <= i < limit and i not in found, "invalid_ordinal")
            found.add(i)
        return found
    holes = positions(absent, osr.COUNT)
    unavailable = positions(parity_absent, STRIPES)
    boundary = 0 in holes or osr.LAST in holes

    def possible(groups):
        return bool(holes) and len(groups) == len(holes) and not groups.intersection(unavailable)

    interleaved = not boundary and possible({stripe(i) for i in holes})
    contiguous = not boundary and possible({0 if i <= 134 else 1+(i-135)//133 for i in holes})
    return dict(missing=len(holes), boundary=boundary, one_per_frame=len(holes) == 1 and interleaved,
                one_per_stripe=interleaved, contiguous_control=contiguous)


def budget():
    """Protocol arithmetic only. No stalls, drain grants or scheduling relief."""
    rate, tx, period = 42, 125000000, 2592
    ordinary, parity = osr.LENGTH+54, SIZE+54  # GMII includes preamble and FCS.
    total = osr.COUNT+STRIPES
    slots = period*total/tx
    return dict(theoretical=True, nominal_hz=rate, side_udp_bytes=SIZE, ipv4_bytes=SIZE+28,
                xor_bytes=osr.LENGTH*STRIPES, data_pps=rate*osr.COUNT, extra_pps=rate*STRIPES,
                wire_bps=rate*8*((ordinary+12)*osr.COUNT+(parity+12)*STRIPES),
                slot_ceiling_hz=1/slots, mean_slack_ms=(1/rate-slots)*1000,
                extra_slots_us=STRIPES*period*1e6/tx,
                ideal_last_side_after_terminal_us=(STRIPES*period+parity-ordinary)*1e6/tx,
                max_packets_100us_1ms=[(tx//d+period-1)//period for d in (10000, 1000)])


def _profile(profile, seq):
    _require(type(profile) is osr.Profile and type(profile.cal) is int and
             type(seq) is int and 0 <= seq <= MASK32, "profile_or_sequence")


def _rolling(packets):
    checksum = 0
    for packet in packets:
        checksum = zlib.crc32(packet, checksum)
    return checksum


def _xor(packet):
    # The integer is an efficient bytewise XOR buffer. No symbol arithmetic.
    return int.from_bytes(packet, "little")


def _base(profile, seq, skew, tail):
    tick, = struct.unpack_from(">Q", tail, 32)
    raw_crc, = CRC.unpack_from(tail, 24)
    return (MAGIC, seq, profile.cal, EPOCH, skew, profile.flags,
            STRIPES, osr.VERSION, osr.COUNT, osr.LENGTH, tick, raw_crc)


def encode(source, profile, seq):
    """Model the TX tap after serialization. Consume one regular ordered stream.

    No measurement is validated or authorized by this function. The TX source
    must already have emitted the real terminal. No parity on an open prefix.
    """
    _profile(profile, seq)
    _require(type(source) in (list, tuple) and len(source) == osr.COUNT, "tx_incomplete")
    packets, skew, _ = osr.collect(source, profile, seq)
    _require(tuple(packets) == tuple(source), "tx_order")
    lanes = [0]*STRIPES
    for i in INTERIOR:
        lanes[stripe(i)] ^= _xor(packets[i])
    base = _base(profile, seq, skew, packets[-1])
    stream_crc = _rolling(packets)
    output = []
    for group, value in enumerate(lanes):
        header = HEAD.pack(*base[:6], group, *base[6:], stream_crc)
        body = header+value.to_bytes(osr.LENGTH, "little")
        output.append(body+CRC.pack(zlib.crc32(body)))
    return tuple(output)


def _data(received, profile, seq):
    # Bound memory and duplicate work even for an ill-formed iterable.
    packets = [None]*osr.COUNT
    duplicates = 0
    for slot, packet in enumerate(received):
        _require(slot < 2*osr.COUNT, "duplicate_limit")
        _require(type(packet) is bytes and len(packet) == osr.LENGTH, "packet_size")
        tag, fid, i, num, width, height, cal, epoch, skew, crc, flags, frac, step, ver = \
            osr.HEADER.unpack_from(packet)
        _require((tag, fid, num, width, height, cal, epoch, frac, step, ver) ==
                 (osr.MAGIC, seq, osr.COUNT, osr.W, osr.H, profile.cal, EPOCH, 6, 9, osr.VERSION)
                 and i < osr.COUNT and abs(skew) <= 1 and flags == (profile.flags | (i == osr.LAST))
                 and (i == osr.LAST or crc == 0), "packet_header")
        if packets[i] is not None:
            _require(packets[i] == packet, "packet_conflict")
            duplicates += 1
        packets[i] = packet
    _require(packets[0] is not None and packets[-1] is not None, "original_boundaries_required")
    tail = packets[-1]
    _require(not any(tail[96:128]) and not any(tail[992:]), "terminal_padding")
    return packets, duplicates


def _parities(sidebands, base):
    lanes = {}
    duplicates = 0
    checksum = None
    for slot, packet in enumerate(sidebands):
        _require(slot < 2*STRIPES, "side_duplicate_limit")
        _require(type(packet) is bytes and len(packet) == SIZE, "side_size")
        _require(CRC.unpack_from(packet, SIZE-4)[0] == zlib.crc32(packet[:-4]), "side_crc")
        fields = HEAD.unpack_from(packet)
        group, actual = fields[6], fields[-1]
        _require(group < STRIPES and fields[:6]+fields[7:-1] == base, "side_identity")
        _require(checksum is None or checksum == actual, "side_binding")
        checksum = actual
        if group in lanes:
            _require(lanes[group] == packet, "side_conflict")
            duplicates += 1
        lanes[group] = packet
    return lanes, checksum, duplicates


@dataclass(frozen=True)
class _Candidate:
    """Internal algebra only. An XOR solution is not an E99 observation."""
    data: tuple
    recovered: tuple
    duplicates: int
    side_count: int
    side_duplicates: int


def _solve(received, sidebands, profile, seq, *, per_stripe=False):
    _profile(profile, seq)
    _require(type(per_stripe) is bool, "policy")
    data, repeats = _data(received, profile, seq)
    missing = tuple(i for i in INTERIOR if data[i] is None)
    _require(missing, "already_complete")
    _require(len(missing) == 1 or per_stripe, "not_one_erasure")
    holes = {stripe(i):i for i in missing}
    _require(len(holes) == len(missing), "multiple_in_stripe")
    skew = osr.HEADER.unpack_from(data[0])[8]
    lanes, expected_crc, dup = _parities(sidebands, _base(profile, seq, skew, data[-1]))
    _require(holes.keys() <= lanes.keys(), "missing_parity")
    for group, payload in lanes.items():
        value = _xor(payload[HEAD.size:-4])
        for i in range(group+1, osr.LAST, STRIPES):
            if data[i] is not None:
                value ^= _xor(data[i])
        if group in holes:
            # The header is recovered too. Never fix up a guessed index or CRC.
            i = holes[group]
            data[i] = value.to_bytes(osr.LENGTH, "little")
            _require(osr.HEADER.unpack_from(data[i])[2] == i, "recovered_ordinal")
        else:
            _require(value == 0, "unexpected_syndrome")
    _require(_rolling(data) == expected_crc, "wire_crc")
    canonical, _, _ = osr.collect(data, profile, seq)
    _require(canonical == data, "ordinal_mismatch")
    return _Candidate(tuple(data), missing, repeats, len(lanes), dup)


@dataclass(frozen=True)
class Observation:
    """Digest-only audit. Cannot be handed to a receiver, tracker or FPS counter."""
    sequence: int
    tick: int
    policy: str
    recovered: tuple
    original_unique: int
    duplicates: int
    side_unique: int
    side_duplicates: int
    full_packet_sha256: str
    image_sha256: str
    xyz_sha256: str
    raw_crc32: int
    synthetic_only: bool = True


def _guard42(cert):
    # Keep this stdlib-only scalar witness at least as strict as the clock
    # part of studio.cadence.certify(..., 42), including the anchor itself.
    _require(all(1302 <= t <= 1310 for t in cert[2:4]), "camera_line_clock")
    _require(cert[5] <= 1350000 and (cert[11] & 0x6000) == 0x4000, "alert_or_locator")


def observe(received, sidebands, profile, plan, *, previous_original, previous_seq, per_stripe=False):
    """Use the previous *original* witness in the same uninterrupted source scope.

    Inputs are already closed, independent copies from one synthetic trial.
    No recovered frame may supply a previous witness for later recovery.
    """
    _profile(profile, previous_seq)
    _require(type(previous_original) in (list, tuple) and len(previous_original) == osr.COUNT,
             "source_anchor")
    seq = (previous_seq+1) & MASK32
    candidate = _solve(received, sidebands, profile, seq, per_stripe=per_stripe)
    # Derive the anchor only from an independent complete original. No supplied
    # clock, decoded result or mutable reader state can replace that witness.
    origin = osr.receive(tuple(previous_original), profile, previous_seq, plan)
    anchor = osr.CERT.unpack(origin.certificate)
    _guard42(anchor)
    previous_tick = anchor[0]
    # Original scalar code fully re-decodes the canonical symbols, Q4 grid,
    # seven-byte CRC, certificate reductions, nearest point, sectors and XYZ.
    frame = osr.receive(candidate.data, profile, seq, plan, previous_tick)
    cert = osr.CERT.unpack(frame.certificate)
    _guard42(cert)
    delta = (cert[0]-previous_tick) & MASK64
    _require(0 < delta <= 2430000, "capture_gap")
    _require(630450 < delta < 654750, "nonmonotonic_exposure")
    raw_crc = zlib.crc32(frame.raw)
    _require(raw_crc != zlib.crc32(origin.raw), "repeated_exposure")
    _require(all(frame.raw[eye::7] != origin.raw[eye::7] for eye in (0, 1)), "repeated_eye")
    digest = sha256()
    for packet in candidate.data:
        digest.update(packet)
    return Observation(seq, cert[0], "one_per_stripe" if per_stripe else "one_per_frame",
                       candidate.recovered, osr.COUNT-len(candidate.recovered), candidate.duplicates,
                       candidate.side_count, candidate.side_duplicates, digest.hexdigest(),
                       sha256(frame.raw).hexdigest(), sha256(frame.xyz).hexdigest(), raw_crc)


if __name__ == "__main__":
    import argparse
    import json

    cli = argparse.ArgumentParser(description="Synthetic capacity and erasure opportunities only")
    cli.add_argument("--missing", nargs="+", type=int, help="absent OSR3 ordinals, 0 to 1066")
    cli.add_argument("--side-missing", nargs="+", default=[], type=int, help="absent RS81 stripes, 0 to 7")
    options = cli.parse_args()
    if options.side_missing and not options.missing:
        cli.error("--side-missing requires --missing")
    report = dict(budget=budget())
    if options.missing:
        report["upper_bounds_only"] = opportunities(options.missing, parity_absent=options.side_missing)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
