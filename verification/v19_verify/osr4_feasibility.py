"""Offline OSR4 feasibility check, not a selectable wire format.

Run with python -B verification/v19_verify/osr4_feasibility.py. No device,
recording, generated build, network, subprocess, or third-party dependency.
Reuse only the scalar OSR3 reference for unchanged Q4/XYZ/certificate rules.
--rates checks arithmetic only. --rate-trace additionally reads four existing
synthetic event logs, never packet data, and does not execute the codec sweep.
"""
from array import array
from bisect import bisect_right
from hashlib import sha256
from pathlib import Path
import struct
import zlib

import osr3_codec as old


W, H, N = 640, 480, 640 * 480
LAST, COUNT, PIXELS, TAIL = 984, 985, 312, 192
BODY, END, LENGTH = 136, 952, 1462
MISSING, POISON = 0xFFFF, 0x3FFFF
WORD = (1 << 34) - 1
P = old.Profile(77, True, (65536, 320 * 65536, 240 * 65536, 256000000), 1000000)
SEQ = 0xFFFFFFFF
HEADER = struct.Struct(">4sIHHHHIHhIBBBB")
SAMPLE = struct.Struct("<HHHB")
COMPACT = struct.Struct("<HHB")
ROOT = Path(__file__).resolve().parents[2]
AUDITED = {
    "hardware/fpga_core/sgm_5path_wta_fused.v":
        "fb268bc1524c1cec59f6aefc8d069bc08a695a38c3c12e742caf557bf5a14d25",
    "hardware/fpga_core/zncc11_refine_v6.v":
        "e1a8de6c32c044502b4a23bd172204780c0800e3dc50349853165924e22be4e8",
    "hardware/fpga_sys/rect_join_v6.v":
        "36a3ca117eda385fdaffd765d9ce93bba089b7dbc9c622df8f42980ae86ae7e2",
    "hardware/pds_board_vga64/contest_v11/axial_support_v11.v":
        "be44db652527202be915d71c94de7954808ee0fd17836982ab840e1269dff477",
    "verification/v19_verify/osr3_codec.py":
        "761de3327edb7ff51ac89a642e16268e21f2a784a91aae78b1fd223af5de0257",
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def audit_sources():
    for name, digest in AUDITED.items():
        data = (ROOT / name).read_text(encoding="utf-8-sig").encode("utf-8")
        check(sha256(data).hexdigest() == digest, "re-audit source " + name)


def encode(q, c):
    """Fail closed. The poison token also requires cancellation at the owner."""
    if not (0 <= q < 6144 or q == MISSING) or not 0 <= c < 256:
        return POISON
    flags, z = (c >> 2) & 3, c >> 6
    raw = bool(c & 2)
    if raw != (flags == 3) or bool(c & 16) != (q != MISSING and not raw):
        return POISON
    if q == MISSING:
        return POISON if c & 0xE1 else (flags << 16) | 6144
    if z == 2 or (z == 1 and not 32 <= q <= 6111) or (z == 3 and not q):
        return POISON
    if c & 1:
        if not raw or z not in (1, 3):
            return POISON
        flags, z = z, 2
    return (flags << 16) | (z << 14) | ((c & 32) << 8) | q


def decode(token):
    check(0 <= token <= POISON, "reserved")
    low, slot, z = token & 8191, token >> 16, (token >> 14) & 3
    axis = z == 2
    flags = 3 if axis else slot
    if axis:
        check(slot in (1, 3), "reserved")
        z = slot
    raw = flags == 3
    q = MISSING if low == 6144 else low
    c = ((z << 6) | ((token >> 8) & 32) | ((not raw and q != MISSING) << 4)
         | (flags << 2) | (raw << 1) | axis)
    check(token != POISON and encode(q, c) == token, "reserved")
    return q, c


def source_domain():
    """Build a conservative image from independent producer decisions.

    Losing the scene correlations here can only enlarge the required set.
    q buckets cover all numeric tests at the ZNCC and axial boundaries.
    """
    buckets = [set() for _ in range(5)]
    for uniq in (0, 1):
        for match in (0, 1):
            raw = uniq & match
            for votes in range(26):
                med = votes >= 5
                sgm = ((votes >= 13) << 5 | (med and not raw) << 4
                       | uniq << 3 | match << 2 | raw << 1)
                # z=01 preserves the input d in [1,95], z=11 emits 64*d +/- u6.
                outcomes = [(0, (0, 1, 2, 3)), (1, (2,)), (3, (1, 2, 3))]
                for z, ids in (outcomes if med else [(0, (4,))]):
                    for k in ids:
                        c = sgm | (z << 6)
                        buckets[k].add(c)
                        if z and raw:
                            buckets[k].add(c | 1)
    return buckets


def exhaustive():
    zero, small, middle, high, absent = source_domain()
    check(list(map(len, (zero, small, middle, high, absent))) == [8, 18, 28, 18, 4],
          "source categories")
    used = bytearray(1 << 18)
    tokens = array("I")
    empty = set()
    for q in range(65536):
        valid = (zero if q == 0 else small if q < 32 else middle if q < 6112
                 else high if q < 6144 else absent if q == MISSING else empty)
        for c in range(256):
            token = encode(q, c)
            if token == POISON:
                if c in valid:
                    raise ValueError(("missed", q, c))
                continue
            check(c in valid and not used[token], ("alias or bad source", q, c))
            check(decode(token) == (q, c), "source roundtrip")
            old.encode_symbol(q, c)
            used[token] = 1
            tokens.append(token)
    for token, valid in enumerate(used):
        try:
            q, c = decode(token)
        except ValueError:
            check(not valid, "lost token")
        else:
            check(valid and encode(q, c) == token, "wire roundtrip")
    check(len(tokens) == 171386 and 2**17 < len(tokens) < 2**18, "alphabet")
    # OSR3 deliberately accepts a broader domain than this particular producer.
    check(old.decode_symbol(old.encode_symbol(128, 2)) == (128, 2)
          and encode(128, 2) == POISON and 6145 * 128 + 6143 * 16 > 2**18,
          "not a general OSR3 replacement")
    print(f"source u24 {len(tokens)} accepted, {2**24 - len(tokens)} rejected")
    print(f"wire u18 {len(tokens)} unique, {2**18 - len(tokens)} reserved")
    return tokens


def geometry():
    check(HEADER.size == 32 and old.CERT.size == 64 and BODY == 32 + 13 * 8, "prefix")
    check(BODY + PIXELS // 4 * 17 == LENGTH and BODY + TAIL // 4 * 17 == END, "body")
    check(LAST * PIXELS + TAIL == N and LAST * 13 * 8 == old.XYZ_SIZE, "raster")
    check(1440 < LENGTH <= 1500 - 28 and 32 + 13 * (8 + 24 * 36 // 8) > 1472, "MTU")
    for i in range(COUNT):
        y = (31949 * i) >> 16
        x = (312 * i - y * 640) & 1023
        check((y, x) == divmod(i * PIXELS, W), "raster origin")
        if i == LAST:
            continue
        for g in range(13):
            for offset in (9, 15, 3, 21):
                pair = 12 * g + offset // 2
                local = pair * 2 + 1
                global_i = i * PIXELS + 24 * g + offset
                slot = 24 * ((5 * i + g) & 7) + offset
                check(pair < 156 and slot == global_i % 192, "probe slot")
                check((y + (x + local >= W), (x + local) % W) == divmod(global_i, W),
                      "probe wrap")
    for n in (PIXELS, TAIL):
        # One synchronous 68-bit read per TX clock. Preload two pairs per quartet.
        reads = set(range(8, 60)) if n == PIXELS else set()
        for k in range(n // 4):
            emit = 138 + BODY + 17 * k
            for delta in (0, 1):
                cycle = emit - 4 + delta
                check(cycle not in reads and cycle + 1 <= emit - 2, "RAM collision")
                reads.add(cycle)
                check(31 * 156 + 2 * k + delta < 32 * 156 <= 1 << 13, "RAM address")
    check(59 + 25 + 1 < 88 and 138 + LENGTH + 4 + 12 == 1616, "MAC schedule")
    print("geometry 307200 pixels, 12792 XYZ, 51168 probes, 985 x 1462 B, IP 1490 B")
    for hz in (42.02252, 45, 48, 50, 60):
        print(f"{hz:g} Hz  {COUNT*hz:.2f} pps  {COUNT*(LENGTH+66)*8*hz/1e6:.3f} Mbit/s"
              f"  mean period <= {int(125e6/(COUNT*hz))} TX clocks")


def fixture(tokens):
    """Synthetic only. Populate every admitted token and all raw stereo bytes."""
    raw = bytearray(N * 7)
    plan = array("I")
    count = trusted = best = where = 0
    for i in range(N):
        q, c = decode(tokens[i % len(tokens)])
        SAMPLE.pack_into(raw, i * 7, i & 65535, 0, q, c)
        if 0 < q < 6144:
            count += 1
            if c & 0x12 == 2:
                trusted += 1
                if q > best:
                    best, where = q, i
    # Independent synthetic rectification. Different fractions in each eye.
    for i in range(N):
        if i >= N - W or i % W == W - 1:
            plan.extend((old.NO_TAP, old.NO_TAP))
            continue
        for eye, x, y in ((0, 5, 9), (1, 11, 3)):
            p = 7 * i + eye
            top = (16 - x) * raw[p] + x * raw[p + 7]
            below = p + 7 * W
            bottom = (16 - x) * raw[below] + x * raw[below + 7]
            raw[p + 2] = ((16 - y) * top + y * bottom + 128) >> 8
            plan.append((i << 8) | (y << 4) | x)
    # The synthetic sweep triggers danger in each of the five sectors.
    cert = old.CERT.pack(101, 1, 100, 100, 10, 11, N-count, N-trusted,
                         best, where % W, where // W, 0xCAAA, 0, 0, 0, 0, 0, 0, 0, 12)
    return old.Frame(SEQ, 1, bytes(raw), old.xyz_reference(raw, P.coefficients), cert), plan


def packets(frame):
    out = []
    p = 0
    for i in range(COUNT):
        tail = i == LAST
        buf = bytearray(LENGTH)
        HEADER.pack_into(buf, 0, b"OSR4", frame.seq, i, COUNT, W, H, P.cal, 99, frame.skew,
                         zlib.crc32(frame.raw) if tail else 0, P.flags | tail, 6, 17, 6)
        if tail:
            buf[32:96] = frame.certificate
        else:
            buf[32:BODY] = frame.xyz[i * 104:(i + 1) * 104]
        for pos in range(BODY, END if tail else LENGTH, 17):
            part = 0
            for lane in range(4):
                eyes, _, q, c = SAMPLE.unpack_from(frame.raw, p)
                p += 7
                token = encode(q, c)
                check(token != POISON, "bad source")
                part |= (eyes | (token << 16)) << (34 * lane)
            buf[pos:pos + 17] = part.to_bytes(17, "little")
        out.append(bytes(buf))
    check(p == len(frame.raw), "source length")
    return out


def collect(batch):
    order = [None] * COUNT
    skew = None
    for b in batch:
        check(type(b) is bytes and len(b) == LENGTH, "length")
        magic, seq, i, n, w, h, cal, epoch, d, crc, flags, frac, unit, ver = HEADER.unpack_from(b)
        check((magic, n, w, h, cal, epoch, frac, unit, ver)
              == (b"OSR4", COUNT, W, H, P.cal, 99, 6, 17, 6), "profile")
        check(seq == SEQ and i < COUNT, "identity")
        check(-1 <= d <= 1 and skew in (None, d), "skew")
        skew = d
        check(flags == P.flags | (i == LAST), "flags")
        if i == LAST:
            check(not any(b[96:BODY]) and not any(b[END:]), "padding")
        else:
            check(crc == 0, "early crc")
        check(order[i] in (None, b), "conflict")
        order[i] = b
    check(None not in order, "incomplete")
    return order, skew


def unpack(group, packed, p):
    value = int.from_bytes(group, "little")
    for _ in range(4):
        word = value & WORD
        q, c = decode(word >> 16)
        COMPACT.pack_into(packed, p, word & 65535, q, c)
        p += 5
        value >>= 34


def restore(order, plan):
    packed = bytearray(5 * N)
    p = 0
    for i, b in enumerate(order):
        for k in range(BODY, END if i == LAST else LENGTH, 17):
            unpack(b[k:k+17], packed, p)
            p += 20
    check(p == len(packed) and len(plan) == 2 * N, "count")
    raw = bytearray(7 * N)
    for i in range(N):
        j, k = i * 7, i * 5
        raw[j:j+2] = packed[k:k+2]
        raw[j+2] = old._tap(packed, plan[i*2], 0)
        raw[j+3] = old._tap(packed, plan[i*2+1], 1)
        raw[j+4:j+7] = packed[k+2:k+5]
    return bytes(raw)


def finish(order, skew, raw):
    check(zlib.crc32(raw) == HEADER.unpack_from(order[-1])[9], "crc")
    cert = order[-1][32:96]
    old.verify_certificate(raw, cert, P, skew, 100)
    xyz = b"".join(b[32:BODY] for b in order[:-1])
    check(xyz == old.xyz_reference(raw, P.coefficients), "xyz")
    return old.Frame(SEQ, skew, raw, xyz, cert)


def regression(tokens):
    frame, plan = fixture(tokens)
    blocks = packets(frame)
    order, skew = collect([blocks[-1], *reversed(blocks), blocks[10]])
    raw = restore(order, plan)
    check(finish(order, skew, raw) == frame, "frame roundtrip")
    faults = 0

    def reject(reason, fn, *args):
        nonlocal faults
        try:
            fn(*args)
        except ValueError as exc:
            check(str(exc) == reason, ("unexpected error", exc))
            faults += 1
            return
        raise ValueError("accepted " + reason)

    def flip(i, pos):
        bad = blocks.copy()
        b = bytearray(bad[i])
        b[pos] ^= 1
        bad[i] = bytes(b)
        return bad

    for i in (0, 491, LAST):
        reject("incomplete", collect, blocks[:i] + blocks[i+1:])
    reject("length", collect, [blocks[0][:1440]])
    reject("conflict", collect, [blocks[0], flip(0, BODY)[0]])
    for pos in (0, 11, 13, 15, 19, 21, 29, 30, 31):
        reject("profile", collect, flip(1, pos))
    for pos, name in ((7, "identity"), (8, "conflict"), (23, "skew"),
                      (25, "early crc"), (28, "flags")):
        reject(name, collect, flip(1, pos))
    for pos in (96, BODY - 1, END, LENGTH - 1):
        reject("padding", collect, flip(LAST, pos))
    for lane in range(4):
        bad = (POISON << (16 + lane * 34)).to_bytes(17, "little")
        reject("reserved", unpack, bad, bytearray(20), 0)
    reject("crc", finish, flip(LAST, 27), skew, raw)
    reject("crc", finish, order, skew, raw[:-1] + bytes([raw[-1] ^ 2]))
    reject("crc", finish, order, skew, raw[:2] + bytes([raw[2] ^ 1]) + raw[3:])
    reject("point_count", finish, flip(LAST, 32 + 27), skew, raw)
    reject("xyz", finish, flip(LAST - 1, BODY - 1), skew, raw)
    print(f"roundtrip {len(raw)} original bytes, {len(frame.xyz)} XYZ bytes,"
          f" {len(frame.certificate)} certificate bytes, {faults} faults rejected")


def rates():
    """Nominal clocks and a normal (non-draining) sender. No register writes."""
    hts, vts = 1896, 984
    for hz, mult, pre, root, r3, r4 in (
            (78_400_000, 98, 3, 2, 2592, 2800),
            (89_600_000, 56, 3, 1, 2304, 2500),
            (93_600_000, 39, 2, 1, 2208, 2384)):
        check(hz * root * 5 * pre == 24_000_000 * mult and hz * root * 5 <= 800_000_000,
              "PLL arithmetic")
        fps = hz / (hts * vts)
        href = 2 * hts * 27_000_000 / hz
        check(href > W and hz < 96_000_000 and 480 * 2 <= vts, "sensor arithmetic")
        print(f"{hz/1e6:.1f} MHz {fps:.6f} FPS HREF {href:.3f} sys ticks "
              f"half frame {13_500_000/fps:.2f} sys ticks exposure cap {980*hts*1000/hz:.4f} ms")
        for name, n, size, period in (("OSR3", old.COUNT, old.LENGTH, r3), ("OSR4", COUNT, LENGTH, r4)):
            ceiling = (125_000_000 * hts * vts) // (hz * n)
            check(period <= ceiling and size + 28 <= 1500, "mean schedule or MTU")
            print(f"  {name} {n*fps:.1f} packets/s {n*(size+66)*8*fps/1e6:.3f} Mbit/s "
                  f"period {period} / mean limit {ceiling} TX ticks")
    check(78_400_000 < 45 * hts * 2 * H, "VTS-only test for current two-line mapping")
    check(125_000_000 < 48 * old.COUNT * 2592, "unchanged normal pacing cannot reach 48")
    print("PASS arithmetic only")


def _events(folder, digest):
    data = (ROOT / ".sim_out/v19" / folder / "trace.txt").read_bytes()
    check(sha256(data).hexdigest() == digest, "synthetic trace changed: " + folder)
    return data.decode("ascii").splitlines()


def _replay(rows, stride, period, earliest_next, wire_bytes):
    """Bound five complete rasters. Fixed spacing while queued, no emergency.

    Rebuild publication from the producer's every-48-pixel trace. OSR4 odd
    blocks lie between two records. Earliest writes against latest releases
    bound occupancy because max(previous + period, arrival + 3) is monotone.
    """
    commits, writes = {}, {}
    for line in rows:
        if line.startswith(("WR ", "OK ")):
            kind, index, stamp, _ = line.split()
            (commits if kind == "OK" else writes)[int(index)] = int(stamp)
    lower, upper = [], []
    for frame in range(5):
        for end in range(stride, N, stride):
            idx = frame*N + end
            lower.append(writes[idx//48*48])
            upper.append(writes[(idx+47)//48*48])
        lower.append(commits[(frame+1)*N])
        upper.append(lower[-1])
    count = (N+stride-1)//stride
    check(len(lower) == 5*count and period >= earliest_next and
          all(lo <= hi for lo, hi in zip(lower, upper)) and
          all(a < b for a, b in zip(upper, lower[1:])), "invalid publication trace")
    starts = []
    for t in upper:
        starts.append(max(t+3, starts[-1]+period if starts else 0))
    # Same conservative writer-side pointer-return allowance as board19_pacing.
    released = [s + earliest_next - 2 + 14 for s in starts]
    peak = max(i+1-bisect_right(released, t) for i, t in enumerate(lower))
    delay = max(starts[i]+90+wire_bytes-lower[i] for i in range(count-1, len(starts), count))
    bursts = tuple((ticks+period-1)//period for ticks in (12_500, 125_000, 500_000))
    print(f"  {stride} px period {period} peak <= {peak}, normal burst bound "
          f"{bursts}, commit-to-wire-end <= {delay/125:.3f} us")
    return peak, starts


def rate_trace():
    """Use the 42 Hz OSR3 MAC as a control, not evidence for other clocks."""
    stream = _events("board19_osr3_stream_guard42_20261226_203545_327245_s1",
                     "6b2b1cfde47d431b6089fe6a5ad4c90d9f0cf6ea8f9ce2f5e59534c0cf12acaf")
    mac = [int(row.split()[1]) for row in stream if row.startswith("MAC ")]
    check(len(mac) == 50*old.COUNT, "missing control packets")
    base = "board19_sensor_slots_20261226_110537_710196_s1_"
    for folder, digest, r3, r4, expected4 in (
            ("board19_arrivals_20261226_110537_710196_s1",
             "169e1c6b5d58c972bb69c6c6b913c0b7ad097469a85e2398f223e518ccd87fff", 2592, 2800, 19),
            (base+"89600000",
             "f8455e50708e08b673447a61052a42a822fa5b5338452b90e745867760a191dd", 2304, 2500, 21),
            (base+"93600000",
             "3c66d0fe2771c1a2097418c5b6d320b61908dac1493b2384fa272c9e871aa43a", 2208, 2384, 16)):
        print(folder)
        rows = _events(folder, digest)
        peak, starts = _replay(rows, old.PIXELS, r3, 1582, old.LENGTH+54)
        check(peak == 21, "OSR3 FIFO control")
        if r3 == 2592:
            check([s+90 for s in starts] == mac[:5*old.COUNT], "OSR3 first-byte schedule")
        if r3 == 2304:
            print("  negative control, no emergency modeled:")
            check(_replay(rows, old.PIXELS, 2352, 1582, old.LENGTH+54)[0] == 42, "burst control")
        # Hypothetical OSR4 MAC has 38 additional serialized bytes with the
        # same prefetch and pointer timing. This is not an RTL measurement.
        peak, _ = _replay(rows, PIXELS, r4, 1582 + LENGTH-old.LENGTH, LENGTH+54)
        check(peak == expected4, "OSR4 upper bound")
    print("PASS synthetic event replay only, 5335 matched control starts")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] in (["--rates"], ["--rate-trace"]):
        rates()
        if sys.argv[1:] == ["--rate-trace"]:
            rate_trace()
    else:
        check(len(sys.argv) == 1, "expected --rates, --rate-trace, or no argument")
        audit_sources()
        geometry()
        regression(exhaustive())
        print("PASS offline scalar model only")
