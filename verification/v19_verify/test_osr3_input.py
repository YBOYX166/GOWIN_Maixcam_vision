"""Offline E99 OSR3 tests. Real queue ABI, synthetic cameras, no files or sockets."""
import ctypes as ct
from hashlib import sha256
import zlib

import test_compact as ref
import osr3_codec as codec
from dev_roll import np, require
from geometry_v11 import support_profile
from geometry_v11.quality import cloud_input
from geometry_v11.v19 import osr3_input as rx3
import udp_contest_v9 as wire


def sample(geom, grid, seq, tick):
    _, image, _ = ref.vectors(geom, grid, seq, tick)
    arr = np.frombuffer(image, wire.DTYPE).reshape(480, 640).copy()
    c, q = arr["conf"], arr["disp_q"]
    # Force many true support bits including both parities. The rest is
    # deliberately noisy and includes both missing and exact-zero disparities.
    q[45:250, 16:630] = 1500 + seq%37
    c[45:250, 16:630] = 0xee
    q[:10, :] = 65535
    q[20:30, :] = 0
    c &= 254
    c |= support_profile.reference(q, c).astype(np.uint8)
    require((c & 1).sum() > 100000, "weak axial support vector")
    old, raw, points = ref.encode(arr, grid, seq, tick, geom, only="OSR2")
    spec = geom.wire
    pin = codec.Profile(spec.calib_id, bool(spec.flags & 16), spec.constants,
                        round(spec.constants[-1] / 1024))
    frame = codec.Frame(seq, 0, raw, points, old["OSR2"][-1][32:96])
    return codec.packets(frame, pin), raw, points, old["OSR2"]


def new(geom, grid, reader="direct"):
    rx = rx3.publisher(geom.wire, grid, sha256(grid).hexdigest(), reader)
    rx.delivery = cloud_input.Delivery((ct.c_uint8*cloud_input.LENGTH)(), ref.Local())
    return rx


def token(b, pair, high, code):
    index = 128+pair*9
    val = int.from_bytes(b[index:index+9], "little")
    shift = 16+36*int(high)
    val = (val & ~(0xfffff << shift)) | (code << shift)
    return b[:index]+val.to_bytes(9, "little")+b[index+9:]


def check_bits():
    """Visit every allowed symbol in both nibble alignments with two raw traces."""
    fun = rx3.connect().pg_osr3_unpack
    target = (ct.c_uint8*1442)()
    ptr = ct.addressof(target)+1
    target[0], target[1441] = 37, 61
    symbols = np.r_[np.arange(0xc0080, dtype=np.uint32),
                    np.arange(0xe0010, 0xf8000, dtype=np.uint32)]
    count = symbols.size
    require(count == 884848, "domain")
    x = np.resize(symbols, ((count+143)//144)*144)
    # Check scalar oracle samples from the valid intervals, then all legal
    # input values in both halves via independent array layout and decoding.
    high = x >= 0xe0010
    q = np.where(high, (x & 0x1ffff) >> 4, x >> 7)
    q[q == 6144] = 65535
    c = np.where(high, 67+128*((x>>3)&1)+32*((x>>2)&1)+4*(x&3), (x&127)*2)
    for k in (0, 1, 127, 128, 786559, 786560, count-1):
        require(codec.decode_symbol(int(x[k])) == (int(q[k]), int(c[k])), "oracle")
    low = np.arange(len(x), dtype=np.uint32) & 65535
    top = 65535-low
    p = np.empty((len(x), 9), np.uint8)
    p[:, 0], p[:, 1], p[:, 2], p[:, 3] = low, low >> 8, x, x >> 8
    p[:, 4] = (x >> 16) | (top << 4)
    p[:, 5], p[:, 6], p[:, 7], p[:, 8] = top >> 4, (top >> 12) | (x << 4), x >> 4, x >> 12
    e = np.empty((len(x), 10), np.uint8)
    e[:, 0], e[:, 1], e[:, 2], e[:, 3], e[:, 4] = low, low >> 8, q, q >> 8, c
    e[:, 5], e[:, 6], e[:, 7], e[:, 8], e[:, 9] = top, top >> 8, q, q >> 8, c
    for i in range(0, len(x), 144):
        require(fun(p[i:i+144].tobytes(), 1296, ptr, 1440) == 0, "legal code")
        require(ct.string_at(ptr, 1440) == e[i:i+144].tobytes(), "decoded pair")
        require((target[0], target[1441]) == (37, 61), "guard")
    for size, cap in ((0,1440),(865,1440),(1295,1440),(1297,1440),(1296,1439),(864,959)):
        require(fun(bytes(size), size, ptr, cap) == -1, "length")
    require(fun(None, 1296, ptr, 1440) == -1 and
            fun(bytes(864), 864, None, 960) == -1, "null span")
    return count


def run():
    geom, grid = ref.fixture()
    rx3.build()
    domain = check_bits()
    data, a, points, older = sample(geom, grid, 20, 900000)
    follow, b, xyz, _ = sample(geom, grid, 21, 1542513)
    positive = bad = 0
    for reader in ("direct", "wide", "iocp"):
        rx = new(geom, grid, reader)
        ref.submit(rx, data, 2., step=256)
        require(rx.fast_count == 1065 and rx.dec.validated == 1, "native gather")
        require(rx.ring[-1]["raw"] == a and rx.ring[-1]["xyz8"] == points
                and rx.ring[-1]["crc32"] == zlib.crc32(a), "full frame mismatch")
        require(rx.details()["format"] == "OSR3" and rx.dec.length == 1424, "mode")
        positive += 1
    rng = np.random.default_rng(6423)
    for case in ("shuffle", "tail_first", "dup_tail", "dup", "holes", "single", "foreign"):
        rx = new(geom, grid)
        items = data.copy()
        if case == "shuffle":
            rng.shuffle(items)
        elif case in ("tail_first", "dup_tail"):
            items.insert(0, items.pop())
            if case == "dup_tail":
                items.insert(0, items[0])
        elif case == "dup":
            items.insert(601, items[524])
        elif case == "holes":
            items[27], items[771] = items[771], items[27]
        elif case == "foreign":
            ref.submit(rx, [ref.replace(data[0], 17)], 1.9, peer=0)
        ref.submit(rx, items, 2., step=1 if case == "single" else 131)
        require(rx.dec.validated == 1 and rx.ring[-1]["raw"] == a
                and rx.ring[-1]["xyz8"] == points, case)
        if case.startswith("dup"):
            require(rx.dec.counts["duplicate"] == 1, "duplicates")
        positive += 1

    def failures():
        for i in (0,7,9,10,12,14,16,20,22,24,28,29,30,31,32,95,96,127,128,129,1423):
            yield "header_or_body_"+str(i), 387, ref.replace(data[387], i)
        for i in (24,28,31,56,96,127,128,991,992,1423):
            yield "tail_"+str(i), -1, ref.replace(data[-1], i)
        for where, pair in ((0,0), (1,143), (568,72), (-1,95)):
            for hi in (False, True):
                for code in (0xc0080, 0xe000f, 0xf8000, 0xfffff):
                    yield "reserved_symbol", where, token(data[where], pair, hi, code)
        yield "wrong_magic", 381, older[381]
        yield "short", 300, data[300][:-1]
        yield "oversize", 355, data[355]+b"x"
        yield "lost", 370, None
        yield "timeout", 0, None
        yield "tail_conflict", 100, ref.replace(data[-1], 32)
        yield "tail_conflict", 102, ref.replace(data[-1], 26)
        yield "tail_conflict", 300, ref.replace(data[-1], 128)
        yield "duplicate_conflict", 307, ref.replace(data[307], 56)
        yield "duplicate_conflict", 308, ref.replace(data[308], 129)
        require(data[1065][32:128] != follow[1065][32:128], "degenerate last slot")
        yield "stale_xyz", 1065, data[1065][:32]+follow[1065][32:128]+data[1065][128:]
        yield "stale_image", 119, data[119][:128]+follow[119][128:]

    for case, where, changed in failures():
        rx = new(geom, grid, "iocp")
        items = data.copy()
        if case == "lost":
            items.pop(where)
        elif case == "timeout":
            ref.submit(rx, items[:15], 1.76)
            items = items[15:]
        elif case == "tail_conflict":
            items.insert(0, items.pop())
            items.insert(where, changed)
        elif case == "duplicate_conflict":
            items.insert(where+1, changed)
        else:
            items[where] = changed
        ref.submit(rx, items, 2., step=256)
        require(not rx.dec.validated and not rx.ring, "accepted "+case)
        if case == "reserved_symbol":
            require(rx.dec.counts[case] == 1, "unrecognized reserved code")
        ref.submit(rx, follow, 3. if case == "header_or_body_7" else 2.05, step=185)
        require(rx.dec.validated == 1 and rx.ring[-1]["raw"] == b and
                rx.ring[-1]["xyz8"] == xyz and rx.ring[-1]["generation"] > 0,
                "no recovery "+case)
        bad += 1

    other = ref.replace(grid, 1156, 8)
    rx = new(geom, other)
    ref.submit(rx, data, 3.)
    require(rx.dec.counts["crc"] == 1 and not rx.dec.validated, "wrong map")
    rx = new(geom, grid)
    ref.submit(rx, data, 3.)
    repeated = follow.copy()
    repeated[-1] = repeated[-1][:32]+data[-1][32:40]+repeated[-1][40:]
    ref.submit(rx, repeated, 3.04)
    require(rx.dec.counts["time_order"] == 1 and rx.dec.validated == 1 and not rx.ring, "time order")
    bad += 2
    rx = new(geom, grid)
    for pos, (seq, tick, vec) in enumerate(((0xffffffff, (1<<64)-280001, data), (0, 362512, follow))):
        wrap = [p[:4]+seq.to_bytes(4, "big")+p[8:] for p in vec]
        wrap[-1] = wrap[-1][:32]+tick.to_bytes(8, "big")+wrap[-1][40:]
        ref.submit(rx, wrap, 5.+pos*.03)
        require(rx.dec.validated == pos+1 and rx.ring[-1]["frame_id"] == seq and
                rx.ring[-1]["certificate"]["tick"] == tick, "wrap")
        positive += 1
    print("PASS OSR3", domain, "codes on both parities,", positive, "positive,", bad,
          "negative; original 7-byte VGA, certificate and 12792 XYZ slots.")


if __name__ == "__main__":
    run()
