"""Native and reference host receivers on verified synthetic GMII, without a socket."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys

from check import FRAME, HERE, ROOT, peak_mib
from check_transport import validate, PINS


def check(wire, base):
    if wire.stat().st_size != 2022*1402:
        raise ValueError("full transport output required")
    for name in ("core.udp", "core-frame1.bin"):
        if sha256((base/name).read_bytes()).hexdigest() != PINS[name]:
            raise ValueError("non-reference core")
    validate(base, wire, True)
    sys.path.insert(0, str(HERE.parents[1]))
    from fixture import np, w, batches, feed
    from geometry_v11.v20.live_repair import Decoder, NativeDecoder

    profile = w.Profile(0x08090a0b, 20, 0x12345678, True, ("192.0.2.1", 52010))
    raw = np.memmap(base/"core-frame1.bin", dtype="u1", mode="r", shape=(720, 1280, 8))
    q = raw[:, :, 4:6].view("<u2").reshape(720, 1280)
    conf = raw[:, :, 6] & 0x92
    keep = (q > 0) & (q < 6144) & ((conf & 18) == 2)
    preview = (raw[:, :, 2] >> 4)*17
    with wire.open("rb") as source:
        # History prefix is intentionally incomplete. The entire wire,
        # including it, has already been checked byte by byte above.
        stream = [p[50:-4] for p in iter(lambda: source.read(1402), b"")
                  if p[50:54] != b"OHX1"]
    if len(stream) != 1830:
        raise ValueError("missing originals or parity")
    tests = {
        "clean": ((), True), "head": (range(30), True),
        "middle": (range(897, 927), True), "tail": (range(1770, 1800), True),
        "cross": (range(1799, 1829), True),
        "collision": ((126, 156), False), "oversize": (range(30, 61), False),
    }
    for cls in Decoder, NativeDecoder:
        for name, (omit, ok) in tests.items():
            items = (p for i, p in enumerate(stream) if i not in omit)
            receiver = cls(profile)
            if cls is NativeDecoder:
                results = [f for buf, n in batches(items) for f in receiver.batch(buf, n)]
                if receiver.counts["fast_packets"] < 1700:
                    raise ValueError("native batch not used")
            else:
                results = feed(receiver, items, peer=profile.peer)
            if len(results) != int(ok):
                raise AssertionError((cls, name, len(results), receiver.counts))
            if not ok:
                receiver.expire(2.)
                if receiver.last_delivery is not None or receiver.active is not None:
                    raise AssertionError("incomplete frame still current")
                continue
            frame, = results
            if (frame.seq, frame.profile, frame.invalid, frame.excluded, frame.commit_ticks,
                    frame.crc, frame.full, receiver.last_delivery.recovered) != (
                    FRAME, profile, 23101, 29942, 647136, 0x802bbf3e, False,
                    tuple(i for i in omit if i < 1800)):
                raise AssertionError("delivery certificate")
            for observed, expected in ((frame.q, q), (frame.conf, conf),
                                       (frame.trusted, keep), (frame.preview, preview)):
                if (observed.flags.writeable or observed.dtype != expected.dtype
                        or not np.array_equal(observed, expected)):
                    raise AssertionError((cls, name, observed.dtype))
            del frame, results
        print(cls.__name__, "5 deliveries matched raw 921600 x 4 fields, 2 refused")
    print(f"Python peak={peak_mib():.1f} MiB")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("wire", type=Path)
    p.add_argument("--base", type=Path, default=ROOT/".sim_out/v20/stream")
    args = p.parse_args()
    check(args.wire, args.base)
