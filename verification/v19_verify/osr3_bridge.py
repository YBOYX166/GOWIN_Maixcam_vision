"""Exercise the TX RTL against a real 31x41 grid and OSR3 native input.

Synthetic pixels throughout. No device, calibration files or network access.
The independent wire oracle checks the captured bytes before the Win64
queue ABI is fed the payloads cut from those same GMII traces.
"""
import argparse
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import zlib

import re

from dev_roll import OUT, np, require, save, read
from geometry_v10 import metric_scene_v10 as scene
from geometry_v11.quality import cloud_profile
from geometry_v11.v19 import osr3_input
import osr3_tx as tx
import osr3_codec as codec
import test_compact as ref
import test_osr3_input as incoming
import udp_contest_v9 as wire


def fixture():
    _, grid = ref.fixture()
    spec = cloud_profile.CloudWire(calib_id=tx.CAL, epoch=99, swap=True, constants=tx.COEFF)
    geom = SimpleNamespace(wire=spec)
    _, raw, points, old = incoming.sample(geom, grid, 50, 0x123456789)
    f = np.frombuffer(raw, wire.DTYPE).reshape(480, 640)
    cert = list(wire.CERT.unpack(old[-1][32:96]))
    cert[1] = -277
    alert, sectors = scene.sectors(f["disp_q"], f["conf"], {"FB_MM_Q4": tx.PROFILE.fb_q6})
    cert[11] = 0xc000 | alert << 10 | sum(level << (2*k) for k, level in enumerate(sectors))
    stamp = wire.CERT.pack(*cert)
    witness = wire.certificate(stamp, f, spec.calib_id, -1)
    require(witness["sectors"] == sectors and witness["global_alert"] == alert, "alarm oracle")
    return geom, grid, codec.Frame(tx.SEQ, -1, raw, points, stamp)


def replay(d, geom, grid, frame):
    blob = (d/"gmii.bin").read_bytes()
    expected = codec.packets(frame, tx.PROFILE)
    prefix = tx.prefix_burst(frame.raw, 0xfffffffe, 1, 3, 0x35)
    suffix = tx.prefix_burst(frame.raw, 0, 0, 1, 0xb6)
    stress = tx.prefix_burst(frame.raw, 2, 0, 27, 0xd2)
    stream = prefix + [tx.gmii(body) for body in expected] + suffix + stress
    require(len(blob) == tx.GMII*len(stream), "GMII trace length")
    for i, packet in enumerate(stream):
        tx.expect_frame(blob, i, packet)
    payloads = [blob[i*tx.GMII+50:(i+1)*tx.GMII-4] for i in range(len(stream))]
    actual = payloads[len(prefix):len(prefix)+codec.COUNT]
    rx = incoming.new(geom, grid, "iocp")
    ref.submit(rx, payloads[:len(prefix)], 3.)
    require(not rx.ring and not rx.dec.validated, "cancelled prefix exposed")
    prefix_fast = rx.fast_count
    require(prefix_fast == len(prefix)-1, "partial frame gather")
    ref.submit(rx, actual, 3.002, step=32)
    require(rx.dec.validated == 1 and rx.dec.counts["incomplete"] == 1 and len(rx.ring) == 1,
            "prefix was not cancelled atomically")
    result = rx.ring[-1]
    require(result["raw"] == frame.raw and result["xyz8"] == frame.xyz and
            result["crc32"] == zlib.crc32(frame.raw) and result["frame_id"] == tx.SEQ
            and result["dline"] == -1 and rx.dec.terminal == frame.certificate, "end-to-end bytes")
    fast = rx.fast_count-prefix_fast
    require(fast == 1065, "packet span count")
    ref.submit(rx, payloads[len(prefix)+codec.COUNT:], 3.026, step=32)
    require(rx.dec.validated == 1 and rx.dec.counts["incomplete"] == 2
            and rx.dec.counts["missing"] == 1 and not rx.ring, "leaked wrap prefix")
    ref.submit(rx, [actual[0]], 3.027)
    require(rx.dec.validated == 1 and rx.dec.counts["old"] == 1, "old packet accepted")
    # The exact same trace must fail with a different Q4 mapping even if
    # that wrong map has a valid hash and all packets have correct FCS.
    other = incoming.new(geom, ref.replace(grid, 1156, 8), "direct")
    ref.submit(other, actual, 3.1)
    require(not other.dec.validated and other.dec.counts["crc"] == 1, "wrong calibration")
    reverse = incoming.new(geom, grid, "wide")
    ref.submit(reverse, actual[::-1], 3.2, step=97)
    require(reverse.dec.validated == 1 and reverse.ring[-1]["raw"] == frame.raw
            and reverse.ring[-1]["xyz8"] == frame.xyz, "reverse order")
    dropped = incoming.new(geom, grid, "iocp")
    ref.submit(dropped, actual[:776]+actual[777:]+payloads[1070:1071], 3.4, step=32)
    require(not dropped.dec.validated and dropped.dec.bad_packets == 1
            and not dropped.ring, "one omitted packet")
    return dict(physical=False, synthetic=True, sources=tx.hashes(True),
                native=osr3_input.versions("iocp"), grid_sha=sha256(grid).hexdigest(),
                program=sha256(Path(__file__).read_bytes()).hexdigest(),
                fixture=sha256(Path(incoming.__file__).read_bytes()).hexdigest(),
                reference=sha256(Path(ref.__file__).read_bytes()).hexdigest(),
                evidence=d.name, gmii_sha=sha256(blob).hexdigest(),
                received=codec.COUNT, payload_bytes=sum(map(len, actual)), mac_frames=len(stream),
                committed=rx.dec.validated, checked_fast=fast, checked_partial=prefix_fast, fcs=len(stream),
                crc32=result["crc32"], raw_bytes=len(frame.raw), xyz_slots=len(result["xyz8"])//8,
                valid_points=result["xyz_count"], terminal=sha256(frame.certificate).hexdigest(),
                reversed_complete=True, missing_one_refused=True, different_map_refused=True,
                rejected_partial=rx.dec.counts["incomplete"], skipped_frame_ids=rx.dec.counts["missing"])


def inspect(name):
    require(re.fullmatch(r"osr3_bridge_\d{8}_\d{6}_\d{6}\.json", name), "bridge evidence")
    record = read(name)
    work = record["evidence"]
    require(re.fullmatch(r"osr3_witness_\d{8}_\d{6}_\d{6}", work), "witness evidence")
    d = OUT / work
    require(d.resolve(strict=True) == d and (d/"gmii.bin").resolve(strict=True) == d/"gmii.bin",
            "indirect source")
    result = replay(d, *fixture())
    result["sources"] = list(result["sources"])
    require(result == record, "OSR3 bridge evidence changed")
    return result


def main():
    osr3_input.build()
    geom, grid, frame = fixture()
    d = OUT / ("osr3_witness_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    require(d.resolve() == d, "indirect directory")
    d.mkdir(parents=True, exist_ok=False)
    before = tx.hashes(True), osr3_input.versions("iocp")
    try:
        tx.fixtures(d, frame, True)
        tx.simulate(d, tx.BENCHES[1], True)
        result = replay(d, geom, grid, frame)
        require((result["sources"], result["native"]) == before, "bridge sources changed during run")
        save("osr3_bridge", result)
    finally:
        # Only the private files produced by this invocation. Keep the
        # complete synthetic GMII stream, slot timeline and small logs.
        for filename in ("pairs.hex", "tags.hex", "raster.hex", "binding.vh", "test.vvp"):
            p = d/filename
            require(p.resolve() == p and p.parent == d, "indirect temporary path")
            p.unlink(missing_ok=True)
    print("PASS synthetic GMII to OSR3 receiver", result["received"], "packets,",
          result["raw_bytes"], "recovered bytes,", result["xyz_slots"], "checked XYZ slots")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify")
    args = parser.parse_args()
    if args.verify:
        print("PASS replay", inspect(args.verify)["gmii_sha"])
    else:
        main()
