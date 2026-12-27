"""Recompute every LIVE byte from the native RTL stream, including failures."""
import argparse
import csv
import json
import re
import struct
from collections import defaultdict
from pathlib import Path
from zlib import crc32

import numpy as np
import planes

from chain import DUT, OUT, verify_stage
from run import HERE, require, sha, write

W, H, SIZE = 1280, 720, 1402
N = W * H
TAIL_DRIVER = "6e43ab3855ea6285c0abc2f64609755bea804e0eb8a9ff9620bcddf02bc30dff"
FREQ = 94_500_000_000
ETH = bytes.fromhex("55555555555555d50200000000020200000000010800")
IP = bytes.fromhex("45000560000040004011b189c0000201c0000202cb2acb2a054c0000")
HEADER = struct.Struct(">4sIHHHHIIQIiHHBBBB")
TERM = struct.Struct(">IIII")


def read_rows(path, prefix):
    return [dict((k, int(v)) for k, v in re.findall(r"(\w+)=(-?\d+)", line))
            for line in path.read_text().splitlines() if line.startswith(prefix)]


def digest(root, names):
    return {n: sha((root / n).read_bytes()) for n in names}


def encode(pixels, panel=False):
    q = pixels[:, 5:7].copy().view("<u2").ravel()
    conf = pixels[:, 7].astype(np.uint16)
    require(np.all((q == 65535) | (q < 6144)), "impossible Q6")
    coded = (q > 0) & (q < 6144)
    trusted = coded & (conf & 2 != 0) & (conf & 16 == 0)
    sample = (np.where(q == 65535, 6144, q) |
              ((conf & 2) << 12) | ((conf & 16) << 10) | ((conf & 128) << 8))
    data = np.empty((len(q)//2, 5), dtype=np.uint8)
    data[:, :4] = sample.astype("<u2").view(np.uint8).reshape(-1, 4)
    data[:, 4] = (pixels[0::2, 3] >> 4) | (pixels[1::2, 3] & 0xf0)
    stats = dict(invalid=int((~coded).sum()), excluded=int((~trusted).sum()),
                 refined=int((conf >> 7).sum()))
    if len(q) == N and panel:
        stats["planes"] = planes.assess(q, trusted, int(pixels[0, 0]), (conf & 128) != 0)
    elif len(q) == N:
        # Explicitly exclude the occluding step and its shifted edge.
        area = np.s_[215:510, 450:760]
        interior = trusted.reshape(H, W)[area]
        region = q.reshape(H, W)[area]
        target = 45 + int(pixels[0, 0])
        error = np.abs(region[interior].astype(np.float64)/64 - target)
        require(interior.mean() >= .97 and error.mean() < .05, "synthetic disparity sanity")
        stats.update(interior_trusted=float(interior.mean()), interior_mae=float(error.mean()))
    return data.tobytes(), stats


def audit_core(d):
    rows = read_rows(d / "simulation.log", "frame=")
    negatives = read_rows(d / "simulation.log", "fault=")
    require((d / "driver.cpp").read_bytes() == (HERE / "driver.cpp").read_bytes(), "core driver")
    require(len(rows) == 6 and len(negatives) == 2 and
            (d / "simulation.log").read_text().splitlines()[-1].startswith("PASS "), "core incomplete")
    require(all(r["accepted"] == r["emitted"] == N and not r["ccl_error"] and
                r["done"] < r["commit"] <= r["period"] for r in rows), "core counts")
    require(rows[4]["done"] == 942167 and rows[4]["longest"] == N, "II=1 regression")
    require(all(r["recovery"] < 120000 for r in negatives), "slow abort recovery")
    records = defaultdict(list)
    with (d / "runs.csv").open(newline="") as f:
        for entry in csv.DictReader(f):
            records[int(entry["frame"])].append((int(entry["start"]), int(entry["length"])))
    require(list(records) == [1, 2, 3], "live capture roster")
    for seq, lines in records.items():
        row = rows[seq - 1]
        require(row["frame"] == seq and row["period"] == 1296000 and
                row["start"] == (seq - 1)*1296000 and lines[0][0] == row["first"]+row["start"] and
                sum(n for _, n in lines) == N and max(n for _, n in lines) == row["longest"] and
                all(b > a+n and n > 0 for (a, n), (b, _) in zip(lines, lines[1:])), "live timing")
    return dict(cycles=rows, negative=negatives, inputs=digest(d, [
        "driver.cpp", "simulation.log", "runs.csv", "frame1.bin", "frame2.bin", "frame3.bin"]))

def audit_joint(d, model, pds, cal30=False, tail=False, panel=False):
    profile = verify_stage(pds)
    warp = profile != "reference"
    master_hz = 3_186_000_000_000 if warp else FREQ
    mac = master_hz // 125_000_000
    fps = (94_400_000 if warp else 94_500_000) / (3024*750)
    line = 865 if warp else 864
    if profile == "y8":
        master_hz, mac, line = 1_998_000_000_000, 15984, 863
        fps = 59_200_000/(1892*750)
    if cal30:
        require(profile in ("rgb32", "fast32"), "cal30 requires RGB565")
        master_hz, mac, line = 108_000_000_000, 864, 1183
        fps = 86_400_000/(3784*750)
    if tail:
        require(profile in ("rgb32", "fast32") and not cal30, "incompatible tail profile")
        master_hz, mac, line = 5_319_000_000_000, 42552, 864
        fps = 94_560_000/(3024*750)
    test_id = 0x7f200021 if warp else 0x7f200020
    metadata = json.loads((model / "sources.json").read_bytes())
    require(metadata["top"] == DUT and all(sha((pds / "src" / n).read_bytes()) == h
            for n, h in metadata["sources"].items()) and len(metadata["sources"]) == 31+warp, "RTL split")
    driver = (d / "driver.cpp").read_bytes()
    # The first reference run predates the 94.4 MHz stimulus.
    original = "20fd1755981dd61f00b34447fa5d6ae7ebb6cdbbd6b62c3339ec53a666f47b8c"
    yuv32 = "a3c02b9247e9f76f0d08056e6eae3b871fd7034f3f24f3406e74fa2bb7f2bc3f"
    rgb32 = "8b4be14ca9cb33264be0725a7d08fa6d59a7d7f289445d2bd00761b2c7680850"
    cal = "50c09b86efac0283002921bfebb98354ba355c11149a7134f4b23c69acd3f6d1"
    require(driver == (HERE / "joint.cpp").read_bytes() or
            (profile == "fast32" and tail and sha(driver) == TAIL_DRIVER) or
            (not warp and sha(driver) == original) or
            (profile == "warp32" and sha(driver) == yuv32) or
            (profile == "rgb32" and cal30 and sha(driver) == cal) or
            (profile == "rgb32" and not cal30 and not tail and sha(driver) == rgb32), "joint driver")
    log = d / "simulation.log"
    rows = read_rows(log, "END ")
    require(panel == ("PANELS fb=35628.8 slope=0.00095 500/1000/2000/3000 synthetic=1" in log.read_text()),
            "wrong stimulus")
    require("PASS frames=4 rejects=1" in log.read_text() and len(rows) == 5, "incomplete joint test")
    require([r["frame"] for r in rows] == [1, 2, 3, 4, 5] and
            [r["commit"] for r in rows] == [1, 1, 1, 0, 1] and
            [r["reject"] for r in rows] == [0, 0, 0, 1, 0], "bad terminal count")
    pixels = np.memmap(d / "pixels.bin", mode="r", dtype="u1").reshape(-1, 8)
    packets = np.memmap(d / "wire.bin", mode="r", dtype="u1").reshape(-1, SIZE)
    with (d / "packets.csv").open(newline="") as f:
        marks = list(csv.DictReader(f))
    require(len(marks) == len(packets) and
            all(int(row["packet"]) == i for i, row in enumerate(marks)), "packet trace")
    tick = [int(row["master_tick"]) for row in marks]
    require(all((b-a) % mac == 0 and (b-a)//mac >= SIZE+12
                for a, b in zip(tick, tick[1:])), "IFG below 12")
    native, index, start, wire_stats = 0, 0, None, []
    if tail or profile == "y8":
        require(rows[3]["ingress"] == 719*1280 and rows[3]["emitted"] > 880000 and
                rows[3]["ingress_err"] == 8 and rows[3]["depth_err"] == 2, "lost final row")
    for row in rows:
        seq = row["frame"]
        accepted = seq != 4
        require((row["emitted"] == row["ingress"] == N) if accepted else
                (0 < row["emitted"] < row["ingress"] < N), "wrong frame length")
        offsets = (-643, -642) if tail else ((-105, -104, -103) if warp else (-104,))
        periods = (863, 864) if tail or profile == "y8" else (line,)
        require(row["dt"] in offsets and row["line"] in periods and row["slot_peak"] < 16, "sync or FIFO")
        if warp:
            require(30500 < row["raw_peak"] < 32768, "raw FIFO bypass or overflow")
        last = native + row["emitted"]
        require((pixels[native:last, 0] == seq).all(), "pixel stream mixed")
        end = index
        while end < len(packets) and int.from_bytes(packets[end, 54:58], "big") == seq:
            end += 1
        count = end-index
        require(count == 1800 if accepted else 0 < count < 1800, "terminal/partial accounting")
        require(count*512 <= row["emitted"], "packet completion from missing pixels")
        expected, stats = encode(pixels[native:native+count*512], panel)
        for order in range(count):
            packet = bytes(packets[index+order])
            terminal = order == 1799
            require(packet[:50] == ETH+IP, "Ethernet/IPv4/UDP header")
            require(crc32(packet[8:-4]) == int.from_bytes(packet[-4:], "little"), "Ethernet FCS")
            require(crc32(packet[50:-8]) == int.from_bytes(packet[-8:-4], "big"), "application CRC")
            tag = HEADER.unpack(packet[50:98])
            if start is None:
                start = tag[8]
            timestamp = row["timestamp"] if warp else start + (seq-1)*648000
            require(abs((timestamp-start) - (seq-1)*27e6/fps) < 1.01, "nonuniform VSYNC")
            require(tag[12] in periods and tag == (b"OSH4", seq, order, 1800, W, H, test_id, 1,
                            timestamp, 0xda123456, row["dt"], row["line"], tag[12],
                            int(terminal), 6, 20, 1), "descriptor integrity")
            witness = TERM.unpack(packet[98:114])
            if terminal:
                require(witness == (crc32(expected), stats["invalid"], stats["excluded"],
                                    row["latency"]), "terminal CRC/counters")
            else:
                require(not any(witness), "false prefix terminal")
            require(packet[114:-8] == expected[1280*order:1280*(order+1)], "pixel mismatch")
        wire_stats.append(dict(frame=seq, packets=count, terminal=accepted,
                               first_packet=tick[index], last_packet=tick[end-1], **stats))
        index, native = end, last
    require(index == len(packets) and native == len(pixels), "unaccounted words")
    if panel:
        require(np.array_equal(pixels[:N, 1:], pixels[-N:, 1:]), "post-fault repeat mismatch")
    end_time = [r["last_packet"] + SIZE*mac for r in wire_stats]
    rates = [master_hz/(end_time[j]-end_time[j-1]) for j in (1,2)]
    floor = 30 if cal30 else 40
    require(min(rates) >= floor and 0 < end_time[4]-end_time[2] < master_hz*2/floor,
            "cadence or recovery")
    return dict(cycles=rows, wire=wire_stats, total_packets=len(packets), nominal_fps=fps,
                measured_gmii_fps=rates, recovery_gap_ms=(end_time[4]-end_time[2])*1000/master_hz,
                minimum_ifg=min((b-a)//mac-SIZE for a,b in zip(tick, tick[1:])),
                inputs=digest(d, ["driver.cpp", "wire.bin", "packets.csv", "simulation.log", "pixels.bin"]),
                snapshot=sha((pds / "sources.json").read_bytes()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="chain")
    parser.add_argument("--model", default="joint_model")
    parser.add_argument("--joint", default="joint")
    parser.add_argument("--core", default="hd54")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--cal30", action="store_true", help="verify 86.4 MHz RGB565 mode only")
    parser.add_argument("--tail", action="store_true", help="verify late short row and 94.56 MHz")
    parser.add_argument("--planes", action="store_true", help="verify physical optics fixture with synthetic input")
    args = parser.parse_args()
    for name in (args.stage, args.model, args.joint, args.core):
        require(re.fullmatch(r"[a-zA-Z0-9_]{1,32}", name), "run name")
        require((OUT / name).resolve() == OUT / name, "indirect output")
    result = dict(core=audit_core(OUT / args.core),
                  joint=audit_joint(OUT / args.joint, OUT / args.model, OUT / args.stage,
                                    args.cal30, args.tail, args.planes),
                  physical_fps=None, calibrated=False, synthetic=True)
    receipt = json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n"
    dest = OUT / args.joint / "receipt.json"
    if args.save:
        write(dest, receipt)
    if dest.exists():
        require(dest.read_text() == receipt, "evidence changed")
    print(receipt)
