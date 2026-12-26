"""Bounded, offline Bank42 old/new miter plus independent Python wire replay.

Run with no arguments, or --verify bank42_equiv_YYYYMMDD_hhmmss_ffffff.
The original queue is a checked-in fixture. No installed board source tree,
already generated image or live device supplies a queue under test.
"""
from datetime import datetime
import argparse
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import zlib

sys.dont_write_bytecode = True
import bank42_source as source
import osr3_tx as tx
from osr3_codec import check


HERE = Path(__file__).resolve().parent
OUT = tx.OUT
FIXTURE = HERE / "fixtures" / "bank42_pre.v"
BENCH = HERE / "bank42_equiv.sv"
DEPENDENCIES = tuple(tx.RTL[1:])  # Both queues use these identical real modules.
FILES = (Path(__file__), BENCH, FIXTURE, Path(source.__file__), Path(tx.__file__),
         Path(tx.codec.__file__), *DEPENDENCIES)
SEED = 0x42BA1901
N = 44 * 288
CERT = bytes((i*193 + 37) & 255 for i in range(64))
METRICS = ("clk_edges", "tx_edges", "starts", "bursts", "drains", "writes", "w127",
           "w128", "w143", "r127", "r128", "r143", "tail95", "xyz_hi", "overlap", "gaps")


def inputs():
    paths, _ = tx.binaries()
    return ({p.name: tx.sha(p.read_bytes()) for p in FILES},
            {key: tx.sha(p.read_bytes()) for key, p in paths.items()})


def stimulus():
    """Every even sample ID is unique, including repeated passes over slot zero."""
    rng = random.Random(SEED)
    raw = bytearray()
    for i in range(N):
        q = rng.randrange(6144)
        c = rng.getrandbits(8) & 0xfe
        if i % 11 == 0:
            c, q = (c & 0xac) | 0x43, max(1, q)
        elif i % 13 == 0:
            q = (0, 127, 128, 6143, 65535)[rng.randrange(5)]
        raw.extend(struct.pack("<IHB", (rng.getrandbits(16) << 16) | i, q, c))
    return bytes(raw)


def snapshot(raw):
    original = FIXTURE.read_bytes()
    bank = source.transform(original)
    check(tx.sha(original) == source.ORIGINAL and tx.sha(bank) == source.CANDIDATE,
          "unexpected queue digest")
    for bad in (bank, original[1:], bytearray(original), original + b"\n"):
        try:
            source.transform(bad)
        except ValueError:
            continue
        raise ValueError("accepted noncanonical queue")
    check(original.count(b"osr3_queue_v19") == 1 and original.count(b"osr3_pacer_v19") == 2,
          "reference rename scope")
    reference = original.replace(b"osr3_queue_v19", b"osr3_queue_reference").replace(
        b"osr3_pacer_v19", b"osr3_pacer_reference")
    header = (f"localparam integer N={N};\n"
              f"localparam [31:0] CAL=32'h{tx.CAL:08x};\n"
              f"localparam [399:0] PFX=400'h{tx.prefix().hex()};\n"
              f"localparam [21:0] STEP=22'd{tx.COEFF[0]};\n"
              f"localparam [31:0] OX=32'd{tx.COEFF[1]},OY=32'd{tx.COEFF[2]},FB=32'd{tx.COEFF[3]};\n"
              f"localparam [511:0] CERT=512'h{CERT.hex()};\n")
    return {"reference.v": reference, "osr3_queue_v19.v": bank,
            "binding.vh": header.encode("ascii"),
            "source.hex": "".join(raw[j:j+7][::-1].hex()+"\n" for j in range(0, len(raw), 7)).encode("ascii")}


def oracle(raw):
    def chunk(i, length=288):
        return raw[i*288*7:(i*288+length)*7]

    frames = [tx.packet(0xfffffffd, i, 1, chunk(i)) for i in range(32)]
    frames += [tx.packet(0xfffffffe, i, -1, chunk(32+i)) for i in range(3)]
    frames += [tx.packet(0xffffffff, i, -1, chunk(35+i)) for i in range(2)]
    # The synthetic jump in the SV test takes exactly 768 samples for frame 0.
    tail = chunk(39, 192)
    crc = zlib.crc32(chunk(37) + chunk(38) + tail)
    frames += [tx.packet(0, 0, 0, chunk(37)), tx.packet(0, 1065, 0, chunk(38)),
               tx.packet(0, 1066, 0, tail, CERT, crc), tx.packet(1, 0, 1, chunk(40)),
               tx.packet(2, 0, -1, chunk(41)), tx.packet(3, 0, 1, chunk(43))]
    return frames


def _simulate(root):
    tools, env = tx.binaries()
    for k in ("TEMP", "TMP", "TMPDIR"):
        env[k] = str(root)
    flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 0

    def invoke(key, *args):
        result = subprocess.run([tools[key], *args], cwd=root, env=env, capture_output=True,
                                text=True, timeout=90, creationflags=flags)
        check(result.returncode == 0 and not result.stderr.strip(), (result.stdout+result.stderr)[-1800:])
        return result.stdout

    try:
        out = invoke("iverilog", "-g2012", "-Wall", "-Wno-timescale", "-s", BENCH.stem,
                     "-o", "bank42.vvp", BENCH, "reference.v", "osr3_queue_v19.v", *DEPENDENCIES)
        check(not out.strip(), out[-600:])
        lines = invoke("vvp", "bank42.vvp").splitlines()
        check(len(lines) in (1, 2) and (len(lines) == 1 or "$finish" in lines[1]), "simulator output")
        with (root / "summary.txt").open("xb") as stream:
            stream.write((lines[0]+"\n").encode("ascii"))
    finally:
        (root / "bank42.vvp").unlink(missing_ok=True)


def _replay(root):
    expected = snapshot(raw := stimulus())
    names = {*expected, "wire.bin", "slots.txt", "summary.txt"}
    check({p.name for p in root.iterdir()} - {"report.json"} == names, "unexpected evidence")
    check(all(p.is_file() and p.resolve() == p for p in root.iterdir()), "indirect evidence")
    data = {name: (root / name).read_bytes() for name in names}
    check(all(data[k] == v for k,v in expected.items()), "changed RTL snapshot or fixture")
    summary = data["summary.txt"].decode("ascii").split()
    check(len(summary) == 1 + len(METRICS) and summary[0] == "BANK42", "miter evidence")
    counts = dict(zip(METRICS, map(int, summary[1:])))
    exact = dict(starts=44, bursts=43, writes=6910, w127=46, w128=44, w143=43,
                 r127=43, r128=43, r143=43, tail95=1, xyz_hi=215)
    check(all(counts[k] == n for k,n in exact.items()) and counts["clk_edges"] > 14000
          and counts["tx_edges"] > 90000 and counts["overlap"] > 100 and counts["gaps"] > 500
          and 0 < counts["drains"] < 32, "missing coverage: "+str(counts))
    schedule = [tuple(map(int, ln.split())) for ln in data["slots.txt"].splitlines()]
    packets = oracle(raw)
    check(len(schedule) == len(packets) == 43, "wrong burst count")
    intervals = [b[0]-a[0] for a,b in zip(schedule,schedule[1:])]
    check(min(intervals) >= 1490 and min(intervals) < 2592 and 2592 in intervals, "pacing")
    wire = data["wire.bin"]
    offset = 0
    for i, ((t, n), packet) in enumerate(zip(schedule, packets)):
        check(0 < t < counts["tx_edges"], "burst timestamp")
        if i == 41:
            check(203 <= n <= 210, "disconnect cutoff")
        else:
            check(n == tx.GMII, "truncated valid packet")
        check(wire[offset:offset+n] == packet[:n], f"bad GMII or FCS at burst {i}")
        offset += n
    check(offset == len(wire), "unaccounted GMII bytes")
    sources, tools = inputs()
    return dict(run=root.name, sources=sources, tools=tools, synthetic=True, physical=False,
                original=source.ORIGINAL, candidate=source.CANDIDATE,
                evidence={k:tx.sha(v) for k,v in data.items()}, counters=counts,
                seed=SEED, full_frame=False, seeded_tail=True, capacity=32, resident_pairs=4608,
                capacity_overruns=1, initial_rejections=10, terminal_commits=1, complete_packets=42,
                gmii_bytes=offset, disconnected_bytes=schedule[41][1], external_pass=None)


def _dump(record):
    return (json.dumps(record, sort_keys=True, indent=2, allow_nan=False)+"\n").encode("ascii")


def inspect(root: Path) -> dict:
    """Reconstruct the bounded result without launching a simulator."""
    root = Path(root)
    check(root.parent == OUT and root.is_dir() and root.resolve() == root and
          re.fullmatch(r"bank42_equiv_\d{8}_\d{6}_\d{6}", root.name), "invalid evidence directory")
    result = _replay(root)
    check((root / "report.json").read_bytes() == _dump(result), "changed miter report")
    return result


def run() -> dict:
    check(OUT.is_dir() and OUT.resolve() == OUT, "invalid output root")
    root = OUT / ("bank42_equiv_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    root.mkdir()
    check(root.resolve() == root, "redirected run")
    print(root.name, flush=True)
    before = inputs()
    for name, blob in snapshot(stimulus()).items():
        with (root / name).open("xb") as stream:
            stream.write(blob)
    _simulate(root)
    result = _replay(root)
    check(before == (result["sources"], result["tools"]), "changed inputs")
    with (root / "report.json").open("xb") as stream:
        stream.write(_dump(result))
    return inspect(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", metavar="RUN")
    args = parser.parse_args()
    row = inspect(OUT / args.verify) if args.verify else run()
    print("PASS", row["run"], row["candidate"], row["counters"])
