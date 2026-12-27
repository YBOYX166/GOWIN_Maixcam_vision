"""Verify OSH4 with synthetic Verilator frames. No device, socket or PDS access."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import struct
import subprocess
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / ".sim_out/v20/stream"
RTL = ROOT / "hardware/pds_board_vga64/contest_v20"
SOURCES = [RTL / f"osh4_{name}_v20.v" for name in ("crc40", "mac", "stream")]
TOP = "osh4_stream_v20"
CPP = HERE / "stream_tb.cpp"
GMII, UDP, BODY = 1402, 1348, 1280
W, H = 1280, 720
N = W * H
HEADER = struct.Struct(">4sIHHHHIIQIiHHBBBBIIII")
PREF_CRC = struct.Struct(">I")
FCS = struct.Struct("<I")
SYNTHETIC_CAL = 0x10203040


def check(ok, why):
    if not ok:
        raise AssertionError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def compile_rtl(mixed=False, history=False):
    oss = Path(os.environ.get("PG200_OSS", "D:/cerc01/oss-cad-suite"))
    gcc = Path(os.environ.get("PG200_MINGW", "D:/computer/mingw64/bin"))
    vroot = oss / "share/verilator"
    inc = vroot / "include"
    build = tempfile.TemporaryDirectory(prefix="obj-", dir=OUT)
    obj = Path(build.name)
    env = dict(os.environ, PATH=os.pathsep.join([str(gcc), str(oss / "bin"), os.environ["PATH"]]),
               VERILATOR_ROOT=vroot.as_posix(), TEMP=str(OUT), TMP=str(OUT))
    # These non-routable documentation addresses exist only in the bench.
    params = ["-GSRC_MAC=48'h020000000001", "-GDST_MAC=48'h020000000002",
              "-GSRC_IP=32'hc0000201", "-GDST_IP=32'hc0000202", "-GALLOW_RAW_ONLY=1'b1"]
    if mixed:
        top = "tb_osh4_mix"
        sources = [*SOURCES, RTL / "osh4_mux_v20.v", HERE / (top+".sv")]
        cpp = HERE / "mix_tb.cpp"
        params = ["-Wno-PINCONNECTEMPTY"]
        if history:
            sources += [RTL/"osh4_history_v20.v", RTL.parent/"contest_v9/contest_crc_v9.v"]
            params.append("-DOSH4_HISTORY")
    else:
        top, sources, cpp = TOP, SOURCES, CPP
    opts = dict(cwd=OUT, env=env, check=True, timeout=180)
    ivl_env = dict(env, PATH=os.pathsep.join([str(oss/"lib"), str(oss/"bin"), env["PATH"]]))
    defines = ["-DOSH4_HISTORY"] if history else []
    subprocess.run([oss / "bin/iverilog.exe", "-g2012", "-Wall", "-tnull", "-s", top, *defines, *sources],
                   **dict(opts, env=ivl_env))
    subprocess.run([oss / "bin/verilator_bin.exe", "--cc", "--Mdir", obj.as_posix(),
                    "-Wall", "--top-module", top, *params, *(f.as_posix() for f in sources)], **opts)
    units = sorted(obj.glob("*.cpp"))
    exe = OUT / ("burst.exe" if history else "mix.exe" if mixed else "stream.exe")
    subprocess.run([gcc / "g++.exe", "-std=c++17", "-Wno-attributes", "-O2", "-DVL_TIME_CONTEXT",
                    "-I"+obj.as_posix(), "-I"+inc.as_posix(), "-I"+(inc/"vltstd").as_posix(),
                    inc / "verilated.cpp", inc / "verilated_threads.cpp", *units,
                    *defines, cpp, "-lpsapi", "-o", exe], **opts)
    build.cleanup()
    return exe, env


def synthetic():
    # Seeded entropy covers all 6144 regular Q6 codes, FFFF and both trust bits.
    p = np.random.default_rng(20261227).integers(0, 256, (N, 8), dtype=np.uint8)
    q = np.arange(N, dtype=np.uint32) % 6144
    q[::97] = 65535
    p[:, 4] = q & 255
    p[:, 5] = q >> 8
    p[:, 7] = p[:, 6] >> 7
    check(np.unique((q << 8) | (p[:, 6] & 0x92)).size == 6145*8, "missing LIVE code combination")
    check(np.unique(p[:, 6]).size == 256, "missing STILL confidence code")
    return p


def run(case, exe, env):
    path = OUT / f"{case}.txt"
    with path.open("w", encoding="utf-8") as log:
        subprocess.run([exe, case], cwd=OUT, env=env, check=True, timeout=180, stdout=log)
    lines = path.read_text(encoding="utf-8")
    print(case, lines, flush=True)
    return lines


def expected_data(p, still):
    q = p[:, 4].astype(np.uint16) | (p[:, 5].astype(np.uint16) << 8)
    c = p[:, 6]
    check(np.all((q < 6144) | (q == 65535)), "q6 range")
    check(np.all(p[:, 7] == c >> 7), "inconsistent source refinement bit")
    coded = (q > 0) & (q < 6144)
    trusted = coded & ((c & 0x12) == 2)
    if still:
        data = p[:, :7].tobytes()
    else:
        sym = np.where(q == 65535, np.uint16(6144), q)
        sym |= (c.astype(np.uint16) & 2) << 12
        sym |= (c.astype(np.uint16) & 0x10) << 10
        sym |= (p[:, 7].astype(np.uint16) << 15)
        body = np.empty((N // 2, 5), np.uint8)
        body[:, :4] = sym.astype("<u2", copy=False).view(np.uint8).reshape(-1, 4)
        body[:, 4] = (p[0::2, 2] >> 4) | (p[1::2, 2] & 0xf0)
        data = body.tobytes()
    return data, zlib.crc32(data), N - np.count_nonzero(coded), N - np.count_nonzero(trusted)


def ip_sum(b):
    total = sum(struct.unpack(">10H", b))
    while total > 65535:
        total = (total & 65535) + (total >> 16)
    return total ^ 65535


def prefix():
    ip = bytearray(struct.pack(">BBHHHBBHII", 69, 0, 1376, 0, 0x4000, 64, 17, 0,
                               0xc0000201, 0xc0000202))
    ip[10:12] = ip_sum(ip).to_bytes(2, "big")
    check(ip_sum(ip) == 0, "bad reference IPv4 checksum")
    return (b"\x55"*7+b"\xd5"+bytes.fromhex("0200000000020200000000010800")
            +ip+struct.pack(">4H", 52010, 52010, 1356, 0))


def validate_datagram(frame, eth):
    check(len(frame) == GMII and frame[:50] == eth, "prefix")
    check(zlib.crc32(frame[8:-4]) == FCS.unpack_from(frame, GMII-4)[0], "FCS")
    check(zlib.crc32(frame[50:-8]) == PREF_CRC.unpack_from(frame, GMII-8)[0], "app CRC")
    return frame[50:-4]


def inject(wire, eth, data):
    # A damaged MAC payload, a damaged re-wrapped datagram, and a flipped
    # memory bit with fresh wire CRCs must fail at three independent gates.
    test = bytearray(wire[:GMII])
    test[114 + 515] ^= 8
    for gate in ("FCS", "app CRC"):
        try:
            validate_datagram(test, eth)
        except AssertionError as err:
            check(str(err) == gate, "wrong protection layer")
        else:
            raise AssertionError(f"undetected {gate} damage")
        test[-4:] = FCS.pack(zlib.crc32(test[8:-4]))
    test[-8:-4] = PREF_CRC.pack(zlib.crc32(test[50:-8]))
    test[-4:] = FCS.pack(zlib.crc32(test[8:-4]))
    damaged = validate_datagram(test, eth)[64:-4]+data[BODY:]
    tail = wire[1799*GMII:1800*GMII]
    expected = HEADER.unpack_from(tail, 50)[-4]
    check(zlib.crc32(data) == expected and zlib.crc32(damaged) != expected, "frame CRC")


def verify(case, lines, p):
    wire = (OUT/f"{case}.gmii").read_bytes()
    rows = [line.split() for line in lines.splitlines()]
    reports = {int(row[1]):tuple(map(int, row[2:])) for row in rows if row[0] == "FRAME"}
    metrics = ("commits", "rejects", "overruns", "sent", "discarded", "cut",
               "peak_slots", "min_spacing", "stall_cycles")
    total, = [row for row in rows if row[0] == "TOTAL"]
    stats = dict(zip(metrics, map(int, total[1:]), strict=True))
    check(len(wire) == stats["sent"]*GMII and stats["min_spacing"] >= 1414, "frame length/IFG")
    check(len(reports) == stats["commits"], "commit count")
    still = case in ("still", "raw")
    raw = case == "raw"
    core = case == "core"
    if raw:
        p = p.copy()
        p[:, 2:] = [0, 0, 255, 255, 0, 0]
    if core:
        sources = {i: expected_data(frame, False) for i,frame in p.items()}
    else:
        default = expected_data(p, still)
        sources = {i: default for i in reports}
    count = len(next(iter(sources.values()))[0])//BODY
    check(count == (5040 if still else 1800), "packet count")
    eth = prefix()
    seen = {}
    output = bytearray()
    for start in range(0, len(wire), GMII):
        part = validate_datagram(wire[start:start+GMII], eth)
        magic, fid, i, num, w, h, cal, epoch, tick, session, dt, ll, rr, flags, q, bits, ver, *tail = (
            HEADER.unpack_from(part))
        check((magic, num, w, h, cal, epoch, session, dt, ll, rr, q, bits, ver) ==
              (b"OSH4", count, W, H, 0 if raw else SYNTHETIC_CAL, 1 if core else 20,
               0xda123456 if core else 0x11223344, -104, 864, 864 if core else 865,
               6, 56 if still else 20, 1), f"wrong static metadata {fid}/{i}")
        check(len(part) == UDP and i == seen.get(fid, 0) and i < count, "sequence")
        seen[fid] = i+1
        last = i == count-1
        payload, crc, invalid, excluded = sources[fid] if core else default
        if fid in reports:
            timestamp, commit, mode, swap, first, duration = reports[fid]
            check((tick, flags, mode) == (timestamp, last | (2*still) | (4*swap) | (8*raw), int(still)),
                  "frame identity or mode")
            if core:
                check(first == (fid-1)*1296000 and swap == 1 and commit == (duration-1)//2,
                      "synthetic depth path timing")
            else:
                check(timestamp == 0x100000000 + 2700000 + first//2 and commit == duration//2+1,
                      "tick or commit age")
            if last:
                check(tuple(tail) == (crc, invalid, excluded, commit), "terminal metadata")
        else:
            check(case == "fault" and not last and flags == 0, "terminal on rejected frame")
        if not last:
            check(not any(tail), "early commit")
        check(part[64:-4] == payload[i*BODY:(i+1)*BODY], f"pixel data {fid}/{i}")
        if fid == next(iter(reports)):
            output.extend(part)
    check(all(seen[i] == count for i in reports), "missing packet")
    if case == "fault":
        check(seen == {114:2, 115:2, 117:16, 119:1797, 120:1799, 121:1800},
              f"failed frame published incorrectly: {seen}")
    if case == "live":
        inject(wire, eth, default[0])
    check(len(output) == count*UDP, "fixture size")
    if case != "fault":
        (OUT/f"{case}.udp").write_bytes(output)
    stats.update(wire_sha256=sha(wire), first_udp_sha256=sha(output),
                 first_input_sha256=sha((p[1] if core else p).tobytes()))
    return stats


def core_inputs():
    # These are the *synthetic* captures from verification/v20_verify/core.
    # Never substitute a camera sample for these inputs.
    source = ROOT / ".sim_out/v20/core/hd54"
    check(source.resolve() == source, "unexpected synthetic directory alias")
    lines = (source/"simulation.log").read_text(encoding="ascii").splitlines()
    check("metric=off" in lines[0] and lines[-1].startswith("PASS 3x54MHz"),
          "complete synthetic HD run required")
    boot = int(lines[0].split()[0].partition("=")[2])
    check(boot % 2 == 0, "expected even clock origin")
    meta = []
    images = {}
    for i in (1, 2, 3):
        record = dict(field.split("=") for field in lines[i].split())
        check(int(record["frame"]) == i and int(record["emitted"]) == N, "synthetic frame")
        begin, commit = (int(record[k]) for k in ("start", "commit"))
        stamp = (1 << 32)-43000+(boot+begin)//2
        meta.append(f"{i} {begin} {stamp} {commit} {(commit-1)//2}")
        data = (source / f"frame{i}.bin").read_bytes()
        images[i] = np.frombuffer(data, dtype=np.uint8).reshape(N, 8)
        (OUT/f"core-frame{i}.bin").write_bytes(data)
    (OUT/"runs.csv").write_bytes((source/"runs.csv").read_bytes())
    (OUT/"core-times.txt").write_text("\n".join(meta)+"\n", encoding="ascii")
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", action="store_true",
                        help="also use the completed synthetic HD core run, at actual valid/commit cycles")
    args = parser.parse_args()
    check(OUT.resolve() == OUT, "unexpected output alias")
    OUT.mkdir(parents=True, exist_ok=True)
    source = synthetic()
    source.tofile(OUT / "frame1.bin")
    scenarios = dict.fromkeys(("live", "still", "raw", "fault"), source)
    if args.core:
        scenarios["core"] = core_inputs()
    exe, env = compile_rtl()
    evidence = {case:verify(case, run(case, exe, env), pixels)
                for case,pixels in scenarios.items()}
    evidence["synthetic_only"] = True
    evidence["sources"] = {path.name:sha(path.read_bytes()) for path in (*SOURCES, CPP, Path(__file__))}
    (OUT / "summary.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")
    print("PASS OSH4 wire and CRC checks", OUT)


if __name__ == "__main__":
    main()
