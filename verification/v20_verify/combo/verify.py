"""Standalone offline FPGA transport tests. Never opens a device or network."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import zlib

from command import request, reply

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / ".sim_out/v20/combo"
SIM = ROOT / ".sim_out/v20/core/hd54"
SRC = ROOT / "hardware/pds_board_vga64/contest_v20"
BOARD = SRC / "integration"
FPGA = ROOT / "hardware/fpga_sys"
OSS = Path(os.environ.get("PG200_OSS", "D:/cerc01/oss-cad-suite"))
GCC = Path(os.environ.get("PG200_MINGW", "D:/computer/mingw64/bin"))
INC = OSS / "share/verilator/include"
ENV = dict(os.environ, TEMP=str(OUT), TMP=str(OUT), TMPDIR=str(OUT),
           PATH=os.pathsep.join([str(GCC), str(OSS/"bin"), os.environ["PATH"]]),
           VERILATOR_ROOT=INC.parent.as_posix())
IVL = dict(ENV, PATH=os.pathsep.join([str(OSS/"lib"), str(OSS/"bin"), ENV["PATH"]]))
SOURCES = [SRC.parent / "contest_v9/contest_crc_v9.v",
           *(SRC / f"osh4_{m}_v20.v" for m in ("crc40", "mac", "stream", "history", "mux")),
           BOARD / "osh4_ddr_bridge_v20.v", BOARD / "osh4_transport_v20.v"]
PIPELINE = [BOARD / "osh4_control_v20.v", BOARD / "osh4_pipeline_v20.v",
            FPGA / "pair_timestamp_v6.v", FPGA / "hd_dvp_rows_v20.v", FPGA / "hd_ingress_v20.v"]
CFG = ["-GSRC_MAC=48'h020000000001", "-GDST_MAC=48'h020000000002",
       "-GSRC_IP=32'hc0000201", "-GDST_IP=32'hc0000202", "-GENABLE_HISTORY=1'b1"]


def check(x, why):
    if not x:
        raise AssertionError(why)


def run(args, env=ENV, limit=180, **opts):
    subprocess.run(args, cwd=OUT, env=env, timeout=limit, check=True, **opts)


def bridge():
    exe = OUT / "bridge.vvp"
    run([OSS/"bin/iverilog.exe", "-g2012", "-o", exe,
         BOARD/"osh4_ddr_bridge_v20.v", HERE/"tb_bridge.sv"], IVL)
    run([OSS/"bin/vvp.exe", exe], IVL)


def build(mix, fast=False, y8=False):
    top = "osh4_transport_v20" if mix else "osh4_pipeline_v20"
    params = CFG + (["-GRAW_ONLY=1'b0"] if mix else ["-GENABLE=1'b1"])
    files = SOURCES + ([] if mix else PIPELINE)
    if fast:
        check(not mix, "direct HD capture only")
        params += ["-GSWAP=1'b1", "-GMODE=8'd2"]
    if y8:
        from stage import y8_input
        check(not mix and not fast, "Y8 requires its own HD input profile")
        params += ["-GMODE=8'd3"]
        replacement=OUT/"osh4_pipeline_v20.v"
        replacement.write_bytes(y8_input((BOARD/replacement.name).read_bytes()))
        files=[replacement if p.name==replacement.name else p for p in files]
    exe = OUT / ("metric.exe" if mix else "fast.exe" if fast else "y8.exe" if y8 else "raw.exe")
    run([OSS/"bin/iverilog.exe", "-g2012", "-Wall", "-tnull", "-s", top, *files], IVL)
    with tempfile.TemporaryDirectory(dir=OUT, prefix="obj-") as td:
        obj = Path(td)
        waiver = obj / "legacy.vlt"
        waiver.write_text("`verilator_config\n"
                          'lint_off -rule PINMISSING -file "*hd_ingress_v20.v"\n'
                          'lint_off -rule WIDTHTRUNC -file "*pair_timestamp_v6.v"\n'
                          'lint_off -rule WIDTHEXPAND -file "*pair_timestamp_v6.v"\n', encoding="ascii")
        run([OSS/"bin/verilator_bin.exe", "--cc", "--Mdir", obj.as_posix(), "--top-module", top,
             "-Wall", "-Wno-PINCONNECTEMPTY", "-Wno-UNUSEDSIGNAL", "-Wno-SYNCASYNCNET",
             "-Wno-UNUSEDPARAM", *params, waiver.as_posix(), *(f.as_posix() for f in files)])
        run([GCC/"g++.exe", "-std=c++17", "-Wno-attributes", "-O2", "-DVL_TIME_CONTEXT",
             *(["-DMIX"] if mix else []), "-I"+obj.as_posix(), "-I"+INC.as_posix(),
             "-I"+(INC/"vltstd").as_posix(), INC/"verilated.cpp", INC/"verilated_threads.cpp",
             *sorted(obj.glob("*.cpp")), HERE/"combo.cpp", "-lpsapi", "-o", exe])
    return exe


def simulate(case, exe):
    if case in ("mix", "isolate"):
        for f in ("runs.csv", "frame1.bin", "frame2.bin", "frame3.bin"):
            shutil.copyfile(SIM/f, OUT/f)
    else:
        good = request(0xDA123456)
        damaged = good[:-1]+bytes([good[-1]^1])
        extra = request(0,"status")+good+request(0xDA123457) if case=="warm" else b""
        (OUT/"request.bin").write_bytes(damaged+good+extra)
    with (OUT/f"{case}.log").open("w", encoding="utf-8") as log:
        run([exe, case], limit=2700, stdout=log, stderr=subprocess.STDOUT)
    print((OUT/f"{case}.log").read_text(encoding="utf-8").splitlines()[-1], flush=True)


def verify(case):
    import sys
    import numpy as np
    sys.path.insert(0, str(HERE.parent/"stream"))
    from check_stream import expected_data, prefix, validate_datagram, HEADER, GMII, N

    metric = case in ("mix", "isolate")
    n_live = {"mix": 218, "isolate": 10}.get(case, 0)
    fast = case=="fast"
    n_hist = 8 if case in ("raw", "mix", "warm", "fast", "y8") else 0
    first_id = 2 if case=="warm" else 1
    frames = {}
    if metric:
        for f in range(3):
            p = np.fromfile(OUT/f"frame{f+1}.bin", np.uint8).reshape(N, 8)
            for still in (False, True):
                frames[(f, still)] = expected_data(p, still)
    else:
        control = (OUT/f"{case}.uart").read_bytes()
        ack = reply(control[:44])
        if case=="warm":
            after, duplicate, second = (reply(control[k:k+44]) for k in (44,88,132))
            check(after["done"] and not after["busy"] and after["available"] and
                  after["captured"]==after["replayed"]==8 and after["completed_batches"]==1 and
                  duplicate["code"]=="repeat" and not duplicate["accepted"] and
                  second["accepted"] and second["busy"] and second["session_id"]==0xDA123457,
                  "bad completion or duplicate control")
        check(ack["accepted"] and ack["busy"] and ack["profile"] == "raw" and
              ack["session_id"] == 0xDA123456 and ack["swap"]==fast, "UART receipt")
        for f in range(n_hist):
            # Independent RGB565 unpack and weighted luma; all metric fields forbidden.
            p = np.zeros((N, 8), dtype=np.uint8)
            p[:, 4:6] = 255
            for eye, salt in enumerate([0x43be8c31, 0xb7218fac]):
                v = (np.arange(N, dtype=np.uint32)*2654435761) ^ (((f+first_id)*2246822519) & 0xffffffff) ^ salt
                v ^= v >> 16
                if case=="y8":
                    p[:, eye] = v & 255
                    continue
                red, green, blue = (v >> 11) & 31, (v >> 5) & 63, v & 31
                p[:, eye ^ int(fast)] = (8*red+(red >> 2)+8*green+2*(green >> 4)+8*blue+(blue >> 2)) >> 2
            frames[(f, True)] = expected_data(p, True)
    prefix_bytes = prefix()
    stream_hash = hashlib.sha256()
    counts = [0, 0]
    per_live = []
    stamps = []
    hist_ages = []
    with (OUT/f"{case}.gmii").open("rb") as fh:
        while frame := fh.read(GMII):
            stream_hash.update(frame)
            pkt = validate_datagram(frame, prefix_bytes)
            (sig, fid, ordinal, count, width, height, cal, epoch, tick, sid, dt, l, r,
             flags, q, bits, v, crc, inv, exc, age) = HEADER.unpack_from(pkt)
            hist = bool(flags & 2)
            limit = 5040 if hist else 1800
            f, k = divmod(counts[hist], limit)
            check(f < (n_hist if hist else n_live), "extra frame")
            last = k == limit-1
            expected_flags = last | (2*hist) | (4 if metric else 12 if fast else 8)
            check((sig, fid, ordinal, count, width, height, cal, epoch, sid, flags, q, bits, v) ==
                  (b"OSH4", f+first_id, k, limit, 1280, 720, 0x7F200020 if metric else 0,
                   1, 0xDA123456, expected_flags, 6, 56 if hist else 20, 1),
                  f"stale header #{counts}")
            if metric:
                check((tick, dt, l, r) == (0xffff9000+f*648000, -104, 864, 864), "bad epoch")
                if not hist and k == 0:
                    per_live.append(0)
                elif hist:
                    # Two earned credits can remain after the eighth LIVE
                    # terminal, between its seal and the next ordinal zero.
                    check(len(per_live) >= 8 and counts[0] >= 8*1800, "unsealed frame replay")
                    per_live[-1] += 1
            else:
                if not k:
                    stamps.append(tick)
                delta,line=(643,865) if fast else (-104,863) if case=="y8" else (-94,1182)
                check(tick == stamps[f] and abs(dt-delta) <= 2 and
                      abs(l-line) <= 2 and abs(r-line) <= 2, "DVP skew or period")
            data, expected_crc, bad, excluded = frames[(f%3 if metric else f, hist)]
            check(pkt[64:-4] == data[k*1280:(k+1)*1280], f"payload {counts}")
            if last:
                check((crc, inv, exc) == (expected_crc, bad, excluded), "frame CRC or masks")
                if metric:
                    check(age == 647136, "bad metric latency")
                else:
                    expected_age=648686 if fast else 647283 if case=="y8" else 886970
                    check(abs(age-expected_age) < 20, "raw timestamp disagreement")
                    hist_ages.append(age)
            else:
                check((crc, inv, exc, age) == (0, 0, 0, 0), "early terminal")
            counts[hist] += 1
    if case == "mix":
        first = per_live[7]
        check(0 <= first <= 2 and per_live == [0]*7+[first]+[192]*209+[192-first], "quota")
    if case in ("raw","warm","fast","y8"):
        period=648686.440678 if fast else 647179.054054 if case=="y8" else 886875
        check(len(stamps) == 8 and all(abs((b-a)-period) <= 2
              for a, b in zip(stamps, stamps[1:])), "irregular camera time")
    check(counts == [n_live*1800, n_hist*5040], "unexpected packet count")
    evidence = dict(case=case, wire_sha256=stream_hash.hexdigest(), physical=False,
                    packets=counts, starts_27=stamps, ages_27=hist_ages)
    print(evidence, flush=True)
    (OUT/f"{case}.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", nargs="?", default="all", choices=["bridge", "raw", "fast", "mix", "y8", "all"])
    p.add_argument("--verify-only", action="store_true", help="Check existing synthetic logs")
    args = p.parse_args()
    check(OUT.resolve() == OUT, "unexpected output alias")
    OUT.mkdir(exist_ok=True, parents=True)
    if args.case in ("all", "bridge"):
        bridge()
    if args.case in ("all", "fast"):
        if not args.verify_only:
            simulate("fast",build(False,True))
        verify("fast")
    if args.case in ("all", "y8"):
        if not args.verify_only:
            simulate("y8",build(False,y8=True))
        verify("y8")
    for metric, pos, neg in ((False, "raw", "short"), (True, "mix", "isolate")):
        if args.case not in ("all", pos):
            continue
        if not args.verify_only:
            exe = build(metric)
        for scenario in ((neg,pos) if metric else (neg,pos,"warm")):
            if not args.verify_only:
                simulate(scenario, exe)
            verify(scenario)


if __name__ == "__main__":
    main()
