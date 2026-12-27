"""Eight-frame native memory protocol test. Uses no hardware or camera data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

from check_stream import (BODY, GMII, HEADER, HERE, OUT, RTL, SOURCES, SYNTHETIC_CAL,
                          check, compile_rtl, expected_data, prefix, sha, validate_datagram)
from check_mix import prepare

TOTAL = 218


def exercise(exe, env, inject=0):
    n = 9 if inject else TOTAL
    path = OUT / (f"negative-{inject}.txt" if inject else "burst.txt")
    with path.open("w", encoding="ascii") as f:
        subprocess.run([exe, str(n), "core", str(inject)], cwd=OUT, env=env, check=True,
                       timeout=n*16+60, stdout=f,
                       creationflags=getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))
    lines = path.read_text(encoding="ascii").splitlines()
    if inject:
        check(lines[-1].startswith(f"REJECT {inject} "), "unobserved abort")
    print(lines[-1], flush=True)
    return lines


def run():
    frames, _ = prepare(True)
    exe, env = compile_rtl(mixed=True, history=True)
    for fault in (1, 4, 5, 7, 8):
        exercise(exe, env, fault)
    exercise(exe, env)
    return frames


def verify(images):
    summary = (OUT/"burst.txt").read_text(encoding="ascii").splitlines()
    totals = [line.split() for line in summary if line.startswith("TOTAL ")]
    check(len(totals) == 1, "missing history statistics")
    fields = ("frames", "live_sent", "still_sent", "still_commits", "packets",
              "live_peak", "still_peak", "min_spacing", "still_unready")
    stats = dict(zip(fields, map(int, totals[0][1:]), strict=True))
    frames = [list(map(int, row.split()[1:])) for row in summary if row.startswith("FRAME ")]
    check(len(frames) == TOTAL and stats["frames"] == TOTAL, "wrong number of periods")
    for i, (fid, commits, sent, hist, live_peak, still_peak) in enumerate(frames):
        check((fid,commits,sent) == (10+i, i+1, 1800*(i+1)), "LIVE missed its 24 ms boundary")
        check(live_peak < 16 and still_peak <= 4, "queue overflow")
        if i<7:
            check(hist==0, "historical data published before sealing batch")
        elif i>=8:
            check(hist>=192*(i-7), "historical data behind target")
    check((stats["live_sent"], stats["still_sent"], stats["still_commits"]) ==
          (TOTAL*1800, 8*5040, 8), "missing historical frames")
    check(stats["min_spacing"]>=1414 and stats["packets"] == 1800*TOTAL+8*5040, "wire spacing")
    memory, = [list(map(int, row.split()[1:])) for row in summary if row.startswith("MEMORY ")]
    writes, fences, reads, peak = memory
    check((writes, fences, reads) == (1843200, 8, 1843200) and peak<32, "memory invariants")
    failures = {}
    for code in (1,4,5,7,8):
        log = (OUT/f"negative-{code}.txt").read_text(encoding="ascii").splitlines()
        check(log[-1].startswith(f"REJECT {code} "), "wrong failure cause")
        failures[code] = log[-1]
    eth = prefix()
    expected = {key:[expected_data(images[k], key) for k in (1,2,3)] for key in (False,True)}
    live_done = replay_done = 0
    within = []
    digest = hashlib.sha256()
    with (OUT/"burst.gmii").open("rb") as data:
        while (wire := data.read(GMII)):
            digest.update(wire)
            part = validate_datagram(wire,eth)
            fields = HEADER.unpack_from(part)
            still = bool(fields[13]&2)
            if still:
                index,j = divmod(replay_done,5040)
                check(len(within)>=8 and within[-1] < 192, "misplaced historical packet")
                within[-1]+=1
                check(within[-1]*9 <= live_done-1800*(len(within)-1), "unearned historical packet")
                count = 5040
                replay_done+=1
            else:
                index,j = divmod(live_done,1800)
                if not j:
                    within.append(0)
                count=1800
                live_done+=1
            last = j==count-1
            want = (b"OSH4", 10+index, j, count, 1280, 720, SYNTHETIC_CAL, 20,
                    4297667296+648000*index, 0x11223344, -104, 864, 865,
                    last | (still<<1), 6, 56 if still else 20, 1)
            check(fields[:17] == want, "mixed identifier, mode, tick or sequence")
            body,crc,inv,exc = expected[still][index%3]
            check(part[64:-4] == body[j*BODY:(j+1)*BODY], "history or live byte mismatch")
            check(fields[17:] == ((crc,inv,exc,647136) if last else (0,0,0,0)), "history tail")
    check(live_done == 1800*TOTAL and replay_done == 8*5040, "history wire size")
    stats.update(wire_sha256=digest.hexdigest(), synthetic_only=True, core_trace=True,
                 writes=writes, fences=fences, reads=reads, peak_writes=peak,
                 faults=failures, live_fps=54_000_000/1296000,
                 replay_packets_by_live_frame=within,
                 sources={p.name:sha(p.read_bytes()) for p in
                          (*SOURCES, RTL/"osh4_mux_v20.v", RTL/"osh4_history_v20.v",
                           RTL.parent/"contest_v9/contest_crc_v9.v", HERE/"tb_osh4_mix.sv",
                           HERE/"mix_tb.cpp", HERE/"memory_model.hpp", HERE/"check_mix.py",
                           HERE/"check_stream.py", Path(__file__))})
    (OUT/"burst.json").write_text(json.dumps(stats,indent=2)+"\n", encoding="utf-8")
    print("PASS history", live_done, "live,", replay_done, "replayed packets,", peak, "peak queued writes")
    return stats


if __name__ == "__main__":
    verify(run())
