"""Two OSH4 queues and one fixed-budget GMII packet scheduler, no network."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess

from check_stream import (BODY, GMII, HEADER, HERE, N, OUT, RTL, SOURCES, SYNTHETIC_CAL,
                          check, compile_rtl, core_inputs, expected_data, prefix, sha,
                          synthetic, validate_datagram)

PERIOD = 1_296_000


def prepare(core):
    replay = synthetic()
    replay.tofile(OUT / "frame1.bin")
    if core:
        frames = core_inputs()
        with (OUT/"runs.csv").open(encoding="ascii") as f:
            runs = [(int(r["frame"])-1, int(r["start"]) % PERIOD, int(r["length"]))
                    for r in csv.DictReader(f)]
    else:
        frames = {i:replay for i in (1, 2, 3)}
        runs = [(f, 23826+y*1728, 1280) for f in range(3) for y in range(704)]
        runs += [(f, 23826+704*1728, 1280*16) for f in range(3)]
    cursor, previous = [0]*3, [0]*3
    with (OUT/"mix-runs.csv").open("w", encoding="ascii") as out:
        for f,t,n in runs:
            check(f in range(3) and t >= previous[f] and t+n <= 1294273 and n > 0, "bad trace")
            out.write(f"{f} {t} {n} {cursor[f]}\n")
            previous[f] = t+n
            cursor[f] += n
    check(cursor == [N]*3, "unbalanced schedule")
    return frames,replay


def execute(frames, core):
    exe,env = compile_rtl(mixed=True)
    with (OUT/"mix.txt").open("w", encoding="utf-8") as log:
        subprocess.run([exe, str(frames), "core" if core else "synthetic"], cwd=OUT,
                       env=env, stdout=log, check=True, timeout=160+frames*36)
    return (OUT/"mix.txt").read_text(encoding="utf-8")


def verify(n, lines, images, replay, core):
    reports = [x.split() for x in lines.splitlines()]
    rows = [list(map(int, x[1:])) for x in reports if x[0] == "FRAME"]
    check(len(rows) == n, "wrong live frame count")
    for f, (fid, commits, sent, backfill, peak, hist_peak) in enumerate(rows):
        check([fid,commits,sent,backfill] ==
              [10+f, 1+f, 1800*(f+1), min(5040,192*(f+1))], "frame deadline")
        check(peak < 16 and hist_peak <= 4, "queue overflow")
    totals, = [x for x in reports if x[0] == "TOTAL"]
    fields = ("frames", "live_sent", "still_sent", "still_commits", "packets",
              "live_peak", "still_peak", "min_spacing", "still_stalls")
    stats = dict(zip(fields, map(int, totals[1:]), strict=True))
    check(stats["min_spacing"] >= 1414 and stats["still_stalls"] > 0, "IFG or no backpressure")
    check(stats["still_commits"] == int(n == 27), "snapshot not committed")
    wire = (OUT/"mix.gmii").read_bytes()
    check(len(wire) == stats["packets"]*GMII, "mixed packet size")
    expected = [expected_data(images[k], False) for k in (1, 2, 3)]
    historical = expected_data(replay, True)
    eth = prefix()
    live_done = hist_done = 0
    within = []
    first = bytearray()
    for pos in range(0,len(wire),GMII):
        packet = validate_datagram(wire[pos:pos+GMII], eth)
        sig,fid,ordinal,count,w,h,cal,epoch,tick,session,dt,ll,rr,flags,q,bits,v,*tail = (
            HEADER.unpack_from(packet))
        still = bool(flags & 2)
        if still:
            check(within and within[-1] < 192 and hist_done < 5040, "unearned snapshot packet")
            within[-1] += 1
            check(within[-1]*9 <= live_done-1800*(len(within)-1), "early credit")
            index, number, source, total = 9, hist_done, historical, 5040
            hist_done += 1
        else:
            index, number = divmod(live_done,1800)
            source,total = expected[index%3],1800
            index += 10
            if number == 0:
                within.append(0)
            live_done += 1
        body, crc, inv, exc = source
        last = number == total-1
        check((sig,fid,ordinal,count,w,h,cal,epoch,tick,session,dt,ll,rr,flags,q,bits,v) ==
              (b"OSH4",index,number,total,1280,720,SYNTHETIC_CAL,20,
               4297667296 + (index-10)*648000,0x11223344,-104,864,865,last|(still<<1),
               6,56 if still else 20,1), "bad interleaved header or sequence")
        check(packet[64:-4] == body[number*BODY:(number+1)*BODY], "mixed byte mismatch")
        check(tuple(tail) == ((crc,inv,exc,647136) if last else (0,0,0,0)), "mixed tail mismatch")
        if len(within) == 1 and live_done <= 1800:
            first.extend(packet)
    check(within == [192]*min(n,26)+([48] if n==27 else []), f"quota error {within}")
    check(live_done == n*1800 and hist_done == min(5040,n*192), "wrong output count")
    check(len(first) == (1800+192)*1348, "wrong first multiplexed window size")
    (OUT/"mix.udp").write_bytes(first)
    stats.update(wire_sha256=sha(wire),first_udp_sha256=sha(first),core_trace=core,
                 synthetic_only=True, live_fps=54_000_000/PERIOD, replay_by_live=within,
                 sources={p.name:sha(p.read_bytes()) for p in
                          (*SOURCES, RTL/"osh4_mux_v20.v", HERE/"tb_osh4_mix.sv",
                           HERE/"mix_tb.cpp", HERE/"check_stream.py", Path(__file__))})
    (OUT/"mix.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", action="store_true",
                        help="repeat the three synthetic HD output traces instead of the synthetic raster")
    parser.add_argument("--full", action="store_true", help="27 LIVE periods, one complete STILL replay")
    args = parser.parse_args()
    check(OUT.resolve() == OUT, "unexpected output alias")
    OUT.mkdir(parents=True, exist_ok=True)
    count = 27 if args.full else 3
    images, replay = prepare(args.core)
    lines = execute(count, args.core)
    stats = verify(count, lines, images, replay, args.core)
    print("PASS mixed OSH4", stats["live_sent"], "LIVE,", stats["still_sent"],
          "STILL, queue peaks", stats["live_peak"], stats["still_peak"])


if __name__ == "__main__":
    main()
