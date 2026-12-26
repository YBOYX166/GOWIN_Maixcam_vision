"""Compare illumination, simultaneous 8-frame support and read-back on a proven E99.

This tool only reads the diagnostic UART. It never changes exposure or the
network. Pixels, camera counters per pixel and all individual models stay
in memory. Neither noise nor repeatability is an absolute accuracy label.
"""
import argparse
from collections import Counter
from pathlib import Path
import threading
import time

from dev_roll import require, save, np
from dev_pixels import sha
import camera_policy as dim_receiver
import light_repeat as light
from prove_live import bench, session, cloud_input
from selection import data, current_trial

MASK = 0xffffffff
ALLOWED_BREAKS = ("repeated_eye", "repeated_frame", "skew", "discontinuity")


def photometry(frames, geom):
    stats = light.summary(frames, geom)
    for side in ("left","right"):
        raw = np.stack([f["raw_"+side][48:432,64:576] for f in frames])
        stats[side+"_clip_pct"] = float(100*np.count_nonzero(raw>=248)/raw.size)
        stats[side+"_black_pct"] = float(100*np.count_nonzero(raw<16)/raw.size)
        # Broad lighting distribution: 8 x 6 non-overlapping 64-pixel tiles.
        # Detect a hot region pulling a dark frame above the mean threshold.
        tiles = raw.reshape(8,6,64,8,64).mean(axis=(2,4))
        stats[side+"_tile_lt33_pct"] = float(100*np.mean(tiles<33.))
        stats[side+"_tile_median"] = float(np.median(tiles))
    stats["xyz_points"] = float(np.median([r["xyz_count"] for r in frames]))
    stats["light_ok"] = stats["weak_left"] == 0 and stats["weak_right"] == 0
    return stats


def group(frames, geom):
    require(hasattr(geom,"p") and callable(getattr(geom,"sample",None)), "unregistered geometry")
    stats=photometry(frames,geom)
    checks = []
    # Independent coordinate, five-zone, support direction, XYZ and light
    # computations. Store only a scalar projection of each frame in RAM.
    for f in frames:
        w = bench.witness(geom, f)
        require(not w["errors"], "inconsistent UDP semantics")
        checks.append(dict(pair=w["pair"], ref={key:w["ref"][key] for key in bench.FIELDS},
                           probe=w["probe"], alert=w["alert"][0]))
    return checks, stats


def pooled(values):
    if not values:
        return {}
    result={}
    keys=sorted(set().union(*(v.keys() for v in values))-{"stationary","light_ok"})
    for key in keys:
        a = [v[key] for v in values if key in v]
        require(all(np.isfinite(n) for n in a), "nonfinite aggregate")
        result[key] = [len(a),round(float(np.median(a)),5)]
    return result


def joined(groups, packets, counters, extended):
    require(2 <= len(groups) <= 60, "need at least two disjoint windows")
    c1 = [r for r in packets if r["kind"]=="commit"]
    d1 = [r for r in packets if r["kind"]=="regions"]
    serial = {"commit":c1, "regions":d1}
    for name, rows in serial.items():
        require(len(rows)==counters[name] and
                not {"duplicate","reset_or_reorder"}.intersection(bench.serial.gaps(rows)),
                "serial order or count")
    c = {v["pair"]:v for v in c1}
    d = {v["pair"]:v for v in d1}
    checks = [w for block, stats in groups for w in block]
    ids = [v["pair"] for v in checks]
    require(len(c)==len(c1) and len(d)==len(d1) and len(set(ids))==len(ids) and
            all(0<((b-a)&MASK)<(1<<31) for a,b in zip(ids,ids[1:])), "ambiguous exposure ID")
    require(all(len(block)==8 and all(((v["pair"]-block[0]["pair"])&MASK)==i
            for i,v in enumerate(block)) for block,_ in groups), "invalid exposure window")
    require(all(i in c and i in d for i in ids), "missing C1 or D1")
    for v in checks:
        ci,di = c[v["pair"]],d[v["pair"]]
        p = v["probe"]
        require(p["frame"]==v["pair"] and ci["loc_errors"]==0 and di["epoch"]==99 and di["ok"]
                and dim_receiver.permitted(ci["exposure_q4"],ci["gain_code"],extended)
                and all(di[k]==v["ref"][k] for k in bench.FIELDS), "unmatched topology or gain")
        require((bool(ci["decision"]&32),bool(ci["decision"]&16))==(bool(p["bright"]),bool(p["dark"])),
                "inconsistent optical decision")
    proof = bench.compare([v["probe"] for v in checks],packets,counters)
    require(proof["confirmed"] and proof["checked"]==len(checks), "C1 photometry mismatch")
    tags = Counter()
    settings = Counter()
    mixed = 0
    for block,_ in groups:
        codes = [(c[w["pair"]]["exposure_q4"],c[w["pair"]]["gain_code"]) for w in block]
        settings.update(codes)
        if len(set(codes))==1:
            tags[codes[0]]+=1
        else:
            mixed+=1
    rows = [s for _,s in groups]
    valid = [s for s in rows if s["stationary"] and s["light_ok"]]
    def hist(counts):
        return [dict(exposure_q4=e, gain=g, count=n) for (e,g),n in sorted(counts.items())]
    return dict(windows=len(rows), checked=len(ids), one_setting=len(settings)==1,
                frame_settings=hist(settings), window_settings=hist(tags), mixed_windows=mixed,
                light_ok=sum(s["light_ok"] for s in rows), stationary=sum(s["stationary"] for s in rows),
                light_and_still=len(valid), both_weak=sum(s["weak_both"] for s in rows),
                per_frame_alarm=dict(Counter(int(w["alert"]) for w in checks)),
                serial_seen={k:len(v) for k,v in serial.items()},
                skipped_serial_ids={k:bench.serial.gaps(v).get("skipped_ids",0) for k,v in serial.items()},
                all_windows=pooled(rows), eligible_windows=pooled(valid))


def run(proof, count, deadline, uart):
    require(2 <= count <= 60 and 8 <= deadline <= 180, "bounded sample only")
    current_trial(data(proof))
    info, geom, grid = session(proof)
    extended = dim_receiver.enabled(info)
    require(info["epoch"]==99 and info["transport"] in ("OSR2","OSR3"), "E99 compact receiver")
    bench.diagnostic_port(uart)
    tap = light.Tap()
    packets, failures, groups = [], [], []
    faults = Counter()
    stop, ready = threading.Event(), threading.Event()
    parser = dim_receiver.parser_for(info)
    thread = threading.Thread(target=bench.read_uart, args=(uart,stop,ready,packets,parser,failures),
                              daemon=True, name="read_only_C1_D1")
    thread.start()
    try:
        require(ready.wait(5.) and not failures, "no serial witness")
        with cloud_input.live(geom,grid,reader="iocp",transport=info["transport"],on_frame=tap) as rx:
            tap.view=rx
            begin=time.perf_counter()
            end=begin+deadline
            while not rx.closed and time.perf_counter()<end and len(groups)<count:
                tap.arm()
                while not tap.ready.wait(.04) and not rx.closed and time.perf_counter()<end:
                    rx.drain()
                if not tap.ready.is_set():
                    break
                rx.drain()
                try:
                    groups.append(group(tap.take(), geom))
                except ValueError as ex:
                    if str(ex) not in ALLOWED_BREAKS:
                        raise
                    faults[str(ex)]+=1
            elapsed = time.perf_counter()-begin
        require(not rx.failure, "stopped compact receiver")
    finally:
        stop.wait(.25)
        stop.set()
        thread.join(3.)
        tap.window.clear()
        tap.view=None
    require(not thread.is_alive() and not failures, "serial session failed")
    current_trial(data(proof))
    report = joined(groups,packets,parser.counters,extended)
    report.update(reader_proof=proof, requested=count, elapsed_s=round(elapsed,4),
                  target_met=len(groups)==count, restarts=tap.breaks, faults=dict(faults),
                  exposure_extension=extended, transport=info["transport"],
                  source=sha(Path(__file__)), tap=sha(Path(light.__file__)), camera=dim_receiver.identity(info),
                  sample_count=12288, accuracy_verified=False, full_rate_measured=False, pixels_saved=False)
    print({k:report[k] for k in ("windows","checked","one_setting","frame_settings","mixed_windows",
          "light_ok","stationary","light_and_still","both_weak","restarts","faults","skipped_serial_ids")})
    print("all windows",report["all_windows"])
    return save("light_witness",report)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("proof")
    cli.add_argument("--count", type=int, default=60)
    cli.add_argument("--deadline", type=int, default=90)
    cli.add_argument("--uart",default="COM9")
    run(**vars(cli.parse_args()))
