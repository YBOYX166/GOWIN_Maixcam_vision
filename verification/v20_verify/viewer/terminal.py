"""Local synthetic RTL through browser draw, including geometric fitting.

Only synthetic RTL receipts. No hardware or live camera paths are allowed.
Draw time is not a monitor/photon timestamp.
"""

import sys
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter as clock, sleep
from datetime import datetime
from hashlib import sha256
from multiprocessing import freeze_support
from dataclasses import replace
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cadence"))
import bench as b
from bench import np, require, ingress, stream, vector, fast, qr, cv2
from geometry_v11.v20.viewer import Latest, palette
from headless_viewer import browser


def sources():
    entries = b.code()
    for group in (HERE, b.BASE / "viewer", b.BASE / "interleave"):
        for f in group.iterdir():
            if f.is_file() and f.suffix in (".py", ".html", ".cjs", ".cpp"):
                entries[f.relative_to(b.ROOT).as_posix()] = b.digest(f)
    return entries


def process(s, screen, solver, passive, compiled):
    # Same UDP clock, queues, CRC, decoder and process-isolated model
    # fits as the cadence test. Branch at raster input.
    lib = ingress.library()
    rx, tx = b.sockets()
    textures, stills = [], []
    approved = None
    monitor = b.upstream.Monitor(s.periods)
    monitor.starts = s.starts
    with rx, tx, ThreadPoolExecutor(1) as pool:
        binding = replace(b.TEST, peer=tx.getsockname())
        if compiled:
            from geometry_v11.v20.interleave import CompiledDuplex

            dec = CompiledDuplex(binding)
        else:
            dec = ingress.BatchedDuplex(binding)
        buf = fast.Buffer()
        station = b.IsolatedStation(
            binding, s.camera, calibrated_id=binding.calib_id, solver=solver, defer_joint=True
        )
        reader = qr.Session(lib, "iocp", rx, binding.peer)
        last = None
        visits = {}
        try:
            start = clock()
            tx_done = pool.submit(s.launch, tx, passive)
            end = None
            while clock() - start < s.periods * b.PERIOD * 2 + 12:
                n = reader.read(buf)
                now = clock()
                if n < 0:
                    raise OSError(-n, "IOCP")
                for f in dec.batch(buf, n):
                    decoded = clock()
                    mark = station.accept(f)
                    require(
                        (f.tick, f.line_l, f.line_r, f.dt) == (b.tick(f.seq), 865, 865, -104),
                        "timestamps",
                    )
                    if not mark:
                        stills.append(dict(seq=f.seq, accepted=clock()))
                        continue
                    require(f.crc == s.crcs[f.seq - 1], "source_crc")
                    chosen = bool(stream._supports_selection(station, f, mark))
                    good = bool(mark["compatible"])
                    accepted = clock()
                    screen.simulation(f, good, chosen)
                    submitted = clock()
                    monitor(station, f, mark, submitted)
                    if chosen and approved is None:
                        approved = f.seq, station.last_joint
                    if station.result is not None and station.result.last not in visits:
                        obs = station.result
                        visits[obs.last] = dict(
                            last=obs.last,
                            via=f.seq,
                            solver=obs.audit.get("solver"),
                            panel_ms=obs.audit.get("panel_ms"),
                            options=len(obs.audit.get("panel", {})),
                        )
                    textures.append(
                        dict(
                            seq=f.seq,
                            complete=f.complete_s,
                            tick=f.tick,
                            decoded=decoded,
                            accepted=accepted,
                            delivered=submitted,
                            valid=good,
                            end=mark["measurement_end"],
                            selected=chosen,
                        )
                    )
                    last = f
                if not n:
                    dec.expire(now)
                    station.expire(now)
                if end is None and tx_done.done():
                    info = tx_done.result()
                    end = clock()
                if end and (last is not None and last.seq == s.periods or clock() - end > 0.5):
                    break
            info = tx_done.result()
        finally:
            try:
                peak = reader.close()
            finally:
                station.close()
    require(last is not None, "no_live_packet")
    result = dict(
        source=info,
        native=reader.stats,
        staged=dict(dec.staged) if compiled else None,
        peak=peak,
        station=dict(station.counts),
        solver=solver,
        monitor=monitor.report(),
        decisions=list(visits.values()),
        merge=list(station.merge_history),
        history=b.project_receipt(approved, s.camera),
        join=dict(station.collect.counts),
        live=dict(dec.live.counts),
        still=dict(dec.still.counts),
    )
    trace = dict(
        textures=textures,
        still=stills,
        spans=[{key: getattr(x, key) for key in b.TIME_NAMES} for x in s.spans],
    )
    deadline = clock() + 1.0
    while (not screen.records or screen.records[-1]["seq"] != last.seq) and clock() < deadline:
        sleep(0.005)
    return result, trace, last


def inspect(s, result, trace, image, screen, sample):
    b.summarize(s, result, trace)
    for k in ("to_texture_ms", "endpoint_to_texture_ms", "raster_ms"):
        name = k.replace("texture", "handoff").replace("raster", "enqueue")
        result[name] = result.pop(k)
    obs = list(screen.records)
    trace["browser"] = obs
    drawn = [r for r in obs if r["status"] == "draw"]
    require(len(drawn) > 1, "no_presentations")
    times = np.array([f["browser_done"] * 0.001 for f in drawn])
    ack = np.array([f["ack"] for f in drawn])
    did = [r["seq"] for r in drawn]
    done = np.asarray([f["complete"] for f in drawn])
    # The first and last transmission times and the received acknowledgements
    # are all local perf_counter(). JS has a different origin, compare only deltas.
    sh = result["source"]
    window = (sh["start"], max(sh["stop"], ack[-1] + 1.0e-8))
    elapsed = window[1] - window[0]
    last = sample[0] == "#" + str(image.seq)
    color = np.frombuffer(palette(), "u1").reshape(-1, 4)[np.where(image.trusted, image.q, 0)]
    colors = sha256(color).hexdigest()
    bp = b.windows(times)
    rolling = b.windows(ack, *window)
    live = trace["textures"]
    sel = [r["seq"] for r in live if r["selected"]]
    checks = dict(
        js_new=did == list(range(1, s.periods + 1)),
        freshness=bool(np.all(ack - done < 0.120)),
        average=len(drawn) / elapsed >= 40.0,
        min_40=all(
            (bp[str(k)] or 0) >= 40 * k and (rolling[str(k)] or 0) >= 40 * k for k in [1, 5, 10]
        ),
        last_pixel_match=bool(last and sample[1] == colors and sample[2:4] == [1280, 720]),
        chronological=bool(
            np.all(np.diff(times) > 0)
            and np.all(np.diff(ack) > 0)
            and all(
                v["tick"] == b.tick(v["seq"])
                and v["browser_done"] >= v["browser_call"] >= v["browser_read"]
                and v["ack"] >= v["sent"] >= v["opened"] >= v["complete"]
                for v in drawn
            )
        ),
        panel_fits=len(result["decisions"]) == len(s.starts)
        and all(v["panel_ms"] is not None and v["options"] for v in result["decisions"]),
        stale=not any(v["valid"] or v["selected"] for v in live[-10:]),
    )
    if len(s.starts) == 3:
        checks["joint"] = bool(
            sel
            and result["history"]
            and len(result["merge"]) == 1
            and result["merge"][0]["confirmed_on"] < sel[0]
            and sel == list(range(sel[0], s.periods - 9))
            and all(v["valid"] and v["end"] == s.starts[-1] + 7 for v in live if v["selected"])
        )
    starts = np.array([x["first"] for x in trace["spans"]])
    rel = np.array([x["browser_call"] - x["browser_read"] for x in drawn])
    render = np.array([x["browser_done"] - x["browser_call"] for x in drawn])
    shown = set(did)
    result.update(
        display=dict(
            events=dict(screen.events),
            checks=checks,
            fps=len(drawn) / elapsed,
            elapsed_s=elapsed,
            distinct=len(set(did)),
            selected=len(sel),
            missing=sorted(set(range(1, s.periods + 1)) - set(did)),
            js_1_5_10=bp,
            js_gap_ms=b.stats(np.diff(times)),
            ack_1_5_10=rolling,
            ack_gap_ms=b.stats(np.diff(ack)),
            receive_to_ack_ms=b.stats(ack - done),
            transmit_to_ack_ms=b.stats(ack - starts[np.asarray(did) - 1]),
            browser_queue_ms=b.stats(rel / 1000.0),
            browser_draw_ms=b.stats(render / 1000.0),
            last_hash=sample[1],
            reference_hash=colors,
            ready=[w["seq"] for w in live if w["valid"] and w["seq"] in shown][:6],
        )
    )
    result["gate"] &= all(checks.values())


def main():
    p = ArgumentParser()
    p.add_argument("--pilot", action="store_true", help="One 8-pair group, no acceptance gate")
    p.add_argument(
        "--compiled",
        action="store_true",
        help="Fold confirmed STILL prefixes away from the last packet",
    )
    p.add_argument("--gentle", action="store_true")
    args = p.parse_args()
    cv2.setNumThreads(1)
    room = b.memory()
    before = sources()
    binary = b.build()
    qr.build("iocp")
    fast.build()
    vector.build()
    ingress.build()
    row_sha = None
    if args.compiled:
        from geometry_v11.v20.interleave import build_accel

        row_sha = build_accel()
    folder = b.ROOT / ".sim_out" / "v20" / "viewer" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    print(folder, room, flush=True)
    s = b.Source(
        binary,
        "center_near",
        "moving_a",
        "center_near",
        425 if args.pilot else 2500,
        0,
        1 if args.pilot else 3,
    )
    with Latest(synthetic=True, audit=True) as screen, browser(screen) as read:
        result, trace, last = process(s, screen, "panel", args.gentle, args.compiled)
        sample = json.loads(read("sample"))
    inspect(s, result, trace, last, screen, sample)
    result.update(
        trace_hash=b.emit(folder / "trace.json", trace),
        code=before,
        unchanged=sources() == before,
        sender=b.digest(binary),
        scope="synthetic_localhost_IOCP_station_rAF_putImageData_ACK",
        physical=False,
        eyes=False,
        blind=False,
        args=vars(args),
        row_sha=row_sha,
    )
    result["gate"] &= result["unchanged"]

    print("SHA256", b.emit(folder / "summary.json", result))
    print("handoff", result["delivered"], result["fps"], result["full_window_min"])
    print(
        "browser",
        {
            key: val
            for key, val in result["display"].items()
            if key not in ("last_hash", "reference_hash", "missing")
        },
    )
    print("gate", result["gate"], result["checks"])


if __name__ == "__main__":
    freeze_support()
    main()
