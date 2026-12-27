"""Diagnostic full-size optical replay. Operator-run, no board or desktop."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter as clock, sleep
from hashlib import sha256
import sys, json
from optical_source import Optical, driver, b, ex, w, VERIFY, HERE, require, io
from geometry_v11.v20 import extent
from headless_viewer import browser
from geometry_v11.v20.smooth import SmoothLatest
from geometry_v11.v20.clocked import Clocked
from geometry_v11.v20.viewer import palette
from geometry_v11.v20.multi_chain import Angles
import numpy as np


def run(s, screen, method, *, hardware_timer=False, session_factory=Angles,
        decoder_factory=driver.ExpressDuplex):
    lib = b.ingress.library()
    rx, tx = b.sockets()
    frames = []
    history = []
    display = None
    with rx, tx, ThreadPoolExecutor(1) as pool:
        peer = replace(s.profile, peer=tx.getsockname())
        decoder = decoder_factory(peer, s.grid, s.grid_sha, 3)
        buf = b.fast.Buffer()
        engine = session_factory(
            peer,
            s.camera,
            source=s.origin,
            grid_sha=s.grid_sha,
            mode=method,
            confirmed=True,
            same_support=True,
            fixed=method == "upright",
            native_crc=s.history_crc,
            live_crc=s.expected,
        )
        reader = None
        try:
            reader = b.qr.Session(lib, "iocp", rx, peer.peer)
            start = clock()
            task = pool.submit(s.launch, tx, not hardware_timer)
            end = None
            while clock() - start < s.periods * b.PERIOD * 2 + 12:
                n = reader.read(buf)
                if n < 0:
                    raise OSError(-n, "IOCP")
                ready = decoder.batch(buf, n)
                if not n:
                    now = clock()
                    decoder.expire(now)
                    if display is not None and now - display.complete_s > 0.120:
                        engine.cut("timeout")
                if decoder.failure:
                    engine.cut(decoder.failure)
                for f in ready:
                    t0 = clock()
                    require(
                        (f.tick, f.line_l, f.line_r, f.dt) == (b.tick(f.seq), 865, 865, -104),
                        "capture_clock",
                    )
                    # Records are exposed by the interleaved stream itself.
                    record = decoder.records[-1] if decoder.records else None
                    if f.full:
                        require(
                            not decoder.failure and f.crc == s.history_crc[f.seq],
                            "not_original_still",
                        )
                        engine.still(f, record)
                        history.append(
                            dict(
                                seq=f.seq,
                                accepted=clock(),
                                first=f.first_s,
                                unlocked=f.complete_s,
                                crc=f.crc,
                            )
                        )
                        continue
                    require(f.crc == s.crcs[f.seq - 1], "unrelated_live")
                    compatible, combined, prior, why = engine.live(f, record)
                    t1 = clock()
                    permitted = bool(
                        compatible and prior and engine.audit and engine.audit[-1]["eligible"]
                    )
                    query = engine.audit[-1]["first"] + 7 if compatible else None
                    screen.simulation(f, permitted, bool(permitted and combined))
                    t2 = clock()
                    frames.append(
                        dict(
                            seq=f.seq,
                            complete=f.complete_s,
                            tick=f.tick,
                            decoded=t0,
                            accepted=t1,
                            delivered=t2,
                            valid=permitted,
                            selected=bool(permitted and combined),
                            end=query,
                            geometry=compatible,
                            combined=combined,
                            original=prior,
                            reason=why,
                        )
                    )
                    display = f
                if end is None and task.done():
                    info = task.result()
                    end = clock()
                if end and ((display and display.seq == s.periods) or clock() - end > 0.5):
                    break
            info = task.result()
        finally:
            try:
                if reader is not None:
                    peak = reader.close()
            finally:
                decoder.close()
                engine.close()
    require(display is not None, "missing_live")
    out = dict(
        source=info,
        native=reader.stats,
        peak=peak,
        express=decoder.records,
        transport_error=decoder.failure,
        model_error=engine.failure,
        staged=dict(decoder.staged),
        method=method,
        decisions=engine.audit,
        retired=engine.retired,
        report=engine.report,
    )
    trace = dict(
        textures=frames,
        still=history,
        spans=[{k: getattr(v, k) for k in b.TIME_NAMES} for v in s.spans],
        ohx1_unlock=decoder.ends,
    )
    if hasattr(engine, "append_evidence"):
        engine.append_evidence(out, trace)
    deadline = clock() + 1.0
    while (not screen.records or screen.records[-1]["seq"] != display.seq) and clock() < deadline:
        sleep(0.005)
    return out, trace, display


def timing(stamp, t0=None, t1=None):
    series = np.asarray(stamp, dtype=float)
    ordered = len(series) > 1 and np.isfinite(series).all() and np.all(np.diff(series) > 0)
    if not ordered:
        return dict(ordered=False, ok=False)
    span = b.windows(series, t0, t1)
    internal = b.windows(series)
    return dict(
        ordered=True,
        minimum=span,
        internal=internal,
        gaps_ms=b.stats(np.diff(series)),
        ok=all((v[str(i)] or 0) >= 40 * i for v in (span, internal) for i in (1, 5, 10)),
    )


def assess(s, report, trace, display, screen, sample):
    started = report["source"]["start"]
    stopped = report["source"]["stop"]
    trace["browser"] = list(screen.records)
    js = [r for r in trace["browser"] if r["status"] == "draw"]
    require(len(js) > 1, "no_presentations")
    still = trace["still"]
    tx = np.asarray([v["first"] for v in trace["spans"]])
    live = trace["textures"]
    hand = [q["delivered"] for q in live]
    done = [r["browser_done"] * 0.001 for r in js]
    confirmed = np.asarray([r["ack"] for r in js])
    seq = [r["seq"] for r in js]
    all_ids = list(range(1, s.periods + 1))
    stop = max(stopped, confirmed[-1] + 1.0e-8)
    times = dict(
        source=timing(tx, started, stopped),
        host=timing(hand, started, max(stopped, hand[-1] + 1.0e-8)),
        browser=timing(done),
        ack=timing(confirmed, started, stop),
    )
    colors = sha256(
        np.frombuffer(palette(), "u1").reshape(-1, 4)[np.where(display.trusted, display.q, 0)]
    ).hexdigest()
    confirmed_at = {q["seq"]: q["ack"] for q in js}
    bands = []
    for first, neg in zip(s.starts, s.empty, strict=True):
        present = [w for w in live if first <= w["seq"] < neg and w["geometry"]]
        permitted = [w for w in present if w["valid"]]
        candidates = [w for w in live if neg <= w["seq"] < neg + 11]

        def observed(rows):
            if rows and rows[0]["seq"] in confirmed_at:
                return round(1000 * (confirmed_at[rows[0]["seq"]] - tx[first - 1]), 3)

        bands.append(
            dict(
                first=first,
                empty_seq=neg,
                n=len(present),
                diagnostic_draw_ms=observed(permitted),
                geometric_result_ms=(
                    round((present[0]["accepted"] - tx[first - 1]) * 1000, 3) if present else None
                ),
                geometry_complete=(
                    [w["seq"] for w in present] == list(range(present[0]["seq"], neg))
                    if present
                    else False
                ),
                visible=len(permitted),
                retired=len(candidates) == 11
                and not any(w["valid"] or w["selected"] or w["geometry"] for w in candidates),
            )
        )
    latency = confirmed - [q["complete"] for q in js]
    fps = len(confirmed) / (stop - started)
    x = report["express"]
    checks = dict(
        no_packet_loss=report["source"]["count"]
        == report["native"]["packets"]
        == s.periods * w.LIVE + 3 * (ex.BATCH + 2),
        tx_clock=stopped - started + 1.0e-6 >= s.periods * b.PERIOD
        and np.min(np.diff(tx)) >= b.PERIOD - 1.0e-6,
        sequences=[q["seq"] for q in live] == all_ids == seq,
        unique_patterns=len(set(s.crcs)) == 44,
        chronological=all(
            q["tick"] == b.tick(q["seq"])
            and q["browser_done"] >= q["browser_call"] >= q["browser_read"]
            and q["ack"] >= q["sent"] >= q["opened"] >= q["complete"]
            for q in js
        ),
        bounded=max(latency) < 0.120,
        fps=fps >= 40.0 and all(k["ok"] for k in times.values()),
        picture=sample[0] == "#" + str(s.periods)
        and sample[1] == colors
        and sample[2:4] == [1280, 720],
        history=(
            [t["seq"] for t in still] == [a + k for a in s.starts for k in range(8)]
            and len(x) == 3
            and all(
                r["join"].get("complete") == 1 and r["join"]["matched"] == 8 and "released_s" in r
                for r in x
            )
        ),
        no_error=report["transport_error"] is None and report["model_error"] is None,
        decisions=len(report["decisions"]) == 3 and report["report"] is not None,
        empty=all(k["retired"] for k in bands)
        and ("未确认当前箱体" in sample[-1] or "没有新帧" in sample[-1]),
        no_stale=all(not q["valid"] or q["geometry"] and q["original"] for q in live)
        and all(not q["selected"] or q["valid"] and q["combined"] for q in live),
    )
    joint = report["report"] or {}
    geometry = all(o["geometry_complete"] for o in bands) and joint.get("accepted", False)
    permitted = geometry and joint.get("eligible", False) and all(o["visible"] for o in bands)
    report.update(
        checks=checks,
        draws=len(seq),
        picture_hash=colors,
        sample=sample,
        templates=len(set(s.crcs)),
        min_rates=times,
        elapsed_s=stop - started,
        fps=fps,
        rolling_ok=all(checks.values()),
        events=dict(screen.events),
        issued=[q["seq"] for q in live if q["selected"]][:6],
        bands=bands,
        pose_diagnostics=geometry,
        display_consistent=permitted,
        first_to_ack_ms=b.stats(confirmed - tx[np.asarray(seq) - 1]),
        receive_to_ack_ms=b.stats(latency),
        worker_check_ms=b.stats([q["accepted"] - q["decoded"] for q in live]),
        complete_to_websocket_ms=b.stats([q["sent"] - q["complete"] for q in js]),
    )


def sources():
    files = driver.sources()
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if not name:
            continue
        p = Path(name)
        if p.suffix == ".py" and p.is_relative_to(b.ROOT) and p.exists():
            files[p.relative_to(b.ROOT).as_posix()] = b.digest(p)
    for file in [
        b.BASE / "smooth/present.js",
        b.BASE / "clocked/clock.js",
        HERE / "optical_source.py",
        Path(__file__),
    ]:
        files[file.relative_to(b.ROOT).as_posix()] = b.digest(file)
    return files


def main():
    p = ArgumentParser()
    p.add_argument("suite")
    p.add_argument("seal")
    p.add_argument("block", type=int)
    p.add_argument("--mode", choices=("extent", "translation", "upright"), default="extent")
    p.add_argument("--minute", action="store_true")
    p.add_argument("--capture-clock", action="store_true")
    p.add_argument(
        "--dedicated-sender",
        action="store_true",
        help="Independent synthetic source using one CPU thread, same quotas, no catch-up.",
    )
    args = p.parse_args()
    b.cv2.setNumThreads(1)
    free = b.memory()
    lib = ex.build()
    src = Optical(lib, args.suite, args.seal, args.block, 2500 if args.minute else 720)
    dest = b.ROOT / ".sim_out/v20/multi_chain" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    require(dest.resolve() == dest, "redirected")
    dest.mkdir(parents=True, exist_ok=False)
    before = sources()
    print(dest, free, flush=True)
    renderer = Clocked if args.capture_clock else SmoothLatest
    with renderer(synthetic=True, audit=True) as screen, browser(screen) as read:
        result, trace, last = run(src, screen, args.mode, hardware_timer=args.dedicated_sender)
        sample = json.loads(read("sample"))
    assess(src, result, trace, last, screen, sample)
    result.update(
        short=not args.minute,
        physical=False,
        metric_authorized=False,
        synthetic=True,
        blind=False,
        sender=b.digest(lib),
        version=before,
        unchanged=all(b.digest(b.ROOT / k) == v for k, v in before.items()),
        inputs=src.inputs,
        signature=b.emit(dest / "trace.json", trace),
        args=vars(args),
        grid=src.grid_sha,
    )
    result["minute_transport"] = args.minute and result["rolling_ok"] and result["unchanged"]
    print("REPORT", b.emit(dest / "summary.json", result))
    print(
        result["fps"],
        result["draws"],
        [d["minimum"] for d in result["min_rates"].values() if "minimum" in d],
        "age",
        result["receive_to_ack_ms"],
    )
    print(result["transport_error"], result["model_error"], result["decisions"])
    print(result["bands"], (result["report"] or {}).get("eligibility_reason"))
    print(
        "transport",
        result["minute_transport"],
        "geometry",
        result["pose_diagnostics"],
        "eligible",
        result["display_consistent"],
        [k for k, v in result["checks"].items() if not v],
    )
    require(
        result["unchanged"] and (not args.minute or result["minute_transport"]), "minute_chain_checks"
    )


if __name__ == "__main__":
    main()
