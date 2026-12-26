"""Witness every admitted frame against C1/D1. No photos or points are saved."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import threading
import time

from dev_roll import require
from dev_pixels import sha, stamp, get, store, RESULTS
from geometry_v11.v19 import osr3_live as cloud_input
from qualification_mix42 import decode
from camera_policy import parser_for
import camera_policy
import bringup as bench


def session(name):
    """Use this trial explicitly. A historical activation is never substituted."""
    require(re.fullmatch(r"proof19_\d{8}_\d{6}_\d{6}", name), "proof name")
    d = RESULTS/name
    require(d.resolve(strict=True) == d, "proof folder")
    start, summary = get(d/"start.json"), get(d/"summary.json")
    timing = get(d/"timing.json")
    binding, geom, grid = decode(summary["binding"]["wired"])
    require(summary["binding"] == binding == start["binding"] and summary["hardware_matches"]
            and summary["matched"] == summary["validated"] == timing["validated"] >= 120
            and not summary["hardware_errors"] and not timing["failure"]
            and summary["timing"] == sha(d/"timing.json") and start["audit"] == sha(Path(bench.__file__))
            and start["receiver"] == cloud_input.versions(start["reader"], binding["transport"])
            and timing["start"] == sha(d/"start.json") and timing["evidence"] == sha(d/"numeric.json"),
            "invalid UART and UDP evidence")
    if re.fullmatch(camera_policy.PATTERN, binding["run"]):
        require(start["reader"] == "iocp" and start["entry"] == sha(Path(__file__)),
                "MIX42 audit path changed")
        evidence = get(d/"numeric.json")
        require(len(evidence["rows"]) == timing["validated"]
                and not camera_policy.osr3_issues(evidence["rows"], timing, summary)
                and summary.get("sensor", {}).get("capture_class") == 42
                and timing["spool"].get("readers") == start["receiver"]
                and timing["spool"].get("format") == "OSR3"
                and timing["spool"].get("bytes_per_packet") == 1424, "changed sensor or reader evidence")
    binding.update(receive_proof=sha(d/"summary.json"), signed_external=False)
    return binding, geom, grid


def run(wired, seconds=16, reader="iocp", uart="COM9"):
    require(8 <= seconds <= 300, "8..300 seconds")
    binding, geom, grid = decode(wired, full=True)
    mode = binding["transport"]
    if re.fullmatch(camera_policy.PATTERN, binding["run"]):
        require(reader == "iocp", "MIX42 requires the approved IOCP receiver")
    bench.diagnostic_port(uart)
    d = RESULTS/("proof19_"+stamp())
    require(d.resolve() == d, "evidence path")
    d.mkdir()
    print(d.name, mode, reader, flush=True)
    start = store(d/"start.json", dict(binding=binding, reader=reader, seconds=seconds,
                  receiver=cloud_input.versions(reader, mode), entry=sha(Path(__file__)), audit=sha(Path(bench.__file__))))
    stop, ready = threading.Event(), threading.Event()
    packets, problem, rows, samples = [], [], [], []
    parser = parser_for(binding)
    thread = threading.Thread(target=bench.read_uart, args=(uart, stop, ready, packets, parser, problem),
                              name="c1_d1", daemon=True)
    fifo = deque()
    peak = 0

    def submit(f):
        nonlocal peak
        if len(fifo) >= 48:
            raise RuntimeError("live audit capacity")
        fifo.append(f)
        peak = max(peak, len(fifo))

    thread.start()
    try:
        require(ready.wait(5.) and not problem, "no diagnostic port")
        with ThreadPoolExecutor(max_workers=4, thread_name_prefix="wire_check") as pool:
            audit = bench.OrderedAudit(pool, geom, samples, 12)
            with cloud_input.live(geom, grid, reader=reader, transport=mode, on_frame=submit) as rx:
                begin = time.perf_counter()
                while not rx.closed and time.perf_counter()-begin < seconds:
                    rows.extend(rx.drain()[0])
                    if fifo:
                        audit.add(fifo.popleft())
                    else:
                        time.sleep(.001)
                elapsed = time.perf_counter()-begin
            rows.extend(rx.drain()[0])
            while fifo:
                audit.add(fifo.popleft())
            audit.finish()
    finally:
        stop.wait(.25)
        stop.set()
        thread.join(3.)
        if thread.is_alive():
            problem.append("UART_timeout")
    evidence = store(d/"numeric.json", dict(rows=rows, samples=samples, serial=packets, problem=problem))
    spool = rx.details()
    spool.setdefault("recoveries", 0)
    timing = dict(start=start, elapsed=elapsed, counts=dict(rx.dec.counts), validated=rx.dec.validated,
                  peak=rx.high_water, spool=spool, failure=rx.failure, evidence=evidence, fifo_peak=peak,
                  audit_workers=4, audit_pending_peak=audit.high)
    store(d/"timing.json", timing)
    summary = bench.check(binding, rows, samples, packets, parser.counters, problem, timing)
    camera_policy.audit(binding, rows, timing, summary)
    summary["timing"] = sha(d/"timing.json")
    store(d/"summary.json", summary)
    print("Matched", summary["matched"], "/", summary["validated"], "errors", summary["hardware_errors"],
          "reader", rx.failure, "UDP", summary["udp"])
    print("Telemetry", summary["rate"], "driver", {k: spool.get(k) for k in
          ("lag_ms", "relay", "validate_ms_p50_p95_max", "holes_at_rollover")})
    print("Sensor", {k: (s.get("p50") if isinstance(s, dict) else s) for k, s in summary["sensor"].items()
                     if k in ("skew_lines","trusted_pct","invalid_pct","probe_ms","xyz_points",
                              "mean_l","mean_r","commit_ms","location_ms","alert_ms")})
    return dict(summary, proof_name=d.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("wired")
    parser.add_argument("--seconds", type=int, default=16)
    parser.add_argument("--uart", default="COM9")
    parser.add_argument("--reader", choices=("iocp", "direct", "wide"), default="iocp")
    require(run(**vars(parser.parse_args()))["hardware_matches"], "unproven data path")
