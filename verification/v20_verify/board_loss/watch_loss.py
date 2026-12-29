"""Exclusive COM9 status and OSR3 header diagnostic. Output aggregate JSON only."""
import argparse
import json
from pathlib import Path
import socket
import sys
import time

if __package__:
    from .loss_summary import HEAD, Headers, summarize
else:
    from loss_summary import HEAD, Headers, summarize


def _unchanged(sel, record):
    if sel.selected() != record:
        raise ValueError("station changed")
    sel.current_trial(record)


def _bind(sel, wire):
    record = sel.selected()
    sel.current_trial(record)
    binding, geom, _ = sel.session(record["proof"])
    profile = geom.wire
    if (record["transport"] != "OSR3" or binding["transport"] != "OSR3"
            or any(binding[k] != record[k] for k in ("wired", "run", "witness"))
            or binding["host_bridge"] != record["bridge"]
            or binding["receive_proof"] != record["summary"]
            or binding["capture_class"] != 42 or geom.capture_class != 42
            or binding["epoch"] != 99 or profile.epoch != 99
            or binding["wire_id"] != profile.calib_id
            or (profile.width, profile.height) != (640, 480)
            or wire.SOURCE[1] != 52010 or wire.HEAD.format != HEAD.format):
        raise ValueError("OSR3 E99/42 station mismatch")
    _unchanged(sel, record)
    return record, binding, Headers(profile.calib_id, profile.flags)


def _observe(sock, source, udp, seconds, clock=time.perf_counter):
    # The OS returns entire datagrams. Reuse a single buffer and read headers only.
    scratch = bytearray(65536)
    sock.settimeout(0.1)
    start = clock()
    try:
        while clock() - start < seconds:
            try:
                size, peer = sock.recvfrom_into(scratch)
            except socket.timeout:
                continue
            udp.push(scratch, size, peer == source)
        return clock() - start
    finally:
        scratch[:] = bytes(len(scratch))


def live(seconds):
    if type(seconds) is not int or not 1 <= seconds <= 120:
        raise ValueError("1..120 s")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v19_verify"))
    import selection as sel
    import panel_watch
    import udp_contest_v9 as wire
    from geometry_v11.isolated_input import bound_socket

    record, binding, udp = _bind(sel, wire)
    with panel_watch.Watch(binding) as watch:
        with bound_socket() as sock:
            elapsed = _observe(sock, wire.SOURCE, udp, seconds)
        time.sleep(0.24)  # Allow next A539 and delayed C1/D1 to arrive.
    _unchanged(sel, record)
    if (watch.failure or not watch.rows or len(watch.pairs) > watch.bus.cnt["unscored"]
            or len(watch.rows) != watch.bus.cnt["snapshots"]):
        raise ValueError("incomplete COM9 watch")
    report = summarize(udp, watch.pairs, watch.bus.c1, watch.bus.d1, watch.bus.cnt)
    return dict(report, udp_seconds=round(elapsed, 4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", required=True, type=int)
    args = parser.parse_args()
    try:
        result = live(args.seconds)
    except Exception as exc:
        # Do not emit exception details from NIC or serial libraries.
        raise SystemExit("Header diagnostic stopped (" + type(exc).__name__ + ")") from None
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
