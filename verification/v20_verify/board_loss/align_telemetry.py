"""Offline v19 chain diagnosis. Run with Python -B -S and a chain_*.json basename.

Only sibling panel, wire and browser reports bound by the chain are used. No
station trace, raw traffic, photos, device access, selection or output files.
Times are relative to the browser window, in milliseconds. Discard intervals
are polling brackets. They cannot identify the packet or the affected frame.
RX possibilities use the exact first-longest-gap rule of flow_account.account.
They are per-ID possibilities, not independent choices. A539 lacks a checksum.
Scope is a short single-view report with <=1024 undrawn exposures and no
accepted exposure missing either witness. No individual RX trace is inferred.
"""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

if __package__:
    from .loss_summary import MASK, _healthy, _serial_index
else:
    from loss_summary import MASK, _healthy, _serial_index


ROOT = Path(__file__).resolve().parents[3] / ".sim_out" / "v19"
STAMP = r"[0-9]{8}_[0-9]{6}_[0-9]{6}"
FIELDS = {
    "chain": "browser health measured panel panel_sha source spatial_tool start station station_proof tool wire wire_sha",
    "panel": "browser c1 counts d1 illumination images samples start station unscored_pairs verified_monitor",
    "wire": "browser image_data samples start station",
    "browser": "mode images views scriptErrors shutdown",
}
TEXT_FIELDS = set("browser entry view panel panel_sha source spatial_tool start station "
                  "station_proof tool wire wire_sha keys spatial mode scene".split())


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def numeric(x):
    return type(x) in (float, int) and math.isfinite(x)


def matrix(rows, widths):
    check(type(rows) is list and rows and all(
        type(r) is list and len(r) in widths and all(numeric(v) for v in r)
        for r in rows), "invalid numeric telemetry")


def numeric_report(value, field=None):
    """Refuse raw data, including nested attachments, even in unused fields."""
    if type(value) is dict:
        for k, v in value.items():
            check(not re.search(r"(?:^|_)(?:raw|payload|image|images|capture|pixel|pixels|"
                                r"photo|blob|base64|frame_data)(?:_|$)", k, re.I)
                  or k in ("images", "image_data") and v is False
                  or k == "capture_gap" and type(v) is int and v >= 0, "raw data refused")
            numeric_report(v, k)
    elif type(value) is list:
        for item in value:
            numeric_report(item, field)
    elif type(value) is str:
        check(field in TEXT_FIELDS and len(value) <= 128, "non-numeric data refused")
    else:
        check(value is None or type(value) is bool or numeric(value), "invalid number")


def report(name, kind, digest=None):
    stamp = r"[0-9]{17}" if kind == "browser" else STAMP
    check(type(name) is str and re.fullmatch(kind + "_" + stamp + r"\.json", name),
          "expected a local report basename")
    path = ROOT / name
    check(path.resolve(strict=True) == path and path.is_file()
          and path.stat().st_size <= 2_000_000, "invalid report location or size")
    data = path.read_bytes()
    if kind != "chain":
        check(hashlib.sha256(data).hexdigest() == digest, "report digest mismatch")
    doc = json.loads(data.decode("utf-8-sig"))
    check(type(doc) is dict and set(doc) == set(FIELDS[kind].split()), "unsupported report")
    numeric_report(doc)
    if kind != "chain":
        check(doc["image_data" if kind == "wire" else "images"] is False, "image data refused")
    return doc


def rx_bounds(undrawn, no_commit, total, longest, end):
    """Exact RX status by offset when all accepted IDs had both witnesses.

    The first run reaching longest ends at end. Its members are mandatory.
    Earlier runs must be shorter. To maximize losses, insert a receipt at
    the latest optional position whenever the run would exceed its bound.
    This greedy interval cover leaves the most room for subsequent losses.
    Turning extra optional losses into receipts achieves every lower count.
    """
    check(no_commit <= undrawn and len(no_commit) <= total <= len(undrawn) <= 1024,
          "unsupported gap count or missing draw witness")
    if not total:
        check(longest == 0 and end is None, "unexpected receive gap")
        return set(), set()
    check(0 < longest <= total and type(end) is int, "missing receive gap")
    must = no_commit | set(range(end - longest + 1, end + 1))
    check(must <= undrawn and len(must) <= total, "inconsistent mandatory losses")
    ordered = sorted(undrawn)

    def possible(absent=None, received=None):
        if absent is not None and len(must) == total:
            return False
        previous = optional = -2
        start = receipts = 0
        for x in ordered:
            if previous + 1 != x:
                start = x
            previous = x
            if x == received:
                start = x + 1
                receipts += 1
                continue
            if x not in must and x != absent:
                optional = x
            if x - start + 1 > longest - int(x < end):
                if optional < start:
                    return False
                start = optional + 1
                receipts += 1
        return len(ordered) - receipts >= total

    check(possible(), "impossible receive history")
    free = undrawn - must
    certain = must | {i for i in free if not possible(received=i)}
    allowed = must | {i for i in free if possible(absent=i)}
    return certain, allowed


def draw_clock(trace, measured, samples):
    """Use the same minimum-RTT anchors and inner counters as verify_chain."""
    def anchor(series):
        matrix(series, (4,))
        check(len(series) >= 4 and all(a <= b and s == trace["before"][0][3]
                                      for a, b, _, s in series), "clock series mismatch")
        a, b, q, _ = min(series, key=lambda r: r[1] - r[0])
        return .0005 * (a + b), q, .0005 * (b - a)

    u, q, e = anchor(trace["before"])
    v, r, f = anchor(trace["after"])
    check(v > u and r > q and abs(r - q - v + u) < .05 and max(e, f) < .02
          and numeric(trace["start"]) and numeric(trace["duration"])
          and round(1000 * (max(e, f) + .00035), 4) == measured["anchor_uncertainty_ms"],
          "inconsistent time anchors")

    def host(t):
        return q + (r - q) * ((trace["start"] + t) / 1000 - u) / (v - u)

    begin, end = host(0), host(trace["duration"])
    matrix(samples, (6, 8))
    check(all(len(s) == len(samples[0]) and s[0] <= s[1] and
              all(type(i) is int and i >= 0 for i in s[2:6]) for s in samples)
          and all(x[1] <= y[0] for x, y in zip(samples, samples[1:])), "invalid wire samples")
    rows = [s for s in samples if begin <= s[0] and s[1] < end]
    nic = measured["nic"]
    check(len(rows) >= 2 and len(rows) == nic["intervals"] + 1, "wire window mismatch")
    intervals = []
    for x, y in zip(rows, rows[1:]):
        check(all(i <= j for i, j in zip(x[2:6], y[2:6])), "wire counters reset")
        if y[4] > x[4]:
            intervals.append([round(1000 * (x[0] - begin), 3),
                              round(1000 * (y[1] - begin), 3), y[4] - x[4]])
    check(len(intervals) == nic["intervals_with_discards"] and all(
        rows[-1][k] - rows[0][k] == nic[name] for k, name in enumerate(
            ("bytes_received", "packets_received", "driver_discards", "receive_errors"), 2)),
        "wire totals mismatch")
    times = trace["times"]
    check(type(times) is list and len(times) == len(trace["ids"])
          and all(numeric(t) and 0 <= t < trace["duration"] for t in times)
          and all(a <= b for a, b in zip(times, times[1:])), "invalid draw times")
    return [round(1000 * (host(t) - begin), 3) for t in times], intervals


def analyse(measured, panel, trace, samples):
    flow, counters = measured["exposure_flow"], measured["panel"]
    check(all(type(v) is int and v >= 0 for k, v in flow.items()
              if k not in ("uart_all", "until_frame"))
          and (flow["until_frame"] is None or type(flow["until_frame"]) is int
               and 0 <= flow["until_frame"] <= MASK), "invalid flow counters")
    first, last, n = flow["first"], flow["last"], flow["span"]
    check(0 <= first <= MASK and 0 <= last <= MASK
          and n == ((last - first) & MASK) + 1 <= 64000, "invalid exposure interval")

    def pos(fid):
        return (fid - first) & MASK

    def ids(offsets):
        return [(first + x) & MASK for x in sorted(offsets)]

    c1, d1, pairs = panel["c1"], panel["d1"], panel["unscored_pairs"]
    draws = trace["ids"]
    check(all(type(row) is list and row and len(row) <= 70000
              for row in (c1, d1, pairs, draws)), "invalid telemetry array")
    matrix(pairs, (7,))
    commits = [_serial_index(row)[0] for row in (c1, d1)]
    pair, faults = _serial_index(pairs, pairs=True)
    check(not faults and len(pairs) == panel["counts"]["unscored"], "ambiguous A539 records")
    jumps = [sum(((b - a) & MASK) != 1 for a, b in zip(s, s[1:])) for s in (c1, d1)]
    duplicates = [len(s) - len(set(s)) for s in (c1, d1)]
    sequence = int(any(jumps) or any(duplicates))
    check(sequence == counters["issues"].get("sequence", 0), "sequence flag mismatch")
    both = commits[0].keys() & commits[1].keys()
    check(len(both) == counters["c1_d1"] and not _serial_index(draws)[1]
          and draws[0] == first and draws[-1] == last and len(draws) == flow["drawn"]
          and all(pos(a) < pos(b) for a, b in zip(draws, draws[1:])), "invalid draw IDs")
    domain = set(range(n))
    no_commit = domain - {pos(i) for i in both}
    undrawn = domain - {pos(i) for i in draws}
    missing = flow["missing_before_accept"]
    check(flow["uart_common"] == n - len(no_commit) and flow["uart_all"] is (not no_commit)
          and flow["accepted"] + missing == n
          and flow["analysed"] + flow["skipped_analysis"] == flow["accepted"]
          and flow["drawn"] + flow["skipped_render"] == flow["analysed"], "flow mismatch")
    check(missing == len(no_commit) + flow["uart_unreceived"],
          "cannot reconstruct gaps when a receipt lacks both witnesses")
    end = flow["until_frame"]
    certain, allowed = rx_bounds(undrawn, no_commit, missing, flow["longest_receive_gap"],
                                 None if end is None else pos(end))
    draw_ms, discards = draw_clock(trace, measured, samples)
    brackets = [[a, b, draw_ms[k], draw_ms[k + 1]]
                for k, (a, b) in enumerate(zip(draws, draws[1:])) if pos(b) != pos(a) + 1]
    corroborated = set()
    for i in ids(no_commit):
        x, y = pair.get(i), pair.get((i + 1) & MASK)
        if (i not in commits[0] and i not in commits[1] and x and y and _healthy(x)
                and _healthy(y) and x[3] == y[3] and ((y[4] - x[4]) & MASK) == 1):
            corroborated.add(pos(i))
    return dict(session_sequence=sequence, session_c1_d1_jumps=jumps,
                session_c1_d1_duplicates=duplicates, span=n, uart_all=not no_commit,
                uart_gaps=ids(no_commit), both_absent_lost_plus_one=ids(corroborated),
                paired_samples=sum(pos(i) < n for i in pair),
                rx_missing_certain=ids(certain), rx_missing_ambiguous=ids(allowed - certain),
                ambiguous_rx_missing_count=missing - len(certain),
                accepted_not_drawn_certain=ids(undrawn - allowed),
                skipped_analysis=flow["skipped_analysis"], skipped_render=flow["skipped_render"],
                draw_brackets_ids_ms=brackets, anchor_uncertainty_ms=measured["anchor_uncertainty_ms"],
                discard_brackets_ms_count=discards)


def inspect(name):
    chain = report(name, "chain")
    panel = report(chain["panel"], "panel", chain["panel_sha"])
    wire = report(chain["wire"], "wire", chain["wire_sha"])
    browser = report(chain["browser"], "browser", chain["source"])
    check(all(doc[k] == chain[k] for doc in (panel, wire)
              for k in ("browser", "station", "start")), "unrelated reports")
    check(len(chain["measured"]) == len(browser["views"]) == 1
          and not browser["scriptErrors"], "need one verified view")
    measured, trace = chain["measured"][0], browser["views"][0]["trace"]
    check(measured["view"] == trace["view"] and not trace["errors"] and not trace["mismatched"],
          "browser view mismatch")
    return analyse(measured, panel, trace, wire["samples"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -B -S align_telemetry.py chain_YYYYMMDD_HHMMSS_ffffff.json")
    try:
        print(json.dumps(inspect(sys.argv[1]), separators=(",", ":"), allow_nan=False))
    except (OSError, ValueError, OverflowError, TypeError, IndexError, KeyError, RecursionError):
        sys.exit("Rejected unsupported, inconsistent or unavailable telemetry.")
