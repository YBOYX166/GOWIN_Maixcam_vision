"""Replay synthetic write events at 125 MHz. No input pictures or device access."""
from bisect import bisect_right
import json

import board19_osr3_stage as design
from board19_pacing import burst, parse, schedule, score
from board19_pins import check

SOURCE = design.OUT / "board19_arrivals_20261226_110537_710196_s1"
TRACE = "169e1c6b5d58c972bb69c6c6b913c0b7ad097469a85e2398f223e518ccd87fff"
PACING = "4d48473d29631ede5674b95deccea47a4261356f7a22cb8da00bd5c0d178ae56"
FRAME = 640 * 480
GRANT_TO_WIRE = 90
MIN_INTERVAL = 1582


def expected():
    saved = json.loads(design.pinned(SOURCE / "pacing.json", PACING))
    events = parse(design.pinned(SOURCE / "trace.txt", TRACE))
    check(saved["trace"] == TRACE and saved["simulation"] is True and saved["hardware"] is False
          and score(events, 192, 1744, 4) == saved["runs"][0] and saved["acceptance"] is True
          and len(events["TX"]) == 8000, "OSR1 grant control changed")
    commits = {i: tick for i, tick, _ in events["OK"]}
    check(sorted(commits) == [FRAME * i for i in range(1, 6)], "incomplete commit series")
    # 288 does not divide VGA. Restart the slot phase at each raster.
    writes = [tick if i % FRAME else commits[i] for i, tick, _ in events["WR"]
              if (i % FRAME) % design.PIXELS == 0]
    check(len(writes) == 5 * design.COUNT and writes[design.TAIL::design.COUNT] == list(commits.values())
          and all(a < b for a, b in zip(writes, writes[1:])), "tail cannot publish before commit")
    starts = schedule(writes, MIN_INTERVAL, design.PERIOD, design.HIGH)
    freed = [t + MIN_INTERVAL - 2 + 14 for t in starts]
    peak = max(i + 1 - bisect_right(freed, t) for i, t in enumerate(writes))
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    first = [s + GRANT_TO_WIRE for s in starts]
    tails = [first[i] + design.BYTES - writes[i] for i in range(design.TAIL, len(first), design.COUNT)]
    peak100, peak1m = burst(first, 100000), burst(first, 1000000)
    check(min(gaps) == design.PERIOD and peak < design.HIGH and peak100 <= 5 and peak1m <= 49
          and min(tails) > 0, "nominal pacing or FIFO budget")
    record = dict(synthetic=True, hardware=False, arrival_sha=TRACE, baseline_starts=len(events["TX"]),
                  starts=len(starts), min_ticks=min(gaps), max_ticks=max(gaps), predicted_peak=peak,
                  early=sum(gap < design.PERIOD for gap in gaps), peak_100us=peak100, peak_1ms=peak1m,
                  max_commit_to_end_us=max(tails) / 125, grant_to_wire=GRANT_TO_WIRE)
    return first, record


if __name__ == "__main__":
    print(json.dumps(expected()[1], sort_keys=True))
