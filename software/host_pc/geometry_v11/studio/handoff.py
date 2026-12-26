"""At most one undelivered E99 exposure. No clock-based resampling or backfill."""
from collections import Counter
from . import cadence
from ..dashboard import tag


def consecutive(a, b):
    if not a or not b or a[0] != b[0]:
        return False
    f, g = a[1], b[1]
    return (f["cfg_epoch"] == g["cfg_epoch"] == 99
            and f["calib_id"] == g["calib_id"] and f["generation"] == g["generation"]
            and (g["frame_id"]-f["frame_id"]) & 0xffffffff == 1
            and cadence.interval((g["certificate"]["tick"]-f["certificate"]["tick"])
                                 & 0xffffffffffffffff, 1, 42))


def clear(item):
    gen, f, m = item
    c = f["certificate"]
    return (m["live"] and m["origin"] == "hardware" and m["rx_generation"] == gen
            and m["key"] == tag(f) and c["loc_ok"] and not c["loc_error"]
            and f["xyz_count"] > 0 and not m["glare"] and cadence.binocular(m))


def safe_transition(a, b):
    # Never delay changed alerts or newly acquired/lost geometry. The receiver
    # always services sensors independently of how many viewers are connected.
    if not clear(a) or not clear(b):
        return False
    x, y = a[2], b[2]
    if x["level"] != y["level"] or x["sectors"] != y["sectors"]:
        return False
    left, right = x["solid"], y["solid"]
    if left.get("pose") or right.get("pose"):
        return False
    l, r = left["state"], right["state"]
    if l == r and l in ("live", "facets"):
        return left["initial"] == right["initial"]
    return (l in ("discovering", "waiting") and r in ("discovering", "waiting")
            and not x["tracking"]["stable"] and not y["tracking"]["stable"]
            and not x["surface"]["available"] and not y["surface"]["available"])


class Handoff:
    """Called only under Stream.ready. A slow subscriber cannot delay the others."""
    max_age = .052

    def __init__(self):
        self.before = self.anchor = None
        self.counts = Counter()

    def publish(self, current, newest):
        # The old anchor is a key only, not another 2.25 MB capture.
        if not consecutive(current, newest):
            self.before = self.anchor = None
            return
        self.anchor = self.before[2]["key"] if self.before else None
        self.before = current

    def choose(self, newest, after, now):
        if not newest or not after or newest[2]["key"] == after:
            return newest
        if after == self.anchor:
            old = self.before
            if not 0 <= now-old[1]["seconds"] < self.max_age:
                self.counts["expired"] += 1
            elif not safe_transition(old, newest):
                self.counts["transition"] += 1
            else:
                self.counts["adjacent"] += 1
                return old
        elif self.before and after == self.before[2]["key"]:
            self.counts["latest"] += 1
        else:
            self.counts["unrelated"] += 1
        return newest
