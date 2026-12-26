"""At most one undelivered E99 exposure. No clock-based resampling or backfill."""
from collections import Counter
import numpy as np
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


def available(prev, generation, ring, now):
    """Use at most one waiting acquisition when two have just arrived together.

    The input is an immutable snapshot of the normal eight-slot ring. This
    never schedules a replay, sleeps for an earlier ID, or searches for a
    nonadjacent frame. A changed alert always goes straight to the newest.
    """
    if not prev or len(ring) < 3 or prev[0] != generation or prev[1] != tag(ring[-3]):
        return False
    a,b,c = ring[-3:]
    if not (0. <= now-c["seconds"] < .012 and
            a["seconds"] < b["seconds"] < c["seconds"] and
            now-b["seconds"] < .036):
        return False
    tokens = [(generation,f,None) for f in (a,b,c)]
    if not consecutive(*tokens[:2]) or not consecutive(*tokens[1:]):
        return False
    if len({f["crc32"] for f in (a,b,c)})!=3:
        return False
    prev_alert = (a["certificate"]["global_alert"], a["certificate"]["sectors"])
    for frame in (a,b,c):
        k = frame["certificate"]
        if (not k["loc_ok"] or k["loc_error"] or not cadence.line_ok(k) or
                not abs(k["skew_lines"])<=1. or frame["xyz_count"]<=0 or
                (k["global_alert"], k["sectors"])!=prev_alert):
            return False
    from .. import measure
    for frame in (b,c):
        # This prefilter cannot authorize any geometry. The selected input
        # will pass through the full ordinary, current-exposure chain.
        light=measure.describe(frame)
        if not cadence.binocular(light) or light["glare"]:
            return False
    for eye in ("raw_left","raw_right"):
        delta=b[eye][::6,::6].astype("i2")-c[eye][::6,::6]
        if abs(delta.mean())>4. or np.count_nonzero(abs(delta)>24)>delta.size//200:
            return False
    return True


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
