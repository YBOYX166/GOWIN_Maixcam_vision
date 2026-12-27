"""Causal 720p command and visibility ledger, independent of box dimensions.

A request is irrevocable. Withdrawal is immediate, including before STREAM
transport or a geometry job has finished. No failed stop can be replaced
in a session. The virtual control turnaround is a replay assumption, never
a hardware promise. A board caller must separately verify its own receipts.
"""

from dataclasses import dataclass, asdict
from . import Selector, Decision
from ...panels import need

LAG = 4  # request on LIVE n, mock reply after n+3, first exposure n+4
CLOSE = 90  # 8 + ceil(15840/192) periods including first
DRAIN = 7  # conservatively leave time to disclose and confirm the 8 images


@dataclass
class Request:
    generation: int
    issued: int
    first: int
    retired: int | None = None
    why: str | None = None

    def record(self, last):
        d = asdict(self)
        d["last"] = self.first + 10
        d["seal"] = self.first + CLOSE
        d["incomplete"] = last < d["seal"]
        d["stationary"] = last >= d["last"] and (self.retired is None or self.retired > d["last"])
        return d


class Timeline:
    """For a calibrated diagnostic stream, with the same timing on both passes."""

    def __init__(self, camera):
        self.selector = Selector(camera)
        self.entries = []
        self.first = self.seq = None
        self.failure = None
        self.latest = 0
        self.wait = 0

    def cut(self, reason):
        self.failure = self.failure or str(reason) or "cut"
        self.latest = 0
        self.selector.cut(self.failure)

    def available(self, seq):
        return not self.failure and len(self.entries) < 3 and seq >= self.wait

    def _observe(self, z):
        need(
            self.failure is None
            and isinstance(z, Decision)
            and (self.seq is None or z.seq == self.seq + 1),
            "wrong_order",
        )
        self.seq = z.seq
        if self.first is None:
            self.first = z.seq
        if self.latest and (not z.active or z.pulse):
            previous = self.entries[-1]
            previous.retired = z.seq
            previous.why = z.status
            self.latest = 0
        if z.pulse:
            need(self.available(z.seq) and z.active, "busy_history")
            start = z.seq + LAG
            self.wait = start + CLOSE + DRAIN
            self.latest = len(self.entries) + 1
            self.entries.append(Request(self.latest, z.seq, start))
        # Once hidden the former overlay cannot be made current by a delayed
        # solve, even if the object later returns to the same image location.
        return (z.seq, z.status, self.latest)

    def live(self, f):
        try:
            return self._observe(self.selector.observe(f, available=self.available(f.seq)))
        except ValueError as exc:
            self.cut(exc)
            raise

    def feed(self, seq, preview, q, conf, crc):
        try:
            return self._observe(
                self.selector.feed(seq, preview, q, conf, crc, available=self.available(seq))
            )
        except ValueError as exc:
            self.cut(exc)
            raise

    def snapshot(self):
        need(self.seq is not None, "no_live")
        return dict(
            first=self.first,
            last=self.seq,
            cut=self.failure,
            events=[e.record(self.seq) for e in self.entries],
        )
