"""One-shot OHX1 receiver with early release of LIVE image buffers.

The original packet decoder, exposure checks, repair jobs and Join stay in
force. Only the order of recording LIVE proofs changes. Each proof is accepted
before the corresponding original frame goes to the restore worker.
"""
from time import perf_counter

from .. import wire
from ..compact.receiver import History, need
from ..link import Join


def _finish(proofs, jobs):
    """Only the single restore worker owns proofs after seal()."""
    start = perf_counter()
    times, result = [], None
    for job in jobs:
        still, elapsed = job.result()
        result = proofs.accept(still)
        times.append(elapsed)
    need(result is not None and len(result) == 8 and not proofs.records and
         proofs.counts["matched"] == 8 and proofs.counts["complete"] == 1, "join")
    return result, proofs, times, (perf_counter()-start)*1000.


class RollingHistory(History):
    """Same constructor and admission policy as the ordinary History."""

    def begin(self, fence, history_reply, now):
        if not super().begin(fence, history_reply, now):
            return False
        self._proofs = Join(self.profile, self.period)
        return True

    def _release(self):
        self._proofs = None
        super()._release()

    def _attach(self, live):
        n = (live.seq-self.first) & wire.MASK32
        if n < 8:
            # The ingress _live already required read-only images and an
            # unbroken clock. Join takes only identity, CRC and arrival time.
            need(self._proofs is not None and n not in self.bound, "live_gap")
            self._proofs.accept(live)
        super()._attach(live)

    def _schedule(self, n):
        super()._schedule(n)
        slot = self.pending[n]
        if slot is not None and slot.job is not None and self.bound.get(n) is not None:
            # The job still owns the original arrays for all pixel checks.
            # The slot retains packet bytes to reject conflicting late copies.
            self.bound[n] = None

    def seal(self, status_reply, now):
        if self.phase != "receiving":
            return False
        try:
            self._clock(now)
            self._status(status_reply, True)
            p = self._proofs
            need(len(self.bound) == 8 and all(t and t.job for t in self.pending), "incomplete")
            need(p is not None and len(p.records) == p.counts["live"] == 8 and not p.segment
                 and all(v is None for v in self.bound.values()), "live_gap")
            self.final = self.pool.submit(_finish, p, tuple(t.job for t in self.pending))
            self._proofs = None
            self.phase = "sealed"
            return True
        except ValueError as exc:
            self.cut(exc)
            return False
