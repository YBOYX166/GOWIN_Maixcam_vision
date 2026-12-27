"""Opt-in reacquisition for the decoded local 720p diagnostic.

A short, verified loss aborts the entire round. No observation, motion
witness, still image or model from that round can seed the replacement.
The regular Series still treats all transport discontinuities as fatal.
"""
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from time import perf_counter

from .series import Series, Decision, summary
from .. import trackproof as tp
from ..trackproof.contract import PERIOD, need, next_stamp


@dataclass(frozen=True)
class Drain:
    epoch: int
    issued: int
    through: int
    empty: bool


def short_loss(a, b):
    """No wrap, camera change, timeout, stale packet or unmarked jump."""
    gap = b.seq-a.seq
    return (a.profile == b.profile and 2 <= gap <= 4 and b.segment == a.segment+1
            and 0 < b.complete_s-a.complete_s <= .120 and b.first_s >= a.complete_s
            and abs((b.tick-a.tick)/(gap*PERIOD)-1.) <= .006)


def finished(session):
    """Poll, never join a running fit or a motion proof on the LIVE path."""
    if session.future is not None and not session.future.done():
        return False
    track = session.track
    while track.queue and track.queue[0].done():
        track._pop()
    track._poll()
    return not track.queue and track._proof is None


class Reacquire(Series):
    """Single caller, bound to one simulated sender.

    detach(epoch, last_valid_seq) must discard pending local history and
    acknowledge the *actual* number of requests, synchronously or with a
    Future[Drain] behind its last queued job. The replacement still owes
    the original wire wait. No sender queue is shared between epochs.
    """
    def __init__(self, *args, detach, **kwargs):
        need(callable(detach), "missing_detach")
        self.detach = detach
        self.draining = False
        self._pending = self._expected = None
        self.losses = deque(maxlen=16)
        super().__init__(*args, **kwargs)

    def _revoke(self, mark):
        old = self.active
        need(not self.draining and not old.failure and not old.track.failure,
             "unsettled_loss")
        last = self.previous.seq
        req = len(old.timeline.entries)
        old.cut("loss_revoked")
        self._expected = Drain(self.epoch, req, last, True)
        self._pending = self.detach(self.epoch, last)
        self._acknowledged()
        self.draining = True
        self.losses.append(dict(epoch=self.epoch, last=last, revoked=mark.seq,
                                lost=mark.seq-last-1, wait=old.timeline.wait, restart=None))

    def _acknowledged(self):
        if self._expected is None:
            return True
        ack = self._pending
        if isinstance(ack, Future):
            if not ack.done():
                return False
            need(not ack.cancelled() and ack.exception() is None, "failed_drain")
            ack = ack.result()
        need(type(ack) is Drain and ack.empty is True and type(ack.epoch) is int
             and type(ack.issued) is int and type(ack.through) is int
             and ack == self._expected, "undrained_history")
        self._pending = self._expected = None
        return True

    def _discard(self):
        old = self.active
        old.close()
        rec = summary(old, self.epoch)
        self.records.append(rec)
        need(rec["failure"]=="loss_revoked", "unaccounted_abort")

    def _hold(self, mark, reason):
        self._remember("live", mark.crc)
        self.previous = mark
        return Decision(self.epoch, mark.seq, False, False, reason)

    def live(self, f, record=None, *, stage=None):
        """Optional stage(engine, f) binds history only after admission."""
        need(not self.closed and not self.failure, "series_closed")
        try:
            m = tp.mark(f)
            need(m.profile == self.profile, "series_profile")
            need(-.002 <= perf_counter()-m.complete_s < .120, "expired_live")
            need(("live", m.crc) not in self.seen, "series_replay")
            need(stage is None or record is None, "two_history_sources")
            if self.previous is not None:
                if short_loss(self.previous, m):
                    need(record is None, "receipt_across_loss")
                    self._revoke(m)
                    return self._hold(m, "loss_revoked")
                next_stamp(self.previous, m)
                need(m.seq == self.previous.seq+1, "series_rollover")
            if self.draining:
                need(record is None, "receipt_across_loss")
                if not self._acknowledged():
                    return self._hold(m, "draining_old_history")
                if not finished(self.active):
                    return self._hold(m, "draining_old_fit")
                self._discard()
                self._start(m.seq)
                self.active.timeline.wait = self.losses[-1]["wait"]
                self.losses[-1]["restart"] = m.seq
                self.draining = False
            if stage is not None:
                record = stage(self, f)
        except tp._REJECT as exc:
            self._stop(exc)
        return super().live(f, record)

    def still(self, f, receipt):
        if not self.closed and self.draining:
            self._stop(ValueError("history_after_revoke"))
        super().still(f, receipt)

    def close(self):
        if not self.closed:
            self.detach = self._pending = self._expected = None
        super().close()
