"""Continuous local diagnostic with one solver and no cross-box carryover.

Each turn is an independent three-stop hypothesis. A missing target can only
end a round after the selector and the independent motion worker both see
clear support. Transport errors terminate the stream, not just the round.
"""
from collections import deque
from dataclasses import dataclass

from . import Session
from .. import trackproof as tp
from ..trackproof.contract import next_stamp, need


CLEAR = 12
REPLAY = 4096


@dataclass(frozen=True)
class Decision:
    epoch: int
    seq: int
    single: bool
    joint: bool
    reason: str


def clear_to_change(s):
    """The producer thread never waits for a queued image or an unfinished fit."""
    t = s.track
    if (s.failure or t.failure or not s.count or s.timeline.latest or s.armed is not None
            or s.future is not None or len(s.audit) != s.count
            or s.count != len(s.timeline.entries) or len(s.log)<CLEAR
            or s.log[-1][0] < s.timeline.wait
            or any(row[1:3] != ("no_target",0) for row in s.log[-CLEAR:])):
        return False
    # Drain completed work on the producer, exactly as Motion.push does.
    # An unobserved exposure, lost floor, clutter or stale worker is not clear.
    while t.queue and t.queue[0].done():
        t._pop()
    t._poll()
    return (not t.failure and not t.queue and t._proof is None and len(t.path)==len(s.log)
            and all(row[0]==step[0] and row[1] is None and row[4]=="no_foreground"
                    for row,step in zip(t.path[-CLEAR:], s.log[-CLEAR:],strict=True)))


def summary(s, epoch):
    """Image-free counters. Never retain a session, full model or pending future."""
    track, plan = s.track,s.report or {}
    evidence = track.evidence or {}
    usage = plan.get("identity_usage") or {}
    return dict(epoch=epoch, first=s.first_seq, last=s.timeline.seq,
                requests=[r.issued for r in s.timeline.entries],
                retired=[r.retired for r in s.timeline.entries],
                observed=len(s.log), tracked=len(track.path),
                joined=len(s.audit), joint=len(track.permits),
                decision=plan.get("reason"), motion=evidence.get("reason"),
                plan=plan.get("detail",{}).get("frozen"),
                peak_child_bytes=usage.get("peak_bytes",0),
                failure=s.failure or track.failure, metric_authorized=False)


class Series:
    """Feed frames as received. The callback handles (epoch, local stop, real seq).

    A receipt echoes the local epoch as well as the unmodified source IDs.
    History CRCs are still supplied by the sender. No relabelled frame may
    fill a new stop after the previous round's compact record is retained.
    """
    def __init__(self, profile, camera, *, source, grid_sha, authorize, confirmed, same_support,
                 first_seq=1, packed=False, isolated_identity=False):
        tp._header(profile,camera,grid_sha,source)
        self.profile = profile
        self.camera = dict(camera)
        self.source = source
        self.grid_sha = grid_sha
        self.options = dict(confirmed=confirmed,same_support=same_support,
                            packed=packed,isolated_identity=isolated_identity)
        self.issue = authorize
        self.epoch = 0
        self.previous = self.failure = None
        self.closed = False
        self.records = deque(maxlen=16)
        self.recent = deque()
        self.seen = set()
        self._start(first_seq)

    def _start(self, first):
        epoch = self.epoch+1
        key = tp.digest(dict(sequence=self.source,epoch=epoch,first=first))
        self.active = Session(self.profile,self.camera,source=key,grid_sha=self.grid_sha,
                              mode="extent",fixed=False,rebin=True,first_seq=first,
                              native_crc={},live_crc={},**self.options,
                              authorize=lambda generation,seq: self.issue(epoch,generation,seq))
        self.epoch = epoch

    def _retire(self):
        session = self.active
        session.close()
        self.records.append(summary(session,self.epoch))
        self.failure = self.failure or session.failure or session.track.failure

    def _stop(self, exc):
        self.failure = self.failure or str(exc)[:96] or "series_cut"
        self.active.cut(self.failure)
        raise ValueError(self.failure) from exc

    def _remember(self, channel, crc):
        key = channel,crc
        need(key not in self.seen, "series_replay")
        self.seen.add(key)
        self.recent.append(key)
        if len(self.recent)>REPLAY:
            self.seen.remove(self.recent.popleft())

    @property
    def live_crc(self):
        return self.active.live_crc

    @property
    def native_crc(self):
        return self.active.native_crc

    def live(self, f, record=None):
        need(not self.closed and not self.failure, "series_closed")
        try:
            mark = tp.mark(f)
            need(mark.profile == self.profile, "series_profile")
            if self.previous is not None:
                next_stamp(self.previous,mark)
                need(mark.seq == self.previous.seq+1, "series_rollover")
            self._remember("live", mark.crc)
            if clear_to_change(self.active):
                need(record is None, "history_during_change")
                self._retire()
                need(not self.failure, self.failure or "retirement")
                self._start(f.seq)
            if record is not None:
                need(record["epoch"]==self.epoch, "wrong_epoch")
            s = self.active
            valid,joint,prior,reason = s.live(f,record)
            need(not s.failure and not s.track.failure,s.failure or s.track.failure or "tracker")
            measured = s.publishable(valid,prior)
            self.previous = mark
            return Decision(self.epoch,f.seq,bool(measured and not joint),
                            bool(measured and joint),reason)
        except tp._REJECT as exc:
            self._stop(exc)

    def still(self, f, receipt):
        need(not self.closed and not self.failure, "series_closed")
        try:
            need(receipt["epoch"]==self.epoch and receipt["first"]>=self.active.first_seq,
                 "wrong_epoch")
            self._remember("history",f.crc)
            self.active.still(f,receipt)
            need(not self.active.failure,self.active.failure or "history_cut")
        except tp._REJECT as exc:
            self._stop(exc)

    def close(self):
        if not self.closed:
            self.closed = True
            self._retire()
            self.previous = self.issue = None
            self.active = None
            self.seen.clear()
            self.recent.clear()
