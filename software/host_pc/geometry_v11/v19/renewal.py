"""Bounded, same-generation re-search for measured open surfaces only.

A nomination is allowed to challenge a new frame. None of the older
nomination's votes, corners, measurements or approval flags move into it.
"""
from dataclasses import dataclass
import time

import numpy as np

from .. import measure
from ..panels import need
from ..studio import cadence


def retryable(trace):
    """Only renew a specific physical hypothesis, never spin on a bare desk."""
    if trace.get("floor_error") != "weak_floor_consensus":
        return False
    wall = trace.get("walls_error")
    if wall == "unstable_wall":
        return True
    return (wall == "unresolved_uprights"
            and trace.get("facets_error") in ("ambiguous_border", "weak_optical_border",
                                               "ambiguous_silhouette", "no_exterior_step"))


@dataclass(frozen=True)
class Revisit:
    """A deadline shortcut on a disjoint burst. Carries no image or pose."""
    stamp: object
    crcs: frozenset
    serial: int
    continuity: int

    def ready(self, stamp, ring, serial, continuity, rate):
        gap = (stamp.number-self.stamp.number) & 0xffffffff
        ticks = (stamp.tick-self.stamp.tick) & 0xffffffffffffffff
        if not (len(ring)==8 and all(isinstance(f,dict) and isinstance(f.get("frame_id"),int)
                                     and isinstance(f.get("crc32"),int) for f in ring)):
            return False
        return (self.serial == serial and self.continuity == continuity
                and stamp.session == self.stamp.session and 8 <= gap < 64
                and cadence.interval(ticks, gap, rate)
                and all(((stamp.number-f["frame_id"]) & 0xffffffff) == 7-i
                        and f["crc32"] not in self.crcs for i,f in enumerate(ring)))


def observed(probe, job, serial, rate, stamp, frame, data, start):
    """Common frame and lifetime checks for both independent challenges."""
    count = (stamp.number-job.stamp.number) & 0xffffffff
    elapsed = (stamp.tick-job.stamp.tick) & 0xffffffffffffffff
    need(job.serial == serial and job.stamp.session == stamp.session
         and stamp.crc not in job.crcs and cadence.interval(elapsed, count, rate)
         and not any(a == stamp.eyes[0] or b == stamp.eyes[1]
                     for a,b in probe.eye_keys), "not_a_new_frame")
    need(0. <= start-job.submitted <= 4., "preview_expired")
    face = probe.challenge(data, frame)
    need(face["frame"] == measure.identity(frame) and
         time.perf_counter()-frame["seconds"] <= .20, "stale_result")
    uv = np.asarray((face["left"], face["right"]))
    need(uv.shape == (2,6,2) and np.isfinite(uv).all(), "invalid_facet")
    return face, uv


@dataclass(frozen=True)
class JointFrame:
    """At most one make-before-break challenge at the renewal boundary."""
    probe: object
    job: object
    prev_uv: np.ndarray
    exposure: object
    prior: float

    @classmethod
    def arm(cls, session, replacement):
        # A revalidated or quarantined nomination may not bridge a renewal.
        if (not session.preview or session.preview is replacement
                or session.preview_uv is None or session.preview_misses
                or session.recheck_left or session.recheck_used
                or session.preview_veto is None or len(session.recent) < 2
                or session.preview_id.continuity != session.continuity):
            return None
        prev, curr = session.recent[-2], session.recent[-1]
        if (curr.session != prev.session or ((curr.number-prev.number)&0xffffffff) != 1
                or session.preview_veto.number != prev.number):
            return None
        return cls(session.preview, session.preview_id, session.preview_uv,
                   curr, session.preview_veto.time)

    def current(self, serial, rate, stamp, frame, data, challenger):
        need(stamp == self.exposure and 0. < frame["seconds"]-self.prior <= .075, "renewal_gap")
        face, uv = observed(self.probe, self.job, serial, rate, stamp, frame, data, time.perf_counter())
        # Bidirectional six-corner agreement and the prior's own temporal
        # confirmation are both required. Only the prior's *new* face can
        # be published. The challenger still needs another exposure.
        need(np.linalg.norm(uv-self.prev_uv, axis=2).max() <= 1.5 and
             np.linalg.norm(uv-challenger, axis=2).max() <= 1.5, "renewal_disagreement")
        return dict(state="facets", initial=self.job.stamp.number, facet=face)
