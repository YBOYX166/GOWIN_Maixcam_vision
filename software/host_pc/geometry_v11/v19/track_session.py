"""Opt-in stationary metrology plus current-only pose while the parcel moves.

Keep the existing session as sole owner of certificates, the receipt history,
time limits, queued work and dimensional release. A pose is never a box.
"""
import time
from weakref import ref

import numpy as np

from .. import measure
from ..panels import need
from . import acquire, session
from .track_remeasure import Measure, local_fold
from .track_rigid import Register, Search


# A failed correspondence is a reason to attempt a different registration.
# A confirmed occlusion, stale frame or disallowed acquisition is not.
SEARCH = frozenset(("different_surface", "changed_surface", "lost_binocular_edges",
                    "lost_second_surface", "moving_box", "poor_current_fit",
                    "outside_local_range", "no_translation_consensus", "asymmetric_motion"))


class Follow:
    """A single immutable key installed after at least two post-seed observations."""
    def __init__(self, session_, confirmed, data, result):
        self.parent = ref(session_)
        self.fixed = confirmed
        # A replay of the optical key must not become a new exposure after
        # it rolls out of the short per-session history.
        self.eye_keys = confirmed.eye_keys+(session_.recent[-1].eyes,)
        self.key = result["frame"]
        self.reg = Register(data[:2], confirmed.lock.engine, result["box"])
        self.measure = Measure(confirmed.lock)
        self.origin = np.asarray(result["box"]["corners"])
        self.clear()

    def clear(self):
        self.hint = self.origin
        self.event = self.rest = None
        self.parked = self.optical = None
        self.moving = False

    def project(self, data):
        owner = self.parent()
        start = time.perf_counter()
        owner.stats["reproject_attempts"] += 1
        try:
            retry = self.parked is not None
            if retry:
                # Freeze only the correspondence addresses after settling.
                # No old intensity, range, feature count or dimension may be
                # presented as a fresh observation. All nine variables refit.
                try:
                    box = self.measure.check(self.parked, data[:2], data[2], data[3])
                except measure.NUMERIC as exc:
                    self.parked = None
                    if str(exc) not in SEARCH:
                        raise
                else:
                    box["evidence"].update(self.fixed.provenance,
                                           track_route="stationary_reprojection")
                    owner.stats["parked_measured"] += 1
                    return box
            proposal = self.reg.propose(data[:2], self.hint)
            step = time.perf_counter()
            owner.stages["track_optical"].append((step-start)*1000.)
            # Do not retry a suspect stationary exposure under a second fit.
            need((self.moving and not retry) or proposal.metrics["step_px"] > 1.5,
                 "no_distinct_motion")
            box = self.measure.check(proposal, data[:2], data[2], data[3])
            box["evidence"].update(self.fixed.provenance)
            owner.stats["reproject_measured"] += 1
            owner.stages["track_measure"].append((time.perf_counter()-step)*1000.)
            self.moving = True
            self.optical = Search(proposal.corners, {})
            return box
        except measure.NUMERIC as exc:
            owner.routes["track_reject_"+str(exc)[:72]] += 1
            raise
        finally:
            owner.stages["track_attempt"].append((time.perf_counter()-start)*1000.)

    def challenge(self, data, frame):
        self.event = None
        if self.moving:
            # Failure is final for this exposure. Never try a second shape
            # after contradictory evidence has appeared in the newer view.
            box = self.project(data)
        else:
            try:
                box = self.fixed.challenge(data, frame)
            except measure.NUMERIC as exc:
                if str(exc) not in SEARCH:
                    raise
                box = self.project(data)
        owner = self.parent()
        view = np.asarray((box["left"], box["right"]))
        # Rotation about the optical centre can leave the centroid nearly
        # unchanged. Require the boundaries to settle as well as the centre.
        if owner.geometry is None:
            # After a dropped or rejected exposure, two old confirmations
            # must not turn the first recovered observation into metrology.
            owner.after_motion = True
            self.rest = None
        else:
            previous = owner.geometry[0]
            if self.rest is None:
                self.rest = previous
            fast = np.linalg.norm(view-previous, axis=2).max()
            crawl = np.linalg.norm(view-self.rest, axis=2).max()
            if fast > .65 or crawl > .90:
                owner.geometry = owner.rest_origin = self.rest = None
                owner.votes = 0
                owner.after_motion = True
                owner.stats["boundary_settling"] += 1
        if self.rest is None:
            self.rest = view
        self.hint = np.asarray(box["corners"])
        self.event = (frame["frame_id"], frame["crc32"], box)
        return box

    def preview(self, frame, data):
        number, checksum, box = self.event
        obs = box["evidence"]
        need(number == frame["frame_id"] and checksum == frame["crc32"] and box["fresh"],
             "wrong_pose_frame")
        need(np.count_nonzero(obs["measured"]) >= 2 and obs["lines"] >= 4 and
             obs["native_px"] < .3 and obs["contour_px"] < .82, "insufficient_pose")
        if "fold_gain_px" not in obs:
            obs["fold_gain_px"] = local_fold(self.fixed.lock.engine, data, obs)
        need(time.perf_counter()-frame["seconds"] <= .25, "late_pose")
        # Do not send dimensions, volume or an accuracy flag from the anchor.
        # All projected corners, including hidden ones, belong to this solve.
        return dict(frame=number, crc=checksum, measured_frame=number, key_frame=self.key,
                    initial=self.parent().stamp.number, fresh=True, hidden_inferred=True,
                    metric_ready=False, source=obs.get("track_route", "local_stereo"),
                    left=box["left"], right=box["right"], xyz=box["xyz"],
                    corners=box["corners"], evidence=dict(obs))


class Automatic(session.Automatic):
    """Same constructor as session.Automatic. A missing pose must be erased."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.open_faces and self.rate == 42 and self.geom.wire.epoch == 99:
            from . import change_kernel, pose_kernel
            self.pose_kernel = pose_kernel.connect()
            self.change_kernel = change_kernel.connect()

    def _process(self, ring, meta, data, now):
        before = self.live
        if isinstance(before, Follow):
            before.event = None
        result = super()._process(ring, meta, data, now)
        state = result["state"]
        if state == "live" and isinstance(self.live, acquire.Confirm):
            if self.live.guard is not None or time.perf_counter()-ring[-1]["seconds"] > .20:
                # An initially moving background requires its own original
                # non-overlap tests. It cannot borrow a moving-key exemption.
                return result
            start = time.perf_counter()
            try:
                self.live = Follow(self, self.live, data, result)
                self.stats["track_keys"] += 1
            except measure.NUMERIC as exc:
                self.routes["track_key_"+str(exc)[:72]] += 1
            self.stages["track_key"].append((time.perf_counter()-start)*1000.)
            if time.perf_counter()-ring[-1]["seconds"] > .25:
                self.stats["published"] -= 1
                self.shapes.pop()
                self.reset()
                return dict(state="unavailable", reason="stale_key")
        if self.live is before and isinstance(before, Follow):
            try:
                if state not in ("checking", "live"):
                    # An optical proposal can retry the previous search
                    # location, never an image or a reported measurement.
                    # The base session removes the key after three misses.
                    before.parked = before.optical = before.rest = None
                elif state == "live":
                    before.parked = before.optical
                elif state == "checking":
                    before.parked = None
                    if before.event is not None and len(self.recent) > 1:
                        seq = (self.recent[-1].number-self.recent[-2].number) & 0xffffffff
                        if seq == 1 and self.after_motion:
                            result["pose"] = before.preview(ring[-1], data)
                            self.stats["pose_exposures"] += 1
                            self.routes["pose_"+result["pose"]["source"]] += 1
            except measure.NUMERIC as exc:
                # The provisional frame failed its own depth proof. Remove
                # its vote rather than letting a later frame inherit it.
                why = str(exc)[:72]
                self.routes["pose_reject_"+why] += 1
                self.stats["effective_measurements"] -= 1
                self.stats["lost"] += 1
                self.votes = 0
                self.after_motion = True
                self.geometry = self.rest_origin = None
                self.live = self.thumbnail = None
                self.retry = now+.10
                self.reason = why
                return dict(state="lost", reason=why)
            finally:
                before.event = None
        return result

    def report(self):
        result = super().report()
        result["algorithm"] = "registered_v19_with_motion_pose"
        result["accelerated"] = self.kernels is not None
        if self.pose_kernel is not None:
            result["pose_kernel_sha256"] = self.pose_kernel.digest
        if self.change_kernel is not None:
            result["change_kernel_sha256"] = self.change_kernel.digest
        return result
