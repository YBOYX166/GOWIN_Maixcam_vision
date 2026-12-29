"""Live 42 Hz observation adapter.

The 30 Hz observation file is a signed dependency of the offline 27-burst
evaluation. Keep those imports unchanged. Geometry, motion thresholds, reference
expiry and partial-pose handling must be the same for both profiles.
"""
import time
import secrets
from .. import dashboard as d, field_solve, measure as m, turn
from ..panels import need
from . import cadence, ground_link
from .inspection import Timed, face8, reconstruct


def estimate(stream, raw, cam, refs):
    """Use the live solver for registered V19 static bursts without a blank."""
    auto = getattr(stream, "auto", None)
    if (not refs and getattr(auto, "refinement", None) == "refine"
            and getattr(auto, "temporal_guard", False)):
        # Mirror only the already registered split lane. Capture, motion and
        # eight-frame identity checks have run before reaching this point.
        if (getattr(stream, "_registered", False) and getattr(auto, "open_faces", False)
                and cadence.speed(stream.geom) == 42):
            from ..v20.reentry import stationary
            return stationary.reconstruct(raw, cam)
        from ..v19 import precision_action
        return precision_action.reconstruct(raw, cam)
    return reconstruct(raw, cam, refs)


def evaluate(self, mode, gen, frames, request, *, comparison=None):
    geom = self.stream.geom
    need(cadence.speed(geom)==42, "wrong_capture_class")
    # A regular static shot (including a guided visit) may use the same
    # registered support policy as the one-shot search. Printed-face
    # matching, empty-room references and the adjacent-face pair still
    # require global stillness. No live geometry enters this decision.
    scoped = (mode == "measure" and comparison is None
              and getattr(getattr(self.stream, "auto", None), "auto_scope", False)
              and self.supports_target() and geom.wire.epoch == 99
              and not self.reference.active() and not self.first.active())
    if mode == "target":
        need(comparison is None and self.supports_target() and not self.reference.active()
             and not self.first.active() and self.series is None, "local_measure_only")
    if mode == "target" or scoped:
        from ..v19 import acquire
        raw, _ = acquire.verified(geom, frames)
        motion = None  # Decide the policy from these verified frames below.
    else:
        raw, motion = cadence.frames8(frames, geom)
    cam = m.camera(geom)
    last = frames[-1]
    meta = d.info(geom, last, 0., 0., {}, time.perf_counter())
    meta["frame"] = cadence.stamp(last, geom)
    result = dict(meta, capture_class=42, origin="inspection", live=False, request=request, mode=mode,
                  frames=[cadence.stamp(f, geom) for f in frames], motion=motion, box=None, rx_generation=gen,
                  face=None, outcome="rejected")
    first = ref = None
    if mode == "target" or scoped:
        from ..v20.reentry import stationary
        box, detail = stationary.target(raw, cam, self.stream.auto.rays)
        if detail.get("combined") in ("motion_at_object", "global_lighting_change",
                                      "broad_motion", "overlapping_motion"):
            raise ValueError("moved_surface")
        result.update(box=box, evidence=detail, boundary=detail.get("boundary"),
                      contact=detail.pop("contact", None), motion=detail.get("motion"))
        if box is not None:
            result.update(outcome="solid")
        elif (scoped and detail.get("support_policy") == "whole_frame"
              and detail.get("combined") != "repeated_eye"):
            # A globally still burst may still describe a single face.
            # Never turn a motion veto into a partial pose or a second solve.
            try:
                face, _ = face8(frames, cam)
                result.update(face=face, outcome="surface")
            except m.NUMERIC as exc:
                detail["face"] = str(exc)[:80]
    elif mode == "reference":
        blank = field_solve.Background(raw, cam)
        ref = ground_link.Reference.record(blank, last, gen, geom)
        result.update(outcome="reference", support=blank.old)
    elif mode in ("first", "adjacent"):
        face, points = face8(frames, cam)
        pose = turn.stable(points, cadence.stamp(last, geom), cam)
        turn.interval(pose, cam)
        result["face"] = face
        if mode == "first":
            first = dict(pose=pose, gen=gen, token=secrets.token_hex(12))
            result.update(outcome="first", token=first["token"])
        else:
            start = self.first.active()
            need(start, "expired_front")
            cadence.disjoint(start["pose"]["frame"], pose["frame"], start["gen"], gen)
            model = turn.pair(start["pose"], pose, cam, same_upright_adjacent=True)
            result.update(outcome="two_poses", box=dict(model["box"], method="two_poses"),
                          pair={k: model[k] for k in ("common_heights_mm", "base_difference_mm",
                                                      "observations", "corrections_mm")})
    else:
        held = self.reference.active()
        refs, warning = [], None
        if held:
            try:
                refs.append(held.checked(last, gen, cam))
            except ValueError as exc:
                warning = ground_link.reason(str(exc))
                if str(exc) != "reference_overlap":
                    with self.guard:
                        self.reference = Timed(None, 0.)
        if comparison is not None:
            from ..v20.reentry import stationary
            auto = getattr(self.stream, "auto", None)
            need(mode == "measure" and not refs and getattr(self.stream, "_registered", False)
                 and getattr(auto, "refinement", None) == "refine"
                 and getattr(auto, "temporal_guard", False), "compare_live_only")
            box, detail = stationary.reconstruct(raw, cam, compact=True, handoff=comparison)
        else:
            box, detail = estimate(self.stream, raw, cam, refs)
        check = detail.pop("ground", warning)
        if check is not None:
            result["ground"] = ground_link.attach(check, last)
        contact = detail.pop("contact", None)
        result.update(box=box, evidence=detail, boundary=detail.get("boundary"), contact=contact)
        if box is not None:
            result["outcome"] = "solid"
        elif detail.get("combined") != "repeated_eye":
            try:
                face, _ = face8(frames, cam)
                result.update(face=face, outcome="surface")
            except m.NUMERIC as exc:
                result["evidence"]["face"] = str(exc)[:80]
    return result, first, ref
