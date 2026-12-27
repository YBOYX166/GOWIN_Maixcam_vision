"""Offline accepted pixel arrays -> independent upright poses -> common spans.

The entry point has no station object, path, angle labels, nominal dimensions
or measured range. Depth always comes from the current FPGA Q6 observations.
"""
from hashlib import sha256

import cv2
import numpy as np

from udp_contest_v9 import DTYPE
from geometry_v11 import field_corner, field_rim, field_solve, fixed_session, measure
from geometry_v11.field_lab import background, floor
from geometry_v11.panels import need
from geometry_v11.quality import cloud_profile, repeat_projection, replicate, visibility
from geometry_v11.studio import inspection
from geometry_v11.v20 import association, multiview

SCOPE = "osc9_e99_fixed_three_views"


def pixels(views, cam):
    need(isinstance(cam, dict) and set(cam) == set(measure.PARAMS)
         and all(type(v) in (int,float) or isinstance(v,(np.integer,np.floating)) for v in cam.values())
         and all(np.isfinite(v) for v in cam.values()) and cam["fx"]>0 and cam["fy"]>0
         and 0 < cam["cx"] < 640 and 0 < cam["cy"] < 480 and abs(cam["d_cx"])<96.
         and 27.5 <= cam["baseline_mm"] <= 33., "invalid_camera")
    for group in views:
        need(len(group) == 8, "eight_native_frames_required")
        for f in group:
            need(type(f) is np.ndarray and f.dtype == DTYPE and f.shape == (480, 640)
                 and not f.flags.writeable and f.flags.c_contiguous, "native_osc9_required")


def inputs(views, cam):
    need(len(views) == 4, "four_eight_pair_groups_required")
    pixels(views, cam)
    cloud_profile.coefficients(cam)


def reference(raw, cam):
    # A misplaced carton in the declared empty scene must not validate another pose.
    blank = field_solve.Background(raw, cam)
    found, _ = inspection.reconstruct(raw, cam, fast=False)
    need(found is None, "carton_in_empty_reference")
    return blank


def change(raw, cam, blank, *, context=None):
    """Independent before/after witness, never a depth map in the old coordinates."""
    chart, floor_info = floor.estimate(raw, cam)
    eyes = field_rim.data8(raw)[:2]
    match = background.best_reference((blank,), eyes, chart, floor_info)
    need(match.proof["max_shift_px"] <= repeat_projection.MAX_MOVE_PX, "camera_moved")
    q, stable = field_corner.observed(raw)
    y, x = np.nonzero(stable & match.valid)
    need(len(x) >= 120, "few_observations")
    d = q[y, x].astype(float)/64.
    # Reuse the field_lab foreground tests, but never use the old depth as
    # a measurement. When the old floor ray is absent, insist on much
    # stronger photometric change in BOTH eyes at the actual Q6 disparity.
    mapped = background.warp(np.column_stack([x, y]), np.linalg.inv(match.matrix))
    i, j = np.rint(mapped).astype(int).T
    inside = (i >= 0) & (i < 640) & (j >= 0) & (j < 480)
    i, j = i.clip(0, 639), j.clip(0, 479)
    seen = inside & match.reference[1][j, i]
    prior = match.reference[0][j, i]/64.
    closer = seen & (d-prior > np.maximum(.60, .05*prior))
    changes = []
    for im, (bg, _, _, noise) in zip(eyes, match.lights, strict=True):
        delta = (abs(im-bg) > max(6., 3.*noise)).astype("f")
        changes.append(cv2.boxFilter(delta, -1, (7, 7)))
    rx = np.rint(x-d).astype(int)
    valid = (rx >= 0) & (rx < 640)
    rx = rx.clip(0, 639)
    diff = np.minimum(changes[0][y, x], changes[1][y, rx])
    u, v, a = chart.chart(np.column_stack([x, y]), d)
    rise = chart.h*a/chart.B-v
    hit = (inside & valid & match.valid[y, rx] & (a > 1.) & (rise > 7.) & (abs(u) < 1280.)
           & (diff > .25) & (closer | (~seen & (diff > .6))))
    allow = np.zeros_like(stable)
    allow[y[hit], x[hit]] = True
    need(np.count_nonzero(allow) >= 24, "no_new_native_object")
    if context is not None:
        context.update(chart=chart, eyes=eyes, match=match, q=q, stable=stable, changed=allow)
    return allow, float(match.proof["max_shift_px"])


def fit(raw, cam, blank):
    """The fixed reference gets first choice. An explicit veto cannot be retried."""
    box, note = inspection.reconstruct(raw, cam, ref=(blank,), fast=False)
    route = "fixed_reference"
    if box is None and note.get("combined") == "missing_views" and "visibility" not in note:
        from geometry_v11.optics import native
        from geometry_v11.v19 import precision_action
        if native.connect():
            box, note = precision_action.reconstruct(raw, cam)
            route = "v19_refine_after_missing_views"
    need(box is not None, note.get("combined") or "missing_views")
    need(note.get("visibility") == "checked" and note.get("perimeter", {}).get("clear") is True,
         "unverified_surface")
    return box, route


def pose(raw, cam, blank, *, independent=False):
    if independent:
        if __package__:
            from . import osc9_outline
        else:
            import osc9_outline
        context = {}
        allow, motion = change(raw, cam, blank, context=context)
        need(bool(context), "missing_reference_support")
        box, route = osc9_outline.propose(**context), "independent_outline"
    else:
        allow, motion = change(raw, cam, blank)
        box, route = fit(raw, cam, blank)
    # Derive all output numbers and both sets of image bounds from the
    # accepted vertices. Do not reuse arbitrary reported projections.
    v = replicate.Measurement.read(box, cam)
    geometry = measure.geometry(v.spans, box["corners"], cam, box["xyz"])
    accepted = dict(geometry, method=box["method"])
    visibility.check(raw, cam, accepted)
    proof = []
    for f in (raw[0], raw[-1]):
        # Veto only. No confidence is promoted; no Q6 code is interpolated.
        c = np.where(allow, f["conf"], np.uint8(0))
        evidence = fixed_session.depth_proof(accepted, (f["left"], f["right"], f["disp_q"], c), cam)
        proof.append(evidence)
    return accepted, dict(ok=True, route=route, method=box["method"],
                          camera_drift_px=motion, changed_support_px=int(allow.sum()),
                          q6_endpoints=proof, bearing_deg=multiview.bearing(v),
                          range_mm=v.distance, dims_mm=list(v.spans), volume_cm3=geometry["volume_cm3"])


def combine(views, cam):
    # Absolute optical leverage, fixed center, common vertical, reprojection.
    # No label angle, even for signs or approximate ordering.
    result = association.association(views, cam, fixed=True)
    spans = result["dims"]
    values = np.asarray([b["dims"] for b in views])
    return dict(dims_mm=spans, volume_cm3=float(np.prod(spans)*.001),
                spread_pct=((values.max(0)/values.min(0)-1.)*100.).tolist(),
                center_span_px=result["movement_px"], depth_span_px=result["depth_change_px"],
                reprojection_px=result["projection"]["movement_px"], repeat_only=True)


def failure(exc):
    reason = str(exc)
    # Do not emit paths, arbitrary metadata or source image names on failure.
    return reason if reason.isascii() and reason.replace("_", "").isalnum() and len(reason)<80 else "numeric_rejection"


def fingerprints(raw):
    marks = frozenset(sha256(f[k].tobytes()).digest() for f in raw for k in ("raw_left", "raw_right"))
    need(len(marks) == 16, "repeated_eye")
    return marks


class OutlineReference:
    """In-memory research adapter, separate from the E99 registration / receipt checks.

    The caller supplies a declared empty group and exactly the same physical camera
    for each shot. Cache only its registration object, never a successful box fit.
    """
    def __init__(self, empty, cam):
        self.reason = None
        self.blank = None
        try:
            pixels((empty,), cam)
            self.cam = {k:float(cam[k]) for k in measure.PARAMS}
            self.keys = fingerprints(empty)
            self.blank = reference(empty, self.cam)
        except measure.NUMERIC as exc:
            self.reason = failure(exc)

    def inspect(self, raw):
        status = dict(route="independent_outline", reference_ok=self.blank is not None,
                      station_verified=False, accuracy_verified=False, offline=True)
        if self.blank is None:
            return None, dict(status, ok=False, reason=self.reason, stage="empty")
        try:
            pixels((raw,), self.cam)
            need(self.keys.isdisjoint(fingerprints(raw)), "reused_reference_eye")
            box, report = pose(raw, self.cam, self.blank, independent=True)
            return box, dict(status, **report, reason="ok", stage="confirmed", visibility="checked")
        except measure.NUMERIC as exc:
            return None, dict(status, ok=False, reason=failure(exc), stage="pose")


def outline_once(empty, raw, cam):
    """One independent reference + query. No path, session, result catalogue or labels."""
    return OutlineReference(empty, cam).inspect(raw)


def independent_triad(views, cam, blank):
    # Three complete re-estimates, no seed from the first pass. No selection
    # among mixed paths, no substitution of the two easier visits for the third.
    boxes, reports = [], []
    for raw in views[1:]:
        box, row = pose(raw, cam, blank, independent=True)
        boxes.append(box)
        reports.append(row)
    return reports, combine(boxes, cam)


def solve(views, cam):
    """Three separate visits. Missing observations have no numbers or implied dimensions."""
    inputs(views, cam)
    out = dict(schema=SCOPE, offline=True, development=True, accuracy_verified=False,
               identity_requires_operator=True, poses=[], common=None)
    try:
        blank = reference(views[0], cam)
    except measure.NUMERIC as exc:
        return dict(out, reference_ok=False, reason=failure(exc),
                    poses=[dict(ok=False, reason="no_verified_reference") for _ in range(3)])
    out["reference_ok"] = True
    accepted = []
    for raw in views[1:]:
        try:
            box, row = pose(raw, cam, blank)
        except measure.NUMERIC as exc:
            row = dict(ok=False, reason=failure(exc))
        else:
            accepted.append(box)
        out["poses"].append(row)
    if len(accepted) != 3:
        return dict(out, reason="incomplete_views")
    try:
        out["common"] = combine(accepted, cam)
    except measure.NUMERIC as exc:
        why = failure(exc)
        # This is only a geometric ambiguity between three individually
        # verified measurements. No fallback on missing, repeated or occluded
        # observations, bad association, moved rig or changed identity.
        if why != "inconsistent_reprojection":
            return dict(out, reason=why)
        try:
            reports, common = independent_triad(views, cam, blank)
            for original, second in zip(out["poses"], reports, strict=True):
                a, b = np.array(original["dims_mm"]), np.array(second["dims_mm"])
                need(np.all(np.maximum(a/b,b/a) <= 1.+multiview.MAX_SPREAD)
                     and abs(original["bearing_deg"] - second["bearing_deg"]) < multiview.MIN_SEPARATION,
                     "competing_models")
        except measure.NUMERIC as alternative:
            return dict(out, reason=why, independent_rejection=failure(alternative))
        initial = dict(reason=why, poses=out["poses"], common=None)
        return dict(out, reason="ok", first_pass=initial, poses=reports, common=common)
    return dict(out, reason="ok")
