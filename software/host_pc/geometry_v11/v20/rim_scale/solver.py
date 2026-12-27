"""Independent observed-panel, vertical and slant checks around a frozen proposal."""
from dataclasses import dataclass, replace

import numpy as np

from ... import measure, panels
from ...joint import lines
from ...panels import need
from . import outlines, surfaces

ARMS = ("wall", "contact", "height", "agreement")


@dataclass(frozen=True)
class Vote:
    source: str
    fixed: int
    side: int
    axis: int
    height: float
    span: float | None
    observed_centre: np.ndarray
    mm_per_px: float
    visible_range: float
    range_change: float
    support: int
    plane_scatter: float
    plane_fraction: float


def _lift_top(bottom, uv, rise, cam):
    """Solve a vertical segment at each observed bottom contact.

    A ray through a top corner is NOT a distance. Only the intersection
    of the bottom ray with a native supporting plane sets physical scale.
    """
    values = []
    for eye in (0, 1):
        origin = [eye*cam["baseline_mm"], 0., 0.]
        base = bottom[eye]-origin
        rays = panels.rays(uv[eye, :, 1] + [eye*cam["d_cx"], 0.], cam)
        a = rise[:2] - rays[:, :2]*rise[2]
        b = base[:, :2] - rays[:, :2]*base[:, 2:]
        need(np.min(np.linalg.norm(a, axis=1)) > .55, "vertical_unobservable")
        h = -np.sum(a*b, axis=1)/np.sum(a*a, axis=1)
        need(np.min(h) > 0., "negative_height")
        top = bottom[eye] + h[:, None]*rise
        observed = panels.project(top, cam, eye)
        need(np.max(np.linalg.norm(observed-uv[eye, :, 1], axis=1)) < 1.25, "nonvertical_edge")
        values.append(top)
    return np.stack((bottom, np.array(values)), axis=2)


def _vote(rim, source, plane, axes, cam):
    if source == "contact":
        bottom = plane.points(rim.uv[:, :, 0], cam)
        rise = panels.unit(plane.vector)*np.sign(plane.vector@axes[0])
        xyz = _lift_top(bottom, rim.uv, rise, cam)
    else:
        xyz = plane.points(rim.uv, cam)
    # xyz indices: eye, visible vertical, bottom/top, XYZ.
    scale = float(np.median(xyz[..., 2])/cam["fy"])
    need(scale > 0., "behind_camera")
    vertical = xyz[:, :, 1]-xyz[:, :, 0]
    h = np.linalg.norm(vertical, axis=-1)
    need((vertical@axes[0]/h).min() > .98 and np.ptp(h) <= 2.*scale, "unequal_heights")
    width = None
    if len(rim.slots) == 2:
        sides = xyz[:, 1]-xyz[:, 0]
        w = np.linalg.norm(sides, axis=-1)
        need((sides@axes[rim.axis]/w).min() > .98 and np.ptp(w) <= 2.5*scale, "unequal_spans")
        width = float(np.median(w))
    centre = xyz.mean(axis=(0, 1, 2))
    seed = np.asarray([rim.corners[k] for slot in rim.slots
                       for k in ((0, 1) if not slot else (2, 3))]).mean(0)
    eye_mid = np.array([cam["baseline_mm"]*.5, 0., 0.])
    distance = float(np.linalg.norm(centre-eye_mid))
    change = distance/np.linalg.norm(seed-eye_mid)-1.
    return Vote(source, rim.fixed, rim.side, rim.axis, float(np.median(h)), width,
                centre, scale, distance, float(change), len(rim.slots), plane.scatter, plane.fraction)


def _offset_test(rim, vote, plane, axes, cam):
    """Counterfactual common disparity offsets. Never update the fitted model."""
    possible = []
    for offset in (-.2, .2):
        shifted = replace(plane, vector=plane.vector+[0., 0., offset])
        try:
            possible.append(_vote(rim, vote.source, shifted, axes, cam))
        except measure.NUMERIC:
            pass

    def stress(name):
        original = getattr(vote, name)
        if original is None or not possible:
            return None
        return max(abs(getattr(q, name)-original) for q in possible)

    return dict(feasible_offsets=len(possible), delta_range_mm=stress("visible_range"),
                delta_height_mm=stress("height"), delta_span_mm=stress("span"))


def _model(vertices, axes, sizes, votes, cam, *, only_height):
    need(bool(votes), "no_plane_vote")
    scale = float(np.median([v.mm_per_px for v in votes]))
    heights = [v.height for v in votes]
    need(np.ptp(heights) <= 2.*scale, "height_conflict")
    spans = sizes.copy()
    spans[0] = np.median(heights)
    ctr = vertices.mean(0)+axes[0]*(spans[0]-sizes[0])*.5
    if not only_height:
        complete = [v for v in votes if v.span is not None]
        need(complete, "missing_second_vertical")
        for k in (1, 2):
            measurements = [v.span for v in complete if v.axis == k]
            if measurements:
                need(np.ptp(measurements) <= 2.*scale, "width_conflict")
                spans[k] = np.median(measurements)
        centres = np.stack([v.observed_centre+(.5-v.side)*spans[v.fixed]*axes[v.fixed]
                            for v in complete])
        ctr = np.mean(centres, axis=0)
        need(np.max(np.linalg.norm(centres-ctr, axis=1)) < 2.5*scale, "centre_conflict")
    # Axes unobserved by this diagnostic retain their original dimensions.
    # In height-only mode the support contact is held fixed.
    proposal = ctr+((lines.COEFFICIENTS-.5)*spans)@axes
    need(np.array_equal(lines.facing(vertices, cam), lines.facing(proposal, cam)), "visibility_changed")
    return measure.geometry(spans[[1, 2, 0]], proposal, cam)


def _consensus(votes, sizes):
    overlap = []
    proof = dict(height=False, span=False, face_distance=False, disagreement=False)
    for a in votes:
        if a.source != "wall":
            continue
        for b in votes:
            if b.source != "contact" or a.axis != b.axis:
                continue
            scale = max(a.mm_per_px, b.mm_per_px)
            # The same silhouette is shared. Agreement of depth sources
            # checks scale, not independent statistical certainty.
            if (abs(a.height-b.height) > 2.*scale or abs(a.range_change-b.range_change) > .02
                    or (a.span is not None and b.span is not None and abs(a.span-b.span) > 2.*scale)):
                proof["disagreement"] = True
                continue
            overlap.extend((a, b))
            for key, val1, val2, target, threshold in (
                ("height", a.height, b.height, sizes[0], scale),
                ("span", a.span, b.span, sizes[a.axis], scale),
                ("face_distance", a.range_change, b.range_change, 0., .02),
            ):
                if val1 is None or val2 is None or (key == "face_distance" and a.span is None):
                    continue
                left, right = val1-target, val2-target
                if left*right > 0. and min(abs(left), abs(right)) >= threshold:
                    proof[key] = True
    return overlap, proof


def inspect(frames, cam, model):
    """No filenames, pose metadata, guessed dimensions or cross-visit labels."""
    need("dims" in model and "corners" in model and model.get("accuracy_verified") is False,
         "no_released_anchor")
    vertices = np.asarray(model["corners"], float)
    measure.geometry(model["dims"], vertices, cam, model["xyz"])
    axes, sizes = lines.basis(vertices)
    need(axes[0, 1] < -.5, "not_upright")
    eyes = surfaces.eyes(frames, cam)
    rims, nlines = outlines.confirmed(vertices, cam, eyes)
    votes, reasons, sensitivity = [], [], []
    floor = None
    if rims:
        try:
            floor = surfaces.witness(frames, cam, vertices, axes[0], floor=True)
        except measure.NUMERIC as exc:
            reasons.append(str(exc))
    for rim in rims:
        try:
            face = surfaces.witness(frames, cam, rim.corners, axes[rim.fixed], floor=False)
        except measure.NUMERIC as exc:
            reasons.append(str(exc))
            face = None
        for source, plane in (("wall", face), ("contact", floor)):
            if plane is None:
                continue
            try:
                vote = _vote(rim, source, plane, axes, cam)
                probe = _offset_test(rim, vote, plane, axes, cam)
            except measure.NUMERIC as exc:
                reasons.append(str(exc))
                continue
            votes.append(vote)
            sensitivity.append(probe)
    both, warning = _consensus(votes, sizes)
    result = dict(line_count=nlines, upright_pairs=sum(len(r.slots) for r in rims),
                  face_count=len(rims), floor_plane=floor is not None,
                  wall_votes=sum(v.source == "wall" for v in votes),
                  contact_votes=sum(v.source == "contact" for v in votes),
                  overlap=len(both)//2, conflict=warning,
                  full_axes_supported=len({v.axis for v in both if v.span is not None}) == 2,
                  failures=reasons, veto={}, proposals={})
    for mode in ARMS:
        if mode == "height":
            chosen = votes
        elif mode == "agreement":
            chosen = both
        else:
            chosen = [v for v in votes if v.source == mode]
        try:
            result["proposals"][mode] = _model(vertices, axes, sizes, chosen, cam,
                                                only_height=mode == "height")
        except measure.NUMERIC as exc:
            result["veto"][mode] = str(exc)
    # A single visible face does not constrain its hidden thickness. Report
    # a centre check only after both independent witnesses on both sides
    # agree on one rigid model. This does not certify metric accuracy.
    result["centre_supported"] = result["full_axes_supported"] and "agreement" in result["proposals"]
    result["supported_rig_range_mm"] = (result["proposals"]["agreement"]["rig_range_mm"]
                                       if result["centre_supported"] else None)
    # All remaining slants refer to the observed face/vertical only.
    result["evidence"] = [dict(wall=v.source == "wall", verticals=v.support, axis=v.axis,
                                horizontal_long=bool(sizes[v.axis] == max(sizes[1:])),
                                measured_height_mm=v.height, measured_span_mm=v.span,
                                visible_range_mm=v.visible_range, q6_median_abs_px=v.plane_scatter,
                                patch_fraction=v.plane_fraction,
                                d_height_px=(v.height-sizes[0])/v.mm_per_px,
                                d_span_px=None if v.span is None else (v.span-sizes[v.axis])/v.mm_per_px,
                                visible_range_change_pct=100.*v.range_change,
                                offset_test=stress) for v, stress in zip(votes, sensitivity, strict=True)]
    return result
