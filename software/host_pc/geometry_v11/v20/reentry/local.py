"""Extra gates for the operator-requested static E99 shot."""
import cv2
import numpy as np

from ... import field_solve, measure, panels
from ...joint import facets
from . import fast_rim, fold, ground, isolation, line_light, rim_seed

__all__ = ["fast_rim", "fold", "ground", "isolation", "line_light", "rim_seed", "inspect_lid"]


def _opposes(corners, cam, evidence, bit):
    """Require positive contradiction on the same wall in both time halves.

    Missing matches, a clipped face or a single contradictory half are
    insufficient evidence to remove a competing solution.
    """
    poly = panels.project(corners[[0, 1, bit+1, bit]], cam)
    h, w = evidence.pairs.shape[1:]
    if not np.all((poly >= 4) & (poly < [w-4, h-4])):
        return False
    inside = np.zeros((h, w), "u1")
    cv2.fillConvexPoly(inside, np.rint(poly).astype("i"), 1)
    inside = cv2.erode(inside, np.ones((9, 9), "u1"), borderValue=0)
    normal = panels.unit(corners[6-bit]-corners[0])
    distance = float(normal@corners[0])
    if abs(distance) <= 1.:
        return False
    for i in (1, 2):
        y, x = np.nonzero(inside & evidence.pairs[i])
        if len(x) < 24 or len(np.unique((y//11)*w+x//11)) < 4:
            return False
        rays = panels.rays(np.column_stack((x, y)), cam)
        expected = cam["fx"]*cam["baseline_mm"]*(rays@normal/distance)+cam["d_cx"]
        delta = np.abs(evidence.med[i, y, x].astype(float)/64. - expected)
        if not (np.all(expected > 0.) and np.median(delta) >= .5):
            return False
    return True


def inspect_lid(lid, chart, ev, frames):
    """Challenge a lid that predicts two visible sides with the same witness.

    Require a measured conflict plus a weak outer rim of THAT face.
    Uncertain or supported alternatives retain their normal veto in
    inference.select. This function cannot certify a wall.
    """
    if "dims" not in lid:
        return lid
    try:
        outline = facets.outlines(chart, ev.eyes, lid)
        corners = np.asarray(lid["corners"], float)
        try:
            field_solve.witness(corners, frames, chart.cam)
        except ValueError as reason:
            bit = {"left_native_conflict": 2, "right_native_conflict": 4}.get(str(reason))
            if (bit and outline["mean"][bit-1] <= .28
                    and _opposes(corners, chart.cam, ev, bit)):
                return dict(reason="lid_"+str(reason), ms=lid["ms"])
    except measure.NUMERIC:
        pass
    return lid


def certify(initial, reviewed):
    """Static and live requests must certify the same underlying observation."""
    from . import exterior
    ev, box, trace = reviewed.evidence, reviewed.proposal, initial.trace
    cam = initial.chart.cam
    panels.need(ev is initial.evidence and reviewed.zones is initial.zones,
                "unbound_evidence")
    panels.need(trace["floor_observed"] and trace.get("sides") == "ok" and
                (initial.proposal["method"] == "facets" or initial.proposal.get("unassisted_check")),
                "local_support_required")
    if reviewed.zones is not None:
        reviewed.zones.disjoint(box)
    result = dict(exterior=exterior.observe(box, cam, ev))
    exterior.verify(result["exterior"])
    if "dense_fold" in trace:
        result["dense_fold"] = fold.confirm(box, cam, ev)
    return result
