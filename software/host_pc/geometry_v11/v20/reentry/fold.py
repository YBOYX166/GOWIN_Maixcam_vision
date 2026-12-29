"""Test a hinge on native scanlines. No fitted slope can create a Q6 vote.

Any planar surface, including a tilted one, has disparity a*x + b*y + c.
At fixed y its slope cannot change sign. A visible convex vertical corner
can have positive fall toward BOTH exterior edges. Use one vote per 11-row
strip and demand this in each time half, with no residual-based sampling.
"""
import cv2
import numpy as np

from ... import panels
from ...joint import lines
from ...panels import need


def _strips(q, valid, corners, uv, cam, bit):
    face = uv[[0, 1, bit+1, bit]]
    x0, y0 = np.maximum(np.floor(face.min(0)).astype(int)-1, 0)
    x1, y1 = np.minimum(np.ceil(face.max(0)).astype(int)+2, q.shape[::-1])
    need(min(x1-x0, y1-y0) > 12, "short_face_unresolved")
    area = np.zeros((y1-y0, x1-x0), "u1")
    cv2.fillConvexPoly(area, np.rint(face - [x0,y0]).astype("i"), 1)
    area = cv2.erode(area, np.ones((9, 9), "u1"), borderValue=0)
    yy, xx = np.nonzero(area & valid[y0:y1, x0:x1])
    need(len(xx) >= 24, "sparse_held_face")
    x, y = xx + x0, yy + y0
    direction = np.sign((face[2:,0]-face[:2,0]).mean())
    need(abs(direction) > 0., "short_face_unresolved")
    # Select opposing quartiles by image position alone, even for large
    # residuals. No agreement with the 8-frame or estimated depth is needed.
    rows, start, count = np.unique(y, return_index=True, return_counts=True)
    left = start + (count-1)//4
    right = start + count-1 - (count-1)//4
    dx = x[right] - x[left]
    use = (dx >= 4) & (count >= 4)
    near, far = (left[use], right[use]) if direction > 0 else (right[use], left[use])
    fall = (q[y[near], x[near]].astype(float) - q[y[far], x[far]])/64.
    # Only a veto against a different wall; observed signs stand alone.
    axis = corners[6-bit] - corners[0]
    off = axis@corners[0]
    need(abs(off) > 1., "grazing_plane")
    expected = (x[near]-x[far])*cam["baseline_mm"]*axis[0]/off
    tiles = rows[use]//11
    levels = np.unique(tiles)
    return np.asarray([(np.median(fall[tiles == t]), np.median(expected[tiles == t]))
                       for t in levels], dtype=float).reshape(-1, 2)


def observe(box, cam, ev):
    c = np.asarray(box["corners"], float)
    need(lines.facing(c, cam)[0, 1:].all(), "two_walls_required")
    uv = panels.project(c, cam)
    rows = []
    for bit in (2, 4):
        for half in (1, 2):
            votes = _strips(ev.med[half], ev.pairs[half], c, uv, cam, bit)
            n = len(votes)
            if n == 0:
                rows.append(dict(wall=bit, half=half, bands=0))
                continue
            fall, pred = votes.T
            median = float(np.median(fall))
            mad = float(1.4826*np.median(abs(fall-median)))
            rows.append(dict(wall=bit, half=half, bands=n, positive=int((fall > 0).sum()),
                             fall_px=median, sigma_px=mad, predicted_px=float(np.median(pred)),
                             error_px=float(np.median(abs(fall-pred)))))
    return rows


def verify(rows):
    need(len(rows) == 4 and {(r["wall"],r["half"]) for r in rows}
         == {(2,1),(2,2),(4,1),(4,2)}, "missing_fold")
    for r in rows:
        n = r["bands"]
        need(n >= 4 and 4*r["positive"] >= 3*n and
             r["fall_px"] > 8./64. and r["predicted_px"] > 8./64.,
             "single_plane_explains_corner")


def challenge(box, cam, evidence, slot):
    """Cross-check upper and lower halves on the entire eroded native face.

    The optical candidate has seen the burst. This is an alternative-model
    veto, not independent calibration. Balance both walls at training and
    scoring. Neither mask uses the expected disparity or residual.
    """
    c = np.asarray(box["corners"], float)
    need(lines.facing(c, cam)[0, 1:].all(), "two_walls_required")
    axes, _ = lines.basis(c)
    q = evidence.med[slot]
    uv = panels.project(c, cam)
    sections = []
    for k, bit in enumerate((2, 4)):
        poly = np.rint(uv[[0, 1, bit+1, bit]]).astype("i")
        mask = np.zeros(q.shape, "u1")
        cv2.fillConvexPoly(mask, poly, 1)
        mask = cv2.erode(mask, np.ones((9, 9), "u1"), borderValue=0)
        y, x = np.nonzero(mask & evidence.pairs[slot])
        rays = panels.rays(np.column_stack((x, y)), cam)
        target = q[y, x].astype(float)/64. - cam["d_cx"]
        axis = axes[2-k]
        offset = float(axis@c[0])
        need(abs(offset)>1., "grazing_plane")
        expected = (cam["fx"]*cam["baseline_mm"]/offset)*(rays@axis)
        primary = rays@axes[0] > (np.median(rays@axes[0]) if len(x) else 0.)
        for region in (primary, ~primary):
            tiles = (y[region]//11)*q.shape[1]+x[region]//11
            _, ids, n = np.unique(tiles, return_inverse=True, return_counts=True)
            need(len(n) >= 2 and len(tiles) >= 12, "short_face_unresolved")
            sections.append((rays[region]@axes[1:].T, target[region], expected[region],
                             1./np.sqrt(n[ids].astype(float)*len(n))))
    scores = []
    for i in (0, 1):
        train = [np.concatenate(col) for col in zip(*sections[i::2])]
        X, y, _, base = train
        w = base
        for _ in range(4):
            p, _, rank, _ = np.linalg.lstsq(X*w[:, None], y*w, rcond=None)
            need(rank == 2, "degenerate_wall")
            w = base / np.sqrt(1. + ((X@p-y)/.18)**2)
        for rays, obs, expected, _ in sections[1-i::2]:
            scores.append((np.median(abs(rays@p-obs)), np.median(abs(expected-obs))))
    flat, solid = np.mean(scores, axis=0)
    return dict(flat_px=float(flat), solid_px=float(solid), gain_px=float(flat-solid))


def confirm(box, cam, ev):
    """A second proof for a unique contender with too few sparse samples.

    The sign test is insensitive to slope attenuation at a blurred rim.
    The quantitative test uses raw disparity errors, independently of
    the sign votes. The same two-code margin must be cleared three times.
    """
    strips = observe(box, cam, ev)
    verify(strips)
    checks = [challenge(box, cam, ev, j) for j in (0, 1, 2)]
    need(all(t["gain_px"] > 2./64. for t in checks), "single_plane_explains_corner")
    return dict(strips=strips, cross_checks=checks)
