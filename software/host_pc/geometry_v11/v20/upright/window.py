"""Check the support of a predicted surface before reading held-out Q6 values.

At integer pixel centres the ZNCC11 block reads a left 11 x 11 window
and a shared right 13 x 11 window (centre and two neighbours). At a
projected depth the nearest integer disparity is used to test visibility.
This tests geometric support, not the unknown intermediate RTL branch.
Results never upgrade the original hd_probe verdict.
"""

import numpy as np
from ... import panels
from ...joint import lines
from ...panels import need

from geometry_v11.v20 import hd_probe as hd
from geometry_v11.quality import solid_evidence
from geometry_v11.v20 import wire


def within(quad, x, y, ex, ey):
    # rectangle inside a convex face iff all four corners satisfy all four half spaces
    center = np.mean(quad, axis=0)
    yes = np.ones_like(x, dtype=bool)
    for a, b in zip(quad, np.roll(quad, -1, axis=0), strict=True):
        perp = np.array([a[1] - b[1], b[0] - a[0]])
        normal = perp * np.sign(perp @ (center - a))
        yes &= (x - a[0]) * normal[0] + (y - a[1]) * normal[1] >= abs(normal[0]) * ex + abs(
            normal[1]
        ) * ey
    return yes


def support(m, c):
    solid = hd.geometry(m, c)
    pts = np.asarray(solid["corners"])
    left = np.asarray(solid["left"])
    right = np.asarray(solid["right"])
    visible = lines.facing(pts, c)
    axes, lens = lines.basis(pts)
    candidates = []
    count = {}
    for axis, bit in enumerate(lines.BITS):
        if not visible[:, axis].any():
            continue
        a, b = lines.BITS[lines.BITS != bit]
        start = bit if visible[1, axis] else 0
        ids = start + np.array([0, a, a + b, b])
        quad = left[ids]
        p = np.ceil(quad.min(0)).astype(int)
        q = np.floor(quad.max(0)).astype(int)
        y, x = np.mgrid[p[1] : q[1] + 1, p[0] : q[0] + 1]
        ok = within(quad, x, y, 5.0, 5.0)
        x = x[ok]
        y = y[ok]
        # Eligibility is determined from model and camera only, never the Q6 error.
        rays = panels.rays(np.c_[x, y], c)
        d = (rays @ axes[axis]) / (axes[axis] @ pts[start])
        pred = c["fx"] * c["baseline_mm"] * d + c["d_cx"]
        both = within(right[ids], x - np.rint(pred), y, 6.0, 5.0)
        count[axis] = int(both.sum())
        if count[axis] < 12:
            continue
        sub = np.flatnonzero(both)
        scale = len(sub)

        idx = sub[np.rint(np.linspace(0, scale - 1, min(scale, 768))).astype(int)]
        local = ((rays[idx] / d[idx, None] - pts[start]) @ axes.T) / lens
        cells = np.clip((local[:, np.arange(3) != axis] * 4.0).astype(int), 0, 3)
        candidates.append(hd._Face(axis, y[idx], x[idx], pred[idx], cells[:, 0] * 4 + cells[:, 1]))
    return hd.Probe((c["height"], c["width"]), c["d_cx"], tuple(candidates), "walls"), count


def verify(m, c, visit):
    need(len(visit) == 11, "incomplete_visit")
    scope, width = support(m, c)
    old = hd.prepare_q6(c, m)
    observed = []
    for field in visit[8:]:
        q = field["disp_q"]
        usable = wire.reliable(q, field["conf"] & wire.CONF_LIVE)
        valid = scope(q, usable)
        need(valid["ok"], "full_" + valid["reason"])
        prior = old(q, usable)
        reasons = [row["face"] for row in prior["faces"] if row["conflict"]]
        need(set(prior["supported"]) >= {1, 2}, "both_walls_required")
        need(all(axis == 0 and width.get(0) == 0 for axis in reasons), "original_conflict")
        solid_evidence.outside(m, c, (q, usable))
        observed.append(prior["reason"])
    return dict(
        eligible_pixels=[width.get(t, 0) for t in range(3)],
        original=observed,
        legacy_ok=all(reason == "ok" for reason in observed),
        roof_visible_support=width.get(0, 0) > 0,
    )
