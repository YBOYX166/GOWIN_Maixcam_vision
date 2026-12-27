"""Coverage on both physical eye rasters. This audit never changes an estimate.

Visit geometry is fixed before inspecting LIVE. No depth interpolation or
borrowing observations from the other views. Boundaries use the full 13x11
aperture. The dual bounds make no independent-pixel assumption.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np

from ..wire import reliable, CONF_LIVE
from . import borders as b, diagonal, dual, phase, scale_limits as sl
from .borders import need


def _tiles(pose, cam, axis, left, right):
    """All integer centers whose nominal projection fits the two wall faces."""
    width, height = cam["width"], cam["height"]
    lo = np.ceil(np.maximum(left.min(0), [8, 8])).astype(int)
    hi = np.floor(np.minimum(left.max(0), [width-9, height-9])).astype(int)
    if np.any(hi < lo):
        return
    f = np.array([cam["fx"], cam["fy"]])
    center = np.array([cam["cx"], cam["cy"]])
    normal = pose.axes[axis]
    dist = normal @ pose.center + pose.lengths[axis] / 2.
    need(dist < -.01, "hidden_wall")
    for top in range(lo[1], hi[1] + 1, 8):
        y, x = np.mgrid[top:min(top+8, hi[1]+1), lo[0]:hi[0]+1].reshape(2, -1)
        uv = np.column_stack([x, y])
        uv = uv[diagonal.interior(uv, left)]
        if not len(uv):
            continue
        rays = np.column_stack([(uv-center)/f, np.ones(len(uv))])
        dot = rays @ normal
        need(np.max(dot) < 0., "ray_at_infinity")
        xyz = rays * (dist / dot)[:, None]
        partner = b.projection(xyz, cam)[1]
        ok = diagonal.interior(partner, right)
        ok &= ((partner >= 8) & (partner < [width-8, height-8])).all(1)
        if not np.any(ok):
            continue
        local = ((xyz[ok] - pose.center) @ pose.axes.T) / pose.lengths
        need(np.max(abs(local[:, axis]-.5)) < 1.e-5, "wrong_face_depth")
        yield uv[ok], rays[ok], local[:, [1-axis, 2]]


@dataclass
class Count:
    total: int = 0
    lo: object = None
    hi: object = None

    def add(self, points):
        if len(points):
            low, high = points.min(0), points.max(0)
            self.lo = np.minimum(low, self.lo) if self.total else low
            self.hi = np.maximum(high, self.hi) if self.total else high
            self.total += len(points)

    def summary(self):
        span = (self.hi-self.lo) if self.total else np.zeros(2)
        return dict(n=self.total, span=span.tolist(), sufficient=bool(
            self.total >= 4 and min(span) >= .25))


def wall(pose, cam, axis, frames):
    """Check every geometric pixel. Keep one deterministic row per cell for the LP."""
    need(axis in (0, 1) and len(frames) in (3, 4), "bad_window")
    left, right = b.projection(pose.xyz()[pose.panel(axis)], cam)
    counts = {k: Count() for k in ("geometric", "trusted", "matched")}
    cells = {}
    inside = 0
    conflict = 0
    for uv, rays, local in _tiles(pose, cam, axis, left, right):
        counts["geometric"].add(local)
        x, y = uv.T
        q = np.stack([v[y, x] for v, _ in frames])
        c = np.stack([v[y, x] for _, v in frames])
        ok = reliable(q, c).all(0)
        counts["trusted"].add(local[ok])
        disp = q.astype(float) / 64.
        for sample in disp:
            partner = uv - np.column_stack([sample, np.zeros(len(x))])
            ok &= diagonal.interior(partner, right)
            ok &= ((partner >= 8) & (partner < [cam["width"]-8, cam["height"]-8])).all(1)
        if not np.any(ok):
            continue
        local = local[ok]
        rays = rays[ok]
        counts["matched"].add(local)
        disp = disp[:, ok]
        median = np.median(disp, axis=0)
        eps = .5 + np.max(abs(disp - median), axis=0)
        depth, jac = sl.wall_system(pose, cam, rays, np.full(len(local), axis))
        err = depth + cam["d_cx"] - median
        inside += int(np.sum(abs(err) <= eps))
        conflict += int(np.sum(abs(err) > eps))
        # Keep at most 16x16 rows, selected by position only. Check every
        # residual above. There is no rejection by predicted disparity.
        grid = np.clip((local + .5) * 16., 0., 15.999999)
        bins = grid.astype(int)
        cost = np.square(grid - bins - .5).sum(axis=1)
        labels = bins[:, 0] * 16 + bins[:, 1]
        order = np.lexsort((cost, labels))
        unique = np.r_[True, np.diff(labels[order]) != 0]
        for i in order[unique]:
            cell = int(labels[i])
            if cell not in cells or cost[i] < cells[cell][0]:
                cells[cell] = (float(cost[i]), float(err[i]), jac[i].copy(), float(eps[i]))
    info = {k: v.summary() for k, v in counts.items()}
    stage = next((k for k in counts if not info[k]["sufficient"]), "covered")
    info.update(axis=axis, stage=stage, in_budget=inside, conflict=conflict,
                majority=inside > conflict, representatives=len(cells))
    need(inside + conflict == counts["matched"].total, "unscored_support")
    if stage != "covered":
        return info, None
    _, r, j, e = zip(*cells.values(), strict=True)
    return info, (np.asarray(r), np.stack(j), np.asarray(e))


def inspect(view, cam, frames, *, live):
    need(type(live) is bool and len(frames) == (3 if live else 4), "bad_count")
    for q, c in frames:
        need(q.shape == c.shape == (720, 1280) and q.dtype == np.uint16
             and c.dtype == np.uint8 and (not live or not np.any(c & (255-CONF_LIVE))),
             "invalid_sample")
    for i in range(2):
        need(not any(np.shares_memory(a[i], b0[i]) for a, b0 in combinations(frames, 2)),
             "reused_sample")
    view.pose.visible(cam)
    return [wall(view.pose, cam, axis, frames) for axis in (0, 1)]


def certificate(view, cam, early, late):
    """At the *same* pose, extend each earlier coefficient vector by zero."""
    r, j, e = b.system(view.pose, cam, view.observations)
    prior = (sl.SELECT @ np.linalg.pinv(j/e[:, None])) * (1. + abs(r)/e)
    need(np.allclose(1.25*abs(prior).sum(1), view.guard), "changed_original")
    last = view.guard
    row = dict(original=last, early=[s[0] for s in early], late=[s[0] for s in late])
    for key, sample in (("lines", []), ("still", early), ("both", late)):
        # A partial pair can diagnose coverage but supplies no precision.
        if sample and all(term is not None for _, term in sample):
            r, j, e = [np.concatenate(p) for p in zip((r, j, e),
                       *(term for _, term in sample), strict=True)]
        elif sample:
            row[key] = last
            continue
        prior, current = sl.envelope(j, e, r, prior)
        need(np.all(current <= last+1.e-9), "non_nested")
        row[key] = last = current
    return row


def audit(prepared, cam, eyes, held):
    out = dict(accepted=False, identity_verified=False, metric_authorized=False,
               diagnostic_only=True)
    try:
        need(len(prepared) == len(held) == len(eyes) == 3, "missing_visits")
        views = [v for v, _ in prepared]
        need(all(v is not None for v in views), "insufficient_visits")
        for i in range(2):
            data = [a[i] for stop in held for a in stop]
            need(not any(np.shares_memory(a, z) for a, z in combinations(data, 2)), "reused_live")
        rows = [certificate(v, cam, early, inspect(v, cam, t, live=True))
                for (v, early), t in zip(prepared, held, strict=True)]
        bounds = {k: sl.width(views, rows, k) for k in ("original","lines","still","both")}
        out.update(visits=rows, bounds=bounds)
        # Do not suppress an earlier conflict, even if new evidence is good.
        need(bounds["both"]["status"] == "bounded", bounds["both"]["status"])
        for label in ("early", "late"):
            checks = [m for row in rows for m in row[label]]
            need(all(q["stage"] == "covered" for q in checks), label + "_incomplete")
            need(all(q["majority"] for q in checks), label + "_depth_conflict")
        for name, fixed in (("shape", False), ("pivot", True)):
            scores = dual.challenge(views, cam, fixed=fixed)
            out[name] = scores
            need(max(scores.values()) <= 1.25, name + "_disagreement")
        pairs, ok = phase.links(dict(enumerate(views)), cam, eyes)
        need(ok and all(p[-1] not in ("repeat","unlinked") for p in pairs), "missing_print")
        out["reason"] = "compatible_only"
    except b.Unobservable as exc:
        out["reason"] = str(exc)
    return out
