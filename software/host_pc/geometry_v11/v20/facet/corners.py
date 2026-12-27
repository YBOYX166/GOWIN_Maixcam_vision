"""Recover a finite cuboid from two adjoining measured planes."""
from dataclasses import dataclass
from itertools import combinations, chain

import cv2
import numpy as np

from ... import measure, panels
from ...joint import lines
from ...optics.projective import Pose
from ...panels import need
from .. import hd_probe

def flat_test(view, pair, basis, offsets):
    """Do distinct measured planes improve on one affine patch?"""
    ids = np.concatenate([p.idx for p in pair])
    r, d = view.rays[ids], view.code[ids]
    folded = (view.fb*(r@basis[:2].T)/offsets).min(1)
    label = np.repeat([0, 1], [len(p.idx) for p in pair])
    x, y = view.uv[ids].T
    split = ((x//12 + y//12) % 2) == 1
    gains = []
    for fit in (split, ~split):
        weight = np.zeros(len(r))
        for axis in (0, 1):
            use = fit & (label == axis)
            need(use.sum() >= 8, "short_unobserved")
            weight[use] = 1./use.sum()
        w = weight
        for _ in range(4):
            p = np.linalg.solve((r.T*w)@r, (r.T*w)@d)
            diff = abs(r@p-d)
            w = weight/np.maximum(1., diff/.12)
        for axis in (0, 1):
            check = ~fit & (label == axis)
            need(check.sum() >= 8, "short_unobserved")
            gains.append(np.median(diff[check])-np.median(abs(folded[check]-d[check])))
    need(np.mean(gains) > 2./64., "single_plane_sufficient")


def fit_normals(view, pair):
    initial = np.stack([plane.normal for plane in pair])
    # Nearest orthonormal pair. Both normals point away from the camera,
    # because the supporting distances are positive.
    left, _, right = np.linalg.svd(initial, full_matrices=False)
    n = left@right
    offsets, samples = [], []
    for i, patch in enumerate(pair):
        k = patch.idx[::max(1, len(patch.idx)//1800)]
        r, d = view.rays[k], view.code[k]
        offsets.append(float(np.median(view.fb*(r@n[i])/d)))
        samples.append((r, d))
    z = np.array(offsets)
    need(min(z) > 0., "behind_plane")
    for _ in range(12):
        A, g = np.zeros((5, 5)), np.zeros(5)
        for i, (r, d) in enumerate(samples):
            pred = view.fb*(r@n[i])/z[i]
            err = pred-d
            w = 1./np.maximum(1., abs(err)/.12)/np.sqrt(len(r))
            jac = np.zeros((len(err), 5))
            jac[:, :3] = view.fb*np.cross(n[i], r)/z[i]
            jac[:, 3+i] = -pred
            A += (jac.T*w)@jac
            g += jac.T@(w*err)
        need(np.linalg.cond(A) < 1.e7, "weak_bearing")
        step = -np.linalg.solve(A, g)
        if max(abs(step)) < 1.e-6:
            break
        step /= max(1., np.linalg.norm(step)/.08)
        n = n@cv2.Rodrigues(step[:3])[0].T
        z *= np.exp(step[3:])
    noise = [np.median(abs(view.fb*(r@n[i])/z[i]-d)) for i, (r, d) in enumerate(samples)]
    need(max(noise) < .17, "nonrectangular_planes")
    return np.vstack([n, np.cross(*n)]), z, max(noise)


def span(view, patch, basis, offsets, i):
    j = 1-i
    rays = view.rays[patch.idx]
    denom = rays@basis[i]
    need(denom.min() > .015, "grazing_plane")
    xyz = rays*(offsets[i]/denom[:, None])
    u = xyz@basis[j]-offsets[j]
    v = xyz@basis[2]
    left, right = np.percentile(u, [3., 98.])
    low, high = np.percentile(v, [2., 98.])
    unit = np.median(xyz[:, 2])/view.cam["fx"]
    need(right > 10.*unit and high-low > 10.*unit, "small_face")
    need(abs(left) <= .22*right+3.*unit and (u > 0.).mean() >= .82, "no_shared_edge")
    bins = np.column_stack([u/right, (v-low)/(high-low)])
    coverage = len(np.unique(np.clip(np.floor(bins*8.), 0, 7), axis=0))/64.
    need(coverage > .26, "sparse_face")
    return right, low, high, coverage


def dense(view, patch, basis, offsets, i, length, low, high):
    """Locate the three free extent limits on trusted full-resolution Q6.

    A sparse sample may establish the plane but cannot move its limits past
    native cells. Work in the actual projected patch, not a filled rectangle.
    """
    j = 1-i
    lo, hi = patch.limits
    x0, y0 = np.maximum(lo-10, 0)
    x1, y1 = hi+11
    box = np.s_[y0:y1, x0:x1]
    y, x = np.nonzero(view.valid[box])
    x, y = x+x0, y+y0
    cam = view.cam
    rx, ry = (x-cam["cx"])/cam["fx"], (y-cam["cy"])/cam["fy"]
    n = basis[i]
    den = n[0]*rx+n[1]*ry+n[2]
    live = (den > .015) & (abs(view.fb*den/offsets[i]-
            (view.raw[y, x]/64.-cam["d_cx"])) < .24)
    need(live.sum() >= 30, "thin_native_area")
    z = offsets[i]/den[live]
    def position(axis):
        a = basis[axis]
        return (a[0]*rx[live]+a[1]*ry[live]+a[2])*z
    u = position(j)-offsets[j]
    v = position(2)
    # Independent along-edge strips. Quantiles suppress isolated hot pixels
    # while the median across strips vetoes one local extension.
    def limit(orth, val, reach):
        inner = (orth >= .12) & (orth < .88)
        # The first patch can include a thin intersection rail beyond a
        # genuine short side. Search the whole measured half-line; requiring
        # hits only in its outer third would never let a long guess shrink.
        zone = inner & (val > 0.) & (val < 1.25*reach)
        selected = val[zone]
        bins = max(4, min(12, len(selected)//10))
        index = np.floor((orth[zone]-.12)*bins/.76)
        out = []
        for k in range(bins):
            points = selected[index == k]
            if len(points) >= 5:
                out.append(np.percentile(points, 99.))
        need(len(out) >= 4 and np.ptp(np.percentile(out, [20., 80.])) < .20*np.median(out),
             "no_extent_consensus")
        return np.median(out)
    far = limit((v-low)/(high-low), u, length)
    start = high-limit(u/length, high-v, high-low)
    end = low+limit(u/length, v-low, high-low)
    need(end > start and far > 0., "empty_face")
    return far, start, end


@dataclass(frozen=True)
class Candidate:
    pose: Pose
    method: str
    score: float
    residual: float


def fit(view, pair, constrained=None):
    basis, offsets, noise = fit_normals(view, pair) if constrained is None else constrained
    flat_test(view, pair, basis, offsets)
    intervals = [span(view, p, basis, offsets, i) for i, p in enumerate(pair)]
    (_, lo1, hi1, q1), (_, lo2, hi2, q2) = intervals
    overlap = min(hi1, hi2)-max(lo1, lo2)
    need(overlap > .48*max(hi1-lo1, hi2-lo2), "nonmatching_extent")
    sides = [dense(view, p, basis, offsets, i, *intervals[i][:3]) for i, p in enumerate(pair)]
    # Each observed surface measures the extent perpendicular to the other.
    (b, u0, u1), (a, v0, v1) = sides
    low, high = min(u0, v0), max(u1, v1)
    need(min(u1, v1)-max(u0, v0) > .64*(high-low), "edge_length_conflict")
    sizes = np.array([a, b, high-low])
    center = (np.r_[offsets, low] + sizes*.5)@basis
    # Only assign a name to the most vertical axis after recovering the
    # three lengths. The fit uses no support plane, known level or pose.
    k = np.argmax(abs(basis[:, 1]))
    need(abs(basis[k, 1]) > .72, "ambiguous_up")
    need(k == 2 or basis[k, 1] > 0., "underside")
    order = [k]+[t for t in range(3) if t != k]
    axes = basis[order].copy()
    axes[0] *= -np.sign(axes[0, 1])
    pose = Pose(center, axes, sizes[order], view.cam)
    hd_probe.geometry(dict(corners=pose.points()), view.cam)
    score = np.sqrt(q1*q2*len(pair[0].idx)*len(pair[1].idx))/(.12+noise)
    return Candidate(pose, "walls" if k == 2 else "top", float(score), float(noise))


def roof(view, candidate):
    """A third measured plane fixes the upper endpoint of two upright faces.

    An apparent silhouette can include a broad top. Do not use a whole
    patch contour as the front fold if Q6 actually measures its elevation.
    """
    pose = candidate.pose
    if candidate.method != "walls":
        return candidate
    xyz = pose.points()
    if not lines.facing(xyz, view.cam)[1, 0]:
        return candidate
    probe = hd_probe.prepare_q6(view.cam, dict(corners=xyz))
    match = next((p for p in probe.faces if p.axis == 0), None)
    if match is None:
        return candidate
    y, x = match.y, match.x
    valid = view.valid[y, x]
    if valid.sum() < max(16, len(y)*.4):
        return candidate
    xy = np.column_stack([x[valid], y[valid]])
    code = view.raw[y[valid], x[valid]]/64.-view.cam["d_cx"]
    n = pose.axes[0]
    projected = view.fb*(panels.rays(xy, view.cam)@n)
    target = float(np.median(projected/code))
    original = xyz[1]@n
    if min(abs(target), abs(original)) < 1. or target*original <= 0.:
        return candidate
    diff = abs(projected/target-code)
    useful = diff < .35
    span = np.bincount(match.cells[valid][useful], minlength=16).reshape(4, 4)
    if (useful.mean() < .65 or (span > 0).sum() < 5 or
            span.any(0).sum() < 2 or span.any(1).sum() < 2 or
            np.median(diff) >= np.median(abs(projected/original-code))):
        return candidate
    delta = target-original
    if abs(delta) > .15*pose.side[0]:
        return candidate
    changed = Pose(pose.center+.5*delta*n, pose.axes, pose.side+[delta, 0., 0.], pose.cam)
    uv = lines.projection(changed.points(), view.cam)-lines.projection(xyz, view.cam)
    if np.linalg.norm(uv, axis=2).max() > 8.:
        return candidate
    return Candidate(changed, candidate.method, candidate.score, candidate.residual)


def collect(view, planes, folded):
    proposals, refusal = [], []
    for a, b in chain(combinations(planes, 2), folded):
        if abs(a.normal@b.normal) >= .60:
            continue
        gap = np.maximum(0., np.maximum(a.limits[0], b.limits[0])-np.minimum(a.limits[1], b.limits[1]))
        if np.linalg.norm(gap) > 36.:
            continue
        try:
            proposals.append(fit(view, (a, b)))
        except measure.NUMERIC as exc:
            refusal.append(str(exc)[:64])
    proposals.sort(key=lambda p: -p.score)
    return proposals, refusal
