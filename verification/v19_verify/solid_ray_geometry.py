"""Geometry for the two fixed-ray experiments. No image, device or label I/O.

An outward face plane is stored as a signed support coordinate along an axis
of the orthonormal object frame. In this module disparity excludes d_cx. The
right image is sampled only at an actual hardware correspondence, a specified
physical plane, or at colour-only distractors. No host depth search or fill.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from geometry_v11 import panels
from geometry_v11.joint import lines
from geometry_v11.optics.projective import Pose
from geometry_v11.panels import need


@dataclass(frozen=True)
class Shot:
    eye: tuple
    xy: np.ndarray
    ray: np.ndarray
    obs: np.ndarray
    ok: np.ndarray
    cells: np.ndarray


def samples(ev, frames, seed, k):
    """Fix a padded sensor domain before fitting any boundary. Each half has
    its own Q6 median, mask, independent intensity stack and spatial lattice.
    No median or exclusion mask from the other half may certify a pixel.
    """
    cam = seed.cam
    uv = panels.project(seed.points(), cam)
    pad = np.clip(.33*np.ptp(uv, axis=0), 28., 88.)
    start = np.maximum(4, np.floor(uv.min(0)-pad).astype(int))
    stop = np.minimum([636, 476], np.ceil(uv.max(0)+pad).astype(int))
    need(np.all(stop-start > 12), "tiny_domain")
    step = max(2, int(np.ceil(np.sqrt(np.prod(stop-start)/12500.))))
    x, y = (np.arange(a+(k-1)*(step//2), b, step) for a, b in zip(start, stop))
    xy = np.column_stack([a.ravel() for a in np.meshgrid(x, y)])
    x, y = xy.T
    q = ev.med[k, y, x].astype(float)/64.
    ok = ev.pairs[k, y, x] & (q > max(0., cam["d_cx"])) & (q < 96.) & (x-q >= 3.)
    eyes = []
    for key in ("left", "right"):
        plane = np.zeros((480, 640), "f")
        for f in frames[4*k-4:4*k]:
            plane += f[key]
        eyes.append(plane*.25)
    return Shot(tuple(eyes), xy, panels.rays(xy, cam), q-cam["d_cx"], ok, (y//11)*64+x//11)


def bounds(pose, axes):
    v = pose.points()@axes.T
    # Rotation is estimated independently so a projected envelope would
    # artificially inflate all spans. Keep the old spans only as a search ROI.
    return v.mean(0)+np.array([[-.5], [.5]])*pose.side


def pose_for(cam, axes, cuts):
    side = cuts[1]-cuts[0]
    need(side.min() > 0. and np.isfinite(cuts).all(), "unordered_slab")
    return Pose(cuts.mean(0)@axes, axes, side, cam)


def intersect(direction, cuts, origin=None):
    """Finite solid, not its infinite plane extensions. Rays have optical Z=1.

    direction and origin are already in object axes. A parallel ray exterior
    to a slab misses the entire solid. A ray past an edge must not count as
    a nearer measurement or a meaningful constraint on that plane.
    """
    bars = cuts if origin is None else cuts-origin
    parallel = abs(direction) < 1.e-12
    den = np.where(parallel, 1., direction)
    near = np.where(parallel, -np.inf, np.where(direction > 0, bars[0], bars[1])/den)
    far = np.where(parallel, np.inf, np.where(direction > 0, bars[1], bars[0])/den)
    bad = np.any(parallel & ((bars[0] > 0.) | (bars[1] < 0.)), axis=1)
    enter = near.max(1)
    hit = (~bad) & (enter > 0.) & (far.min(1) >= enter)
    return hit, np.where(hit, enter, np.inf), np.where(hit, near.argmax(1), -1)


def inside(xy, polygon, margin):
    """Inside every projected edge by a signed distance in sensor pixels."""
    centre = polygon.mean(0)
    good = np.ones(len(xy), bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        normal = (b-a)[[1, 0]]*[-1., 1.]
        normal *= np.sign((centre-a)@normal)/max(1.e-9, np.linalg.norm(normal))
        good &= (xy-a)@normal > margin
    return good


def _anchors(shot, seed):
    """The nomination supplies approximate orientation and donor locations,
    never the metric offset of a donor. All usable pixels in a donor core
    participate in the median, including any that disprove the nomination.
    """
    points = seed.points()
    uv = panels.project(points, seed.cam)
    facing = lines.facing(points, seed.cam)
    mask = {}
    for i, bit in enumerate(lines.BITS):
        if not facing[:, i].any():
            continue
        a, b = lines.BITS[lines.BITS != bit]
        j = bit if facing[1, i] else 0
        good = shot.ok & inside(shot.xy, uv[j+np.array([0, a, a+b, b])], 5.5)
        if good.sum() >= 12 and len(np.unique(shot.cells[good])) >= 4:
            mask[int(facing[1, i]), i] = np.flatnonzero(good)
    return mask


def _offset(shot, ids, axis, fb):
    raw = fb*(shot.ray[ids]@axis)
    value = np.median(raw/shot.obs[ids])
    if abs(value) < 1.:
        return None
    coeff = 1./value
    obs = shot.obs[ids]
    for _ in range(3):
        error = obs-raw*coeff
        weight = 1./(1.+(error/.18)**2)
        coeff = (weight*raw)@obs/max(1.e-8, (weight*raw)@raw)
    residual = obs-raw*coeff
    med = np.median(abs(residual))
    ok = abs(residual) < .45
    if (abs(coeff) < 1.e-9 or med > .28 or ok.mean() < .64 or
            ok.sum() < 10 or len(np.unique(shot.cells[ids[ok]])) < 4):
        return None
    return float(1./coeff), float(med), ids[ok]


def _turn(shot, anchors, axes, fb):
    """Estimate one yaw correction after eliminating each wall offset.
    A narrow or foreshortened donor cannot steer the orientation by itself.
    """
    rhs = den = 0.
    for (_, i), ids in anchors.items():
        if i == 0:
            continue
        fit = _offset(shot, ids, axes[i], fb)
        if fit is None:
            continue
        p, sigma, use = fit
        ray = shot.ray[use]
        d = fb/p*(ray@axes[i])
        j = fb/p*(ray@np.cross(axes[0], axes[i]))
        e = shot.obs[use]-d
        w = 1./(1.+(e/.17)**2)
        j = j-d*((w*j)@d)/max(1.e-9, (w*d)@d)
        w *= len(np.unique(shot.cells[use]))/(len(use)*max(.08, 1.48*sigma)**2)
        rhs += (w*j)@e
        den += (w*j)@j
    if den < 1./np.deg2rad(1.5)**2:
        return 0.
    return rhs/den


def donors(shots, seed, chart, family, trace, nominated):
    """Two independent plane fits. The camera chart comes from the current
    accepted burst. Its measured support normal is never invented from pose.
    """
    fb = seed.cam["fx"]*seed.cam["baseline_mm"]
    up = np.asarray(chart.n, float)
    need(np.linalg.norm(up-seed.axes[0]) <= np.deg2rad(3.), "floor_heading_conflict")
    a = seed.axes[1]-up*(seed.axes[1]@up)
    a /= np.linalg.norm(a)
    b = np.cross(up, a)*np.sign(np.linalg.det(seed.axes))
    axes = np.array([up, a, b])
    # Only originally witnessed faces can nominate offsets. For instance
    # a very thin roof projected into the far wall is not a third donor.
    # It is still tested for contradictions on the final, finite shape.
    anchors = [{key: ids for key, ids in _anchors(shot, seed).items() if key[1] in nominated}
               for shot in shots]
    trace["core_pixels"] = [{str(i): len(ids) for (_, i), ids in a.items()} for a in anchors]
    need(all(len(a) >= 2 for a in anchors), "few_native_anchor_cores")
    yaw = np.array([_turn(shot, ids, axes, fb) for shot, ids in zip(shots, anchors)])
    trace["turn_deg"] = np.rad2deg(yaw).tolist()
    need(max(abs(yaw)) < np.deg2rad(3.) and np.ptp(yaw) < np.deg2rad(1.5),
         "inconsistent_yaw")
    turn = yaw.mean()
    axes = axes@cv2.Rodrigues(up*turn)[0].T
    rough = bounds(seed, axes)
    cut = rough.copy()
    witness = {}
    support = []
    for j, i in sorted(anchors[0].keys() & anchors[1].keys()):
        fits = [_offset(shot, ids[j, i], axes[i], fb) for shot, ids in zip(shots, anchors)]
        if any(f is None for f in fits):
            continue
        p = np.array([f[0] for f in fits])
        face = float(p.mean())
        need(face*(2*j-1) < 0., "backfacing_donor")
        spread = np.ptp(p)
        need(spread/abs(face)*fb/seed.center[2] < .16, "unstable_plane")
        need(abs(face-rough[j, i]) < max(18.*seed.displacement(), .32*seed.side[i]),
             "donor_outside_nomination")
        cut[j, i] = face
        witness[i] = j
        support.append(dict(axis=int(i), cells=[int(len(np.unique(s.cells[f[2]])))
                                                for s, f in zip(shots, fits)],
                            residual_px=[f[1] for f in fits], spread_mm=float(spread)))
    trace["donors"] = support
    need(len(witness) >= 2, "weak_native_donors")
    if family == "top":
        need(0 in witness, "missing_native_roof")
    else:
        need(1 in witness and 2 in witness, "missing_native_walls")
    need(np.all(cut[1] > cut[0]), "donor_crossing")
    return axes, cut, witness


_PATCH = np.array([(x, y) for y in (-2, 0, 2) for x in range(-3, 4)], "f")
_CONTROLS = np.r_[3:13, -12:-2].astype("f")


class TextureLookup:
    """A given site on the same physical donor has one transfer, even
    when several edges request it. All state is local to a single call.
    """
    def __init__(self, shot):
        self.shot = shot
        self.cache = {}

    def query(self, ids, i, axes, p, cam):
        if i not in self.cache:
            self.cache[i] = np.full(len(self.shot.xy), -2, np.int8)
        flags = self.cache[i]
        new = ids[flags[ids] == -2]
        if len(new):
            yes, no = texture(self.shot, new, axes[i], p, cam)
            flags[new] = yes.astype(np.int8)-no.astype(np.int8)
        return flags[ids] == 1, flags[ids] == -1


def texture(shot, ids, axis, p, cam):
    """Compare a single physical face between eyes. Test distinctiveness
    against lobes at both signs and a measured alternative if available.
    The shifted controls are optical vetoes, never disparity estimates.
    There is no positive vote for a flat, saturated or periodic patch.
    """
    if not len(ids):
        return np.zeros(0, bool), np.zeros(0, bool)
    fb = cam["fx"]*cam["baseline_mm"]
    u = shot.xy[ids, None].astype("f")+_PATCH
    d = (shot.ray[ids]@axis)[:, None]+_PATCH@np.asarray(
        [axis[0]/cam["fx"], axis[1]/cam["fy"]])
    delta = d*fb/p
    x = (u[..., 0]-cam["d_cx"]-delta).astype("f")
    y = u[..., 1].copy()
    valid = (x.min(1) >= 13.) & (x.max(1) < 626.) & (delta.min(1) > 0.)
    left = cv2.remap(shot.eye[0], u, None, cv2.INTER_LINEAR)
    spread = np.std(left, axis=1)
    grad = np.diff(left.reshape(-1, 3, 7), axis=2)
    valid &= (spread >= 4.) & (np.mean(grad*grad, axis=(1, 2)) >= 6.)
    valid &= (((left < 3.) | (left > 252.)).sum(1) <= 2)
    eligible = np.flatnonzero(valid)
    yes = np.zeros(len(ids), bool)
    no = np.zeros(len(ids), bool)
    if not len(eligible):
        return yes, no
    x, y = x[eligible], y[eligible]
    patch = left[eligible]
    anchor = (patch-patch.mean(1, keepdims=True))/spread[eligible, None]

    def compare(xr):
        im = cv2.remap(shot.eye[1], xr, y, cv2.INTER_LINEAR)
        center = im-im.mean(1, keepdims=True)
        sd = np.sqrt(np.mean(center*center, axis=1))
        corr = np.mean(center*anchor, axis=1)/np.maximum(sd, 1.)
        return np.where((sd >= 3.) & (((im < 3.) | (im > 252.)).sum(1) <= 2), corr, -1.)

    target = compare(x)
    selected = ids[eligible]
    current = shot.obs[selected]
    actual = compare((u[eligible, :, 0]-cam["d_cx"]-current[:, None]).astype("f"))
    contrast = shot.ok[selected] & (abs(current-delta[eligible, 10]) > 1.2)
    veto = contrast & (actual > .82) & (actual-target > .28)
    no[eligible] = veto
    unique = (target > .84) & ~veto & (~contrast | (target-actual > .10))
    # Compare the identical set of shifted controls in bounded batches.
    # No per-peak searches and no disparity is produced by this computation.
    use = np.flatnonzero(unique)
    for a in range(0, len(use), 512):
        sel = use[a:a+512]
        xx = x[sel, None, :]+_CONTROLS[None, :, None]
        yy = np.broadcast_to(y[sel, None, :], xx.shape).copy()
        im = cv2.remap(shot.eye[1], xx.reshape(len(sel), -1),
                       yy.reshape(len(sel), -1), cv2.INTER_LINEAR).reshape(xx.shape)
        im -= im.mean(2, keepdims=True)
        sd = np.sqrt(np.einsum("ijk,ijk->ij", im, im)/im.shape[2])
        rival = np.einsum("ijk,ik->ij", im, anchor[sel])/im.shape[2]/np.maximum(1., sd)
        unique[sel] = ((sd < 3.) | (target[sel, None]-rival > .10)).all(1)
    yes[eligible] = unique
    return yes, no
