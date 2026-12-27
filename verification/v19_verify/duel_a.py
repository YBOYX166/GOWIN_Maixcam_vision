"""Binocular line mixtures for offline refinement of a single rigid box.

Image-space fit of coherent signed step runs, including slanted segments.
Several competing explanations of a line are retained.  Only a joint stereo
pose can choose between explanations.  Metric scale remains tied to measured
Q6 on the interiors of visible planes.  An abstention is explicit and the
caller owns any comparison to the unmodified proposal.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter

from geometry_v11 import measure
from geometry_v11.joint import bundle, lines
from geometry_v11.panels import need
from geometry_v11.optics import projective as pg
from geometry_v11.quality import solid_evidence, visibility


# The two taps describe position and slope of a line, not two independent
# 3-D points. The four residuals in both cameras have ONE joint mixture label.
_TAPS = np.array([.2, .8])
_MAX_MODES = 4


@dataclass
class Segment:
    a: int
    b: int
    outer: bool
    targets: np.ndarray
    sigma: np.ndarray
    likelihood: np.ndarray


def _ridge(derivative, fractions, origin, line, sign, pitch):
    """Refine both eyes independently around a coherent Hough maximum."""
    n = len(fractions)
    p = np.column_stack((np.ones(n), fractions - .5))
    # Locate the subpixel derivative ridge per station, then robustly fit
    # all stations. A partial occlusion must not invalidate the whole strip.
    grid = np.rint((p @ line - origin) / pitch).astype(int)
    k = np.arange(n)
    band = grid[:, None] + np.arange(-3, 4)
    if band.min() < 1 or band.max() >= derivative.shape[1]-1:
        return None
    grad = sign * derivative
    j = band[k, np.argmax(grad[k[:, None], band], axis=1)]
    lo, mid, hi = grad[k, j-1], grad[k, j], grad[k, j+1]
    sharp = 2. * mid - lo - hi
    good = (mid >= lo) & (mid > hi) & (mid > 1.3) & (sharp > .005)
    good &= sharp > .004 * mid
    if good.sum() < max(6, .32 * n) or np.ptp(fractions[good]) < .45:
        return None
    y = origin + pitch * (j + .5 * (hi-lo) / np.maximum(.005, sharp))
    w = np.maximum(0., mid) / (np.maximum(0., mid) + 5.) * good
    fit = line
    for _ in range(4):
        wt = w / (1. + ((p @ fit - y) / .75)**2)
        a = p.T * wt
        fit = np.linalg.solve(a @ p, a @ y)
    support = wt.sum() / n
    if support < .10 or np.max(abs(fit - line)) > 2.8:
        return None
    residual = np.sqrt(np.average((p @ fit - y)**2, weights=wt))
    return fit, support, residual


def _segment(eyes, uv, a, b, outer, radius):
    # Rectified epipolar geometry makes the projected fractions identical:
    # both views have identical Z at either endpoint.
    v = uv[:, b] - uv[:, a]
    length = np.linalg.norm(v, axis=1)
    if length.min() < 13.:
        return None
    normal = v[:, [1, 0]] * [-1., 1.] / length[:, None]
    if normal[0] @ normal[1] < .95:
        return None
    count = min(80, int(.82 * length.min()))
    t = np.linspace(.09, .91, count)
    pitch = .375
    offsets = np.arange(-radius - 6., radius + 6.01, pitch)
    centers = uv[:, a, None, :] + t[:, None] * v[:, None, :]
    xy = centers[:, :, None, :] + offsets[:, None] * normal[:, None, None, :]
    strip = np.array([cv2.remap(image.astype('f', copy=False), coords.astype('f'), None,
                               cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                      for image, coords in zip(eyes, xy, strict=True)])
    grad = gaussian_filter1d(strip, .8 / pitch, order=1, axis=-1) / pitch
    valid = ((xy > 1.) & (xy < np.array(eyes[0].shape[::-1]) - 2.)).all(-1)
    grad[~valid] = 0.
    left, right = grad
    # Equal sign and clipped contribution per station. Very strong printing
    # over a few sites cannot dominate a long, lower contrast side.
    level = np.minimum(abs(left), abs(right))
    evidence = np.where(left * right > 0., np.sign(left) * level/(level+5.), 0.)
    # Hough scores in centre offset / transverse rise coordinates.
    cap = min(8., .065 * length.min())
    rise = np.arange(-np.ceil(cap), np.ceil(cap)+.001, .75)
    offset = offsets[(offsets >= -radius) & (offsets <= radius)]
    x = ((offset[:, None] - offsets[0]) + (t-.5) * rise[:, None, None]) / pitch
    idx = np.floor(x).astype(int)
    frac = x - idx
    row = np.arange(count)
    score = np.mean((1.-frac) * evidence[row, idx] + frac * evidence[row, idx+1], axis=-1)
    mag = abs(score)
    ii, jj = np.nonzero((mag >= maximum_filter(mag, size=(5, 7))) & (mag > .095))
    candidates = []
    for i, j in sorted(zip(ii, jj), key=lambda ij: -mag[ij])[:10]:
        rough = np.array([offset[j], rise[i]])
        pair = [_ridge(g, t, offsets[0], rough, np.sign(score[i, j]), pitch) for g in grad]
        if any(r is None for r in pair):
            continue
        fit, support, scatter = zip(*pair, strict=True)
        delta = np.array(fit) @ np.stack([np.ones(2), _TAPS-.5])
        disparity = np.max(abs(delta[0]-delta[1]))
        if disparity > 1.8 or max(abs(delta.ravel())) > radius + 2.:
            continue
        density = min(support)
        uncertainty = (.32 + .35 * max(scatter) + .07 / np.sqrt(density))
        quality = (mag[i, j] + density) * .5 / uncertainty
        quality *= np.exp(-.5 * (disparity/1.)**2)
        if any(np.max(abs(delta - prev[1])) < 1. for prev in candidates):
            continue
        candidates.append((quality, delta, uncertainty))
    if not candidates:
        return None
    # The seed is a search proposal, not a hard match. Close but weak peaks
    # still compete with displaced, high-coherence runs across the segment.
    ranked = sorted(candidates, key=lambda r: -r[0])[:_MAX_MODES]
    strengths, delta, sigma = map(np.array, zip(*ranked, strict=True))
    center = uv[:, a, None, :] + _TAPS[:, None] * v[:, None, :]
    target = center + delta[..., None] * normal[:, None, :]
    leverage = min(1., length.min()/50.) * (1. if outer else .6)
    return Segment(a, b, outer, target, sigma/np.sqrt(leverage),
                   np.minimum(1., strengths)**2)


class Mixture:
    def __init__(self, segments):
        n = len(segments)
        need(n >= 4 and sum(s.outer for s in segments) >= 3, "few_stereo_segments")
        need(len({s.a ^ s.b for s in segments}) == 3, "missing_direction")
        self.a = np.array([s.a for s in segments])
        self.b = np.array([s.b for s in segments])
        self.target = np.zeros((n, _MAX_MODES, 2, 2, 2))
        self.sigma = np.ones((n, _MAX_MODES))
        self.prob = np.zeros((n, _MAX_MODES))
        for i, s in enumerate(segments):
            q = len(s.targets)
            self.target[i, :q] = s.targets
            self.sigma[i, :q] = s.sigma
            self.prob[i, :q] = s.likelihood

    def equations(self, uv, duv, blur):
        p = uv[:, self.a].transpose(1, 0, 2)
        dp = duv[:, self.a].transpose(1, 0, 2, 3)
        v = uv[:, self.b].transpose(1, 0, 2) - p
        dv = duv[:, self.b].transpose(1, 0, 2, 3) - dp
        length = np.linalg.norm(v, axis=2)
        need(length.min() > 3., "folded_projection")
        normal = v[..., [1, 0]] * [-1., 1.] / length[..., None]
        d = self.target - p[:, None, :, None, :]
        err = np.einsum('nkeij,nej->nkei', d, normal)
        fraction = np.einsum('nkeij,nej->nkei', d, v / length[..., None]**2)
        j0 = np.einsum('nejq,nej->neq', dp, normal)
        j1 = np.einsum('nejq,nej->neq', dv, normal)
        jac = -j0[:, None, :, None, :] - fraction[..., None] * j1[:, None, :, None, :]
        var = self.sigma**2 + blur**2
        # One sign/offset/slope component for all four taps, plus a uniform
        # outlier component. The latter absorbs inconsistent and hidden lines.
        mass = self.prob * np.exp(-.5 * (err**2).mean((2, 3)) / var)
        total = .012 + mass.sum(1)
        probability = mass / total[:, None]
        w = probability / var
        return (-4.*np.log(total).sum(), err.ravel(), jac.reshape(-1, 9),
                np.repeat(w.ravel(), 4), probability)


def _cost(pose, mixture, data, chart, base, blur):
    pts, jac, rot = pose.differential()
    uv, duv = pg.optical(pose.cam, pts, jac)
    value, r, j, w, probability = mixture.equations(uv, duv, blur)
    normal = (j.T * w) @ j
    rhs = -(j.T * w) @ r
    native, dg = pg.native(pose, data, pts, jac, rot)
    # A group of neighbouring tiles measures one plane, and the same texture
    # can bias all the Q6 observations on it. Do not let tile count dominate.
    w0 = data.inverse_sigma**2 * .40
    u = np.hypot(1., native/.14)
    nw = w0/u
    value += .14**2 * np.sum(w0*(u-1.))
    normal += (dg.T * nw) @ dg
    rhs -= (dg.T * nw) @ native
    gr, gj = pg.ground(chart, pose, pts, jac, rot, direction=.018)
    gw = 1./np.hypot(1., gr / 1.5)
    value += 1.5**2 * np.sum(1./gw-1.)
    normal += (gj.T * gw) @ gj
    rhs -= (gj.T * gw) @ gr
    residual = ((uv-base) / 6.).ravel()
    du = duv.reshape(-1, 9) / 6.
    value += .5 * (residual @ residual)
    normal += du.T @ du
    rhs -= du.T @ residual
    return value, normal, rhs, probability


def _optimize(seed, mixture, data, chart, uv):
    pose = seed
    for blur in (1.7, .65, 0.):
        current = _cost(pose, mixture, data, chart, uv, blur)
        for _ in range(9):
            loss, info, rhs = current[:3]
            step = np.linalg.solve(info + np.diag(np.maximum(1.e-7, np.diag(info))*.001), rhs)
            if abs(step).max() < 2.e-4:
                break
            for frac in (1., .5, .25):
                new = pose.step(step * frac)
                value = _cost(new, mixture, data, chart, uv, blur)
                if value[0] < loss:
                    pose, current = new, value
                    break
            else:
                break
    return pose, current


def _estimate(frames, cam, baseline, info):
    need(baseline is not None, "no_initial_solid")
    seed = pg.Pose.read(baseline.proposal["corners"], cam)
    chart, ev = baseline.chart, baseline.evidence
    base = seed.points()
    uv = lines.projection(base, cam)
    data = bundle.quantized_observations(cam, base, *ev.observed)
    eyes = tuple(np.asarray(image, dtype=np.float32) for image in ev.eyes)
    radius = np.clip(.075 * np.linalg.norm(np.ptp(uv[0], axis=0)), 6., 18.)
    segments = []
    for a, b, outer in lines.visible(base, cam):
        found = _segment(eyes, uv, a, b, outer, radius)
        if found is not None:
            segments.append(found)
    info.update(segments=len(segments), modes=sum(len(s.targets) for s in segments),
                support=data.counts)
    mixture = Mixture(segments)
    before = _cost(seed, mixture, data, chart, uv, 0.)[0]
    pose, (after, _, _, probabilities) = _optimize(seed, mixture, data, chart, uv)
    pts = pose.points()
    old = np.median(abs(data.error(base, cam)))
    new = np.median(abs(data.error(pts, cam)))
    move = np.max(np.linalg.norm(lines.projection(pts, cam) - uv, axis=2))
    kept = probabilities.max(axis=1) > .5
    info.update(retained=int(kept.sum()), shift_px=move, gain=before-after,
                before_px=old, after_px=new,
                net_angle_deg=np.rad2deg(np.linalg.norm(pose.axes[0]-seed.axes[0])))
    need(after < before - .01, "no_joint_gain")
    need(kept.sum() >= 4 and len(set((mixture.a ^ mixture.b)[kept])) == 3, "ambiguous_segments")
    need(move < radius and np.max(abs(np.log(pose.side / seed.side))) < .2,
         "incompatible_outline")
    need(new < .33 and new <= old + .05, "depth_mismatch")
    need(np.linalg.norm(pose.axes[0]-chart.n) <= np.deg2rad(6.), "ground_conflict")
    candidate = measure.geometry(pose.side[[1, 2, 0]], pts, cam)
    visibility.check(frames, cam, candidate)
    solid_evidence.outside(candidate, cam, ev.observed)
    if baseline.zones is not None:
        baseline.zones.disjoint(candidate)
    return candidate


def solve(frames, cam, maps, initial, baseline):
    """The map is applied on board. Only the calibrated rectified eyes enter."""
    info = {}
    try:
        return _estimate(frames, cam, baseline, info), info
    except measure.NUMERIC as exc:
        return {"reason": str(exc)[:88] or "unstable_geometry"}, info
