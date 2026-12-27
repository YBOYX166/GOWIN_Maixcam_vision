"""Slanted edge localization on integer raw pixels, with optical nuisance terms.

The signal model consists of a local light ramp and the integral of one
Gaussian-blurred step over a raw pixel. The step can be dark-to-bright or
bright-to-dark. No per-sensor intensity calibration is assumed.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

from ...panels import need
from ..registration.faces import Local
from . import strips


POSITION = np.arange(-4., 4.01, .25)
BLUR = np.array([.5, .80, 1.15, 2.0])
LEAN = np.arange(-3., 3.01)
DX = np.array([-.5, 0., .5])*np.sqrt(.6)
WEIGHTS = np.array([5., 8., 5.])/18.


def integral(t, jac, offsets, sigma):
    """Gaussian PSF plus two-dimensional unit-pixel aperture by quadrature."""
    grid = t[:, None] - offsets
    std = np.linalg.norm(jac, axis=1)[:, None] * sigma
    result = np.zeros_like(grid)
    for i, j in np.ndindex(3, 3):
        phase = (jac[:, 0]*DX[i] + jac[:, 1]*DX[j])[:, None]
        result += WEIGHTS[i]*WEIGHTS[j]*ndtr((grid + phase) / std)
    return result


class Patch(Local):
    def __init__(self, strip, start, stop, gap):
        ok = (strip.along >= start) & (strip.along < stop)
        x = strip.normal
        # Exclude the return edge of a nearby lip. An unresolved doublet
        # is observed once as an interval, never as two independent lines.
        if 2.5 <= abs(gap) < strips.HALF+2.:
            ok &= x*np.sign(gap) < abs(gap)-1.
        need(ok.sum() >= 40, "insufficient_samples")
        self.t = x[ok]
        self.jac = strip.jac[ok]
        tangent = strip.tangent[ok]
        a = np.column_stack((np.ones(len(self.t)), tangent-tangent.mean(), self.t))
        self.inv = np.linalg.solve(a.T @ a, a.T)
        self.ramp = a
        # Fit both temporal halves separately, without comparing left
        # and right camera gain or replacing raw data with interpolated pixels.
        self.value = strip.values[ok]
        self.base = self.inv @ self.value
        self.center = self.value - a @ self.base
        self.power = (self.center**2).sum(0) + 2.**2 * len(self.t)

    def score(self, response):
        # Variable projection: [black level, along-edge illumination,
        # normal illumination] and step amplitude are linear nuisances.
        q = self.inv @ response
        y = response - self.ramp @ q
        norm = (y*y).sum(0)
        dot = self.center.T @ y
        contrast = dot / np.maximum(1.e-5, norm)
        gain = (dot*contrast) / self.power[:, None]
        ramp = self.base[2, :, None] - q[2] * contrast
        # A smooth shadow is already explained by the ramp. Penalize
        # attempts to synthesize a sharp transition with two opposite ramps.
        fraction = abs(contrast) / (abs(contrast) + 3.*abs(ramp) + 1.)
        return np.where((norm >= .15) & (abs(contrast) > 5.) & (abs(contrast) < 290.),
                        np.sign(contrast) * gain * fraction, 0.)

    def search(self):
        # For discovery only, match the second moment of a unit square.
        sigma = np.sqrt(BLUR**2 + 1./12.)[None, :, None]
        distance = (self.t[:, None]-POSITION) / np.linalg.norm(self.jac, axis=1)[:, None]
        response = ndtr(distance[:, None]/sigma)
        votes = self.score(response.reshape(len(self.t), -1))
        y = votes.reshape(2, len(BLUR), len(POSITION))
        return np.where(y[0]*y[1] > 0., np.sign(y[0])*np.minimum(abs(y[0]), abs(y[1])), 0.)

    def fine(self, guess, direction, sigma):
        offsets = guess+np.arange(-1.25, 1.26, .125)
        score = direction * self.score(integral(self.t, self.jac, offsets, sigma))
        need(np.min(np.max(score, axis=1)) >= .15, "temporal_disagreement")
        need(np.ptp(score.argmax(1)) <= 4, "temporal_disagreement")
        peak = score.mean(0)
        i = int(peak.argmax())
        need(0 < i < len(peak)-1, "unlocalized")
        a, b, c = peak[i-1:i+2]
        shift = .5 * (c-a) / max(2.*b-a-c, 1.e-8)
        return float(offsets[i] + .125*shift), float(b)


def line(votes, params):
    """A single polarity and linear tilt must explain both cameras."""
    l, r = votes
    paired = np.where(l*r > 0., np.sign(l)*np.minimum(abs(l), abs(r)), 0.)
    # Keep a wide-response comparison as a shadow diagnostic only.
    order = np.abs(paired[:, :-1]).argmax(1)
    k = np.arange(len(params))
    x = np.arange(len(POSITION))
    scores = paired[k[:, None], order, x]
    scores = np.where(abs(paired[:, -1]) > 1.12*abs(scores), 0., scores)
    offset = np.rint((params-.5)[:, None] * LEAN / .25).astype(int)
    idx = offset[..., None] + x
    inside = (idx >= 0) & (idx < len(POSITION))
    pool = scores[k[:, None, None], idx.clip(0, len(x)-1)] * inside
    merit = np.stack((np.maximum(pool, 0.), np.maximum(-pool, 0.))).mean(1)
    # The Q6 solution is only a search neighbourhood; do not lock the peak.
    merit *= np.exp(-.5*((POSITION/4.5)**2 + (LEAN[:, None]/4.5)**2))
    sign, tilt, peak = np.unravel_index(np.argmax(merit), merit.shape)
    best = float(merit[sign, tilt, peak])
    need(best > .10 and 0 < peak < len(x)-1, "no_coherent_step")
    distant = abs(POSITION-POSITION[peak]) > 2.
    need(np.max(merit[..., distant]) < .94*best, "multiple_parallel_edges")
    direction = 1. if sign == 0 else -1.
    pred = POSITION[peak] + LEAN[tilt]*(params-.5)
    active = direction * pool[:, tilt, peak] > .14
    widths = order[k, idx[:, tilt, peak].clip(0, len(x)-1)]
    return pred, direction, active, BLUR[widths]


@dataclass(frozen=True, repr=False)
class Observation(Local):
    edge: object
    target: np.ndarray
    fraction: np.ndarray
    quality: np.ndarray
    blend: np.ndarray
    positive: bool = False


def locate(frames, grid, edge):
    length = min(edge.length)
    margin = max(.035, 2.5/length)
    count = int(np.clip(length/9., 4, 20))
    bounds = np.linspace(margin, 1.-margin, count+1)
    raw = [strips.collect(frames, grid, edge, s) for s in range(2)]
    patches = []
    for u, v in zip(bounds[:-1], bounds[1:], strict=True):
        z = .5*(u+v)
        gaps = ([float(edge.gap(k, z)) for k in range(2)]
                if edge.other is not None else [np.inf]*2)
        blend = min(map(abs, gaps)) < 2.5
        if blend and not edge.outer:
            continue
        try:
            stripes = [Patch(s, u, v, np.inf if blend else gap)
                       for s, gap in zip(raw, gaps, strict=True)]
            patches.append((z, blend, stripes))
        except (ValueError, np.linalg.LinAlgError):
            continue
    need(len(patches) >= 3, "insufficient_sectors")
    params = np.array([p[0] for p in patches])
    votes = np.stack([[pair[k].search() for _, _, pair in patches] for k in range(2)])
    pred, sign, active, widths = line(votes, params)
    targets, picked, quality, blend = [], [], [], []
    for k in np.flatnonzero(active):
        t, mixed, pair = patches[k]
        try:
            values = [s.fine(pred[k], sign, widths[k]) for s in pair]
        except ValueError:
            continue
        delta, score = np.array(values).T
        if abs(delta[0]-delta[1]) > .90:
            continue
        target = np.stack([edge.location(s, t) for s in range(2)]) + delta[:, None]*edge.normal
        targets.append(target)
        picked.append(t)
        quality.append(float(min(score)))
        blend.append(mixed)
    need(len(picked) >= max(3, count*.30) and np.ptp(picked) > .42, "short_step")
    return Observation(edge, np.stack(targets, 1), np.array(picked), np.array(quality),
                       np.array(blend), bool(sign > 0))
