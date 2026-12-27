"""A vertical edge may change polarity repeatedly across the print.

The vanishing point is known from the current measured support normal.
Profile each short row group with its own two radiances, then estimate
one line position for the whole height in each raw sensor.
"""
import numpy as np
from scipy.special import ndtr

from ...panels import need
from ..registration.faces import Local
from . import optical, strips


class Columns(Local):
    def __init__(self, strip, edge):
        keep = (strip.along > .08) & (strip.along < .92)
        u = strip.along[keep]
        self.eye = strip.values[keep]
        self.jac = strip.jac[keep]
        self.raw = strip.normal[keep]
        count = int(np.clip(min(edge.length)/2., 6, 100))
        self.row = np.minimum((u*count).astype(int), count-1)
        self.count = count
        # A translated 3-D upright still passes through the gravity
        # vanishing point. Its signed image displacement scales as 1/Z.
        self.zoom = edge.depth.mean() / ((1.-u)*edge.depth[0]+u*edge.depth[1])

    def moments(self, d, exact=False):
        x = self.raw[:, None] - self.zoom[:, None]*d
        if exact:
            spread = optical.integral(self.raw, self.jac, self.zoom[:, None]*d, .75)
        else:
            pitch = np.linalg.norm(self.jac, axis=1)[:, None]
            spread = ndtr(x/(np.sqrt(.75**2+1./12.)*pitch))
        # Gaussian neighbourhood follows the proposal. Constant and
        # step amplitude have separate solutions per row and exposure half.
        weight = np.exp(-.5*(x/2.1)**2)

        def sums(values):
            ans = np.zeros((self.count, len(d)))
            np.add.at(ans, self.row, values)
            return ans

        total = np.maximum(1.e-8, sums(weight))
        step = sums(weight*spread)
        energy = sums(weight*spread**2) - step**2/total
        out = []
        for radiance in self.eye.T:
            y = radiance[:, None]
            light = sums(weight*y)
            variation = sums(weight*y**2) - light**2/total
            dot = sums(weight*spread*y)-step*light/total
            explained = dot**2/np.maximum(energy, 1.e-8)
            out.append(np.sign(dot)*explained/(variation+4.*total))
        a, b = out
        return np.where(a*b > 0., np.sign(a)*np.minimum(abs(a), abs(b)), 0.)


def trace(frames, grid, e):
    need(e.a ^ e.b == 1, "vertical_required")
    cols = [Columns(strips.collect(frames, grid, e, k), e) for k in (0, 1)]
    coarse = np.stack([c.moments(optical.POSITION) for c in cols])
    vote = np.sqrt(np.prod(np.abs(coarse).mean(1), 0))
    # A competing printed stripe near the fringe cannot displace the
    # hinge by itself. The original optical neighbourhood remains finite.
    merit = vote * np.exp(-.5*(optical.POSITION/4.)**2)
    i = int(np.argmax(merit))
    guess = optical.POSITION[i]
    need(merit[i] > .20 and abs(guess) < 3.75, "weak_vertical")
    rival = abs(guess-optical.POSITION) > 1.75
    need(merit[rival].max() < .90*merit[i], "ambiguous_vertical")
    offsets = guess + np.arange(-1.25, 1.26, .125)
    values = [c.moments(offsets, exact=True) for c in cols]
    corrected = []
    support = []
    for value in values:
        curve = abs(value).mean(0)
        k = int(curve.argmax())
        need(0 < k < len(offsets)-1, "unstable_vertical")
        a, b, c = curve[k-1:k+2]
        corrected.append(offsets[k] + .0625*(c-a)/max(2.*b-a-c, 1.e-8))
        support.append(value[:, k])
    need(abs(corrected[0]-corrected[1]) < .90, "vertical_disagreement")
    # A gradient reversal across sensors at the same world height must
    # not be rescued by the absolute energy measure.
    a, b = support
    mass = np.sqrt(abs(a*b))
    same = (a*b > 0.) & (mass > .12)
    need(mass[same].sum() > .6*mass.sum() and same.sum() >= 4 and
         np.ptp(np.flatnonzero(same)) >= .4*len(same), "vertical_polarity")
    dst = np.stack([e.location(k, .5) for k in range(2)]) + e.normal*np.array(corrected)[:, None]
    return optical.Observation(e, dst[:, None], np.array([.5]), np.array([vote[i]]), np.array([False]))
