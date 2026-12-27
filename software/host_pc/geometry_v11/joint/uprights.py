"""Recover standing faces directly from one synchronized stereo burst.

A vertical surface projects to a curve in (gravity-aligned x, floor-contact
row). Shadow and wall returns at a common column need not be merged into
one height. All bins here nominate hypotheses only. Fit and certification
always refer to the original pixel grid.
"""
from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np
from .. import field_corner, field_edges
from ..panels import need


@dataclass(frozen=True)
class Mode:
    disparity: float
    height: float
    columns: np.ndarray
    span: tuple
    score: float


@dataclass(frozen=True)
class Columns:
    x: np.ndarray
    contact: np.ndarray
    disparity: np.ndarray
    votes: np.ndarray
    height: np.ndarray

    def modes(self, limit=4):
        """Local consensus on observed height and inverse range.

        A mode may contain a break due to blank printing or an occlusion.
        Allow a bounded gap, then require real returns on each proposed side.
        """
        x, d, n, h = self.x, self.disparity, self.votes, self.height
        need(8 <= len(x) <= 1600, "sparse_or_cluttered_scene")
        dd = abs(np.log(d[:, None]/d))
        dh = abs(np.log(h[:, None]/h))
        mass = np.minimum(1., n/70.)**.45
        vote = np.maximum(0., 1.-(dd/.28)**2)*np.maximum(0., 1.-(dh/.135)**2)*mass
        score = vote.sum(1)
        groups = []
        for i in np.argsort(-score):
            if score[i] < 5.5 or len(groups) >= limit:
                break
            ids = np.flatnonzero((dd[i] < .28) & (dh[i] < .167))
            asc = ids[np.argsort(x[ids])]
            for idx in np.split(asc, np.flatnonzero(np.diff(x[asc]) > 55.)+1):
                if len(idx) < 8 or i not in idx or np.ptp(x[idx]) < 25.:
                    continue
                if any(len(np.intersect1d(idx, m.columns)) > .65*len(idx) for m in groups):
                    continue
                groups.append(Mode(np.median(d[idx]), np.median(h[idx]), idx,
                                   (x[idx].min(), x[idx].max()), score[i]))
        return groups


def accumulate(chart, q, mask):
    need(q.shape == mask.shape and q.ndim == 2 and mask.dtype == bool, "bad_grid")
    # Contact is projected in focal pixels and can exceed the image height.
    # Keep native one-pixel bins for 720p without doubling VGA workspaces.
    h, w = (1440, 768) if q.shape == (720, 1280) else (720, 384)
    v, u = np.nonzero(mask & (q > 0) & (q < 96*64))
    need(len(u) >= 100, "no_strong_pixels")
    x, y, d = chart.chart(np.column_stack([u, v]), q[v, u]/64.)
    base = d*chart.h/chart.B
    rise = base-y
    col = np.floor(x/3.).astype(int)+w//2
    row = np.floor(base).astype(int)
    valid = ((col > 0) & (col < w-1) & (row >= 6) & (row < h-6)
             & (rise > 7.) & (rise < 1.5*base) & (d > 3.8))
    need(valid.sum() >= 100, "no_elevated_stack")
    key = row[valid]*w+col[valid]
    acc = np.bincount(key, minlength=h*w).astype("f").reshape(h, w)
    den = cv2.boxFilter(acc, -1, (1, 9), normalize=False)
    lo, hi = np.full(w*h, np.inf, "f"), np.zeros(w*h, "f")
    np.minimum.at(lo, key, rise[valid])
    np.maximum.at(hi, key, rise[valid])
    low = cv2.erode(lo.reshape(h, w), np.ones((9, 1), "u1"))
    high = cv2.dilate(hi.reshape(h, w), np.ones((9, 1), "u1"))
    footprint = np.arange(h)[:, None]
    solid = ((low < np.minimum(55., .35*footprint+5.))
             & (high-low > np.maximum(12., .22*high)) & (den > 9.)
             & (high > .15*footprint) & (low < .65*high))
    kernel = cv2.getGaussianKernel(15, 3.1, cv2.CV_32F)
    mass = cv2.sepFilter2D(acc*solid, -1, np.ones(1, "f"), kernel)
    hot = (mass == cv2.dilate(mass, np.ones((13, 1), "u1"))) & (mass > 1.45)
    hot[:5] = hot[-5:] = False
    cy, cx = np.nonzero(hot)
    yy = cy[:, None]+np.arange(-4, 5)
    weight = acc[yy, cx[:, None]]
    count = weight.sum(1)
    foot = (weight*yy).sum(1)/np.maximum(count, 1.)+.5
    disp = foot*chart.B/chart.h
    height = high[cy, cx]*chart.B/disp
    select = (disp > 4.3) & (height > 0.) & (height < 1.5*chart.h) & (count >= 8)
    return Columns(*[a[select] for a in ((cx-w//2)*3.+1.5, foot, disp, count, height)])


def transitions(chart, eyes, columns, mode):
    """Vertical signed step in both views. A single strong eye is insufficient."""
    x0, x1 = mode.span
    height, disp = mode.height, mode.disparity
    pad = max(38., .38*(x1-x0), 1.44*disp*height/chart.B)
    grid = np.arange(round(x0-pad)-4, round(x1+pad)+4, .5)
    ids = mode.columns
    a = np.interp(grid, columns.x[ids], np.clip(columns.disparity[ids], disp*.85, disp*1.15))
    a = cv2.GaussianBlur(a[None], (41, 1), 6.)[0]
    v = (chart.h-height*np.linspace(.10, .90, 51)[:, None])*a/chart.B
    scores, signs = [], []
    for eye, image in enumerate(eyes):
        values, valid = chart.sample(image, grid[None, :], v, a, eye)
        delta = values[:, 4:]-values[:, :-4]
        polarity = np.sign(np.median(delta, 0))
        energy = np.clip(delta*polarity/20., 0., 1.)*(valid[:, 4:] & valid[:, :-4])
        scores.append(np.sqrt(np.median(energy, 0)*energy.mean(0)))
        signs.append(polarity)
    score = np.minimum(*scores)*(signs[0] == signs[1])
    return field_edges.peak_list(score, grid[2:-2], score > .06, 2., 12)


def triples(chart, cols, mode, peaks, limit=16):
    """Enumerate ordered triples, solve for one common corner and orthogonal walls."""
    if len(peaks) < 3:
        return []
    dm, hh, span = mode.disparity, mode.height, mode.span
    ids = ((abs(np.log(cols.disparity/dm)) < .29)
           & (cols.height > .24*hh) & (cols.height < 1.27*hh))
    x, d, n, h = [z[ids] for z in (cols.x, cols.disparity, cols.votes, cols.height)]
    if len(x) < 6 or len(x) > 384:
        return []
    priority = np.minimum(1., np.sqrt(n/45.))*(.40+.60*np.maximum(0., 1.-(np.log(h/hh)/.235)**2))
    opts = np.array(peaks[:12])
    abc = np.array(list(combinations(np.argsort(opts[:, 0]), 3)))
    grid, bright = opts[abc, 0], opts[abc, 1]
    xl, xm, xr = grid.T
    keep = ((xm-xl > 9.) & (xr-xm > 9.) & (xr-xl > 26.)
            & (np.maximum(xl, span[0]) < np.minimum(xr, span[1]))
            & (bright[:, 0]+bright[:, 2] > .38))
    if not keep.any():
        return []
    xl, xm, xr = grid[keep].T
    bright = bright[keep]
    a, b, end = xl[:, None, None], xm[:, None, None], xr[:, None, None]
    left, right = (x > a+2.) & (x <= b), (x > b) & (x < end-2.)
    inside = left | right
    phi = np.linspace(.13, 1.44, 19)[None, :, None]-np.arctan(b/chart.F)
    tan = np.tan(phi)
    slope = np.where(x < b, 1./(b+chart.F*tan), -tan/(chart.F-b*tan))
    factor = 1.+slope*(x-b)
    implied = d/np.maximum(factor, .10)
    idx = inside.sum(-1)//2
    peak = np.take_along_axis(np.sort(np.where(inside, implied, 1.e4), axis=-1),
                              idx[..., None], axis=2)
    for _ in range(2):
        delta = peak*factor-d
        weights = inside*priority/(1.+(delta/.18)**2)
        peak = (implied*weights).sum(-1, keepdims=True)/np.maximum(.01, weights.sum(-1, keepdims=True))
    err = abs(peak*factor-d)
    votes = priority*np.maximum(0., 1.-(err/.43)**2)**2
    first, second = (left*votes).sum(-1), (right*votes).sum(-1)
    cover = (np.minimum(1., first*3/(xm-xl-4)[:, None])
             * np.minimum(1., second*3/(xr-xm-4)[:, None]))
    score = ((first+second)**.4*((xr-xl)[:, None]/60.)**.34*cover**.23
             * (np.prod(bright, 1)**.3)[:, None])
    score[(np.minimum(first, second) < 1.15) | (peak[:, :, 0] < .8*dm)
          | (peak[:, :, 0] > 1.3*dm)] = 0.
    choice = score.argmax(1)
    out = []
    for k in np.argsort(-score.max(1))[:limit]:
        i = choice[k]
        if score[k, i] < .28:
            break
        pr = field_corner.Profile(xl[k], xm[k], xr[k], peak[k, i, 0], phi[k, i, 0])
        if pr.at(pr.edges, chart.F).min() > 0.:
            out.append((score[k, i], pr, hh))
    return out
