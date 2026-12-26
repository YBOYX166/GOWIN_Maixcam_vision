"""V19 scan reductions for the two-wall path, isolated from sealed joint code.

Use the same Columns, modes, triples, cuboid construction and outline score.
Grouped dispatch changes the batching only, not the voting or the ordering.
"""
import cv2
import numpy as np

from .. import field_corner, field_edges, measure
from ..joint import facets, uprights
from ..panels import need
from . import cold_groups


def accumulate(chart, q, mask):
    h, w = 720, 384
    need(q.shape == mask.shape and q.ndim == 2 and mask.dtype == bool, "bad_grid")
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
    acc, lo, hi = chart.cold_stack(key, rise[valid], h, w)
    den = cv2.boxFilter(acc, -1, (1, 9), normalize=False)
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
    return uprights.Columns(*[a[select] for a in ((cx-w//2)*3.+1.5, foot, disp, count, height)])


def transitions(chart, eyes, columns, mode):
    x0, x1 = mode.span
    height, disp = mode.height, mode.disparity
    pad = max(38., .38*(x1-x0), 1.44*disp*height/chart.B)
    grid = np.arange(round(x0-pad)-4, round(x1+pad)+4, .5)
    ids = mode.columns
    a = np.interp(grid, columns.x[ids], np.clip(columns.disparity[ids], disp*.85, disp*1.15))
    a = cv2.GaussianBlur(a[None], (41, 1), 6.)[0]
    v = (chart.h-height*np.linspace(.10, .90, 51)[:, None])*a/chart.B
    signs, mean, median = chart.cold_columns(eyes, grid, v, a, 20.)
    score = np.minimum(*np.sqrt(median*mean))*(signs[0] == signs[1])
    return field_edges.peak_list(score, grid[2:-2], score > .06, 2., 12)


def boundary(chart, eyes, profile, height, upper):
    x = np.linspace(profile.left, profile.right, 62)[3:-3]
    scale = chart.B/profile.peak
    level = chart.h-(height if upper else 0.)
    radius = min(25., max(8., .25*height/scale)) if upper else 8.
    offsets = np.arange(-radius, radius+.1, .5)
    y_mm = level+offsets[:, None]*scale
    back, front = chart.cold_rims(profile, x)
    disp = np.where((y_mm > 0.) & upper, back, front)
    y = y_mm*disp/chart.B
    left, right = chart.cold_delta(eyes, x, y, disp, 1.45)
    response = np.minimum(1., np.minimum(abs(left), abs(right))/24.)*(left*right > 0.)
    response *= .88+.12*(np.sign(left) == np.sign(np.median(left, axis=-1, keepdims=True)))
    scale_px = .20*height/scale if upper else 4.
    weight = response.mean(1)*np.exp(-.5*(offsets/scale_px)**2)
    sel = int(weight.argmax())
    return weight[sel], float(y_mm[sel, 0])


def hypotheses(chart, eyes, columns, limit=10, *, grouped=False):
    rough = []
    modes = cold_groups.modes(columns) if grouped else columns.modes()
    score = cold_groups.triples if grouped else uprights.triples
    for mode in modes:
        try:
            peaks = transitions(chart, eyes, columns, mode)
            triples = score(chart, columns, mode, peaks)
        except measure.NUMERIC:
            continue
        for merit, profile, height in triples:
            try:
                roof, y1 = boundary(chart, eyes, profile, height, True)
                foot, y0 = boundary(chart, eyes, profile, height, False)
                need(min(roof, foot) > .18, "no_consistent_boundaries")
                local = field_corner.Chart((chart.n, y0), chart.cam)
                box = local.box(profile, y0-y1)
                outline = facets.outlines(chart, eyes, box)
                merit *= roof*foot*(.15+outline["score"])**2
                rough.append((merit, profile, box, outline))
            except measure.NUMERIC:
                continue
    found = []
    for row in sorted(rough, key=lambda v: -v[0]):
        if not any(np.max(abs(p[1].edges-row[1].edges)) < 2. for p in found):
            found.append(row)
            if len(found) >= limit:
                break
    return found


class Grouped:
    """A per-call E99 provider. Never patch the global solver or store a chart."""

    @staticmethod
    def accumulate(chart, q, mask):
        return accumulate(chart, q, mask)

    @staticmethod
    def hypotheses(chart, eyes, columns, limit=10):
        return hypotheses(chart, eyes, columns, limit, grouped=True)
