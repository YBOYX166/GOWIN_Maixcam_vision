"""Optical initialization for the registered local eight-exposure inspection.

The FPGA profile sets depth. The two image gradients only locate contours.
A cluster of camera-facing votes often ends before a steep narrow wall.
Never extrapolate one smoothed disparity at that endpoint into both eyes.
"""
from dataclasses import replace

import cv2
import numpy as np

from ... import field_corner, field_edges, measure
from ...joint import facets, uprights
from ...panels import need
from ...v19 import cold_sides


def transitions(chart, eyes, columns, mode):
    x0, x1 = mode.span
    h, d = mode.height, mode.disparity
    pad = max(12., .20 * (x1 - x0))
    grid = np.arange(np.floor(x0 - pad) - 3, np.ceil(x1 + pad) + 3, .5)
    ids = mode.columns
    z = np.interp(grid, columns.x[ids], np.clip(columns.disparity[ids], d*.85, d*1.15))
    z = cv2.GaussianBlur(z[None], (41, 1), 6.)[0]
    x = grid[2:-2]
    scores = np.zeros(len(x))
    # The foreground projection may move by several pixels across the last
    # disparity column of a slanted face. Do not alter any input sample.
    reach = min(6, int(np.ceil(.15*d)))
    for shift in range(-reach, reach + 1):
        a = z + shift
        v = (chart.h-h*np.linspace(.10, .90, 51)[:, None])*a/chart.B
        if hasattr(chart, "cold_columns"):
            signs, mean, median = chart.cold_columns(eyes, grid, v, a, 20.)
        else:
            signs, mean, median = [], [], []
            for eye, image in enumerate(eyes):
                value, valid = chart.sample(image, grid, v, a, eye)
                delta = value[:, 4:] - value[:, :-4]
                s = np.sign(np.median(delta, axis=0))
                g = np.clip(delta*s/20., 0., 1.) * (valid[:, 4:] & valid[:, :-4])
                signs.append(s)
                mean.append(g.mean(0))
                median.append(np.median(g, axis=0))
            mean, median = np.asarray(mean), np.asarray(median)
        strength = np.minimum(*np.sqrt(median * mean))*(signs[0] == signs[1])
        scores = np.maximum(scores, strength)
    # Reserve slots for both silhouette neighborhoods even when print is
    # much stronger than the foreground/background transition.
    peaks = []
    for cap, ok in ((3, abs(x-x0) <= pad), (6, abs(x-x1) <= pad),
                    (12, (x > x0) & (x < x1))):
        for pos, strength in field_edges.peak_list(scores, x, ok & (scores > .06), 1.5, 12):
            if all(abs(pos-p[0]) > 2. for p in peaks):
                peaks.append((pos, strength))
            if len(peaks) >= cap:
                break
    return peaks


def orientations(chart, cols, mode, seed):
    """Continuous depth estimation around the discrete 19-angle nomination."""
    ids = mode.columns
    z, x = cols.disparity[ids], cols.x[ids]
    inside = (x > seed.left+2.) & (x < seed.right-2.)
    x, z = x[inside], z[inside]
    if min(np.count_nonzero(x < seed.middle), np.count_nonzero(x > seed.middle)) < 2:
        return
    # Subdivide one original angular bin and recompute peak disparity from
    # real columns. The orthogonal profiles share one common 3D corner.
    for angle in seed.angle + np.linspace(-1., 1., 7) * ((1.44-.13)/18.):
        if angle < .01:
            continue
        try:
            base = replace(seed, angle=angle, peak=1.)
            ratios = base.at(x, chart.F)
            need(np.min(ratios) > 0., "grazing_corner")
            peak = np.median(z/ratios)
            for _ in range(2):
                err = ratios*peak - z
                w = 1./(1. + (err/.18)**2)
                peak = ((z/ratios)@w)/w.sum()
            fit = replace(base, peak=float(peak))
            err = abs(fit.at(x, chart.F) - z)
            # Both sides need their own measured returns.
            support = np.maximum(0., 1. - (err/.43)**2)**2
            if min(support[x < seed.middle].sum(), support[x > seed.middle].sum()) >= 1.15:
                yield fit
        except measure.NUMERIC:
            continue


def build(chart, eyes, profile, height, merit):
    edge = cold_sides.boundary if hasattr(chart, "cold_rims") else facets.boundary
    roof, y1 = edge(chart, eyes, profile, height, True)
    foot, y0 = edge(chart, eyes, profile, height, False)
    need(min(roof, foot) > .18, "no_consistent_boundaries")
    local = field_corner.Chart((chart.n, y0), chart.cam)
    box = local.box(profile, y0-y1)
    outline = facets.outlines(chart, eyes, box)
    merit *= roof*foot*(.15+outline["score"])**2
    return merit, profile, box, outline


def candidates(chart, eyes, columns):
    """Use the measured support span to avoid proposing internal stripes."""
    for mode in columns.modes():
        x0, x1 = mode.span
        try:
            peaks = transitions(chart, eyes, columns, mode)
            triples = uprights.triples(chart, columns, mode, peaks)
        except measure.NUMERIC:
            continue
        accepted = 0
        for merit, prof, height in triples:
            # At most one descriptor radius of foreground spill at either end.
            if prof.left > x0+11. or prof.right < x1-11.:
                continue
            best = None
            for seed in orientations(chart, columns, mode, prof):
                try:
                    row = build(chart, eyes, seed, height, merit)
                except measure.NUMERIC:
                    continue
                if best is None or row[0] > best[0]:
                    best = row
            if best is not None:
                yield best
                accepted += 1
                if accepted == 3:
                    break
