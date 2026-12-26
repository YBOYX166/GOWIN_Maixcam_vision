"""Competing two-wall hypotheses without an empty-scene reference."""
import numpy as np
from .. import field_corner, field_solve, measure, panels
from ..field_lab import silhouette
from ..panels import need
from . import bundle, lines, uprights


def boundary(chart, eyes, profile, height, upper):
    """Test the receding rim or the front rim according to visibility."""
    x = np.linspace(profile.left, profile.right, 62)[3:-3]
    scale = chart.B/profile.peak
    level = chart.h-(height if upper else 0.)
    radius = min(25., max(8., .25*height/scale)) if upper else 8.
    offsets = np.arange(-radius, radius+.1, .5)
    y_mm = level+offsets[:, None]*scale
    disp = np.where((y_mm > 0.) & upper, silhouette.depth(chart, profile, x, True),
                    silhouette.depth(chart, profile, x, False))
    y = y_mm*disp/chart.B
    delta = []
    for eye, im in enumerate(eyes):
        below, inside = chart.sample(im, x, y+1.45, disp, eye)
        above, other = chart.sample(im, x, y-1.45, disp, eye)
        delta.append((below-above)*inside*other)
    l, r = delta
    response = np.minimum(1., np.minimum(abs(l), abs(r))/24.)*(l*r > 0.)
    response *= .88+.12*(np.sign(l) == np.sign(np.median(l, axis=-1, keepdims=True)))
    scale_px = .20*height/scale if upper else 4.
    weight = response.mean(1)*np.exp(-.5*(offsets/scale_px)**2)
    sel = int(weight.argmax())
    return weight[sel], float(y_mm[sel, 0])


def outlines(chart, eyes, box):
    """Check the ends as well as the middle of a proposed outline.

    Check at both optical centres and at identical 3D positions. A high
    response on the long face cannot overrule a missing short face.
    """
    corners = np.asarray(box["corners"])
    views = lines.facing(corners, chart.cam)
    need(views[0, 1:].all(), "inside_horizontal_width")
    # The rear rim is the silhouette only when the top is visible.
    common = 7 if views[1, 0] else 1
    ij = np.array([(k, j) for k in (2, 4) for j in (0, k+1)] +
                  [(3, common), (5, common), (0, 1)])
    alpha = np.linspace(.035, .965, 35)[:, None]
    a, b = corners[ij[:, 0]], corners[ij[:, 1]]
    endpoints = lines.projection(corners, chart.cam)
    dv = endpoints[:, ij[:, 1]]-endpoints[:, ij[:, 0]]
    length = np.linalg.norm(dv, axis=2)
    need(length.min() > 6., "indistinguishable_outline")
    normal = dv[..., [1, 0]]*[1., -1.]/length[..., None]
    points = lines.projection(a[:, None]+(b-a)[:, None]*alpha, chart.cam)
    t = np.arange(-3., 3.1, .5)
    grid = points[..., None, :]+t[:, None]*normal[:, :, None, None, :]
    images = np.array([lines.sample(im, xy) for im, xy in zip(eyes, grid, strict=True)])
    delta = images[..., 5:]-images[..., :-5]
    l, r = delta
    both = np.minimum(abs(l), abs(r))*(l*r > 0.)
    offset = (t[:-5]+t[5:])*.5
    energy = np.max(np.minimum(1., both/19.)*np.exp(-.5*offset**2), axis=-1)
    mean, tip = energy.mean(1), energy[:, :10].mean(1)
    sides = mean[[1, 3]]
    cap = np.maximum(tip[[0, 2]], tip[4:6])
    base = np.minimum(mean[[0, 2]], mean[4:6])
    area = .65*mean[:6].mean()+.35*min(cap.min(), sides.min())
    return dict(mean=mean.tolist(), tips=tip.tolist(), corner=float(min(cap)),
                boundary=float(min(sides)), short_arc=float(min(base)),
                fold=float(mean[-1]), score=float(area))


def hypotheses(chart, eyes, columns, limit=10):
    rough = []
    for mode in columns.modes():
        try:
            peaks = uprights.transitions(chart, eyes, columns, mode)
            triples = uprights.triples(chart, columns, mode, peaks)
        except measure.NUMERIC:
            continue
        for merit, profile, height in triples:
            try:
                roof, y1 = boundary(chart, eyes, profile, height, True)
                foot, y0 = boundary(chart, eyes, profile, height, False)
                need(min(roof, foot) > .18, "no_consistent_boundaries")
                local = field_corner.Chart((chart.n, y0), chart.cam)
                box = local.box(profile, y0-y1)
                outline = outlines(chart, eyes, box)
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


def continuation(chart, columns, corners):
    """Outside the lateral border, evidence of the same wall vetoes a printed stripe."""
    x, _, d = chart.chart(panels.project(corners, chart.cam),
                          chart.F*chart.B/corners[:, 2]+chart.cam["d_cx"])
    h = np.linalg.norm(corners[1]-corners[0])
    extra = []
    for k in (2, 4):
        outside = (columns.x-x[k])*np.sign(x[k]-x[0])
        expected = d[k]+(columns.x-x[k])*(d[k]-d[0])/(x[k]-x[0])
        related = ((outside > 5.) & (outside < 6.+min(.45*(x[4]-x[2]), 40.))
                   & (abs(columns.disparity-expected) < .34)
                   & (columns.height > .45*h) & (columns.height < 1.28*h))
        extra.append(len(np.unique(columns.x[related])))
    return extra


def flat_challenge(cam, corners, q, mask):
    """Negative control for an apparent corner on a flat printed panel.

    Relative to the fitted vertical, both normals of a single upright wall
    are described by two coefficients. Fit that alternative on an upper
    band, test below it, then exchange bands. This is a veto, not a second
    independent validation set. The solid has already seen the same rays.
    """
    points = bundle.quantized_observations(cam, corners, q, mask)
    return challenge_interior(cam, corners, points)


def challenge_interior(cam, corners, points):
    """Run both flat-wall controls on the exact Interior of these corners."""
    keep = points.ray[:, 3] > .5
    idx = points.ray[keep, 3].astype(int)
    axes = lines.basis(corners)[0]
    rays = points.ray[keep, :3]
    design, observed = rays@axes[1:].T, points.code[keep]
    depth_error = points.error(corners, cam)[keep]
    weight = points.inverse_sigma[keep].copy()
    band = np.zeros(len(idx), bool)
    for plane in (1, 2):
        ids = np.flatnonzero(idx == plane)
        need(len(ids) >= 4, "short_face_unresolved")
        order = ids[np.argsort(rays[ids]@axes[0])]
        band[order[:len(order)//2]] = True
        weight[ids] /= np.linalg.norm(weight[ids])
    scores = []
    for check in (band, ~band):
        x, y = design[~check], observed[~check]
        w = weight[~check].copy()
        for _ in range(4):
            plane, _, rank, _ = np.linalg.lstsq(x*w[:, None], y*w, rcond=None)
            need(rank == 2, "degenerate_wall")
            w = weight[~check]/np.sqrt(1.+((x@plane-y)/.18)**2)
        err = design@plane-observed
        for k in (1, 2):
            test = check & (idx == k)
            scores.append([np.median(abs(err[test])), np.median(abs(depth_error[test]))])
    flat, corner = np.mean(scores, axis=0)
    return dict(flat_px=float(flat), solid_px=float(corner), gain_px=float(flat-corner))


def evaluate(chart, q, mask, eyes, columns, row):
    merit, _, original, _ = row
    box, metrics = bundle.adjust(chart, eyes, q, mask, original)
    outline = outlines(chart, eyes, box)
    cr = np.asarray(box["corners"])
    extra = continuation(chart, columns, cr)
    need(min(metrics["tiles"][1:]) >= 3, "unverified_short_side")
    need(max(extra) <= 4, "wall_continues")
    need(outline["boundary"] > .28 and outline["corner"] > .25 and
         outline["short_arc"] > .15 and outline["fold"] > .12, "broken_outline")
    need(metrics["native_after_px"] < .28 and metrics["optical_after_px"] < .72,
         "inconsistent_reprojection")
    quality = outline["score"]**2*np.sqrt(outline["fold"])*merit**.20
    quality /= ((.40+metrics["optical_after_px"])*(.20+metrics["native_after_px"])
                * (1.+.13*sum(extra)))
    flat = flat_challenge(chart.cam, cr, q, mask)
    return box, dict(outline=outline, continuation=extra, fit=metrics, flat_test=flat, score=float(quality))


def proposals(chart, eyes, q, mask):
    columns = uprights.accumulate(chart, q, mask)
    fits = []
    for row in hypotheses(chart, eyes, columns):
        try:
            fits.append(evaluate(chart, q, mask, eyes, columns, row))
        except measure.NUMERIC:
            continue
    return sorted(fits, key=lambda r: -r[1]["score"])


def choose(fits):
    need(fits, "no_complete_pair")
    first, proof = fits[0]
    for item, weight in fits[1:]:
        if weight["score"] < .78*proof["score"]:
            break
        delta = abs(np.log(np.asarray(item["dims"])/first["dims"]))
        shift = np.linalg.norm(np.asarray(item["xyz"])-first["xyz"])
        need(max(delta) < .075 and shift < .025*first["rig_range_mm"], "competing_solids")
    # Do not fall through to a lower ranked, larger box when the best
    # optical explanation is indistinguishable from a common printed wall.
    need(proof["flat_test"]["gain_px"] > 2./64., "single_plane_explains_corner")
    return first, proof


def solve(chart, frames, eyes):
    candidates = proposals(chart, eyes, *field_corner.observed(frames))
    verified = []
    for box, details in candidates:
        try:
            votes = field_solve.witness(box["corners"], frames, chart.cam)
        except measure.NUMERIC:
            continue
        verified.append((box, dict(details, observations=votes)))
    return choose(verified)
