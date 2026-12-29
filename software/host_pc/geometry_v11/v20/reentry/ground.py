"""One robust, spatially balanced support vote per 12x12 native tile.

A disparity plane is affine in rectified coordinates. Weighting x, y and
disparity identically preserves that plane. Do not use the other temporal
half to initialize a held fit or resample disparity on a new image grid.
"""
import numpy as np

from ... import field_support
from ...panels import need
from ...v19.support_cold_fast import score


def sample(evidence, slot, cam):
    q = evidence.med[slot]
    d = q.astype("f")/64. - cam["d_cx"]
    good = evidence.pairs[slot] & field_support.measurable(d, cam["fx"]*cam["baseline_mm"])
    # Propose the physical support from the lower image half, where a
    # supporting surface is directly visible. Do not let the number of
    # tiles on the ceiling, wall or box top set the seed quorum. All dense
    # fits and extrapolation checks below still use the full field.
    good[:q.shape[0]//2] = False
    y, x = np.nonzero(good)
    d = d[y, x].astype(float)
    cell = (y//12)*((q.shape[1]+11)//12) + x//12
    unique, group, count = np.unique(cell, return_inverse=True, return_counts=True)
    k = len(unique)
    need(k >= 75, "sparse_confirmed_floor")
    # A tile containing two depth layers must not become a vote between
    # them. Center on one measured order statistic before averaging.
    mid = np.lexsort((d, group))[np.cumsum(count) - 1 - count//2]
    center = d[mid]
    cutoff = 2.*np.clip(.013*center, .12, .50)
    w = np.maximum(0., 1.-((d-center[group])/cutoff[group])**2)**2
    total = np.bincount(group, w, minlength=k)
    ok = total >= 3.
    need(ok.sum() >= 75, "sparse_confirmed_floor")

    def vote(v):
        return np.bincount(group, v*w, minlength=k)[ok]/total[ok]

    return vote(x), vote(y), vote(d), np.random.default_rng(44013)


def fit(evidence, cam, motion):
    """Independent time halves propose a plane. Full-burst points challenge it.

    The 8-frame mask is much sparser than either 4-frame mask. Drawing a
    third unrelated random seed on that mask can jump to a vertical face.
    Instead start from the two half estimates and re-fit with the untouched
    native 8-frame vote mask. Require coverage and both temporal vetoes.
    """
    import sys
    from ... import panels
    from ...optics import native, support

    need(0. <= motion <= 1., "moved_surface")
    provider = sys.modules[__name__]
    halves = [support.dense(evidence, i, cam, numeric=provider) for i in (1, 2)]
    plane = (halves[0][0] + halves[1][0]) * .5
    fb = cam["fx"] * cam["baseline_mm"]
    h, w = evidence.med.shape[1:]
    q = evidence.med[0].astype(float)/64. - cam["d_cx"]
    y, x = np.nonzero(evidence.pairs[0] & field_support.measurable(q, fb))
    need(len(x) >= 120, "too_few_floor_returns")
    z = q[y, x]
    band = np.clip(.013*z, .12, .50)
    tile = (y//12)*((w+11)//12) + x//12
    region = .65 + .6*(y > h*.55) + .2*(abs(x-cam["cx"]) > w*.33)
    rows = np.column_stack(((x-cam["cx"])/cam["fx"], (y-cam["cy"])/cam["fy"],
                            z, band, tile, region))
    for _ in range(8):
        gram, rhs = native.equations(rows, plane)
        need(np.linalg.cond(gram) < 1.e5, "floor_ill_conditioned")
        proposal = np.linalg.solve(gram, rhs)
        change = np.linalg.norm(proposal-plane)
        plane = proposal
        if change < 1.e-4:
            break
    norm = np.linalg.norm(plane)
    need(plane[1] > .45*norm and plane[2] > .04*norm and abs(plane[0]) < .45*norm
         and fb/4500. < norm < fb/60., "wall_or_ceiling")
    pred = rows[:, 0]*plane[0] + rows[:, 1]*plane[1] + plane[2]
    good = (abs(z-pred) < band) & field_support.measurable(pred, fb)
    cells = len(np.unique(tile[good]))
    need(cells >= 50 and np.ptp(x[good]) > w*.42 and np.ptp(y[good]) > h*.19
         and len(np.unique(tile[good & (y > h*.55)])) >= 30, "partial_floor")
    need((np.histogram(x[good], 6, (0, w))[0] >= 4).sum() >= 4, "no_horizontal_span")
    u, v, d, _ = sample(evidence, 0, cam)
    prediction = panels.rays(np.column_stack((u, v)), cam) @ plane
    eligible = field_support.measurable(prediction, fb)
    supported = eligible & (abs(d-prediction) < np.clip(.013*d, .12, .50))
    need(supported.sum() >= max(50, eligible.sum()*.12), "weak_floor_consensus")
    residual = (z-pred)[good]
    sigma = max(1./64., 1.4826*float(np.median(abs(residual - np.median(residual)))))
    rays = panels.rays(np.array([[a, b] for a in (0., w-1.) for b in (h*.5, h-1.)]), cam)
    error = [float(np.max(abs(rays @ (p-plane)))) for p, _ in halves]
    need(max(error) <= max(.50, 3.*sigma), "inconsistent_floor")
    stats = dict(height_mm=float(fb/norm), down_deg=float(np.rad2deg(np.arcsin(plane[2]/norm))),
                 normal=(-plane/norm).tolist(), cells=cells, sigma_px=sigma,
                 split_error_px=error, motion=float(motion))
    return native.Chart((stats["normal"], stats["height_mm"]), cam), stats
