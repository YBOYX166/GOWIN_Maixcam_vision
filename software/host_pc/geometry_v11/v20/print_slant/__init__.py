"""Conditional, label-free test of texture-direction bias on a planar face.

With L(x,y) = R(x-d,y+e), a horizontal-only brightness fit predicts
    d_observed - d = -e * sum(Rx*Ry) / sum(Rx*Rx).
This is a falsifiable prediction for the Q6 matcher, not a calibration law.
No corrected code, camera, dimensions or image leaves this module.

The supplied corners can already depend on the full burst. Within that
frozen pose, this test uses frames 0:4 for ALL predictions. Frames 4:8
only supply independent measured order statistics at the frozen sites.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from udp_contest_v9 import DTYPE, reliable
from ... import measure
from ...joint import lines
from ...optics import projective
from ...panels import need
from ...quality import row_error


TILE = 7
BLOCK = 4*TILE
SHUFFLES = 63
STEP = 1./64.
SIGN = .15


class Unobservable(ValueError):
    pass


def _require(ok, reason):
    if not ok:
        raise Unobservable(reason)


def _fixed(a):
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _blocks(xy):
    x, y = (xy.astype(int)//BLOCK).T
    return x + 32*y, (x % 2) + 2*(y % 2)


def _one_per_block(values, blocks):
    return np.asarray([np.median(values[blocks == b]) for b in np.unique(blocks)])


def _plane(x, y, blocks):
    """One robust set of training weights, shared by every hypothesis."""
    _, labels, n = np.unique(blocks, return_inverse=True, return_counts=True)
    base = 1./np.sqrt(n[labels])
    weight = base
    for _ in range(2):
        design = weight[:, None]*x
        beta, _, rank, s = np.linalg.lstsq(design, weight*y, rcond=None)
        _require(rank == 3 and s[-1] > .03*s[0], "plane_collinearity")
        residual = y - x @ beta
        scale = max(STEP, 1.4826*np.median(abs(residual-np.median(residual))))
        weight = base/np.sqrt(np.hypot(1., residual/(2.5*scale)))
    return weight


@dataclass(frozen=True, repr=False)
class Prediction:
    xy: np.ndarray
    slant: np.ndarray
    blocks: np.ndarray
    folds: np.ndarray
    baseline: np.ndarray
    delta: np.ndarray
    vertical: tuple


def prepare(xy, slant, q6, rows):
    """Fit a face from first-half data. rows contains left x, y and signed dy.

    Each test block is absent both from its affine plane and from its row
    shift estimate. Random controls exchange directions only WITHIN blocks.
    """
    xy, slant, rows = (np.asarray(a, float) for a in (xy, slant, rows))
    q6 = np.asarray(q6)
    n = len(xy)
    need(xy.shape == (n, 2) and slant.shape == q6.shape == (n,)
         and q6.dtype == np.uint16 and ((q6 > 0) & (q6 < 6144)).all()
         and rows.ndim == 2 and rows.shape[1] == 3
         and all(np.isfinite(a).all() for a in (xy, slant, rows))
         and (xy >= 0).all() and (xy < [640, 480]).all() and np.array_equal(xy, np.rint(xy)),
         "invalid_face_observations")
    _require(n >= 20, "few_texture_sites")
    need(len(np.unique(xy.astype(int)//TILE, axis=0)) == n, "repeated_tile")
    _require(min(np.count_nonzero(slant >= SIGN), np.count_nonzero(slant <= -SIGN)) >= 5,
             "single_orientation")
    span = np.ptp(xy, axis=0)
    _require(np.min(span) >= 14., "plane_collinearity")
    design = np.column_stack((np.ones(n), (xy-xy.mean(0))/span))
    blocks, folds = _blocks(xy)
    _require(len(np.unique(blocks)) >= 4 and len(np.unique(folds)) >= 3, "few_spatial_blocks")

    # The vertical witness is an independent two-dimensional local fit.
    # Keep its 11x11 footprint inside a single spatial block.
    pos = rows[:, :2] % BLOCK
    rows = rows[((pos >= row_error.R) & (pos < BLOCK-row_error.R)).all(1)]
    rblocks, rfolds = _blocks(rows[:, :2])
    _require(len(np.unique(rblocks)) >= 4, "few_vertical_blocks")
    q = q6.astype(float)*STEP
    directions = np.empty((n, SHUFFLES+1))
    directions[:, 0] = slant
    rng = np.random.default_rng(197)
    for b in np.unique(blocks):
        idx = np.flatnonzero(blocks == b)
        order = rng.random((len(idx), SHUFFLES)).argsort(axis=0)
        directions[idx, 1:] = slant[idx][order]

    baseline = np.empty(n)
    delta = np.empty_like(directions)
    vertical = []
    for fold in np.unique(folds):
        held = folds == fold
        train = ~held
        _require(train.sum() >= 12, "few_training_sites")
        witness = rfolds != fold
        shifts = _one_per_block(rows[witness, 2], rblocks[witness])
        _require(len(shifts) >= 3, "few_vertical_blocks")
        e = float(np.median(shifts))
        _require(abs(e) >= STEP and np.mean(shifts*e > 0) >= 2./3., "weak_vertical")
        vertical.append(e)
        x = design[train]
        w = _plane(x, q[train], blocks[train])
        target = np.column_stack((q[train], directions[train]))
        beta, _, rank, s = np.linalg.lstsq(w[:, None]*x, w[:, None]*target, rcond=None)
        _require(rank == 3 and s[-1] > .03*s[0], "plane_collinearity")
        tilt = slant[train] - x @ beta[:, 1]
        _require(np.linalg.norm(w*tilt) > .25*np.linalg.norm(w*slant[train]),
                 "orientation_collinear_with_plane")
        # Refit the three affine nuisance terms for every arm. By linearity
        # the shifted prediction is base - e*(k_test - X_test*beta_k).
        predicted = design[held] @ beta
        baseline[held] = predicted[:, 0]
        delta[held] = -e*(directions[held] - predicted[:, 1:])
    _require(min(vertical)*max(vertical) > 0., "unstable_vertical")
    _require(np.median(abs(delta[:, 0])) >= STEP*.5, "subquantum_signal")
    _require(np.mean(np.std(delta[:, 1:], axis=1)) >= STEP*.5, "no_local_orientation_mix")
    return Prediction(_fixed(xy.astype(int)), _fixed(slant), _fixed(blocks), _fixed(folds),
                      _fixed(baseline), _fixed(delta), tuple(vertical))


def _balanced(values, labels):
    """Equal weight per spatial block, never one vote per frame."""
    _, ids, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return np.average(values, axis=0, weights=1./counts[ids])


def challenge(plan, q6, trusted):
    """Compare original later Q6 to frozen predictions. Never refit on a holdout."""
    q6, trusted = np.asarray(q6), np.asarray(trusted)
    need(q6.dtype == np.uint16 and trusted.dtype == bool
         and q6.shape == trusted.shape == plan.slant.shape
         and ((q6[trusted] > 0) & (q6[trusted] < 6144)).all(), "invalid_held_observations")
    block, fold = plan.blocks[trusted], plan.folds[trusted]
    k = plan.slant[trusted]
    _require(len(block) >= max(16, .6*len(trusted)) and len(np.unique(block)) >= 4
             and len(np.unique(fold)) == len(plan.vertical), "insufficient_held_blocks")
    pos, neg = k >= SIGN, k <= -SIGN
    _require(all(s.sum() >= 4 and len(np.unique(block[s])) >= 2 for s in (pos, neg)),
             "insufficient_held_orientations")
    error = q6[trusted].astype(float)*STEP - plan.baseline[trusted]
    changes = plan.delta[trusted]
    null = np.abs(error)
    forward = np.abs(error - changes[:, 0])
    reverse = np.abs(error + changes[:, 0])
    shuffled = np.abs(error[:, None] - changes[:, 1:])
    baseline, direct, opposite, *controls = _balanced(
        np.column_stack((null, forward, reverse, shuffled)), block)
    # An empirical negative-control rank, not a calibrated statistical test.
    rank = (1 + np.count_nonzero(np.asarray(controls) <= direct))/(SHUFFLES+1)
    gains = [_balanced((null-forward)[s], block[s]) for s in (pos, neg)]
    wins = sum(int(_balanced((null-forward)[fold == f], block[fold == f]) > 0.)
               for f in np.unique(fold))
    if direct >= opposite:
        reason = "wrong_sign"
    elif direct >= baseline:
        reason = "no_held_gain"
    elif min(gains) <= 0.:
        reason = "one_direction_only"
    elif wins < 3:
        reason = "spatially_unstable"
    elif rank > .05:
        reason = "shuffle_not_beaten"
    else:
        reason = "cross_validated"
    return dict(status="supported" if reason == "cross_validated" else "rejected", reason=reason,
                sites=len(trusted), held_sites=len(block), held_blocks=len(np.unique(block)),
                folds=len(plan.vertical), improved_folds=wins,
                vertical_px=float(np.median(plan.vertical)),
                baseline_mae_px=float(baseline), forward_mae_px=float(direct),
                reverse_mae_px=float(opposite), shuffle_p05_mae_px=float(np.percentile(controls, 5)),
                shuffle_rank=float(rank), positive_gain_px=float(gains[0]), negative_gain_px=float(gains[1]))


def _observed(half):
    """Use a measured upper middle code, with at least two agreeing exposures."""
    q = np.stack([f["disp_q"] for f in half])
    c = np.stack([f["conf"] for f in half])
    good = reliable(q, c) & ((c & 192) == 192)
    ranked = np.sort(np.where(good, q, np.uint16(65535)), axis=0)
    raw = np.take_along_axis(ranked, (good.sum(0)//2)[None], axis=0)[0]
    agree = good & (np.abs(q.astype("i")-raw.astype("i")) <= 24)
    return raw, agree.sum(0) >= 2


def _rows(first):
    """Recover the original left pixel of every unambiguous row_error witness."""
    rows = []
    for i, f in enumerate(first):
        phase = (3*i, (5*i) % row_error.STEP)
        q, c = f["disp_q"], f["conf"]
        measured = row_error.estimate(f["left"], f["right"], q, c, phase)
        left = {}
        x, y, d = row_error.candidates(q, c, phase)
        for a, b, r in zip(x, y, x-d, strict=True):
            key = (float(r), int(b))
            left[key] = int(a) if key not in left else None
        for xr, yy, dy, _, _ in measured:
            xx = left.get((float(xr), int(yy)))
            if xx is not None:
                rows.append((xx, yy, dy, xr))
    return np.asarray(rows, float).reshape(-1, 4)


def _tensor(first):
    # Use only training LEFT gradients. Centering on an observed right
    # displacement would couple the predictor to the disparity under test.
    gray = sum(f["left"].astype(np.uint16) for f in first)
    image = ((gray+2)//4).astype(np.uint8)
    _, gx, gy = row_error.optics(image).transpose(2, 0, 1)
    weight = 1./(1.+(gx*gx+gy*gy)/(32.**2))
    xx, xy, yy = (cv2.GaussianBlur(term*weight, (7, 7), 1.5)
                  for term in (gx*gx, gx*gy, gy*gy))
    valid = (xx >= 4.) & (xx >= .1*(xx+yy))
    return xy/np.maximum(xx, 1.e-6), valid


def _interior(quad):
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad*32.).astype("i"), 1, shift=5)
    return cv2.erode(mask, np.ones((15, 15), np.uint8),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0


def _face(pose, points, uv, axis, start, q, valid, tensor, rows, report):
    a, b = lines.BITS[lines.BITS != lines.BITS[axis]]
    ids = start + np.array([0, a, a+b, b])
    left, right = (_interior(eye[ids]) for eye in uv)
    ratio, textured = tensor
    _require(np.any(left & textured), "flat_texture")
    # For affine d(x,y), Lx=(1-dx)Rx and Ly=Ry-dy*Rx. Use the
    # known geometric derivative to express the tensor ratio in right pixels.
    normal, cam = pose.axes[axis], pose.cam
    distance = normal @ points[start]
    _require(abs(distance) > 1., "grazing_face")
    dx, dy = (cam["fx"]*cam["baseline_mm"]/distance)*normal[:2]/[cam["fx"], cam["fy"]]
    y, x = np.nonzero(left & valid & textured)
    xr = np.rint(x - q[y, x].astype(float)*STEP).astype(int)
    k = (1.-dx)*ratio[y, x] + dy
    ok = (xr >= 0) & (xr < 640) & right[y, xr.clip(0, 639)] & (np.abs(k) <= 1.5)
    y, x, k = y[ok], x[ok], k[ok]
    # One site per 7x7 cell, selected by geometry alone among usable
    # samples. Never rank by the residual of the plane we are testing.
    tile = (y//TILE)*100 + x//TILE
    center = (x % TILE-3)**2 + (y % TILE-3)**2
    order = np.lexsort((center, tile))
    _, first, counts = np.unique(tile[order], return_index=True, return_counts=True)
    chosen = order[first[counts >= 3]]
    xy = np.column_stack((x[chosen], y[chosen]))
    u, v, _, r = np.rint(rows).astype(int).T
    subset = rows[left[v, u] & right[v, r], :3]
    report.update(sites=len(chosen), row_witnesses=len(subset),
                  positive_sites=int((k[chosen] >= SIGN).sum()),
                  negative_sites=int((k[chosen] <= -SIGN).sum()),
                  spatial_blocks=len(np.unique(_blocks(xy)[0])))
    return prepare(xy, k[chosen], q[y[chosen], x[chosen]], subset)


def diagnose(frames, model, cam):
    """Eight immutable VGA DTYPE frames, frozen corners and six camera numbers."""
    need(len(frames) == 8 and all(type(f) is np.ndarray and f.dtype == DTYPE and
         f.shape == (480, 640) and not f.flags.writeable for f in frames), "readonly_eight_pairs")
    need(set(cam) == set(measure.PARAMS) and np.isfinite(list(cam.values())).all()
         and min(cam["fx"], cam["fy"], cam["baseline_mm"]) > 0., "invalid_camera")
    out = dict(status="unobservable", reason="no_model", faces=[], supported_faces=0,
               diagnostic_only=True, metric_authorized=False, accuracy_verified=False,
               identity_verified=False, geometry_changed=False)
    if model is None or "corners" not in model:
        return out
    pose = projective.Pose.read(model["corners"], cam)
    points = pose.points()
    uv = lines.projection(points, cam)
    first = frames[:4]
    q, valid = _observed(first)
    tensor = _tensor(first)
    rows = _rows(first)
    frozen = []
    for high, axis in np.argwhere(lines.facing(points, cam)):
        start = int(high*lines.BITS[axis])
        report = dict(axis=int(axis), status="unobservable", reason="unknown")
        out["faces"].append(report)
        try:
            plan = _face(pose, points, uv, axis, start, q, valid, tensor, rows, report)
        except Unobservable as exc:
            report["reason"] = str(exc)
        else:
            x, y = plan.xy.T
            frozen.append((report, plan, tensor[0][y, x]))
    del q, valid, tensor, rows
    if not frozen:
        return dict(out, reason="no_identifiable_face")
    q, valid = _observed(frames[4:])
    ratio, textured = _tensor(frames[4:])
    for report, plan, initial in frozen:
        x, y = plan.xy.T
        try:
            # Veto a texture change for the entire face. Never use the
            # challenge gradients to update a predictor or to pick sites.
            stable = textured[y, x] & (abs(ratio[y, x]-initial) <= .25)
            _require(stable.mean() >= .75, "unstable_held_texture")
            report.update(challenge(plan, q[y, x], valid[y, x]))
        except Unobservable as exc:
            report["reason"] = str(exc)
    supported = sum(r["status"] == "supported" for r in out["faces"])
    if supported:
        out.update(status="supported", reason="cross_validated", supported_faces=supported)
    elif any(r["status"] == "rejected" for r in out["faces"]):
        out.update(status="rejected", reason="no_supported_face")
    else:
        out.update(reason="no_identifiable_face")
    return out
