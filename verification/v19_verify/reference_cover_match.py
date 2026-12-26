"""Empty-floor registration for the offline contact experiment.

The caller supplies *only* calibrated pixels. No archive, order, object ID,
size, ruler or pose labels enter this module. The empty observations may be
from another time and another rig pose. They can only testify about retained
texture. They never supply metric samples for today's box.
"""
from dataclasses import dataclass
from hashlib import sha256

import cv2
import numpy as np

from udp_contest_v9 import DTYPE
from geometry_v11 import measure, panels
from geometry_v11.panels import need


SHAPE = (480, 640)
CELL = 11                      # one native matching footprint
NATIVE = .30                   # px, shared with floor_rim_study


def camera(cam):
    need(isinstance(cam, dict) and all(k in cam and np.isfinite(cam[k])
         for k in measure.PARAMS) and min(cam[k] for k in ("fx", "fy", "baseline_mm")) > 0.,
         "invalid_camera")
    return tuple(float(cam[k]) for k in measure.PARAMS)


def identity(frames):
    """Ephemeral equality check only. Reject even a partial self-reference."""
    need(len(frames) == 8 and all(isinstance(f, np.ndarray) and f.shape == SHAPE
         and f.dtype == DTYPE and f.flags.c_contiguous and not f.flags.writeable
         for f in frames), "read_only_vga_burst")
    return frozenset(sha256(f).digest() for f in frames)


def eyes(frames):
    return tuple(sum(f[key].astype("f") for f in frames)/len(frames)
                 for key in ("left", "right"))


def codes(frames):
    """One actually observed strong Q6 code per site or zero. Never interpolate."""
    need(len(frames) == 4, "require_half_burst")
    q = np.empty((4, *SHAPE), np.uint16)
    for layer, frame in zip(q, frames, strict=True):
        d = frame["disp_q"]
        use = ((frame["conf"] & 0xd2) == 0xc2) & (d > 0) & (d < 6144)
        layer[:] = np.where(use, d, 65535)
    q.sort(axis=0)
    pivot = np.where(q[2] < 6144, q[1], q[0])
    count = sum(abs(layer.astype("i")-pivot) <= 16 for layer in q)
    return np.where((pivot < 6144) & (count >= 2), pivot, 0).astype(np.uint16)


@dataclass(frozen=True, eq=False)
class _Reference:
    camera: tuple
    samples: frozenset
    images: tuple
    q: np.ndarray


def make_reference(empty_frames, cam):
    """Build once for each eligible empty burst. Caller also excludes self."""
    samples = identity(empty_frames)
    model = camera(cam)
    a, b = codes(empty_frames[:4]), codes(empty_frames[4:])
    q = np.where((a > 0) & (b > 0) & (abs(a.astype("i")-b) <= 16), a, 0)
    images = eyes(empty_frames)
    for value in (*images, q):
        value.flags.writeable = False
    return _Reference(model, samples, images, q)


def transfer(H, xy):
    """Map rectified coordinates without silently reflecting border pixels."""
    denominator = xy@H[2, :2]+H[2, 2]
    need(np.isfinite(denominator).all() and np.min(denominator) > 0., "singular_transfer")
    return (xy@H[:2, :2].T+H[:2, 2])/denominator[..., None]


def stereo(coeff, cam):
    """Plane-induced left-to-right map for effective disparity coeff · ray."""
    x, y, z = coeff
    a, b = x/cam["fx"], y/cam["fy"]
    shift = a*cam["cx"] + b*cam["cy"] - z - cam["d_cx"]
    need(1.-a > 0., "inverted_plane")
    return np.array([[1.-a, -b, shift], [0., 1., 0.], [0., 0., 1.]])


def inside(xy, margin):
    return ((xy >= margin) & (xy < np.array(SHAPE[::-1])-margin)).all(-1)


def native(q, xy):
    x, y = np.rint(xy).astype("i").reshape(-1, 2).T
    return q[y.clip(0, SHAPE[0]-1), x.clip(0, SHAPE[1]-1)].reshape(xy.shape[:-1])


def _track(source, blank, xy):
    start = np.ascontiguousarray(xy, dtype="f")
    options = dict(winSize=(19, 19), maxLevel=3)
    out, a, _ = cv2.calcOpticalFlowPyrLK(source, blank, start, None, **options)
    back, b, _ = cv2.calcOpticalFlowPyrLK(blank, source, out, None, **options)
    good = (a.ravel() > 0) & (b.ravel() > 0) & inside(out, CELL)
    return out.astype(float), good & (np.linalg.norm(back-start, axis=1) < .65)


def _fit(design, target):
    """Deterministic robust fit. Residuals and weights are per physical site."""
    w = np.ones(len(design))
    for _ in range(6):
        a, b = design*w[:, None, None], target*w[:, None]
        x, _, rank, _ = np.linalg.lstsq(a.reshape(-1, a.shape[2]), b.ravel(), rcond=None)
        need(rank == a.shape[2], "singular_reference")
        err = np.linalg.norm(design@x-target, axis=1)
        sigma = max(1./64., float(np.median(err)))
        w = 1./np.hypot(1., err/(2.*sigma))
    return x


def _mapping(cam, now, old, code, left_to_right):
    # H is estimated solely on the left. Check its conjugate against separately
    # tracked right sites. The old plane is estimated from old Q6 sites only.
    scale = np.array(SHAPE[::-1], float)
    X = np.column_stack((now/scale-.5, np.ones(len(now))))
    Y = old/scale-.5
    D = np.zeros((len(now), 2, 8))
    D[:, 0, :3], D[:, 1, 3:6] = X, X
    D[:, :, 6:] = -Y[:, :, None]*X[:, None, :2]
    # Evaluate the residual in image pixels, even though the coordinate
    # system used to condition the homography is normalized to unit extent.
    H = np.r_[_fit(D*scale[:, None], Y*scale), 1.].reshape(3, 3)
    norm = np.diag(np.r_[1./scale, 1.])
    norm[:2, 2] = -.5
    H = np.linalg.inv(norm)@H@norm
    need(np.linalg.det(H) > 0., "invalid_warp")
    rays = panels.rays(np.rint(old), cam)
    floor = _fit(rays[:, None, :], (code/64.-cam["d_cx"])[:, None])
    need(floor[1] > 0., "inverted_floor")
    F = stereo(floor, cam)
    return H, F@H@np.linalg.inv(left_to_right), F


@dataclass(frozen=True)
class Match:
    reference: _Reference
    maps: tuple                  # current L/R -> empty L/R, *floor only*
    old_stereo: np.ndarray
    uncertainty: float
    stats: dict


def _evaluate(cam, images, now, left_to_right, foot, old):
    tracks = [_track(a, np.rint(b).astype("u1"), p)
              for a, b, p in zip(images, old.images, now, strict=True)]
    a, b = tracks
    prior = native(old.q, a[0])
    ok = a[1] & b[1] & (prior > 0) & (abs(a[0][:, 1]-b[0][:, 1]) < 1.)
    ok &= abs(a[0][:, 0]-b[0][:, 0]-prior/64.) < 1.
    need(ok.sum() >= 32, "insufficient_ground_tracks")
    x, r = now[0][ok], now[1][ok]
    y, z, q = a[0][ok], b[0][ok], prior[ok]
    # Spatial exclusion, not a random pixel split. Keep the complete box
    # away from both the fit and the reference-selection evidence.
    hold = (x[:, 0].astype(int)//48 + x[:, 1].astype(int)//48) % 2
    errors = np.empty((2, len(x)))
    folds = []
    for group in (0, 1):
        train = hold != group
        need(min(train.sum(), (~train).sum()) >= 12, "insufficient_ground_tiles")
        A, B, _ = _mapping(cam, x[train], y[train], q[train], left_to_right)
        folds.append([transfer(A, foot[0]), transfer(B, foot[1])])
        for i, (H, src, dst) in enumerate(((A, x, y), (B, r, z))):
            errors[i, ~train] = np.linalg.norm(transfer(H, src[~train])-dst[~train], axis=1)
    A, B, F = _mapping(cam, x, y, q, left_to_right)
    corners = np.array([[0., 0.], [639., 0.], [639., 479.], [0., 479.]])
    motion = max(np.linalg.norm(transfer(H, corners)-corners, axis=1).max() for H in (A, B))
    need(motion < np.linalg.norm(SHAPE)/16., "different_rig")
    good = errors.max(axis=0) < 1.25
    need(good.sum() >= 24 and np.ptp(x[good, 0]) > .40*SHAPE[1]
         and np.ptp(x[good, 1]) > .15*SHAPE[0], "local_match_only")
    # The interval cannot be certified by extrapolating outside the floor
    # anchors, even if the residuals on the far side of the picture are tiny.
    hull = cv2.convexHull(x[good].astype("f"))
    need(all(cv2.pointPolygonTest(hull, tuple(p), False) >= 0 for p in foot[0]),
         "extrapolated_ground")
    predicted = [transfer(A, foot[0]), transfer(B, foot[1])]
    spread = float(np.max(np.linalg.norm(np.asarray(folds)-predicted, axis=-1)))
    quantile = np.percentile(errors, 90, axis=1)
    uncertainty = float(quantile.max()+spread)
    need(uncertainty <= 1.25, "imprecise_floor_transfer")
    # Reject spatially inconsistent binocular flow instead of realigning
    # either view at the box boundary.
    stats = dict(sites=int(good.sum()), held_p90_px=quantile.tolist(),
                 fold_px=spread, max_motion_px=float(motion), uncertainty_px=uncertainty)
    return Match(old, (A, B), F, uncertainty, stats)


def select(frames, cam, references, chart, footprint, foot, info):
    """One selection by exterior controls, before the contact sweep."""
    model, samples = camera(cam), identity(frames)
    need(references, "empty_reference_bank")
    prior = set()
    for ref in references:
        need(type(ref) is _Reference and ref.camera == model, "other_calibration")
        need(not (samples & ref.samples), "self_reference")
        need(not (prior & ref.samples), "overlapping_references")
        prior.update(ref.samples)
    images = tuple(np.rint(x).astype("u1") for x in eyes(frames))
    q = codes(frames[:4])
    b = codes(frames[4:])
    use = (q > 0) & (b > 0) & (abs(q.astype("i")-b) <= 16)
    out = np.ones(SHAPE, "u1")
    cv2.fillConvexPoly(out, cv2.convexHull(np.rint(footprint[0]).astype("i")), 0)
    out = cv2.erode(out, np.ones((4*CELL+1,)*2, "u1"), borderValue=0)
    F = stereo(-chart.n*cam["fx"]*cam["baseline_mm"]/chart.h, cam)
    y, x = np.ogrid[:SHAPE[0], :SHAPE[1]]
    on_ground = abs((1.-F[0, 0])*x-F[0, 1]*y-F[0, 2]-q/64.) < NATIVE
    mask = out & use & on_ground
    p = cv2.goodFeaturesToTrack(images[0], 400, .015, CELL, mask=mask.astype("u1"), blockSize=7)
    need(p is not None and len(p) >= 32, "insufficient_floor_texture")
    left = p.reshape(-1, 2).astype(float)
    right = transfer(F, left)
    outline = cv2.convexHull(np.rint(footprint[1]).astype("i"))
    out.fill(1)
    cv2.fillConvexPoly(out, outline, 0)
    out = cv2.erode(out, np.ones((4*CELL+1,)*2, "u1"), borderValue=0)
    valid = inside(right, CELL) & (native(out, right) > 0)
    now = left[valid], right[valid]
    need(len(now[0]) >= 32, "insufficient_stereo_floor")
    choices, failures = [], {}
    for ref in references:
        try:
            choices.append(_evaluate(cam, images, now, F, foot, ref))
        except measure.NUMERIC as exc:
            key = str(exc)[:72]
            failures[key] = failures.get(key, 0)+1
    info.update(reference_count=len(references), compatible=len(choices), failures=failures)
    need(choices, "no_independent_reference")
    choices.sort(key=lambda c: c.uncertainty)
    # No order-dependent tie break and no retry with a different reference
    # after discovering whether the chosen exposure gives an answer.
    need(len(choices) == 1 or choices[0].uncertainty < choices[1].uncertainty,
         "indistinguishable_references")
    info.update(choices[0].stats)
    return choices[0]
