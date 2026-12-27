"""Image-only correspondence of distinct stationary observations.

Two hypotheses must agree. A planar patch with an independently measured
stereo footprint must yield reciprocal left-eye RootSIFT matches that obey
one well-spread normalized mapping. The held-out right eye on a different
half burst must support that mapping on its interior texture. No photograph,
descriptor, filename, dimension, centre or ground-truth value is retained in
the result. The temporary Feature objects are opaque and RAM only.

Sharing a print is not a unique physical identifier. An actual two-pose
measurement still requires that the operator keep the same object upright.
Absence of a common printed face is a refusal, never negative size evidence.
"""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from geometry_v11.joint import lines
from geometry_v11.panels import need


_SIDE = 160
_FIELD = 32
_BOX = np.float32([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]) * (_SIDE-1.)


@dataclass(frozen=True, repr=False)
class _Face:
    corners: tuple
    roof: bool
    xy: np.ndarray
    roots: np.ndarray
    bands: np.ndarray

    def __reduce__(self):
        raise TypeError("ephemeral_features")


def _visible(vertices, cam):
    uv = lines.projection(vertices, cam)
    for high, axis in np.argwhere(lines.facing(vertices, cam)):
        start = int(high * lines.BITS[axis])
        if axis == 0:
            if high == 0:
                continue
            ids = np.array([1, 3, 7, 5])
        else:
            # Upper corners first, consistent with the known vertical. Do
            # not compare the recovered physical extents of two observations.
            span = 4 if axis == 1 else 2
            ids = start + np.array([1, 1+span, span, 0])
        if cv2.contourArea(np.float32(uv[0,ids]), oriented=True) < 0.:
            ids = ids[[0,3,2,1] if axis == 0 else [1,0,3,2]]
        quads = uv[:,ids]
        length = np.linalg.norm(quads - np.roll(quads, 1, axis=1), axis=2)
        if (min(cv2.contourArea(np.float32(q), oriented=True) for q in quads) < 700.
                or length.min() < 16. or np.any(quads < 1.)
                or np.any(quads >= [639.,479.])):
            continue
        yield bool(axis == 0), tuple(map(int, ids)), quads


def _patch(image, quad):
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(np.float32(quad), _BOX),
                               (_SIDE,_SIDE), flags=cv2.INTER_LINEAR)


def _field(image):
    small = cv2.resize(image, (_FIELD,_FIELD), interpolation=cv2.INTER_AREA)
    # Reject DC and broad lighting shifts. This grid of signed, locally
    # normalized bandpass responses only sees inner markings.
    a = cv2.GaussianBlur(small, (0,0), .6)
    b = cv2.GaussianBlur(small, (0,0), 2.2)
    signal = a - b
    power = cv2.GaussianBlur(signal**2, (0,0), 1.6)
    return signal / np.sqrt(power + 4.**2)


def encode(frames, cam, proposal):
    """Accept a proposal or None. Return an opaque tuple, not an image."""
    if not proposal or "corners" not in proposal:
        return None
    pts = np.asarray(proposal["corners"], float)
    need(pts.shape == (8,3) and len(frames) == 8 and np.isfinite(pts).all()
         and pts[:,2].min() > 0., "invalid_pair_inputs")
    if len({id(x) for x in frames}) != 8:
        return None
    # Disjoint exposures and different cameras for nomination / challenge.
    eyes = [sum(frame[field].astype('f') for frame in burst) * .25
            for field, burst in (("left", frames[:4]), ("right", frames[4:]))]
    sift = cv2.SIFT_create(nfeatures=180, contrastThreshold=.025, edgeThreshold=8)
    output = []
    for roof, ids, quads in _visible(pts, cam):
        left, right = [_patch(eye,q) for eye,q in zip(eyes, quads, strict=True)]
        key, desc = sift.detectAndCompute(np.uint8(np.rint(left)), None)
        if desc is None or len(desc) < 6:
            continue
        xy = np.array([p.pt for p in key]) / (_SIDE-1.)
        radii = np.array([p.size for p in key]) / (_SIDE-1.)
        # Exclude responses dominated by the projected silhouette.
        keep = np.minimum(xy, 1.-xy).min(1) > np.maximum(.09, 2.2*radii)
        if keep.sum() < 6:
            continue
        desc = desc[keep]
        roots = np.sqrt(desc / np.maximum(1., desc.sum(1, keepdims=True)))
        bands = _field(right)
        output.append(_Face(ids, roof, xy[keep], roots, bands))
    return tuple(output) or None


def _mutual(a, b):
    # RootSIFT nearest and runner-up on both sides. No ratio against just
    # the second orientation at a duplicated keypoint can create a vote.
    distance = np.maximum(0., 2.-2.*(a.roots @ b.roots.T))
    f = np.argmin(distance, 1)
    g = np.argmin(distance, 0)
    src = np.arange(len(f))
    nxt = np.minimum(np.partition(distance,1,axis=1)[:,1],
                     np.partition(distance,1,axis=0)[1, f])
    ok = ((g[f] == src) & (distance[src,f] < .79**2 * nxt)
          & (distance[src,f] < .60**2))
    chosen = np.flatnonzero(ok)
    best = chosen[np.argsort(distance[chosen,f[chosen]])]
    out = []
    for i in best:
        if out and (np.min(np.linalg.norm(a.xy[i]-a.xy[out],axis=1)) < .045
                    or np.min(np.linalg.norm(b.xy[f[i]]-b.xy[f[out]],axis=1)) < .045):
            continue
        out.append(int(i))
    return a.xy[out], b.xy[f[out]]


def _mapping(a, b):
    # Cuboid projections normalize each face. Matching requires a mild
    # remaining warp rather than an arbitrary text-to-text homography.
    if len(a) < 6:
        return None
    x = np.column_stack([a, np.ones(len(a))])
    ok = np.linalg.norm(b-a, axis=1) <= .11
    for limit in (.055, .035, .03):
        if ok.sum() < 6:
            return None
        h, _, rank, _ = np.linalg.lstsq(x[ok], b[ok], rcond=None)
        if rank < 3:
            return None
        residual = np.linalg.norm(x @ h - b, axis=1)
        ok &= residual <= limit
    if ok.sum() < max(6, .5*len(a)):
        return None
    warp = h[:2]
    if np.linalg.det(warp) < .60 or np.linalg.norm(warp-np.eye(2), 2) > .22:
        return None
    support = min(cv2.contourArea(cv2.convexHull(np.float32(p[ok]))) for p in (a,b))
    if support < .055:
        return None
    return h, int(ok.sum()), float(support), float(np.median(residual[ok]))


def _challenge(first, second, h):
    # No tuning of geometry against these independent right-eye cells.
    y, x = np.mgrid[4:_FIELD-4, 4:_FIELD-4]
    origin = np.stack([x,y], axis=-1).astype(float)
    target = ((origin+.5) @ h[:2]) + h[2]*_FIELD - .5
    valid = np.all((target >= 3.) & (target <= _FIELD-4.), axis=-1)
    pred = cv2.remap(second, target.astype('f'), None, cv2.INTER_LINEAR)
    actual = first[y,x]
    if valid.mean() < .65:
        return None
    def ncc(mask):
        a = actual[mask]
        b = pred[mask]
        if len(a) < 50 or min(a.std(), b.std()) < .24:
            return 0.
        a = a-a.mean()
        b = b-b.mean()
        return float((a@b)/np.sqrt((a@a)*(b@b)))
    tiles = [ncc(valid & ((x < 16) == sx) & ((y < 16) == sy))
             for sx in (True,False) for sy in (True,False)]
    return ncc(valid), sum(t > .45 for t in tiles)


def _match(a, b):
    if a.roof != b.roof:
        return None
    left, target = _mutual(a,b)
    for turn in range(4 if a.roof else 1):
        if turn:
            target = np.column_stack([target[:,1], 1.-target[:,0]])
        fit = _mapping(left, target)
        if fit is None:
            continue
        h, count, area, scatter = fit
        held = _challenge(a.bands, np.rot90(b.bands, turn), h)
        if held is None or held[0] < .62 or held[1] < 2:
            continue
        return dict(left_inliers=count, hull=area, residual=scatter, right_ncc=held[0],
                    quadrants=held[1], face_i=a.corners, face_j=b.corners,
                    roof=a.roof, turns_ccw_j=turn)
    return None


def pairs(features):
    """One strongest witness per pair. No transitive or nearest-size closure."""
    matches = []
    for i,j in combinations(range(len(features)), 2):
        if not features[i] or not features[j]:
            continue
        found = [m for a in features[i] for b in features[j] if (m := _match(a,b))]
        if found:
            best = max(found, key=lambda m: m["right_ncc"]*m["left_inliers"]*m["hull"])
            matches.append(dict(i=i, j=j, faces=len(found), **best))
    return matches
