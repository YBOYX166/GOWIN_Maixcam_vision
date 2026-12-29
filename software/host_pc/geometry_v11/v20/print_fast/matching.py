"""Exact uint8 photometry and rectangular LK masks for one association pass."""
import cv2
import numpy as np

from ..faceprint import ties


_CODES = np.arange(256, dtype=np.float32)
_CODES.flags.writeable = False
_LK = dict(winSize=(19, 19), maxLevel=2, criteria=(3, 27, .008), minEigThreshold=1e-5)


def levels(image):
    """Linear 4th and 96th percentiles without partitioning a copy of a chart.

    Histogram counts are exact here. The largest material chart is 480²,
    well below the count that float32 can no longer represent exactly.
    """
    if image.dtype != np.uint8 or image.ndim != 2 or not 0 < image.size <= 480**2:
        return np.percentile(image, [4, 96])
    hist = cv2.calcHist([image], [0], None, [256], [0., 256.])
    end = np.cumsum(hist, dtype=np.int64)
    result = np.empty(2, dtype=np.float64)
    for i, quantile in enumerate((.04, .96)):
        rank = (image.size - 1) * quantile
        lo = int(rank)
        frac = rank - lo
        a = int(end.searchsorted(lo, side="right"))
        b = int(end.searchsorted(min(lo + 1, image.size - 1), side="right"))
        # Match NumPy's linear interpolation from the nearer endpoint.
        result[i] = a + (b-a)*frac if frac < .5 else b - (b-a)*(1.-frac)
    return result


def _normalize(image, ratio):
    radius = .8 * max(0, ratio**-2 - 1)**.5
    if radius > .2:
        image = cv2.GaussianBlur(image, (0, 1), radius)
    low, high = levels(image)
    # Keep the reference's float32 inputs, scalar promotion and round-to-even.
    lut = np.rint(np.clip((_CODES-low)*(185.0/max(15, high-low))+36, 0, 255))
    return cv2.LUT(image, lut.astype(np.uint8))


def aligned(a, b):
    """Blur depends on the opposite observation, even for the same source."""
    if any(k.ndim != 2 or k.dtype != np.uint8 for k in (a[0], b[0])):
        return ties.aligned(a, b)
    return _normalize(a[0], b[1]), _normalize(b[0], a[1])


def rectangle(shape):
    """Equivalent to testing both coordinates of every dense integer grid point."""
    h, w = shape
    size = np.array([w, h])
    margin = np.clip(size*.11, 11., 22.)
    limit = size-margin
    x, y = np.ceil(margin).astype(int)
    r, b = np.floor(limit).astype(int) + 1
    mask = np.zeros(shape, np.uint8)
    mask[y:b, x:r] = 1
    mask.flags.writeable = False
    return margin, limit, mask


def _coherent(p, q, width, height):
    """Keep the four weighted fits and the original 2-D coverage requirement."""
    X, offset = ties.homogeneous(p), q-p
    weight = np.ones((len(p), 1))
    for _ in range(4):
        model = np.linalg.lstsq(X*weight, offset*weight, rcond=None)[0]
        error = np.linalg.norm(offset-X@model, axis=1)
        weight = (1/np.hypot(1, error/.8))[:, None]
    good = error < .95
    src = p[good]
    if len(src) < 6 or (np.ptp(src, axis=0) < [width*.22, height*.24]).any():
        return None
    return src, q[good]


def correspond(a, b, masks=None):
    """Same forward/backward LK, NCC and robust-fit gates as ties.correspond.

    Only the geometry of the search mask is reusable across pairs. Each call
    detects features again on its own freshly normalized source pixels.
    """
    h, w = a.shape
    if min(h, w) < 36:
        return None
    if masks is None:
        masks = {}
    if a.shape not in masks:
        masks[a.shape] = rectangle(a.shape)
    margin, limit, mask = masks[a.shape]
    corners = cv2.goodFeaturesToTrack(a, 120, .012, max(5, min(w, h)*.045),
                                      mask=mask, blockSize=5)
    if corners is None or len(corners) < 6:
        return None
    p = corners.reshape(-1, 2)
    q, fwd, _ = cv2.calcOpticalFlowPyrLK(a, b, p, None, **_LK)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **_LK)
    valid = ((fwd & rev).ravel().astype(bool)
             & (np.linalg.norm(p-back, axis=1) < .7)
             & (np.linalg.norm(p-q, axis=1) < 15.)
             & np.all((q >= margin-2) & (q < limit+2), axis=1))
    if valid.sum() < 6:
        return None
    p, q = p[valid], q[valid]
    strong = ties.correlation(a, b, p, q) > .56
    if strong.sum() < 6:
        return None
    return _coherent(p[strong], q[strong], w, h)
