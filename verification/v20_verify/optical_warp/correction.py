"""Optional geometric compensation of *known* Q4 sampling offsets.

No truth, scene, surface mask, sensor model or distance enters propose().
The output is an experiment only. Never replace a raw Q6 sample in storage.
"""
import cv2
import numpy as np


def offsets(cal, q4):
    """Back-project each quantised site into its nominal floating camera."""
    height, width = q4.shape[:2]
    y, x = np.mgrid[:height, :width]
    box = np.ones((11, 11), "u1")
    tables = []
    for eye in (0, 1):
        k, d, r, p = (np.asarray(cal[t+str(eye+1)]) for t in ("K", "D", "R", "P"))
        sample = np.ascontiguousarray(q4[:, :, eye], dtype="f8") / 16.
        good = ((sample[..., 0] >= 0) & (sample[..., 0] < width-1) &
                (sample[..., 1] >= 0) & (sample[..., 1] < height-1))
        eligible = cv2.erode(good.astype("u1"), box, borderType=cv2.BORDER_CONSTANT,
                             borderValue=0).astype(bool)
        uv = cv2.undistortPoints(sample.reshape(-1, 1, 2), k, d, R=r).reshape(sample.shape)
        dx = (uv[..., 0]*p[0, 0] + p[0, 2] - x).astype("f")
        tables.append((eligible, dx, cv2.blur(dx, (11, 11))))
    return tables


def propose(tables, q6):
    """Return a common validity map and two independent disparity candidates.

    Use the known left sampling error minus the right error at x-d.
    The second control averages the errors over the hardware ZNCC footprint.
    Neither method changes confidence or invents a missing observation.
    """
    height, width = q6.shape
    y, x = np.mgrid[:height, :width].astype("i4")
    legal = (q6 > 0) & (q6 < 6144)
    disparity = np.where(legal, q6/64., 0.)
    xr = x-disparity
    xi = np.floor(xr).astype("i4").clip(0, width-2)
    frac = xr-xi
    l, r = tables
    good = (legal & l[0] & (xr >= 0) & (xr < width-1) &
            r[0][y, xi] & r[0][y, xi+1])
    out = {"native":disparity}
    for key, a, b in (("point", l[1], r[1]), ("patch11", l[2], r[2])):
        corrected = disparity + a - (b[y, xi]*(1.-frac) + b[y, xi+1]*frac)
        good &= (corrected > 0.) & (corrected < 96.)
        out[key] = corrected
    return good, out
