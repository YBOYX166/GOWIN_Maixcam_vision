"""Unlabelled, native VGA samples for a subpixel phase diagnostic.

Coordinates are integer rectified left pixels. The third field is exactly
one measured OSC9 code divided by 64, *including* the principal-point offset.
The two halves share only calibration, the supplied spatial ROI and a fixed
sampling design. A frozen eight-exposure ROI is not an independent detector.
"""
import numpy as np

from udp_contest_v9 import DTYPE, reliable
from geometry_v11 import field_support
from geometry_v11.v20 import axial_evidence as faces, ground_horizon, hd_probe


_H, _W = 480, 640
_LIMIT, _BLOCK = 6000, 12


def _project(vertices, cam):
    v = np.asarray(vertices, float)
    left = v[:, :2]/v[:, 2:]*[cam["fx"], cam["fy"]]+[cam["cx"], cam["cy"]]
    right = left.copy()
    right[:, 0] -= cam["fx"]*cam["baseline_mm"]/v[:, 2]+cam["d_cx"]
    return left, right


def _inside(poly):
    # Axial evidence uses the complete 11x11 footprint. Its separate
    # depth-dependent _interior() is intentionally not called here.
    result = np.zeros((_H, _W), bool)
    lo = np.clip(np.floor(poly.min(0)), 0, [_W, _H]).astype(int)
    hi = np.clip(np.ceil(poly.max(0)), 0, [_W, _H]).astype(int)
    for first in range(lo[1], hi[1], 32):
        s = np.s_[first:min(first+32, hi[1]), lo[0]:hi[0]]
        y, x = np.mgrid[s]
        result[s] = faces._inside(poly, x, y)
    return result


def _regions(model, cam):
    outline = None
    if model and "corners" in model:
        for axis, _, stereo, poly, _, _ in faces._visible(model, cam):
            if axis and stereo:
                yield "wall_"+str(axis), tuple(_inside(v) for v in _project(poly, cam))
        left, right = _project(model["corners"], cam)
        outline = dict(corners=model["corners"], left=left, right=right)
    masks = []
    for eye in ("left", "right"):
        # As in ground_horizon, exclude a padded silhouette or, without
        # any model, the central region in BOTH images.
        x, y, w, h = ground_horizon._rectangle(cam, outline, eye)
        mask = np.zeros((_H, _W), bool)
        mask[5:-5, 5:-5] = True
        mask[y:y+h, x:x+w] = False
        masks.append(mask)
    yield "ground", tuple(masks)


def _usable(frame, x, y, right, dc):
    q, c = frame["disp_q"][y, x], frame["conf"][y, x]
    # Require the two enclosing integer right windows at the *measured*
    # address. No residual test against a box plane or a temporal median.
    u = 64*x-q.astype(np.int32)
    low, high = u//64, (u+63)//64
    ok = reliable(q, c) & ((c & 192) == 192) & (q > dc*64.) & (low >= 5) & (high < _W-5)
    ok &= right[y, low.clip(0, _W-1)] & right[y, high.clip(0, _W-1)]
    return q, ok


def _floor(frames, left, right, cam):
    # One jittered pilot per 3x3 square. These addresses are EXCLUDED from
    # the returned points in every exposure, even if no pilot vote survived.
    rng = np.random.default_rng(7921)
    rows, cols = _H//_BLOCK, _W//_BLOCK
    iy, ix = np.indices((rows, cols), dtype=np.int32).reshape(2, -1, 1)
    a, b = np.indices((4, 4), dtype=np.int32).reshape(2, 16)
    jitter = lambda: rng.integers(3, size=(len(ix), 16), dtype=np.int32)
    x, y = _BLOCK*ix+3*b+jitter(), _BLOCK*iy+3*a+jitter()
    # Keep native array geometry for field_support.one, never rescale q
    # or focal lengths. Only the scratch confidence image is masked.
    flags = np.zeros((4, _H, _W), np.uint8)
    for i, frame in enumerate(frames):
        _, good = _usable(frame, x, y, right, cam["d_cx"])
        flags[i, y, x] = np.where(left[y, x] & good, frame["conf"][y, x], 0)
    q = np.stack([f["disp_q"] for f in frames])
    codes = q[:, y, x].astype(np.int32)
    votes = ((flags[:, y, x] != 0) & (abs(codes-codes[-1]) < 16)).sum(0)
    stable = (flags[-1, y, x] != 0) & (votes >= 3)
    if stable.sum() < 75:
        return np.zeros_like(left)
    try:
        plane, _ = field_support.one(q, flags, cam)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return np.zeros_like(left)
    # Classify whole cells, not output disparities. A wall cutting through
    # a floor cell must not be allowed to win by one accidental inlier.
    prediction = (plane[0]*(x-cam["cx"])/cam["fx"] +
                  plane[1]*(y-cam["cy"])/cam["fy"] + plane[2])
    d = codes[-1]/64.-cam["d_cx"]
    agree = (stable & (abs(d-prediction) < np.clip(.013*d, .12, .5))).sum(1)
    keep = (agree >= 3) & (3*agree >= 2*stable.sum(1))
    mask = np.zeros_like(left)
    mask[:rows*_BLOCK, :cols*_BLOCK] = np.repeat(
        np.repeat(keep.reshape(rows, cols), _BLOCK, 0), _BLOCK, 1)
    mask[y, x] = False
    return left & mask


def _thin(x, y, rng):
    # One random site per equal-area bin avoids a fixed spatial stride
    # aliasing with an affine ramp. Neither codes nor phases rank sites.
    if len(x) <= _LIMIT:
        return slice(None)
    w, h = int(np.ptp(x))+1, int(np.ptp(y))+1
    nx = min(w, max(1, int(np.sqrt(_LIMIT*w/h))))
    ny = min(h, _LIMIT//nx)
    bins = ((y-y.min())*ny//h)*nx + (x-x.min())*nx//w
    order = rng.permutation(len(x))
    return np.sort(order[np.unique(bins[order], return_index=True)[1]])


def _half(frames, masks, cam, ground):
    left, right = masks
    if ground:
        left = _floor(frames, left, right, cam)
    y, x = np.nonzero(left)
    # Reservoir sampling across eligible exposures at each address. A single
    # reliable wall observation survives even if all other frames missed it.
    rng = np.random.default_rng(53461)
    count = np.zeros(len(x), np.uint8)
    chosen = np.zeros(len(x), np.uint16)
    for frame in frames:
        q, ok = _usable(frame, x, y, right, cam["d_cx"])
        count += ok
        take = ok & (rng.random(len(x), dtype=np.float32)*count < 1.)
        chosen[take] = q[take]
    keep = count > 0
    x, y, q = x[keep], y[keep], chosen[keep]
    pick = _thin(x, y, rng)
    result = (x[pick].astype(float), y[pick].astype(float), q[pick].astype(float)/64.)
    for v in result:
        v.flags.writeable = False
    return result


def sample(frames, model, cam):
    """Return {name: ((x,y,q), (x,y,q))}, all arrays float64 and read-only.

    A surface absent in both halves is omitted. A single missing half has
    three empty arrays so dropping that half cannot change the other sample.
    """
    if len(frames) != 8 or any(not isinstance(f, np.ndarray) or f.dtype != DTYPE
                               or f.shape != (_H, _W) or f.flags.writeable for f in frames):
        raise ValueError("eight_readonly_vga_frames")
    camera = hd_probe.camera(dict({"width":_W, "height":_H}, **cam))
    if (camera["height"], camera["width"]) != (_H, _W):
        raise ValueError("vga_camera")
    out = {}
    for name, masks in _regions(model, camera):
        pair = tuple(_half(part, masks, camera, name == "ground")
                     for part in (frames[:4], frames[4:]))
        if any(a[0].size for a in pair):
            out[name] = pair
    return out
