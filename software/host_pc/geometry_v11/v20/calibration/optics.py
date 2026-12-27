"""Native rectified optical fit, fixed train/holdout roles and metric challenge."""
import cv2
import numpy as np

from . import warp
from .observations import HELD, H, SLOTS, SIZE, W, need


def coverage(views):
    """The 16 fit poses must include centre and edge observations in BOTH eyes."""
    stats = []
    for corners in np.stack([row.points for row in views]).transpose(1, 0, 2, 3):
        center = corners.mean(1) / [W, H]
        bx, by = np.digitize(center, [.40, .60]).T
        cells = set(bx + 3*by)
        extent = np.ptp(corners.reshape(-1, 2), axis=0) / [W, H]
        widths = np.linalg.norm(corners[:, 8] - corners[:, 0], axis=1)
        spread = float(widths.max()/widths.min())
        need({0, 2, 4, 6, 8} <= cells and len(cells) >= 7 and
             min(extent) >= .68 and spread >= 1.30, "insufficient_pose_coverage")
        stats.append(dict(cells=sorted(map(int, cells)), corner_extent=extent.tolist(),
                          apparent_scale_ratio=spread))
    return stats


def train(card, views):
    need(len(views) == SLOTS-len(HELD), "require_sixteen_training_poses")
    report = coverage(views)
    obj = [card.object()] * len(views)
    left, right = (list(c) for c in np.stack([r.points for r in views]).astype("f").transpose(1,0,2,3))
    flags = cv2.CALIB_FIX_K3 | cv2.CALIB_USE_LU
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 80, 1.e-9)
    seeds = []
    for index, corners in enumerate((left, right)):
        rms, k, d, rotations, _ = cv2.calibrateCamera(obj, corners, SIZE, None, None,
                                                    flags=flags, criteria=criteria)
        tilt = np.stack([cv2.Rodrigues(rot)[0][:, 2] for rot in rotations])
        need(rms <= .4 and np.all(tilt[:, :2].min(0) < -.15) and
             np.all(tilt[:, :2].max(0) > .15), "mono_rms_or_tilt_diversity")
        report[index].update(mono_rms=float(rms), tilt_range=np.ptp(tilt[:, :2], axis=0).tolist())
        seeds += [k, d]
    rms, k1, d1, k2, d2, r, t, _, _ = cv2.stereoCalibrate(
        obj, left, right, *seeds, SIZE, flags=flags | cv2.CALIB_USE_INTRINSIC_GUESS,
        criteria=criteria)
    base = float(np.linalg.norm(t))
    need(0. <= rms <= .40 and 27.5 <= base <= 33. and float(t[0,0]) < -.97*base and
         np.linalg.norm(cv2.Rodrigues(r)[0]) < .12, "rms_baseline_or_eye_order")
    for k, d in ((k1, d1), (k2, d2)):
        need(min(k[0, 0], k[1, 1]) > 0. and abs(k[0, 0]/k[1, 1]-1.) < .08 and
             0. < k[0, 2] < W and 0. < k[1, 2] < H and np.isfinite(d).all(), "intrinsic_shape")
    r1, r2, p1, p2, _, _, _ = cv2.stereoRectify(k1, d1, k2, d2, SIZE, r, t,
                                                flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.)
    need(abs(-p2[0, 3]/p1[0, 0]-base) <= 1.e-5, "nonhorizontal_baseline")
    result = dict(size=SIZE, square_mm=card.width_mm/10., train=len(views), baseline_mm=base,
                  rms=float(rms), coverage=report, alpha0_fx=float(p1[0, 0]),
                  **{key: value.tolist() for key, value in
                     zip("K1 D1 K2 D2 R T R1 R2".split(), (k1, d1, k2, d2, r, t, r1, r2), strict=True)})
    # Vertical constraints depend only on the trained optical model.
    f, cx, cy = warp.choose_camera(result)
    result.update(warp.matrices(f, cx, cy, base))
    return result


def _pullback(xy, points):
    x, y = points.T
    a, b = np.floor(x).astype(int), np.floor(y).astype(int)
    need(np.all((a >= 0) & (a < W-1) & (b >= 0) & (b < H-1)), "holdout_outside_aperture")
    p00 = xy[b, a].astype(float)
    p10, p01, p11 = xy[b, a+1], xy[b+1, a], xy[b+1, a+1]
    s, t = (x-a)[:, None], (y-b)[:, None]
    dx, dy = p10-p00, p01-p00
    cross = p11-p00-dx-dy
    value = p00+s*dx+t*dy+s*t*cross
    jac = np.stack((dx+t*cross, dy+s*cross), axis=-1)
    need(np.linalg.det(jac).min() > 64., "folded_rectification")
    return value/16., jac/16.


def inverse_q4(xy, raw, optical):
    """Invert the *expanded*, rounded coordinate table at subpixel corners."""
    points = optical.copy()
    for _ in range(4):
        value, jac = _pullback(xy, points)
        points -= np.linalg.solve(jac, (value-raw)[..., None])[..., 0]
    need(abs(_pullback(xy, points)[0]-raw).max() < .002, "noninvertible_grid")
    return points


def _gauge(card, pts, cam):
    obj = card.object().astype(float)
    f, b, cx, cy = (cam[k] for k in ("fx", "baseline_mm", "cx", "cy"))
    k = np.array([[f, 0., cx], [0., f, cy], [0., 0., 1.]])
    left, right = pts
    disparity = left[:, 0]-right[:, 0]
    need(disparity.min() > 2., "rectified_order")
    ok, rotation, translation = cv2.solvePnP(obj, left, k, None)
    world = obj @ cv2.Rodrigues(rotation)[0].T + translation.ravel()
    need(ok and world[:, 2].min() > 0., "holdout_left_pose")
    depth = f*b/disparity
    xyz = np.c_[(left - [cx, cy])/f, np.ones(len(depth))] * depth[:, None]
    table = xyz.reshape(6, 9, 3)
    observed = np.linalg.norm([(table[:, -1]-table[:, 0]).mean(0),
                               (table[-1]-table[0]).mean(0)], axis=1)
    sizes = [card.width_mm*8./10., card.height_mm*5./7.]
    discrepancy = disparity - f*b/world[:, 2]
    return dict(span_error_pct=(100.*abs(observed/sizes-1.)).tolist(),
                median_disparity_bias_px=float(np.median(discrepancy)),
                depth_bias_pct=float(100.*abs(np.median(depth/world[:, 2])-1.)),
                d96_fraction=float((disparity < 96.).mean()))


def challenge(card, views, calibrated, maps):
    """The four reserved poses cannot change the solution or the grid."""
    from calibration_pack_v9 import validated_camera
    need(len(views) == len(HELD), "require_four_held_poses")
    vertical, actual, q4_points = [], [], []
    for row in views:
        corrected, q4 = [], []
        for eye, raw in enumerate(row.points, 1):
            k, d, r, p = (np.asarray(calibrated[name+str(eye)]) for name in "KDRP")
            uv = cv2.undistortPoints(raw, k, d, R=r, P=p).reshape(-1, 2)
            corrected.append(uv)
            q4.append(inverse_q4(maps[:, :, eye-1], raw, uv))
        vertical.extend(abs(corrected[0][:, 1] - corrected[1][:, 1]))
        actual.extend(abs(q4[0][:, 1] - q4[1][:, 1]))
        q4_points.append(q4)
    p95 = float(np.percentile(vertical, 95))
    q95 = float(np.percentile(actual, 95))
    need(p95 <= .35 and q95 <= .40 and max(actual) <= .75, "held_vertical_error")
    cam = validated_camera(dict(calibrated, valid=True, heldout=len(views), p95_vertical_px=p95))
    report = [_gauge(card, points, cam) for points in q4_points]
    need(all(max(row["span_error_pct"]) < 2. and row["depth_bias_pct"] < 1.5 and
             abs(row["median_disparity_bias_px"]) < .40 for row in report), "held_metric_error")
    return cam, dict(heldout=len(views), corners=len(actual), p95_vertical_px=p95,
                     p95_q4_vertical_px=q95, max_q4_vertical_px=float(max(actual)), gauge=report)
