"""One static pose; evaluate independent optical and D96 votes against the ruler."""
from hashlib import sha256
from math import degrees, acos

import cv2
import numpy as np

from .. import wire
from ..calibration import observations as obs, optics, range_audit, warp
from .reference import Tape, compare

# 3x3 regions, each sampled in every exposure. The ruler is NEVER used
# to pick pixels, change a pose, choose weights, fit a plane, or align a grid.
GRID = obs.XY - [4., 2.5]
SECTORS = (obs.XY[:, 0]//3 + 3*(obs.XY[:, 1]//2)).astype(int)
CHANNELS = ("optical", "grid", "coded", "trusted", "refined")


def _geometry(card, points, cam, maps, fb):
    obs.need(type(card) is obs.Card and points.shape == (8, 2, 54, 2)
             and np.isfinite(points).all(), "eight_native_corner_pairs_required")
    median = np.median(points, axis=0)
    motion = np.linalg.norm(points-median, axis=-1)
    obs.need(np.max(motion) <= 1.15 and np.percentile(motion, 95) <= .45, "moving_board")
    optical, q4 = [], []
    for eye in range(2):
        raw = np.vstack([obs.canonical(pair[eye], allow_reverse=False) for pair in points])
        k, d, r, p = (cam[key+str(eye+1)] for key in "KDRP")
        uv = cv2.undistortPoints(raw, k, d, R=r, P=p).reshape(-1, 2)
        corrected = optics.inverse_q4(maps[:, :, eye], raw, uv)
        optical.append(uv.reshape(8, 54, 2))
        q4.append(corrected.reshape(8, 54, 2))
    disp = q4[0][..., 0] - q4[1][..., 0]
    obs.need(np.min(disp) > 2. and np.max(disp) < 96., "eye_order_or_invalid_disparity")
    vertical = abs(q4[0][..., 1] - q4[1][..., 1])
    obs.need(np.percentile(vertical, 95) <= .40 and vertical.max() <= .75, "vertical_inconsistent")

    # Recover the board centre by projective intersection, not by averaging
    # distorted pixels or using the size returned by a stereo solver.
    def project(left):
        xy = np.median(left, axis=0)
        h, _ = cv2.findHomography(GRID, xy, 0)
        obs.need(h is not None and np.isfinite(h).all(), "homography_degeneracy")
        reproj = cv2.perspectiveTransform(GRID[None], h)[0]
        error = float(np.linalg.norm(reproj-xy, axis=1).max())
        obs.need(error < .75, "left_grid_warp")
        h = h/h[2, 2]
        centres = []
        for points2d in left:
            other, _ = cv2.findHomography(GRID, points2d, 0)
            obs.need(other is not None and np.isfinite(other).all(), "unstable_centre")
            centres.append(other[:2, 2]/other[2, 2])
        drift = float(np.linalg.norm(centres-h[:2, 2], axis=1).max())
        return h, drift, drift+error

    optical_h, drift, optical_margin = project(optical[0])
    grid_h, _, grid_margin = project(q4[0])
    ray = np.linalg.solve(cam["P1"][:, :3], optical_h[:, 2])
    # A physical cross-check only. This pose's metric scale is NOT the
    # external reference and must not enter the frame/point selection.
    _, xyz, _, fit = range_audit._left_only(
        card.object().astype(float), median[0], cam, fb, fb/303000.)
    obs.need(not fit["uncertain"], "left_pose_uncertain")
    normal = np.cross(xyz[8]-xyz[0], xyz[45]-xyz[0])
    tilt = degrees(acos(min(1., abs(normal[2])/np.linalg.norm(normal))))
    report = dict(tilt_deg=tilt, left_pnp_apparent_z_mm=float(xyz[:, 2].mean()),
                  centre_repeat_mrad=float(1000.*drift/cam["P1"][0, 0]),
                  left_rms_px=fit["rms_px"], temporal_p95_px=float(np.percentile(motion, 95)),
                  vertical_p95_px=float(np.percentile(vertical, 95)))
    return ray, report, (optical, optical_h, optical_margin), (q4, grid_h, grid_margin)


def _plane(points, disparity, support, sector, *, step, margin):
    """Fit d(u,v) on a plane. Report actual support; no missing-frame imputation."""
    per_region = np.vstack([support[:, sector == k].mean(1) for k in range(9)])
    result = dict(coverage=float(support.mean()), samples=int(support.sum()),
                  minimum_frame_region=float(per_region.min()),
                  frame_coverage=support.mean(1).tolist())
    if per_region.min() < .50:
        return dict(result, status="insufficient_spatial_or_temporal_support")
    ds, slopes, residuals, local = [], [], [], []
    for xy, d, take in zip(points, disparity, support, strict=True):
        valid = xy[take]
        a = np.c_[np.ones(len(valid)), valid]
        b = d[take]
        weights = 1.
        for _ in range(4):
            beta, _, rank, _ = np.linalg.lstsq(a*weights, b*np.ravel(weights), rcond=None)
            obs.need(rank == 3, "plane_rank")
            err = b-a@beta
            # Quarter-pixel Huber breakpoint; no candidate sees a ruler label.
            weights = np.sqrt(.25/np.maximum(.25, abs(err)))[:, None]
        ds.append(beta[0])
        slopes.append(beta[1:])
        residuals.extend(abs(err))
        local.extend(beta[0]+np.median(err[sector[take] == k]) for k in range(9))
    d0 = float(np.median(ds))
    p95 = float(np.percentile(residuals, 95))
    # A deterministic sensitivity to each region, frame and one quantization
    # step, not a confidence interval. Shared bias need not create any spread.
    projected = float(np.linalg.norm(slopes, axis=1).max()*margin)
    observed = float(max(abs(np.asarray(local)-d0))) + step/2. + projected
    result.update(centre_d_px=d0, allowance_px=observed, frame_d_px=np.asarray(ds).tolist(),
                  slope_xy=np.median(slopes, axis=0).tolist(), centre_sensitivity_px=projected,
                  plane_residual_p95_px=p95,
                  status="available" if p95 <= .5 else "inconsistent_plane")
    return result


def _corner_channel(pair, h, margin):
    left, right = pair
    xy = left-h[:2, 2]
    d = left[..., 0]-right[..., 0]
    return _plane(xy, d, np.ones_like(d, dtype=bool), SECTORS, step=0., margin=margin)


def _sample_board(h):
    # Interior of the 9x6 inner corners; leave half a square at all sides.
    # Uniform in physical board cells, then deduplicate integer sensor sites.
    y, x = np.mgrid[:42, :72]
    a, b = ((x+.5)/72.-.5)*7., ((y+.5)/42.-.5)*4.
    points = np.column_stack((a.ravel(), b.ravel()))
    pixel = np.rint(cv2.perspectiveTransform(points[None], h)[0]).astype(int)
    uv, keep = np.unique(pixel, axis=0, return_index=True)
    sectors = (x//24 + 3*(y//14)).ravel()[keep]
    obs.need(np.bincount(sectors, minlength=9).min() >= 24 and
             np.all((uv >= 0) & (uv < obs.SIZE)), "insufficient_aperture")
    return uv, sectors


def _native_channels(h, margin, q6, confidence, maps):
    names = CHANNELS[2:]
    if q6 is None and confidence is None:
        return {key: dict(status="native_unavailable") for key in names}
    shape = (8, obs.H, obs.W)
    obs.need(type(q6) is np.ndarray and q6.dtype == np.uint16 and q6.shape == shape
             and type(confidence) is np.ndarray and confidence.dtype == np.uint8
             and confidence.shape == shape, "native_q6_and_confidence_required")
    uv, sector = _sample_board(h)
    u, v = uv.T
    q, flags = q6[:, v, u], confidence[:, v, u]
    obs.need(np.all((q < 6144) | (q == 65535)), "illegal_native_code")
    coded = (q > 0) & (q < 6144)
    trusted = wire.reliable(q, flags)
    refined = trusted & ((flags & 128) != 0)

    def aperture(eye, width):
        xy = maps[:, :, eye]
        valid = ((xy[..., 0] >= 0) & (xy[..., 0] < (obs.W-1)*16) &
                 (xy[..., 1] >= 0) & (xy[..., 1] < (obs.H-1)*16))
        return cv2.erode(valid.astype("u1"), np.ones((11, width), dtype="u1"),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)

    # Coverage always uses the full, unfiltered sample count as denominator.
    xr = u - ((q.astype(int)+32) >> 6)
    ok = (aperture(0, 11)[v, u] & (xr >= 0) & (xr < obs.W)
          & aperture(1, 13)[v, np.clip(xr, 0, obs.W-1)])
    display = {}
    for key, mask in zip(names, (coded, trusted, refined), strict=True):
        result = _plane(np.broadcast_to(uv-h[:2, 2], (8, len(uv), 2)),
                        q/64., mask & ok, sector, step=1./64., margin=margin)
        result.update(raw_fraction=float(mask.mean()), samples_per_frame=len(uv))
        display[key] = result
    return display


def diagnose(card, raw_corners, calibration, grid, tape, *, q6=None, confidence=None):
    """Array-only, unregistered diagnostics. Inputs contain no box labels.

    raw_corners: 8 x 2 x 54 x 2 RAW sensor coordinates (marker and eye order
    must be verified on extraction). Optional native full frames: uint16 Q6,
    uint8 unmasked confidence, 8 x 720 x 1280 each. See native.py for binding.
    """
    obs.need(type(tape) is Tape, "explicit_survey_required")
    cam, optical_fb = range_audit._camera(calibration)
    fb = round(64.*optical_fb)/64.
    maps = warp.expand(grid)
    ray, geometry, ideal, actual = _geometry(card, np.asarray(raw_corners, dtype=float), cam, maps, fb)
    channels = dict(optical=_corner_channel(*ideal), grid=_corner_channel(*actual))
    channels.update(_native_channels(actual[1], actual[2], q6, confidence, maps))
    # Nothing above consumes the survey. Only compare AFTER fitting.
    reference = tape.reference(ray)
    if reference["status"] == "bounded" and geometry["centre_repeat_mrad"] > tape.ray_bound_mrad:
        reference["status"] = "ray_bound_inconsistent"
    for data in channels.values():
        if data["status"] == "available":
            data.update(compare(reference, fb, data["centre_d_px"], data["allowance_px"]))
    statuses = {channels[name]["status"] for name in ("optical", "grid", "trusted", "refined")}
    if reference["status"] != "bounded":
        overall = reference["status"]
    elif "outside_1pct" in statuses:
        overall = "outside_1pct"
    elif statuses == {"inside_observed_1pct"}:
        overall = "inside_observed_1pct"
    else:
        overall = "insufficient_or_inconclusive"
    return dict(schema="PG200-independent-plane-check-v1", source="unsealed_arrays",
                model_id=sha256(obs.json_bytes(calibration)+grid).hexdigest(),
                fb_mm_px=fb, reference=reference, geometry=geometry,
                channels=channels, status=overall, can_publish=False,
                verified_metric=False, is_box_accuracy_test=False)
