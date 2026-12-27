"""Eight-exposure *direct* stereo adjustment of one measured cuboid.

An interior pixel on a face follows an affine disparity field determined by the
same nine physical parameters as the silhouette. Compare original luminance at
that warp, not another disparity map. There are no per-tile depth variables.
Variable projection eliminates gain and black level at each texture island.
One shared residual y registration is the only extra variable. Raw sensor
footprints are derived from the calibrated address grid, never synthetic depth.

This is a development candidate, not an online precision certification.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import bundle, current, lines
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import visibility, solid_evidence
from geometry_v11.v19 import acquire, refine


# 7x7 local illumination regions; all 49 rays use the face homography.
_DY, _DX = np.mgrid[-3:4, -3:4].reshape(2, -1)
_PRIOR = np.array([2., 2., .25, .033, .035, .033, 5., 5., 5., .28])


def _raw_lut(words):
    index = words >> 8
    return np.stack([index % 640 + (words & 15)*.0625,
                     index // 640 + ((words >> 4) & 15)*.0625], -1).astype("f")


def _interiors(pose):
    """Choose the same *physical* face in both images, away from mixed pixels."""
    pts, cam = pose.points(), pose.cam
    seen = lines.facing(pts, cam)
    indices = np.where(seen[1], lines.BITS, 0)
    uv = lines.projection(pts, cam)
    fb = cam["baseline_mm"] * cam["fx"]
    out = []
    for k, bit in enumerate(lines.BITS):
        if not seen[:, k].any():
            continue
        a, b = lines.BITS[lines.BITS != bit]
        idx = indices[k]
        quad = uv[:, idx + np.array([0, a, a+b, b])]
        if not np.all((quad >= 0.) & (quad < [640., 480.])):
            continue
        lhs = quad[0]
        area = cv2.contourArea(lhs.astype("f"))
        # At most roughly 220 cells per face, in the spatial coordinate frame.
        step = max(9, int(np.sqrt(area/220.)))
        ll, hi = lhs.min(0), lhs.max(0)
        x, y = np.meshgrid(*(np.arange(x1+6., x2-5., step).round().astype(int)
                             for x1, x2 in zip(ll, hi, strict=True)))
        x, y = x.ravel(), y.ravel()
        if len(x) < 4:
            continue
        n = pose.axes[k]
        rho = pts[idx] @ n
        if abs(rho) < 1.:
            continue
        coeff = fb*n / rho
        du, dv = coeff[0]/cam["fx"], coeff[1]/cam["fy"]
        d = ((x-cam["cx"])*du + (y-cam["cy"])*dv + coeff[2] + cam["d_cx"])
        good = (d > 1.) & (d < 95.) & (x-d > 9.) & (x-d < 630.)
        good &= (y > 8) & (y < 471)
        for side, polygon in enumerate(quad):
            seg = np.roll(polygon, -1, axis=0)-polygon
            normal = seg[:, [1, 0]]*[-1., 1.]/np.maximum(1.e-6, np.linalg.norm(seg, axis=1)[:, None])
            # Allow for skew of the support window in the other camera.
            vx = normal[:, 0]*(1.-side*du)
            vy = normal[:, 1]-side*dv*normal[:, 0]
            pad = 3.*(abs(vx)+abs(vy))+2.3
            xy = np.c_[x-side*d, y]
            dist = (xy @ normal.T) - np.sum(polygon*normal, axis=1)
            good &= (dist > pad).all(axis=1) | (dist < -pad).all(axis=1)
        if good.sum() >= 4:
            out.append(np.c_[x[good], y[good], np.full(good.sum(), k), d[good],
                             np.full(good.sum(), du), np.full(good.sum(), dv)])
    need(out, "no_face_interior")
    return np.vstack(out), indices


def _map_patches(pose, words):
    """Map raw left and right samples, differentiating the sensor calibration.

    The right map is linearized at each predicted ray. Its two central
    derivatives use a four-pixel baseline to reduce 1/16 address phase noise.
    The depth and y update have a bounded trust region below.
    """
    need(words.shape == (480, 640, 2) and words.dtype == np.uint32, "bad_calibration")
    rows, idx = _interiors(pose)
    x, y, k, d, du, dv = rows.T
    u = x.astype(int)[:, None]+_DX
    v = y.astype(int)[:, None]+_DY
    gap = d[:, None]+du[:, None]*_DX+dv[:, None]*_DY
    u2 = u-gap
    i = np.floor(u2).astype(int)
    good = ((i >= 3) & (i < 636)).all(1)
    i = i.clip(3, 635)
    valid = words[v, u, 0] != 0xffffffff
    words2 = words[:, :, 1]
    for di, dj in [(-2, 0), (0, 0), (1, 0), (2, 0), (0, -2), (0, 2)]:
        valid &= words2[v+dj, i+di] != 0xffffffff
    good &= valid.all(1)
    u, v, i = u[good], v[good], i[good]
    m = _raw_lut(words[v, u, 0])
    def lut(dx=0, dy=0):
        return _raw_lut(words2[v+dy, i+dx])
    frac = (u2[good]-i).astype("f")
    m2 = lut()*(1.-frac[..., None])+lut(dx=1)*frac[..., None]
    gx = (lut(dx=2)-lut(dx=-2))*.25
    gy = (lut(dy=2)-lut(dy=-2))*.25
    det = gx[..., 0]*gy[..., 1]-gx[..., 1]*gy[..., 0]
    supported = ((det > .2) & (det < 5.) & ((gx**2+gy**2).sum(2) < 4.*det))
    supported &= ((m > 3.) & (m < [636., 476.])).all(2)
    supported &= ((m2 > 6.) & (m2 < [633., 473.])).all(2)
    active = supported.all(1)
    need(active.sum() >= 8, "few_calibrated_cells")
    return rows[good][active], idx, m[active], m2[active], gx[active], gy[active]


def _sample_luma(frames, field):
    # Fractional mean of the RAW exposures. No brightness gain, remapping or
    # nonlinear denoising applied before comparing the two independent halves.
    mean = np.zeros((480, 640), "f")
    for f in frames:
        mean += f[field]
    mean *= 1./len(frames)
    return cv2.GaussianBlur(mean, (5, 5), .78)


def _read(image, coords):
    return cv2.remap(image, coords.astype("f", copy=False), None, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE).astype(float)


def _normalize(a):
    a = a-a.mean(axis=1, keepdims=True)
    sd = np.sqrt(np.mean(a*a, axis=1))
    return a/np.maximum(.05, sd[:, None]), sd


@dataclass
class _Photo:
    left: np.ndarray
    right: np.ndarray
    ray: bundle.Interior
    xy: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    weight: np.ndarray
    axis: np.ndarray

    @classmethod
    def build(cls, patches, cam, frames):
        rows, index, lxy, rxy, gx, gy = patches
        left = _sample_luma(frames, "raw_left")
        right = _sample_luma(frames, "raw_right")
        rl = cv2.merge([right, cv2.Sobel(right, -1, 1, 0, scale=.125),
                       cv2.Sobel(right, -1, 0, 1, scale=.125)])
        target, contrast = _normalize(_read(left, lxy))
        other, second = _normalize(_read(right, rxy))
        corr = np.mean(target*other, axis=1)
        span = np.minimum(contrast, second)
        texture = span / np.hypot(span, 4.)
        active = (corr > .4) & (span > .9)
        # A constant printed ramp has high correlation but nearly no location
        # information. The gain/offset elimination suppresses its Jacobian.
        weight = (texture*np.clip(corr, 0., 1.))**2
        need(active.sum() >= 8, "few_textured_cells")
        x, y, k, d, du, dv = rows[active].T
        # Affine disparity and Jacobian at the centre plus exact x/y slopes.
        rx = np.column_stack(((x-cam["cx"])/cam["fx"], (y-cam["cy"])/cam["fy"],
                              np.ones(len(x)), k))
        rays = np.vstack((rx, rx+[1./cam["fx"], 0., 0., 0.], rx+[0., 1./cam["fy"], 0., 0.]))
        seed = np.r_[d, d+du, d+dv]-cam["d_cx"]
        count = np.bincount(k.astype(int), minlength=3)
        data = bundle.Interior(index, rays, seed, np.ones(len(rays)), tuple(map(int, count)))
        return cls(target[active], rl, data, rxy[active], gx[active], gy[active],
                   weight[active], k.astype(int))

    def _rows(self, pose, points, g, dn, dy):
        delta, deriv = pg.native(pose, self.ray, points, g, dn)
        d, dx, dv = np.split(delta, 3)
        da, db, dc = np.split(deriv, 3)
        increment = d[:, None]+(dx-d)[:, None]*_DX+(dv-d)[:, None]*_DY
        need(np.max(abs(increment)) < 1.8 and abs(dy) < .8, "map_trust")
        # Increase in disparity moves right samples LEFT in image coordinates.
        right = self.xy-self.gx*increment.astype("f")[..., None]+self.gy*dy
        values = _read(self.right, right)
        y, sd = _normalize(values[:, :, 0])
        e = y-self.left
        gx = -np.sum(values[:, :, 1:]*self.gx, axis=2)
        gy = np.sum(values[:, :, 1:]*self.gy, axis=2)
        local = np.stack((gx, gx*_DX, gx*_DY, gy), axis=-1)
        # Remove the two nuisance columns of each variable photometric response.
        local -= local.mean(axis=1, keepdims=True)
        local -= (local*y[..., None]).mean(axis=1, keepdims=True)*y[..., None]
        local /= np.maximum(1., sd[:, None, None])
        step = np.zeros((len(d), 4, 10))
        step[:, :3, :9] = np.stack((da, db-da, dc-da), axis=1)
        step[:, 3, 9] = 1.
        return e, local @ step

    def normal(self, pose, points, g, dn, dy):
        e, j = self._rows(pose, points, g, dn, dy)
        loss = np.sqrt(1.+(e/.38)**2)
        # Correlated pixels share interpolation and optical response. Saturate
        # information in each face independently, not at a global pixel count.
        mass = (self.weight/np.maximum(1., (e*e).mean(axis=1)/.15))
        raw = mass[:, None]/(.45**2*loss)
        curv = (raw*j[:, :, 2]**2).sum(axis=1)
        groups = np.bincount(self.axis, weights=curv, minlength=3)
        weight = raw/(1.+groups[self.axis, None]*(.03**2))
        h = j.reshape(-1, 10).T*(weight.ravel())
        return h @ j.reshape(-1, 10), h @ e.ravel(), float(np.average(
            np.mean(loss-1., axis=1), weights=self.weight))


def _geometric(pose, args, data, edge, chart, reference):
    """All residuals constrain the same translation, scale, rotation and spans."""
    p, g, dn = args
    uv, du = pg.optical(pose.cam, p, g)
    _, h, rhs = edge.normal(uv, du, np.eye(9))
    nq, dq = pg.native(pose, data, p, g, dn)
    a = data.ray[:, 3].astype(int)
    raw = data.inverse_sigma**2
    weight = raw/(1.+np.bincount(a, weights=raw)[a]*.04**2)
    ground, dg = pg.ground(chart, pose, p, g, dn, direction=.013,
                           uncertainty=np.hypot(2.5, .005*pose.center[2]))
    rows = [(nq, dq, weight, .18), (ground, dg, np.ones(4), 1.8),
            ((uv-reference).ravel(), du.reshape(-1, 9), np.full(uv.size, .25), 2.)]
    for err, jac, w, scale in rows:
        m = jac.T*(w/np.hypot(1., err/scale))
        h += m @ jac
        rhs += m @ err
    return h, rhs


def _fit(seed, photo, edges, chart, data):
    pose = seed
    reference = lines.projection(seed.points(), seed.cam)
    prior = np.diag(_PRIOR**-2)
    change = np.zeros(len(_PRIOR))
    for _ in range(5):
        args = pose.differential()
        hp, rp, _ = photo.normal(pose, *args, change[9])
        h, rhs = _geometric(pose, args, data, edges, chart, reference)
        hp[:9, :9] += h
        rp[:9] += rhs
        delta = np.linalg.solve(hp+prior, -rp-prior@change)
        if np.linalg.norm(delta/_PRIOR) < 2.e-4:
            break
        # Trust region in observable coordinates, not in object dimensions.
        for _ in range(5):
            trial = pose.step(delta[:9])
            uv = lines.projection(trial.points(), seed.cam)
            if (np.linalg.norm(uv-reference, axis=2).max() <= 3. and
                    np.max(abs(np.log(trial.side/seed.side))) < .10 and
                    abs(change[9]+delta[9]) < .65):
                break
            delta *= .5
        else:
            break
        pose = trial
        change += delta
    return pose, change


def _loss(photo, pose, vertical):
    args = pose.differential()
    # Compare at a common physical y alignment; a y-only improvement must
    # not be reported as a 3-D improvement.
    return photo.normal(pose, *args, vertical)[2]


def _solve(frames, cam, maps, initial, baseline, info):
    need(initial is not None and baseline is not None, "no_metric_anchor")
    need(len(frames) == 8 and initial.evidence is baseline.evidence and
         initial.chart is baseline.chart and initial.chart.cam == cam, "anchor_mismatch")
    ev = initial.evidence
    need(initial.trace.get("floor_observed", False), "no_measured_support")
    seed = pg.Pose.read(baseline.proposal["corners"], cam)
    pts = seed.points()
    patches = _map_patches(seed, maps)
    info["cells"] = len(patches[0])
    # Separate nuisance elimination, optical rows and Q6 support across time.
    parts = [_Photo.build(patches, cam, f) for f in (frames[:4], frames[4:])]
    info["texture"] = [tuple(p.ray.counts) for p in parts]
    q = [bundle.quantized_observations(cam, pts, ev.med[i], ev.pairs[i]) for i in (1, 2)]
    need(all(np.count_nonzero(d.counts) >= 2 for d in q), "no_paired_depth")
    edges = refine._Edges([refine._ridges(ev.eyes, pts, cam)])
    values = [_fit(seed, part, edges, initial.chart, native) for part, native in zip(parts, q, strict=True)]
    uv = [lines.projection(candidate.points(), cam) for candidate, _ in values]
    info["fold_px"] = float(np.linalg.norm(uv[0]-uv[1], axis=2).max())
    need(info["fold_px"] < .7, "inconsistent_halves")
    change = np.mean([x for _, x in values], axis=0)
    pose = seed.step(change[:9])
    points = pose.points()
    info["dy"] = change[9]
    info["dd"] = change[2]
    info["side_change"] = (pose.side-seed.side).tolist()
    info["before"] = [_loss(photo, seed, change[9]) for photo in parts]
    info["after"] = [_loss(photo, pose, change[9]) for photo in parts]
    need(all(y < x for x, y in zip(info["before"], info["after"], strict=True)),
         "no_double_photo_gain")
    need(np.linalg.norm(pose.axes[0]-initial.chart.n) < np.deg2rad(3.), "tilt_conflict")
    need(np.array_equal(lines.facing(pts, cam), lines.facing(points, cam)), "changed_visibility")
    info["native_before"] = [float(np.median(abs(t.error(pts, cam)))) for t in q]
    info["native_after"] = [float(np.median(abs(t.error(points, cam)))) for t in q]
    need(all(y < min(x+.045, .28) for x, y in zip(info["native_before"],
                                                info["native_after"], strict=True)),
         "native_conflict")
    need(np.all(np.isfinite(points)), "numeric_solution")
    result = measure.geometry(pose.side[[1, 2, 0]], points, cam, pose.center)
    proposed = dict(result, method=baseline.proposal["method"])
    if baseline.zones is not None:
        baseline.zones.disjoint(proposed)
    # Never weaken the production stereo/occlusion checks for a nicer fit.
    engine = current.Refit(initial.chart, ev.eyes, *ev.observed, proposed)
    visibility.check(frames, cam, proposed)
    solid_evidence.check(proposed, cam, ev.eyes, ev.observed, refit=engine)
    acquire.half_check({}, ev, engine, review=True)
    return result


def solve(frames, cam, maps, initial, baseline):
    info = {}
    try:
        return _solve(frames, cam, maps, initial, baseline, info), info
    except measure.NUMERIC as exc:
        return {"reason": str(exc)[:88] or "fit_failure"}, info
