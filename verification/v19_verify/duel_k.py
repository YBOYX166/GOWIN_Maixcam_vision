"""K: sparse binocular plane factors for a *single* static eight-exposure box.

The seed contributes visible polygons, orientation and a finite trust region.
Inside those polygons correspondences are proposed independently by each eye
and matched over the entire positive epipolar disparity range. Neither the
initial optical flow nor the plane regressions read a disparity map. The
native Q6, support plane, silhouette and occlusion checks remain vetoes.

This is not a second dense depth source. Even a very accurate plane alignment
does not measure the extent of a hidden edge. The image lines must constrain
the three apparent spans, with perspective, in a single rigid solution.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import bundle, current, lines
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import slabs, solid_evidence, visibility
from geometry_v11.v19 import acquire, refine


def _lut(words):
    need(words.dtype == np.uint32 and words.shape == (480, 640, 2), "calibration_grid")
    result = []
    for channel in (0, 1):
        w = words[:, :, channel]
        i = w >> 8
        m = np.stack([i % 640 + (w & 15)*.0625, i // 640 + ((w >> 4) & 15)*.0625], axis=2)
        ok = (w != 0xffffffff) & np.all((m >= 2.) & (m < [637., 477.]), axis=2)
        m[~ok] = -1.
        result.append((np.float32(m), ok))
    return result


def _eyes(half, lut):
    """Undistort fractional means directly from raw sensors, before Q6."""
    out = []
    for name, (xy, ok) in zip(("raw_left", "raw_right"), lut, strict=True):
        raw = np.zeros(ok.shape, "f")
        for frame in half:
            raw += frame[name]
        raw *= 1./len(half)
        src = cv2.GaussianBlur(raw, (3, 3), .65)
        img = cv2.remap(src, xy, None, cv2.INTER_CUBIC)
        # LK sees local contrast, not absolute response or camera gain.
        band = img - cv2.GaussianBlur(img, (0, 0), 4.)
        power = cv2.GaussianBlur(band*band, (0, 0), 4.)
        norm = np.uint8(np.clip(np.rint(128.+44.*band/np.sqrt(9.+power)), 0., 255.))
        out.append((norm, img, ok))
    return out


def _features(eye, quad):
    norm, img, ok = eye
    mask = np.zeros(img.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad*32.).astype("i"), 1, shift=5)
    mask[~ok] = 0
    # Protect the actual square support in both cameras separately.
    mask = cv2.erode(mask, np.ones((17, 17), np.uint8), borderType=cv2.BORDER_CONSTANT,
                     borderValue=0)
    if np.count_nonzero(mask) < 96:
        return None
    hit = cv2.goodFeaturesToTrack(norm, 224, .009, 7., mask=mask, blockSize=5)
    if hit is None or len(hit) < 8:
        return None
    coords = hit[:, 0].copy()
    x, y = coords.astype(int).T
    dy, dx = np.mgrid[-5:6, -5:6].reshape(2, -1)
    v = img[y[:, None]+dy, x[:, None]+dx]
    v -= v.mean(axis=1, keepdims=True)
    contrast = np.linalg.norm(v, axis=1)
    select = contrast > 11.*2.
    if select.sum() < 8:
        return None
    return coords[select], v[select]/contrast[select, None]


def _nominate(f, g):
    # Reciprocal rank with a second-best ambiguity veto in both directions.
    a, left = f
    b, right = g
    d = a[:, None, 0]-b[None, :, 0]
    near = (d > 0.) & (d < 97.) & (abs(a[:, None, 1]-b[None, :, 1]) <= 2.)
    cost = np.where(near, np.maximum(0., 1.-left@right.T), np.inf)
    i = np.arange(len(a))
    j = cost.argmin(axis=1)
    margin = np.minimum(np.partition(cost, 1, axis=1)[:, 1],
                        np.partition(cost, 1, axis=0)[1, j])
    chosen = (cost.argmin(axis=0)[j] == i) & (cost[i, j] < .45) & (cost[i, j] < .75*margin)
    return a[i[chosen]], b[j[chosen]]


def _lk(a, b, x, y):
    """Forward then inverse, with each eye's own keypoint as a proposal."""
    def calc(first, second, points, guesses):
        q, ok, _ = cv2.calcOpticalFlowPyrLK(
            first, second, points.copy(), guesses.copy(), winSize=(11, 11), maxLevel=0,
            criteria=(3, 24, .003), flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
            minEigThreshold=5.e-5)
        valid = (ok.ravel() != 0) & np.isfinite(q).all(1)
        q[~valid] = guesses[~valid]
        return q, valid
    target, v = calc(a, b, x, y)
    source, w = calc(b, a, target, x)
    back = np.linalg.norm(source-x, axis=1)
    valid = v & w & (back < .35) & (np.linalg.norm(target-y, axis=1) < 2.4)
    return (x+source)*.5, target, valid


def _symmetric(eyes, quads):
    a, b = [_features(e, q) for e, q in zip(eyes, quads, strict=True)]
    if a is None or b is None:
        return None
    x, y = _nominate(a, b)
    if len(x) < 8:
        return None
    l, r = (e[0] for e in eyes)
    u, v, ok = _lk(l, r, x, y)
    t, s, good = _lk(r, l, y, x)
    # Average displacements are located at the mean of their own source
    # rays. This is exact for a rectified plane with affine disparity.
    left, right = (u+s)*.5, (v+t)*.5
    disagreement = np.linalg.norm((u-v)-(s-t), axis=1)
    valid = (ok & good & (disagreement < .45) &
             (abs(left[:, 1]-right[:, 1]) < 1.) &
             (left[:, 0] > right[:, 0]) & (left[:, 0]-right[:, 0] < 96.))
    if valid.sum() < 8:
        return None
    return left[valid].astype(float), right[valid].astype(float)


def _robust_plane(xy, d):
    """Fit a free affine disparity with LAD-like reweighting and no box prior."""
    center = np.median(xy, axis=0)
    scale = np.maximum(1., np.ptp(xy, axis=0))
    design = np.c_[np.ones(len(xy)), (xy-center)/scale]
    seed = np.linalg.lstsq(design, d, rcond=None)[0]
    for _ in range(10):
        residual = design@seed-d
        width = max(.05, 1.4826*np.median(abs(residual)))
        w = 1./(1.+(residual/(2.*width))**2)
        xw = design.T*w
        seed = np.linalg.solve(xw@design, xw@d)
    signed = design@seed-d
    sigma = max(.05, 1.4826*np.median(abs(signed)))
    grad = seed[1:]/scale
    return signed, sigma, grad


def _align(eyes, left, right, grad):
    """Remove local foreshortening before refining the independent matches.

    Midpoint coordinates avoid interpolating only one eye. d is affine in
    left x,y, so dd=(du*dx+dv*dy)/(1-du/2) on the midpoint lattice.
    The flow is *per feature*, with its own forward and reverse challenge.
    """
    du, dv = grad
    need(abs(du) < .6 and abs(dv) < .6, "grazing_feature_plane")
    dy, dx = np.mgrid[-4:5, -4:5].reshape(2, -1)
    shear = (du*dx+dv*dy)/(1.-.5*du)
    # Pull both sensor support regions into the same local frame.
    patches = []
    for e, point, sign in zip(eyes, (left, right), (1., -1.), strict=True):
        img = e[1]
        data = cv2.merge([img, cv2.Sobel(img, -1, 1, 0, scale=.125),
                          cv2.Sobel(img, -1, 0, 1, scale=.125)])
        xx = point[:, 0, None]+dx+sign*.5*shear
        yy = point[:, 1, None]+dy
        patches.append((data, xx, yy, sign))
    offset = np.zeros((len(left), 2))
    for _ in range(4):
        z = []
        for data, xx, yy, sign in patches:
            x = np.float32(xx+sign*.5*offset[:, 0, None])
            y = np.float32(yy+sign*.5*offset[:, 1, None])
            samp = cv2.remap(data, x, y, cv2.INTER_LINEAR).astype(float)
            v = samp[:, :, 0]
            v -= v.mean(axis=1, keepdims=True)
            sd = np.maximum(1., np.sqrt(np.mean(v*v, axis=1)))
            v /= sd[:, None]
            jac = samp[:, :, 1:]/sd[:, None, None]
            jac -= jac.mean(axis=1, keepdims=True)
            jac -= v[:, :, None]*np.mean(v[:, :, None]*jac, axis=1, keepdims=True)
            z.append((v, jac, sd))
        e = z[0][0]-z[1][0]
        g = .5*(z[0][1]+z[1][1])
        jtw = np.swapaxes(g/np.hypot(1., e[:, :, None]/.3), 1, 2)
        cov = jtw@g
        step = -np.linalg.solve(cov+.001*np.eye(2), jtw@e[:, :, None])[:, :, 0]
        offset += np.clip(step, -.3, .3)
    valid = ((np.linalg.norm(offset, axis=1) < .65) &
             (np.linalg.eigvalsh(cov)[:, 0] > 1.) &
             (np.mean(e*e, axis=1) < .3) & (np.minimum(z[0][2], z[1][2]) > 2.))
    return left[valid]+offset[valid]*.5, right[valid]-offset[valid]*.5


@dataclass
class _Plane:
    x: np.ndarray
    code: np.ndarray
    sigma: float
    slope: np.ndarray
    mask_area: float


def _face(eyes, quad, cam):
    pair = _symmetric(eyes, quad)
    if pair is None:
        return None
    left, right = pair
    for k in range(2):
        if len(left) < 8:
            return None
        disp = left[:, 0]-right[:, 0]-cam["d_cx"]
        residual, sigma, grad = _robust_plane(left, disp)
        if sigma > .35 or np.max(abs(grad)) > .45:
            return None
        eta = left[:, 1]-right[:, 1]
        valid = ((abs(residual) <= min(.40, 2.8*sigma)) &
                 (abs(eta-np.median(eta)) <= .35) & (disp > .2))
        if valid.sum() < max(8, .65*len(left)):
            return None
        left, right = left[valid], right[valid]
        if k == 0:
            left, right = _align(eyes, left, right, grad)
    xy = left-left.mean(axis=0)
    axis = np.linalg.svd(xy, compute_uv=False)/np.sqrt(len(xy))
    hull = cv2.contourArea(cv2.convexHull(np.float32(left)))
    area = hull/cv2.contourArea(np.float32(quad[0]))
    # A line of text is not an orientation observation across a face.
    if axis.min() < 4. or area < .075:
        return None
    return _Plane(left, left[:, 0]-right[:, 0]-cam["d_cx"], sigma, grad, area)


def _planes(eyes, pose, index):
    seen = lines.facing(pose.points(), pose.cam)
    uv = lines.projection(pose.points(), pose.cam)
    result = {}
    for axis, bit in enumerate(lines.BITS):
        if not seen[:, axis].any():
            continue
        a, b = lines.BITS[lines.BITS != bit]
        quad = uv[:, index[axis]+np.array([0, a, a+b, b])]
        try:
            plane = _face(eyes, quad, pose.cam)
        except measure.NUMERIC:
            continue
        if plane is not None:
            result[axis] = plane
    return result


def _rows(pair, cam, index):
    common = sorted(set(pair[0]) & set(pair[1]))
    need(common, "no_common_feature_plane")
    observations = [[], []]
    for axis in common:
        folds = [part[axis] for part in pair]
        # A hidden extrapolation does not earn votes. Compare each fit
        # at the other's actual two-dimensional footprint.
        agree = True
        for a, b in (folds, folds[::-1]):
            mean = np.median(a.code-a.x@a.slope)
            drift = b.x@a.slope+mean-b.code
            agree &= np.median(abs(drift)) < np.hypot(.10, 2.*b.sigma)
        if not agree:
            continue
        for i, p in enumerate(folds):
            n = len(p.x)
            sigma = np.hypot(p.sigma, .04*np.sqrt(n))
            rays = np.column_stack(((p.x[:, 0]-cam["cx"])/cam["fx"],
                                    (p.x[:, 1]-cam["cy"])/cam["fy"],
                                    np.ones(n), np.full(n, axis), p.code, np.full(n, 1./sigma)))
            observations[i].append(rays)
    need(observations[0], "unstable_feature_planes")
    def data(rows):
        all_rows = np.vstack(rows)
        hits = np.bincount(all_rows[:, 3].astype(int), minlength=3)
        return bundle.Interior(index, all_rows[:, :4], all_rows[:, 4],
                               all_rows[:, 5], tuple(map(int, hits)))
    return [data(rows) for rows in observations]


def _solve_pose(seed, data, strokes):
    """Solve the perspective line and independent stereo factors.

    Eliminate the three angular spans conditionally. Poor directional support
    cannot give one isolated face control over the unseen back of the box.
    Internal data are completely feature-derived, including the scale column.
    """
    # Center px, disparity px, angle rad, apparent span px. Protect the
    # previous shape with a *relative* span cap for thin projected faces.
    width = np.minimum(4., seed.side/seed.displacement()*.04)
    prior = np.diag(np.r_[2., 2., .22, .018, .025, .018, width]**-2)
    state = np.zeros(9)
    eye = np.eye(9)
    pose = seed
    ref = lines.projection(seed.points(), seed.cam)
    for _ in range(6):
        points, g, dn = pose.differential()
        uv, du = pg.optical(pose.cam, points, g)
        _, h, b = strokes.normal(uv, du, eye)
        r, j = pg.native(pose, data, points, g, dn)
        jw = j.T*(data.inverse_sigma**2/np.hypot(1., r/.15))
        h += prior + jw@j
        b += prior@state + jw@r
        # Avoid changing a hidden angular span to improve a printed pattern.
        dz = du.reshape(-1, 9)
        h += dz.T@dz/4.
        b += dz.T@(uv-ref).ravel()/4.
        free = h[6:, 6:]
        coupled = h[:6, 6:]
        project = np.linalg.solve(free, coupled.T).T
        pose_step = np.linalg.solve(h[:6, :6]-project@coupled.T, project@b[6:]-b[:6])
        angular = np.linalg.solve(free, -(b[6:]+coupled.T@pose_step))
        dx = np.r_[pose_step, angular]
        pose = pose.step(dx)
        state += dx
        if dx@prior@dx < 1.e-7:
            break
    return state


def _loss(p, data):
    err = data.error(p.points(), p.cam)
    return float(np.sum(data.inverse_sigma**2*(np.hypot(1., err/.15)-1.)))


def _propose(frames, cam, maps, initial, baseline, info):
    need(initial is not None and baseline is not None, "no_metric_anchor")
    need(len(frames) == 8 and initial.evidence is baseline.evidence and
         initial.chart is baseline.chart and initial.chart.cam == cam and
         initial.trace.get("floor_observed", False), "anchor_mismatch")
    seed = pg.Pose.read(baseline.proposal["corners"], cam)
    pts = seed.points()
    seen = lines.facing(pts, cam)
    index = np.where(seen[1], lines.BITS, 0)
    lut = _lut(maps)
    planes = [_planes(_eyes(part, lut), seed, index) for part in (frames[:4], frames[4:])]
    info["visible"] = int(seen.sum())
    info["found"] = [{str(k): len(v.x) for k, v in fold.items()} for fold in planes]
    evidence = _rows(planes, cam, index)
    info["matched"] = [list(data.counts) for data in evidence]
    ev = initial.evidence
    # No Q6 or depth-labelled cue enters the optical pose update.
    strokes = refine._Edges([refine._ridges(ev.eyes, pts, cam)])
    estimates = [_solve_pose(seed, data, strokes) for data in evidence]
    test = [seed.step(x) for x in estimates]
    uv = [lines.projection(p.points(), cam) for p in test]
    info["split_px"] = float(np.max(np.linalg.norm(uv[0]-uv[1], axis=-1)))
    need(info["split_px"] < .7, "split_disagreement")
    info["gains"] = [float(_loss(seed, held)-_loss(other, held))
                     for held, other in zip(evidence, test[::-1], strict=True)]
    need(min(info["gains"]) > 0., "no_cross_gain")
    pose = seed.step(np.mean(estimates, axis=0))
    need(np.array_equal(seen, lines.facing(pose.points(), cam)), "visibility_changed")
    need(all(_loss(pose, e) < _loss(seed, e) for e in evidence), "unstable_gain")
    # All production visibility, native depth, and half-burst checks remain.
    chart = initial.chart
    guard = slabs.preparation(chart, ev.eyes, *ev.observed, initial.proposal, photometry=False)
    before = float(np.median(abs(guard.data.error(guard.seed.points(), cam))))
    old = [refine._cost(guard, p) for p in (guard.seed, seed)]
    info["old_cost"] = [*old, refine._cost(guard, pose)]
    result, audit = refine._admit(guard, pose, baseline.proposal, dict(before=before, objective=old))
    info["move_px"] = audit["contour_shift_px"]
    if baseline.zones is not None:
        baseline.zones.disjoint(result)
    engine = current.Refit(chart, ev.eyes, *ev.observed, result)
    visibility.check(frames, cam, result)
    solid_evidence.check(result, cam, ev.eyes, ev.observed, refit=engine)
    acquire.half_check({}, ev, engine, review=True)
    return measure.geometry(result["dims"], result["corners"], cam, result["xyz"])


def solve(frames, cam, maps, initial, baseline):
    info = {}
    try:
        return _propose(frames, cam, maps, initial, baseline, info), info
    except measure.NUMERIC as exc:
        return {"reason": str(exc)[:88] or "unstable_feature_geometry"}, info
