"""Label-free reconstruction checks on immutable development exposures."""
import cv2
import numpy as np

from geometry_v11.panels import need

K = np.ones((11, 11), dtype=np.uint8)


def ray(cam, uv, eye=0):
    c = np.array([cam['cx']-eye*cam['d_cx'], cam['cy']])
    return np.column_stack([(uv-c)/[cam["fx"], cam["fy"]], np.ones(len(uv))])


def field(frames, cam):
    """Each retained value is a recorded FPGA code, not an average or a fill."""
    q = np.stack([f["disp_q"] for f in frames])
    conf = np.stack([f["conf"] for f in frames])
    mask = (q > 0) & (q < 6144) & ((conf & 0x12) == 2)
    y, x = np.nonzero((mask[:4].sum(0) >= 2) & (mask[4:].sum(0) >= 2))
    keep = mask[:, y, x]
    rank = (keep.sum(0)-1)//2
    values = np.sort(np.where(keep, q[:, y, x], 65535), axis=0)[rank, np.arange(len(x))]/64.
    lo, hi = np.floor(x-values).astype(int), np.ceil(x-values).astype(int)
    usable = (lo >= 0) & (hi < 640) & (values > cam["d_cx"])
    return x[usable], y[usable], lo[usable], hi[usable], values[usable]-cam["d_cx"]


def masks(model, ids=None):
    out = []
    for eyed in ("left", "right"):
        layer = np.zeros((480, 640), "u1")
        if "dims" in model:
            uv = np.asarray(model[eyed])
            if ids is not None:
                uv = uv[ids]
            hull = cv2.convexHull(np.rint(uv*32.).astype("i"))
            cv2.fillConvexPoly(layer, hull, 1, shift=5)
        # Avoid contamination by the matching footprint. No interpolation.
        keep = cv2.dilate(layer, K, iterations=2) == 0 if ids is None else \
               cv2.erode(layer, K, borderValue=0) == 1
        out.append(keep)
    return out


def sparse(scene, cam, layers):
    x, y, lo, hi, q = scene
    ok = layers[0][y,x] & layers[1][y,lo] & layers[1][y,hi]
    x, y, q = x[ok], y[ok], q[ok]
    index = x//11+640*(y//11)
    order = np.lexsort((q, index))
    _, start, count = np.unique(index[order], return_index=True, return_counts=True)
    ids = order[start+count//2][count >= 3]
    return ray(cam, np.column_stack([x[ids], y[ids]])), q[ids]


def solve(rays, disparity, cam):
    """Independent RANSAC on inverse-depth returns. No initial floor normal."""
    need(len(rays) >= 12, "no_floor_samples")
    rng = np.random.default_rng(240121)
    ix = rng.integers(len(rays), size=(192, 3))
    good = abs(np.linalg.det(rays[ix])) > 1.e-4
    ix = ix[good]
    coeff = np.linalg.solve(rays[ix], disparity[ix, None])[..., 0]
    # A camera looking forward and down has a floor dominating Y disparity.
    coeff = coeff[(coeff[:, 1] > np.max(abs(coeff[:, [0,2]]), 1)) & (coeff[:, 2] > 0.)]
    need(len(coeff) > 0, "no_support_direction")
    error = coeff@rays.T-disparity
    gain = np.maximum(0., 1.-(error/.5)**2).sum(1)
    a = coeff[np.argmax(gain)]
    for _ in range(8):
        r = rays@a-disparity
        weight = np.maximum(0., 1.-(r/.5)**2)
        need(np.count_nonzero(weight) >= 12, "no_consensus")
        a, _, rank, _ = np.linalg.lstsq(weight[:, None]*rays, weight*disparity, rcond=None)
        need(rank == 3, "plane_rank")
    n = -a/np.linalg.norm(a)
    h = cam["fx"]*cam["baseline_mm"]/np.linalg.norm(a)
    residual = abs(rays@a-disparity)
    accepted = residual < .5
    need(np.ptp(rays[accepted, 0]) > .1 and np.ptp(rays[accepted, 1]) > .1, "limited_field")
    return n, float(h), dict(tiles=int(len(disparity)), supported=int(accepted.sum()),
                             residual_px=float(np.median(residual[accepted])))


def report(n, h, cam):
    return dict(normal=n, h_left_mm=float(h), h_rig_mm=float(h+n[0]*cam["baseline_mm"]*.5),
                pitch_deg=float(np.rad2deg(np.arcsin(-n[2]))),
                roll_deg=float(np.rad2deg(np.arctan2(n[0], -n[1]))))


def angle(n, m):
    return float(np.rad2deg(np.arccos(np.clip(np.dot(n, m), -1., 1.))))


def projected(c, n, rig):
    delta = np.asarray(c)-rig
    return delta-np.sum(delta*n, axis=-1, keepdims=True)*n


def perimeter(corners, n, rig):
    """Horizontal same-ray, nearest point, nearest edge midpoint, nearest corner."""
    q = projected(corners[[0, 2, 6, 4]], n, rig)
    edge = np.roll(q, -1, axis=0)-q
    t = (-np.sum(q*edge, axis=1)/np.sum(edge**2, axis=1)).clip(0., 1.)
    center = q.mean(0)
    r = np.linalg.norm(center)
    unit = center/r
    support = q@unit
    radius = []
    for a, delta in zip(q, edge, strict=True):
        d, u = np.linalg.lstsq(np.column_stack([unit, -delta]), a, rcond=None)[0]
        if 0. <= u <= 1. and d > 0. and np.linalg.norm(d*unit-a-u*delta) < 1.e-5:
            radius.append(float(d))
    need(radius, "foot_contact_missing")
    return dict(bottom_center_mm=float(r), near_projection_mm=float(support.min()),
                near_ray_mm=min(radius), near_point_mm=float(np.linalg.norm(q+edge*t[:,None], axis=1).min()),
                near_face_center_mm=float(np.linalg.norm(q+.5*edge, axis=1).min()),
                near_corner_mm=float(np.linalg.norm(q, axis=1).min()))


def floor_rays(model, n, h, cam):
    """Intersect each projected base with a separately estimated support plane."""
    rig = np.array([.5*cam["baseline_mm"], 0., 0.])
    results = []
    for i, eye in enumerate(("left", "right")):
        d = ray(cam, np.array(model[eye]), i)
        a = d[::2]
        origin = 2.*i*rig
        need((a@n < 0.).all(), "bottom_above_horizon")
        floor = -(h+origin@n)*a/(a@n)[:, None]
        projected_base = projected(floor.mean(0)+origin, n, rig)
        t = d[1::2]
        t /= np.linalg.norm(t, axis=1)[:, None]
        rhs = floor-t*np.sum(floor*t, axis=1)[:, None]
        normal = n-t*(t@n)[:, None]
        heights = -np.sum(rhs*normal, axis=1)/np.sum(normal**2, axis=1)
        results.append([np.linalg.norm(projected_base), np.median(heights)])
    return np.asarray(results)


def body(scene, cam, n, h, model):
    rig = np.array([.5*cam["baseline_mm"], 0., 0.])
    c = np.array(model["xyz"])
    bottom = np.array(model["corners"])[::2].mean(0)
    points = np.array(model["corners"])
    direction = points[1]-points[0]
    up = direction/np.linalg.norm(direction)
    vertical = float(-(c-rig)@n)
    r = float(np.linalg.norm(projected(c, n, rig)))
    gap = float(bottom@n+h)
    projected_height = float(direction@n)
    need(abs(np.hypot(r, vertical)-model["rig_range_mm"]) < 1.e-5, "range_decomposition")
    need(abs(h+n@rig-gap-.5*projected_height-vertical) < 1.e-5, "vertical_decomposition")
    audit = dict(**perimeter(points, n, rig), projected_center_mm=r, foot_gap_mm=gap,
                 height_projected_mm=projected_height, plane_angle_deg=angle(n, up),
                 vertical_mm=vertical, pixel_base=floor_rays(model, n, h, cam))
    top = points[1::2].mean(0)
    if min((origin-top)@up for origin in (np.zeros(3), 2.*rig)) > 0.:
        rays, code = sparse(scene, cam, masks(model, [1, 3, 7, 5]))
        audit["full_lid_cells"] = len(rays)
        if len(rays) >= 3:
            height = h+cam["fx"]*cam["baseline_mm"]*(rays@n)/code
            audit["lid_mm"] = np.percentile(height, [25., 50., 75.])
    return audit


def observe(frames, cam, model, original):
    scene = field(frames, cam)
    outside = masks(model)
    rays, q = sparse(scene, cam, outside)
    n, h, proof = solve(rays, q, cam)
    splits = [solve(rays[j::2], q[j::2], cam)[:2] for j in range(2)]
    audit = dict(**report(n, h, cam), **proof,
                 split_height_mm=abs(splits[0][1]-splits[1][1]),
                 split_angle_deg=angle(splits[0][0], splits[1][0]),
                 original=report(np.array(original["normal"]), original["height_mm"], cam),
                 original_angle_deg=angle(n, original["normal"]))
    if "dims" in model:
        audit["body"] = body(scene, cam, n, h, model)
    # Sensor summaries remain in process memory only for alignment.
    images = tuple(np.rint(np.mean([f[k] for f in frames], axis=0)).astype("u1")
                   for k in ("left", "right"))
    return audit, images, outside


def background_motion(images, outside, references):
    """Bidirectional feature flow. Never use empty data to alter the measured body."""
    summaries = []
    for name, ref in references.items():
        views = []
        for a, b, valid in zip(images, ref, outside, strict=True):
            corners = cv2.goodFeaturesToTrack(a, 240, .005, 10., mask=valid.astype("u1"))
            if corners is None or len(corners) < 8:
                break
            y, ok0, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, None)
            x, ok1, _ = cv2.calcOpticalFlowPyrLK(b, a, y, None)
            valid = (ok0 & ok1).ravel().astype(bool) & (np.linalg.norm(x-corners, axis=-1).ravel() < 1.)
            if valid.sum() < 8:
                break
            src, dst = corners[valid, 0], y[valid, 0]
            m, ok = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=1.5)
            if m is None or ok.sum() < 8:
                break
            match = ok.ravel().astype(bool)
            area = cv2.contourArea(cv2.convexHull(src[match]))/(640.*480.)
            if area <= .05:
                break
            error = np.linalg.norm(src[match]@m[:, :2].T+m[:, 2]-dst[match], axis=1)
            shift = m@np.array([320.,240.,1.])-[320.,240.]
            views.append(dict(pairs=int(ok.sum()), support=area, offset_px=shift,
                              median_residual_px=float(np.median(error))))
        if len(views) == 2:
            quality = min(v["pairs"]*v["support"] for v in views)
            summaries.append((quality, name, views))
    if not summaries:
        return dict(valid=False)
    _, name, views = max(summaries, key=lambda item:item[0])
    return dict(valid=True, reference=name, eyes=views)
