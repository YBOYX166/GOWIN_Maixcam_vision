"""Independent stereo line observations, without intersecting adjacent edges.

An incoming legal cuboid selects a visible hexagon, first approximation and
search windows. No seed corners are fed back as observations. Missing strips
have no equation. Four later exposures can veto but cannot improve the fit.
"""
from dataclasses import dataclass
import cv2
import numpy as np
if __package__:
    from . import lift_native as opt, trace_sides as ribbon, strip_line
else:
    import lift_native as opt
    import trace_sides as ribbon
    import strip_line


need = opt.need
DRIFT = opt.MAX_DRIFT
C = opt.unscaled._C


def projection_start(vertices, mapping, cam):
    v = np.asarray(vertices, float)
    c = v.mean(axis=0)
    # The 8x3 centred sign matrix has transpose times itself equal to 2I.
    vectors = .5*mapping.T @ (v-c)
    sides = np.linalg.norm(vectors, axis=1)
    need(min(sides) > 0 and c[2] > 0., "invalid_seed")
    rot = (vectors/sides[:, None]).T
    need(np.allclose(rot.T@rot, np.eye(3), atol=1.e-5) and np.linalg.det(rot)<0.,
         "wrong_handedness")
    base = cam["baseline_mm"]
    pose = np.r_[np.log(sides[:2]/sides[2]), np.log(sides[2]/c[2]),
                 (c[0]-.5*base)/c[2], c[1]/c[2], base/c[2]]
    return pose, rot


def model(pose, rot):
    sides = np.exp(pose[2]+np.r_[pose[:2],0.])
    centres = np.array([[pose[3]+s*pose[5],pose[4],1.] for s in (.5,-.5)])
    return sides, centres


def system(lines, cam):
    """For each measured line constrain the two endpoints along its normal."""
    active = np.isfinite(lines).all(axis=2)
    need(lines.shape == (2,6,3) and (active.sum(1) >= 3).all() and active.sum() >= 7
         and active.any(0).sum() >= 5, "insufficient_lines")
    eye, idx = np.nonzero(active)
    norm = np.linalg.norm(lines[eye,idx,:2],axis=1)
    need(np.max(abs(norm-1.)) <= 1.e-6, "invalid_line_normal")
    k = np.asarray(list(opt.projection(cam).values()))[:, :, :3]
    rows = np.einsum("bi,bij->bj", lines[eye,idx], k[eye])
    side = np.stack((idx,(idx+1)%6),axis=1)
    return np.repeat(eye, 2), side.ravel(), np.repeat(rows, 2, axis=0)


def residual(pose, rot, data):
    eyes, indices, coeff = data
    sides, centres = model(pose, rot)
    local = C[indices]*sides
    v = local @ rot.T
    xyz = v+centres[eyes]
    z = xyz[:, 2]
    if z.min() <= 0. or not np.isfinite(xyz).all():
        return None
    err = np.einsum("ij,ij->i",coeff,xyz)/z
    grad = coeff.copy()
    grad[:,2] -= err
    grad /= z[:,None]
    j = np.empty((len(z), 9))
    j[:,:2] = local[:,:2]*(grad@rot[:,:2])
    j[:,2] = np.einsum("ij,ij->i",v,grad)
    j[:,3:5] = grad[:,:2]
    j[:,5] = grad[:,0]*(.5-eyes)
    j[:,6:] = np.cross(v,grad)
    root = np.sqrt(1.+err*err)
    return float((err*err/(root+1.)).sum()), err, j, root


def optimize(seed, data):
    """Robust line reprojection with translation, orientation and eye shift."""
    pose, rot = seed
    current = residual(pose, rot, data)
    damping = 1.e-3
    for _ in range(45):
        need(current is not None, "behind_camera")
        cost, e, j, root = current
        grad = j.T@(e/root)
        h = j.T@(j/(root**3)[:,None])
        scale = np.maximum((j*j).sum(0), 1.e-16)
        scaled = abs(grad/np.sqrt(scale)).max()
        if scaled < 1.e-6:
            return pose, rot, current
        step = np.linalg.solve(h+damping*np.diag(scale), -grad)
        if max(abs(step[:3])) < 1.:
            r = cv2.Rodrigues(step[6:])[0]@rot
            new = residual(pose+step[:6], r, data)
            if new is not None and new[0] < cost:
                pose, rot, current = pose+step[:6], r, new
                damping = max(1.e-9, damping*.25)
                continue
        damping *= 8.
    raise ValueError("nonstationary_lines")


def measured(half, guide):
    need(len(half) == 4, "four_exposures")
    result = np.full((2,6,3), np.nan)
    for i,eye in enumerate(("left","right")):
        total = np.zeros(half[0][eye].shape, np.uint16)
        for frame in half:
            value = frame[eye]
            need(value.shape == total.shape and value.dtype == np.uint8, "input_contract")
            total += value
        img = ((total+2)//4).astype("u1")
        xy = guide[i]
        for j,args in enumerate(zip(xy, *ribbon._polygon(xy), strict=True)):
            try:
                result[i,j] = strip_line.locate(img, *args)
            except ValueError:
                # An unresolved segment supplies no points or residuals.
                continue
    return result


def check_sampled(lines, contour):
    a = np.isfinite(lines).all(2)
    for side in (contour, np.roll(contour,-1,axis=1)):
        dist = (side*lines[:,:,:2]).sum(2)+lines[:,:,2]
        need(np.max(abs(dist[a])) <= DRIFT, "physical_line_mismatch")


def sensitivity(j, root, power=1.5):
    """Marginal uncertainty with two endpoints sharing each line fit."""
    _, s, vt = np.linalg.svd(j/root[:, None]**power, full_matrices=False)
    need(len(s) == 9 and s[-1] > 1.e-9*s[0], "degenerate_lines")
    inverse = vt/s[:, None]
    shape = inverse[:, :2]
    bound = float(np.sqrt(2.*np.linalg.eigvalsh(shape.T@shape)[-1]))
    baseline = float(np.sqrt(2.)*np.linalg.norm(inverse[:, 5]))
    return bound, baseline


def repeat_check(early, late, pose, rot, cam):
    """Veto-only evidence. Align the sign of each normal, then compare
    signed endpoint residuals on an identical set of actual strips.
    """
    common = (np.isfinite(early) & np.isfinite(late)).all(2)
    paired = np.where(common[:,:,None], early, np.nan)
    lhs = residual(pose, rot, system(paired, cam))
    flip = (early[:,:,:2]*late[:,:,:2]).sum(2) < 0.
    aligned = np.where(flip[:,:,None], -late, late)
    rhs = residual(pose, rot, system(np.where(common[:,:,None],aligned,np.nan), cam))
    need(lhs is not None and rhs is not None, "behind_camera")
    for _, _, j, root in (lhs, rhs):
        sensitivity(j, root)
    return float(abs(lhs[1]-rhs[1]).max())


@dataclass(frozen=True, repr=False)
class Sight:
    box: opt.Optical
    early: np.ndarray
    late: np.ndarray
    shift_sigma: float

    def lift(self, observed, cam, audit):
        """Use original Q6 observations once, then veto by physical reprojection."""
        q, good = observed
        need(q.shape == good.shape == opt.sensor(cam) and q.dtype == np.uint16 and
             good.dtype == np.bool_, "invalid_q6")
        box = self.box
        hits = [box._disparity(q,good,cam,i) for i in range(3)]
        values = [r[0] for r in hits if r is not None]
        blocks = [r[1] if r else 0 for r in hits]
        audit.update(blocks=blocks,two_faces=len(values)>=2)
        need(len(values)>=2, "missing_second_face")
        need(max(values)-min(values) <= 24./64., "incoherent_scale")
        d = float(np.median(values))
        need(np.isfinite(d) and d>0., "invalid_center_disparity")
        z = cam["fx"]*cam["baseline_mm"]/d
        xyz = box.normalized(0)*z
        physical, order = opt.silhouette(xyz, cam)
        need(np.array_equal(order,box.mapping), "changed_visible_faces")
        shift = cam["fx"]*(box.centers[0,0]-box.centers[1,0])
        drift = float(abs(shift-d)/box.normalized(0)[:,2].min())
        audit.update(coherent_scale=True,right_drift_px=drift)
        need(shift > 0., "unphysical_shift")
        delta = float(np.log(d/shift))
        # Disagreement of two scale sources. This is not a metric error.
        # Do not turn a high-variance optical measurement into a correction.
        audit.update(log_scale_gap=delta, log_volume_gap=3.*delta,
                     shift_gap_sd=float(abs(shift-d)/self.shift_sigma))
        need(drift <= DRIFT, "right_view_moved")
        for window in (self.early,self.late):
            check_sampled(window,physical)
        for axis,hit in enumerate(hits):
            if hit is not None:
                mask = box._face(cam,axis,1,z)
                need(np.all(mask[hit[2],hit[3]] != 0), "lost_right_support")
        audit["physical"] = True
        size = box.lengths*z
        return [max(size[:2]),min(size[:2]),size[2]], xyz, blocks


def solve(vertices, mapping, cam, early, late, audit):
    a, b = [np.isfinite(s).all(2) for s in (early,late)]
    audit.update(lines=int(a.sum()), repeat=int((a&b).sum()))
    fit = system(early,cam)
    pose, rot, (_,e,j,root) = optimize(projection_start(vertices,mapping,cam),fit)
    sides, centers = model(pose,rot)
    toward = -centers@rot
    need(pose[5]>0. and (toward*[-1.,-1.,1.] > .5*sides).all(), "hidden_panel")
    need(np.max(abs(e)) <= DRIFT, "incompatible_lines")
    # Keep the frozen-weight and objective-curvature diagnostics separate.
    irls, _ = sensitivity(j, root, .5)
    uncertainty, sigma = sensitivity(j, root)
    sigma *= cam["fx"]
    audit.update(uncertainty=uncertainty, irls=irls, shift_sigma_px=sigma)
    need(uncertainty <= opt.unscaled._SIGMA_MAX, "weak_line_shape")
    # Late exposures can veto but cannot fill any holes in the fit.
    # Require repeat observations of at least the minimum set.
    held = residual(pose,rot,system(late,cam))
    need(held is not None and abs(held[1]).max() <= DRIFT, "held_line_disagreement")
    change = repeat_check(early,late,pose,rot,cam)
    audit["repeat_px"] = change
    need(change <= DRIFT, "inconsistent_repeat")
    box = opt.Optical(centers,sides,rot,mapping,None)
    return Sight(box,early,late,sigma)


def fit(frames, vertices, cam, audit):
    need(len(frames) == 8 and frames[0]["left"].shape == opt.sensor(cam), "stationary_only")
    guide, mapping = opt.silhouette(vertices,cam)
    early = measured(frames[:4],guide)
    late = measured(frames[4:],guide)
    return solve(vertices,mapping,cam,early,late,audit)
