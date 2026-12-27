"""Two successive feasible turns under bounded hand error, with no image access.

The grid is angular, never temporal. Replan at the actual measured stop.
Both eyes must fit the depth support on BOTH vertical faces. A failed
sufficient-condition test makes a turn ineligible, not a box invalid.
"""
import numpy as np

from ...optics.projective import Pose
from ...panels import need
from ...quality import pose_advice as q
from .. import multiview as mv


# Legal relative turns are the same commands shown by the workstation.
COMMANDS = np.r_[np.arange(-60,-19),np.arange(20,61)]
DELTA = np.rint(COMMANDS/q.STEP).astype(int)
R = int(q.TOLERANCE/q.STEP)
HAND = np.arange(-R, R+1)
ZERO = q.LIMIT*2
STEPS = np.arange(-ZERO, ZERO+1)


def _rotation(pose):
    axis = pose.axes[0]
    a = np.radians(STEPS*q.STEP)[:, None, None]
    parallel = (pose.axes @ axis)[:, None]*axis
    return (parallel + (pose.axes-parallel)*np.cos(a)
            + np.cross(axis, pose.axes)*np.sin(a))


def _support(cam, center, axes, sides, quad, xyz, k):
    """Try four actual integer samples on this wall for each candidate angle.

    Nominal samples in its central third are projected, rounded in the left
    eye and intersected back onto the face. All four must stay usable in
    both rectified eyes. Test observed *physical* spread after rounding.
    This is a lower bound, not the footprint estimator used on real stops.
    """
    f = np.array([cam["fx"], cam["fy"]])
    o = np.array([cam["cx"], cam["cy"]])
    border = np.array([cam["width"], cam["height"]])-8.
    other = 3-k
    n = axes[:, k]
    bases = axes[:, [0, other]]
    target = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])/6.
    c = xyz.mean(1)
    p = c[:, None] + (target*sides[[0, other]]) @ bases
    positive = np.min(p[:, :, 2], axis=1) > 60.
    uv = np.rint(o + f*p[:, :, :2]/np.maximum(p[:, :, 2:], 60.))
    rays = np.concatenate(((uv-o)/f, np.ones((*uv.shape[:2], 1))), axis=-1)
    den = np.einsum("bki,bi->bk", rays, n)
    dist = (c*n).sum(1)
    valid = positive & (np.min(abs(den),axis=1) > 1.e-8)
    z = dist[:, None] / np.where(abs(den)>1.e-8, den, 1.)
    valid &= z.min(1) > 60.
    xyz_hit = rays*z[:, :, None]
    local = (xyz_hit-center[:, None]) @ bases.transpose(0, 2, 1) / sides[[0, other]]
    valid &= np.all(np.ptp(local, axis=1) >= .25+1.e-9, axis=1)
    tag = np.sort(uv[:, :, 1]*cam["width"]+uv[:, :, 0], axis=1)
    valid &= np.all(np.diff(tag, axis=1)>0, axis=1)
    uv_r = uv.copy()
    uv_r[:, :, 0] -= cam["fx"]*cam["baseline_mm"]/np.maximum(z, 60.)+cam["d_cx"]
    valid &= ((uv>=8.) & (uv<border) & (uv_r>=[8.5,8.]) & (uv_r<border-[.5,0.])).all((1, 2))
    # A support rectangle must lie strictly inside the whole projected face.
    # The right image additionally reserves half a disparity pixel.
    edge = np.roll(quad, -1, axis=2)-quad
    normal = edge[..., ::-1]*[-1., 1.]
    length = np.linalg.norm(normal, axis=-1)
    normal /= np.maximum(length[..., None], 1.e-8)
    sign = np.sign(((quad.mean(2, keepdims=True)-quad)*normal).sum(-1))
    valid &= (length>1.e-5).all((1, 2)) & (abs(sign.sum(2))==4.).all(1)
    normal *= sign[..., None]
    cost = np.einsum("beji,ei->bej", abs(normal), [[6.5, 5.5], [7., 5.5]])
    proj = np.stack((uv, uv_r), axis=1)
    slack = (proj @ normal.transpose(0,1,3,2)).min(2)-(quad*normal).sum(-1)-cost
    return valid & (slack>1.e-8).all((1,2))


class Arc:
    """One geometry table spans two movements up to 65 degrees each."""
    def __init__(self, corners, cam, previous):
        need(len(previous) in (1,2), "invalid_visit_count")
        need(("width" in cam)==("height" in cam), "unsupported_size")
        cam = {"width":640, "height":480, **cam}
        need((cam["width"],cam["height"]) in ((640,480),(1280,720)), "unsupported_size")
        # Use the original view and rig checks, including pose consistency.
        safe0, sign0, span0, _, _ = q.sweep(corners, cam, previous)
        pose = Pose.read(corners, cam)
        mv.novelty(previous[:-1], previous[-1])
        self.count = len(previous)
        self.nearly = any(v.spans[0]/v.spans[1] <= 1.+mv.MAX_SPREAD for v in previous)
        axes = _rotation(pose)
        e = np.arange(8)[:,None]
        bits = ((e & [1,2,4]) > 0).astype(float)-.5
        pts = pose.center + (bits*pose.side) @ axes
        self.z = pts[:, :, 2]
        z = np.maximum(self.z, 60.)
        code = cam["fx"]*cam["baseline_mm"]/z + cam["d_cx"]
        left = pts[:,:,:2]*[cam["fx"],cam["fy"]]/z[...,None]+[cam["cx"],cam["cy"]]
        xy = np.stack((left, left), axis=1)
        xy[:,1,:,0] -= code
        border = [cam["width"]-8.,cam["height"]-8.]
        valid = ((self.z > 60.) & (code>1.) & (code<94.)).all(1)
        valid &= ((xy>=8.) & (xy<border)).all((1,2,3))
        self.bad = np.cumsum(np.r_[0, ~valid])
        self.lo = xy[:,:,::2,0].argmin(2)*2
        self.hi = xy[:,:,::2,0].argmax(2)*2
        mid = np.array([.5*cam["baseline_mm"],0.,0.])
        u = axes @ (pose.center-mid)
        axis = 1 if pose.side[1]>=pose.side[2] else 2
        self.yaw = np.degrees(np.arctan2(abs(u[:,axis]), abs(u[:,3-axis])))
        self.separation = np.min([self.gap(self.yaw, mv.bearing(v)) for v in previous], axis=0)
        self.width = np.full(len(pts), np.inf)
        self.witness = valid.copy()
        eyes = np.array([[0.,0.,0.],2.*mid])
        d = np.einsum("bji,bei->bje", axes, eyes-pts[:,0,None])
        row = np.arange(len(pts))[:,None]
        for k in (1,2):
            stride = 1 << (3-k)
            back = d[:,k].min(1) > pose.side[k]
            visible = back | (d[:,k].max(1) < 0.)
            ids = (back.astype(int)<<k)[:,None]+[0,1,1+stride,stride]
            poly = xy.transpose(0,2,1,3)[row,ids].transpose(0,2,1,3)
            self.width = np.minimum(self.width, np.where(visible, q.aperture(poly), 0.))
            at = np.flatnonzero(self.witness & (self.width>=q.MIN_SPAN))
            self.witness[:] = False
            if len(at):
                self.witness[at] = _support(cam, pose.center[None,:], axes[at], pose.side,
                                            poly[at], pts[row[at], ids[at]], k)
        # Reconcile immediate endpoints with the deployed planner. The
        # wider table is needed only after the first physical movement.
        here = ZERO+np.arange(-q.LIMIT, q.LIMIT+1)
        self.direct = safe0 & sign0
        self.width[here] = np.minimum(self.width[here],span0)

    def gap(self, a, b):
        delta = abs(a-b)
        return np.minimum(delta, abs(a+b-90.)) if self.nearly else delta

    def options(self, starts, *, first=False, support=True, radius=R):
        """Test each possible endpoint once, then slide the error window."""
        need(type(radius) is int and 0 < radius <= R, "invalid_turn_tolerance")
        starts = np.asarray(starts, dtype=int)
        move = np.arange(-q.LIMIT, q.LIMIT+1)[None,:]
        origin = starts[:,None]
        dst = origin+move
        lo, hi = np.minimum(origin, dst), np.maximum(origin, dst)
        ok = self.bad[hi+1] == self.bad[lo]
        if first:
            need(np.all(starts == ZERO), "bad_start")
            ok &= self.direct
        else:
            # Recompute the screen ends in BOTH eyes from the second pose.
            for side in (0,1):
                for ids, sense in ((self.hi,1), (self.lo,-1)):
                    idx = ids[starts,side,None]
                    ok &= ((self.z[dst,idx]-self.z[origin,idx])*(sense*move)>1.e-8)
        if support:
            ok &= self.witness[dst]
        sep = self.separation[dst]
        if not first:
            sep = np.minimum(sep, self.gap(self.yaw[origin], self.yaw[dst]))
        width = np.where(ok, self.width[dst], 0.)

        def worst(a):
            # Sliding windows share storage. Select columns only *after*
            # reduction to avoid an nStart x nCommand x nError allocation.
            windows = np.lib.stride_tricks.sliding_window_view(a,2*radius+1,axis=1)
            return windows.min(2)[:,DELTA+q.LIMIT-radius]

        gap, width = worst(sep), worst(width)
        allowed = (gap>=mv.MIN_SEPARATION+1.e-7) & (width>=q.MIN_SPAN+1.e-7)
        return np.where(allowed,width,0.),gap

    def routes(self, *, support=True, radius=R):
        aperture, sep = self.options([ZERO], first=True, support=support, radius=radius)
        hand = np.arange(-radius, radius+1)
        width = aperture[0]
        third = np.zeros((len(COMMANDS), len(hand)))
        active = np.flatnonzero(width)
        if self.count == 1 and len(active):
            # For every second pose within tolerance, there must exist a
            # relative command passing ALL of its own hand-error samples.
            # Replanning may choose a different command for each measured pose.
            angle = ZERO+DELTA[active,None]+hand
            unique, index = np.unique(angle.ravel(), return_inverse=True)
            future = self.options(unique, support=support, radius=radius)[0].max(1)
            third[active] = future[index].reshape(angle.shape)
        return width, sep[0], third

    def choices(self, *, support=True):
        width, sep, routes = self.routes(support=support)
        return width, sep, routes.min(1)


def _corridor(yaw, routes):
    """An optional aiming aid only. A partial route is never a guarantee."""
    # Don't join two disjoint strips across an unreachable intermediate pose.
    if not routes.any() or routes.all():
        return None
    cuts = np.flatnonzero(np.diff(np.r_[False,routes>0.,False]))
    best = None
    for a,b in cuts.reshape(-1,2):
        # At least five degrees of adjacent reachable grid points. Require
        # a monotone readout so that the displayed angle isn't ambiguous.
        if (b-a-1)*q.STEP < q.TOLERANCE:
            continue
        slope = np.diff(yaw)
        if not ((slope>0.).all() or (slope<0.).all()):
            continue
        lo,hi = float(yaw[a:b].min()),float(yaw[a:b].max())
        lower,upper = int(np.ceil(lo+.5)),int(np.floor(hi-.5))
        # Allow for nearest-integer display. A bearing in this interval
        # can still change at the next *measurement*, so always replan.
        if upper-lower < 3:
            continue
        score = (float(routes[a:b].min()),int(b-a),-abs(int(a+b-1)-2*R))
        if best is None or score>best[0]:
            best = (score,[lower,upper])
    return best


def plan(corners, cam, previous):
    """Return one direction, never a fitted shape, invented angle or depth."""
    return _recommend(Arc(corners, cam, previous))


def _recommend(arc, *, prefer_corridor=False):
    """prefer_corridor is an offline negative control, never a station flag."""
    width, sep, routes = arc.routes()
    candidates = np.flatnonzero(width)
    if not len(candidates):
        return None
    future = routes.min(1)
    aiming = {}
    if not future.any() and arc.count == 1:
        for j in candidates:
            band = _corridor(arc.yaw[ZERO+DELTA[j]+HAND],routes[j])
            if band is not None:
                aiming[j] = band

    def score(i):
        both = min(width[i],future[i]) if future[i] else width[i]
        # A partial route must not cost us the clear immediate view. A
        # complete route still maximises the worst of its two apertures.
        if prefer_corridor and i in aiming:
            both = min(width[i],aiming[i][0][0])
        return (future[i]>0, prefer_corridor and i in aiming, both, width[i],
                min(sep[i],mv.MIN_SEPARATION+q.TOLERANCE),
                -abs(COMMANDS[i]))

    i = max(candidates, key=score)
    turn = int(COMMANDS[i])
    predicted = arc.yaw[ZERO+DELTA[i]+HAND]
    return dict(away="right" if turn>0 else "left", angle_deg=abs(turn),
                bearing_window_deg=[int(np.floor(predicted.min())), int(np.ceil(predicted.max()))],
                aim_deg=aiming[i][1] if i in aiming else None,
                min_face_px=int(np.floor(width[i])), separation_deg=int(np.floor(sep[i])),
                tolerance_deg=q.TOLERANCE, future_opening=bool(future[i]),
                third_min_face_px=int(np.floor(future[i])) if future[i] else None,
                support_checked=True, simulated=True, accuracy_verified=False)
