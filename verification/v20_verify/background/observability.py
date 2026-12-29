"""Local observability of a constant stereo disparity bias from a rigid scene.

Lengths are in mm. The two camera locations have independent unknown biases.
The nominal calibration and the measurements are never modified in place.
"""
import cv2
import numpy as np


def require(ok,code):
    if not ok:
        raise ValueError(code)


def skew(a):
    x,y,z = np.moveaxis(a,-1,0)
    zero = np.zeros_like(x)
    return np.stack([zero,-z,y,z,zero,-x,-y,x,zero],-1).reshape((*x.shape,3,3))


def camera(cam):
    return np.array([[cam["fx"],0.,cam["cx"]],[0.,cam["fy"],cam["cy"]],[0.,0.,1.]])


def stereo(points, cam, bias):
    """Analytic 4x3 projection derivative at every landmark, left then right."""
    x,y,z = points.T
    require(np.isfinite(points).all() and np.min(z)>60.,"behind_camera")
    u,v = cam["fx"]/z,cam["fy"]/z
    w = x-cam["baseline_mm"]
    image = np.stack([x*u+cam["cx"], y*v+cam["cy"],
                      w*u+cam["cx"]-cam["d_cx"]-bias, y*v+cam["cy"]],1)
    jac = np.zeros((len(points),4,3))
    jac[:,0,0] = jac[:,2,0] = u
    jac[:,1,1] = jac[:,3,1] = v
    jac[:,0,2],jac[:,2,2] = -x*u/z,-w*u/z
    jac[:,1,2] = jac[:,3,2] = -y*v/z
    return image,jac


def cloud(ab,cam,bias=0.):
    ul,vl,ur,vr = ab.reshape(-1,4).T
    d = ul-ur-cam["d_cx"]-bias
    require(np.isfinite(ab).all() and (d>.5).all(),"far_limit")
    z = cam["fx"]*cam["baseline_mm"]/d
    return np.stack(((ul-cam["cx"])*z/cam["fx"],
                     (.5*(vl+vr)-cam["cy"])*z/cam["fy"],z),1)


def linearize(points,R,t,bias,cam):
    a,ja = stereo(points,cam,bias[0])
    moved = points@R.T
    b,jb = stereo(moved+t,cam,bias[1])
    # Left multiplication of SO(3). Bias is measured disparity minus ideal.
    global_jac = np.zeros((len(points),8,8))
    global_jac[:,4:,:3] = -jb@skew(moved)
    global_jac[:,4:,3:6] = jb
    global_jac[:,2,6] = global_jac[:,6,7] = -1.
    point_jac = np.concatenate((ja,jb@R),1)
    return np.concatenate((a,b),1),global_jac,point_jac


def eliminate(jac, nuisance):
    # Reject singular per-point depth directions before removing them.
    u,s,vt = np.linalg.svd(nuisance,full_matrices=False)
    require((s[:,-1]>s[:,0]*1.e-8).all(),"indeterminate_depth")
    inv = (vt.transpose(0,2,1)/s[:,None,:])@u.transpose(0,2,1)
    return jac-nuisance@(inv@jac),inv


def rank(jac, noise_px=.25):
    """Resolve the two bias directions *after* eliminating all pose changes."""
    j = jac.reshape(-1,8)
    p,b = j[:,:6],j[:,6:]
    u,s,_ = np.linalg.svd(p,full_matrices=False)
    if s[-1]<=1.e-9*s[0]:
        return dict(ok=False,reason="degenerate_pose")
    x = b-u@(u.T@b)
    _,v,V = np.linalg.svd(x,full_matrices=False)
    if v[-1]<=1.e-8:
        return dict(ok=False,reason="bias_gauge",singular=v.tolist())
    return dict(ok=True,singular=v.tolist(),weak_direction=V[-1].tolist(),
                sigma_px=float(noise_px/v[-1]))


def initialize(obs,cam):
    a,b = obs[:,0],obs[:,1]
    x = cloud(a,cam)
    success,v,t,ind = cv2.solvePnPRansac(
        x,np.ascontiguousarray(b[:,0]),camera(cam),None,
        iterationsCount=240,reprojectionError=2.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    require(success and ind is not None and len(ind)>=12,"insufficient_motion_witnesses")
    r = cv2.Rodrigues(v)[0]
    t = t.ravel()
    pred = x@r.T+t
    require(np.all(pred[:,2]>60.),"impossible_transform")
    # The fourth projection cannot be certified by a left-only PnP inlier.
    residual = stereo(pred,cam,0.)[0]-b.reshape(-1,4)
    keep = np.flatnonzero((abs(residual)<3.).all(1))
    require(len(keep)>=12 and len(keep)>=.7*len(obs),"not_rigid")
    return x[keep],r,t,keep


def step(rotation, t, bias, points, xy, cam, *, free):
    """Eliminate independent 3-D landmarks, solve only 6 or 8 global variables."""
    projection,g,p = linearize(points,rotation,t,bias,cam)
    e = projection-xy.reshape(-1,8)
    n = 8 if free else 6
    reduced,inv = eliminate(np.concatenate((g[:,:,:n],e[:,:,None]),axis=2),p)
    weights = np.sqrt(np.minimum(1., .65/np.maximum(
        np.linalg.norm(reduced[:,:,-1],axis=1),1.e-8)))
    compact = (weights[:,None,None]*reduced).reshape(-1,n+1)
    cols = np.linalg.norm(compact[:,:n],axis=0)
    require(np.min(cols)>1.e-10,"rigid_nullspace")
    delta,_,rank_j,_ = np.linalg.lstsq(compact[:,:n]/cols,-compact[:,n],rcond=1.e-9)
    require(rank_j==n,"indeterminate_bias")
    delta /= cols
    local = -(inv@(e+g[:,:,:n]@delta)[:,:,None])[:,:,0]
    new_bias = bias+delta[6:] if free else bias
    require(np.max(abs(new_bias))<=1. and np.linalg.norm(delta[:3])<.20,"large_step")
    return cv2.Rodrigues(delta[:3])[0]@rotation, t+delta[3:6], new_bias, points+local


def observable(xy,cam):
    pts,R,t,keep = initialize(xy,cam)
    bias = np.zeros(2)
    obs = xy[keep]
    for _ in range(6):
        R,t,bias,pts = step(R,t,bias,pts,obs,cam,free=False)
    pp,g,p = linearize(pts,R,t,bias,cam)
    residual = pp-obs.reshape(-1,8)
    fit = np.max(abs(residual),axis=1)<1.25
    require(fit.sum()>=12 and fit.mean()>=.8,"unstable_motion")
    geom = pts[fit]
    jac,_ = eliminate(g[fit],p[fit])
    record = rank(jac)
    record["count"] = int(fit.sum())
    record["motion_mm"] = float(np.linalg.norm(t))
    dist = np.linalg.svd(geom-geom.mean(0),compute_uv=False)
    record["depth_ratio"] = float(dist[-1]/dist[0]) if dist[0] else 0.
    # The quarter-pixel scale is a design sensitivity, not a confidence
    # interval calibrated on this camera. Examine it before fitting a bias.
    if not record["ok"]:
        return record,None
    if record["motion_mm"]<15. or record["depth_ratio"]<.05:
        return dict(record,ok=False,reason="low_parallax_or_plane"),None
    if record["sigma_px"]>.10:
        return dict(record,ok=False,reason="weak_disparity"),None
    return record,(R,t,geom,obs[fit])


def train(state,cam):
    R,t,pts,obs = state
    bias = np.zeros(2)
    for _ in range(10):
        R,t,bias,pts = step(R,t,bias,pts,obs,cam,free=True)
    return R,t,bias
