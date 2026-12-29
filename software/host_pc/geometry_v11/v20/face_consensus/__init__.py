"""Development-only spatial cross-fitting on the existing native VGA rays.

No new code, pixel or point is inserted. Plane predictions can only
decrease the influence of existing observations on an experimental fit.
"""
from dataclasses import dataclass, replace

import numpy as np

from ...panels import need

WINDOW = 11
FOLDS = 4
WIDTH = .18  # Same pixel scale as the native term in v19.refine._fit.


@dataclass(frozen=True)
class Audit:
    half: np.ndarray
    persistent: np.ndarray
    checked: np.ndarray

    def factor(self, method):
        need(method in ("time","space"),"unknown_arm")
        residual = self.half if method=="time" else self.persistent
        return 1./np.hypot(1.,residual/WIDTH)


def splits(uv):
    """Mask the scored blocks AND their one-cell halo out of training.

    Rays within one 11x11 tile share the same score partition. Neighboring
    tile indices cannot be used for training, including across wraparound.
    No source/candidate footprint overlap in the left rectified image.
    """
    tiles = np.asarray(uv,dtype=np.int64)//WINDOW
    residue = tiles % FOLDS
    for cell in np.unique(residue,axis=0):
        gap = abs(residue-cell)
        distance = np.minimum(gap,FOLDS-gap).max(axis=1)
        yield distance==0, distance>1


def residuals(uv, measured, folds_ok):
    """Out-of-block prediction of affine disparity, independently in each half."""
    error = np.zeros(measured.shape,dtype=np.float64)
    held = np.zeros(len(uv),dtype=bool)
    for test,learn in splits(uv):
        test &= folds_ok
        learn &= folds_ok
        if not test.any() or np.count_nonzero(learn)<9:
            continue
        xy = uv[learn].astype(np.float64)
        center,scale = xy.mean(axis=0), xy.std(axis=0)
        if min(scale)<WINDOW/2:
            continue
        X = np.column_stack(((xy-center)/scale,np.ones(len(xy))))
        if np.linalg.cond(X)>20.:
            continue
        target = np.column_stack(((uv[test]-center)/scale,np.ones(test.sum())))
        tv = measured[learn]
        estimate=[]
        for values in tv.T:
            weight = np.ones(len(values))
            for _ in range(4):
                xt = X.T*weight
                normal = xt@X
                if np.linalg.cond(normal)>400.:
                    break
                theta = np.linalg.solve(normal,xt@values)
                weight = 1./np.hypot(1.,(X@theta-values)/WIDTH)
            else:
                # Reject a rank-deficient fit or a long unsupported extrapolation.
                leverage = np.einsum("ij,ji->i",target,np.linalg.solve(normal,target.T))
                estimate.append((target@theta,leverage))
        if len(estimate)!=2:
            continue
        prediction = np.stack([a for a,_ in estimate],axis=1)
        uncertainty = np.maximum(estimate[0][1],estimate[1][1])
        ok = (uncertainty<=1.) & np.isfinite(prediction).all(axis=1)
        held[test] = ok
        error[test] = np.where(ok[:,None],measured[test]-prediction,0.)
    return held, error


def inspect(uv, axis, measured, valid):
    """Persistent residual is bounded by the smaller of the two same-sign errors."""
    n = len(uv)
    need(uv.shape==(n,2) and uv.dtype.kind in "iu" and axis.shape==(n,)
         and measured.shape==valid.shape==(n,2) and valid.dtype==bool
         and np.isfinite(measured[valid]).all() and np.all(np.isin(axis,[0,1,2])),
         "invalid_half_samples")
    both = valid.all(axis=1)
    drift, persistent = np.zeros(n), np.zeros(n)
    checked = np.zeros(n,bool)
    drift[both] = abs(measured[both,0]-measured[both,1])/np.sqrt(2.)
    for face in np.unique(axis):
        ids = np.flatnonzero(axis==face)
        if both[ids].sum()<10:
            continue
        held,err = residuals(uv[ids],measured[ids],both[ids])
        consensus = held & (err[:,0]*err[:,1]>0.)
        checked[ids] = held
        persistent[ids[consensus]] = np.minimum(abs(err[consensus,0]),abs(err[consensus,1]))
    return Audit(drift,persistent,checked)


def gather(interior,ev,cam):
    """Reconstruct pixel indices; assert the selected original codes exactly."""
    ray = interior.ray
    uv = ray[:,:2]*[cam['fx'],cam['fy']]+[cam['cx'],cam['cy']]
    pts = np.rint(uv).astype(np.int64)
    x,y=pts.T
    q,ok = ev.observed
    need(len(x) and np.allclose(uv,pts,atol=1e-6,rtol=0.) and
         np.all((x>=0)&(x<q.shape[1])&(y>=0)&(y<q.shape[0])) and
         ok[y,x].all() and np.array_equal(q[y,x]/64.-cam['d_cx'],interior.code),
         "not_native")
    codes = ev.med[1:3,y,x].T
    valid = ev.pairs[1:3,y,x].T & (codes>0) & (codes<6144)
    return inspect(pts,ray[:,3].astype(int),codes/64.-cam['d_cx'],valid)


def weighted(interior,audit,method):
    factor=audit.factor(method)
    original=interior.inverse_sigma
    need(factor.shape==original.shape and np.all((factor>0.) & (factor<=1.)),
         "bad_factor")
    need(np.any(factor<1.-1.e-8),"no_changed_weight")
    # Dataclass replacement preserves every measured code, ray and group.
    return replace(interior, inverse_sigma=original*factor)
