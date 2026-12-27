"""Direct print graph -> orthographic metric closure, using geometry only.

For each camera form the exact projection of the three observed 3-D edge
vectors onto the two-dimensional plane normal to the central ray. Their
normalized outer products sum to I_2, independently of pose. This invariant
is linear in the three inverse squared side lengths. It avoids averaging
individually weak recovered depths and requires no cross-shot translation.
"""
from dataclasses import dataclass
import numpy as np

from .... import measure
from ....joint import lines
from ....optics.projective import Pose
from ....panels import need
from ....quality.repeat_projection import MAX_MOVE_PX, movement

# Frobenius-orthonormal basis: identity, differential scale and shear.
T = np.array([[[1,0],[0,1]], [[1,0],[0,-1]], [[0,1],[1,0]]], float)/np.sqrt(2.)
GOAL = np.array([np.sqrt(2.), 0., 0.])
ARMS = ("gram", "propagated", "tracefree")


@dataclass(frozen=True)
class Item:
    spans: np.ndarray
    design: np.ndarray
    covariance: np.ndarray

    @classmethod
    def read(cls, model, cam):
        pose = Pose.read(model["corners"], cam)
        order = [1,2,0] if pose.side[1] >= pose.side[2] else [2,1,0]
        sizes = pose.side[order]
        need(np.allclose(model["dims"], sizes) and sizes[0] > 1.08*sizes[1],
             "ambiguous_axis")
        line = pose.center - [.5*cam["baseline_mm"],0.,0.]
        radius = np.linalg.norm(line)
        line /= radius
        horizontal = np.cross([0.,1.,0.],line)
        horizontal /= np.linalg.norm(horizontal)
        tangent = np.stack([horizontal, np.cross(line,horizontal)])
        # This is a true projection of the fitted physical vectors. There
        # is no weak-perspective approximation to the original image.
        p = tangent @ (pose.axes[order].T * sizes)
        a = np.einsum("ij,kil,lj->kj",p,T,p)
        need(np.allclose(a @ (1./sizes**2), GOAL,atol=1.e-5), "invalid_edge_metric")
        # Delta method for sampling quantization. Independent endpoint
        # errors, plus a common depth term from stereo. Correlated pixels
        # cannot cause confidence to grow with the image area.
        f = np.sqrt(cam["fx"]*cam["fy"])
        pixel_mm = radius/f
        variance = pixel_mm**2 * 2./12.
        j = 2.*np.einsum("kil,lj->kij",T,p)/(sizes**2)
        cov = variance * (j.reshape(3,-1) @ j.reshape(3,-1).T)
        disparity = cam["fx"]*cam["baseline_mm"]/pose.center[2]
        # One unknown within a raw disparity-cell interval in each
        # direction, before introducing any additional confidence.
        cov[0,0] += 8.*(2./12.)/disparity**2
        return cls(sizes, a, cov)


def solve(items, method):
    need(method in ARMS and len(items)>=2, "insufficient_direct_views")
    sizes = np.stack([row.spans for row in items])
    need(np.ptp(np.log(sizes),axis=0).max()<np.log(1.18), "inconsistent_rigid_spans")
    # Conditioning unit, not a shape estimate.
    unit = np.exp(np.mean(np.log(sizes), axis=0))
    # Unknown x_i = unit_i^2 / length_i^2 is dimensionless.
    a = np.stack([t.design / unit**2 for t in items])
    k = a.reshape(-1,3)
    need(np.linalg.cond(k) <= 100., "unobservable_metric_rows")
    if method == "gram":
        solution = np.linalg.lstsq(k,np.tile(GOAL,len(items)),rcond=None)[0]
    elif method == "propagated":
        factor = np.linalg.cholesky(np.stack([v.covariance for v in items]))
        design = np.linalg.solve(factor,a)
        target = np.linalg.solve(factor,np.tile(GOAL,(len(items),1))[...,None])[...,0]
        weight = np.ones(len(items))
        for _ in range(12):
            m = (design * weight[:,None,None]).reshape(-1,3)
            b = (target * weight[:,None]).ravel()
            solution = np.linalg.lstsq(m,b,rcond=None)[0]
            distortion = np.linalg.norm(design@solution-target,axis=1)
            weight = 1./np.sqrt(np.hypot(1.,distortion/np.sqrt(3.)))
    else:
        # Trace-free rows remove any common physical scale. Recover that
        # scale in a separate one-parameter least squares using the trace.
        _,vals,vt = np.linalg.svd(a[:,1:].reshape(-1,3),full_matrices=False)
        need(vals[1] > 1.e-3*vals[0] and vals[1] > 2.*vals[2], "uninformative_aspect")
        shape = vt[-1]
        traces = a[:,0] @ shape
        solution = shape * GOAL[0] * traces.sum() / (traces @ traces)
    need(np.all(np.isfinite(solution)) and np.all(solution>0.), "nonphysical_metric")
    lengths = unit / np.sqrt(solution)
    need(lengths[0] >= lengths[1] and np.isfinite(lengths).all(), "axis_flip")
    return lengths


def support(model, spans, cam):
    """A compatibility test at the current pose; no live measurement release."""
    xyz = np.asarray(model["corners"],float)
    shift = movement(xyz,spans,cam)
    need(shift <= MAX_MOVE_PX, "unsupported_projection_shift")
    v = Pose.read(xyz,cam)
    order = [1,2,0] if v.side[1]>=v.side[2] else [2,1,0]
    facing = lines.facing(xyz,cam)
    anchor = np.where(facing[0],0.,np.where(facing[1],1.,.5))
    delta = np.asarray(spans)[np.argsort(order)]-v.side
    new = xyz + ((lines.COEFFICIENTS-anchor)*delta)@v.axes
    return measure.geometry(spans,new,cam), shift
