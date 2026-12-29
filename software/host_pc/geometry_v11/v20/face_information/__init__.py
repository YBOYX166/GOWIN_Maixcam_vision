"""Geometry-only cross-view proposals with measured face information.

Fit is conditional on print cycles. Each view keeps its own ground, images,
motion and depth. This branch cannot release measurements or identify objects.
"""
import numpy as np

from ...joint import bundle, lines
from ...optics import projective
from ...panels import need
from ..registration import gram, leverage
from ..triad import triangles

METHODS=("slope","relative","absolute")


def depth_jacobian(pose,interior,order):
    """Use the same fixed-length translations and log-side columns as leverage.

    The unmodified optical transform's disparity step also rescales every
    side. Remove that component *before* eliminating independent nuisance
    pose directions. Never alter the measured Q6 code.
    """
    points,jac,axes=pose.differential()
    residual,depth=projective.native(pose,interior,points,jac,axes)
    need(np.isfinite(depth).all() and np.isfinite(residual).all(),"nonfinite_face")
    depth[:,2]+=depth[:,6:]@(pose.side/pose.cam["baseline_mm"])
    depth[:,6:]=depth[:,6:][:,order]*(pose.side[order]/pose.displacement())
    return depth


def profile(depth,axis,weights,method):
    """Whiten and project out zero, one or several unknown offset columns."""
    depth=np.asarray(depth,float)
    w=np.asarray(weights,float)
    axis=np.asarray(axis)
    need(method in METHODS and depth.shape==(len(axis),9) and w.shape==axis.shape
         and len(axis)>0 and np.isfinite(depth).all() and np.isfinite(w).all()
         and np.all(w>0) and np.all(np.isin(axis,[0,1,2])), "invalid_depth_rows")
    j=depth*w[:,None]
    if method=="absolute":
        return j
    # Orthogonal projection in whitened coordinates. One column for
    # every observed face removes independent additive face biases.
    labels=axis if method=="slope" else np.zeros_like(axis)
    for key in np.unique(labels):
        sel=labels==key
        u=w[sel]/np.linalg.norm(w[sel])
        j[sel]-=u[:,None]*(u@j[sel])
    return j


def observations(model,cam,q,valid):
    """Return only log-side means and three 3x3 information matrices."""
    ref=leverage.Observation.read(model,cam)
    p=projective.Pose.read(model["corners"],cam)
    xyz=p.points()
    order=[1,2,0] if p.side[1]>=p.side[2] else [2,1,0]
    interior=bundle.quantized_observations(cam,xyz,q,valid)
    active=interior.ray[:,3].astype(int)
    # At most one observation per occupied 7x7 tile. Reuse the original
    # within-face dispersion, incidence and cap on independent observations.
    visible=np.unique(np.array([ab[:2] for ab in lines.visible(xyz,cam)]))
    points=leverage.physical_jacobian(p,order)[:,visible].reshape(-1,9)
    depth=depth_jacobian(p,interior,order)
    estimates={}
    for name in METHODS:
        native=profile(depth,active,interior.inverse_sigma,name)
        precision=leverage.precision(np.concatenate((points,native)))
        need(np.isfinite(precision).all(),"unobservable")
        estimates[name]=leverage.Observation(ref.spans,precision)
    return estimates


def propose(uid,graph,models,information,cam,method):
    cycles=triangles(uid,graph)
    need(method in METHODS and cycles,"no_direct_cycle")
    others=sorted({w for pair in cycles for w in pair})
    keys=[uid,*others]
    need(all(k in information for k in keys),"missing_face_information")
    records=[information[k][method] for k in keys]
    dims=leverage.solve(records,"novelty")
    return gram.support(models[uid],dims,cam)
