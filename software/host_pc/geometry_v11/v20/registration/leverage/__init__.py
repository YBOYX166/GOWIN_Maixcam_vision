"""Estimate what a second stereo pose actually resolves.

This is a counterfactual calculation with fitted vertices, not fresh pixels.
Treat the projection of each binocularly visible vertex as one noisy point,
eliminate the nuisance rigid motion of each acquisition, then compare the
remaining metric information ellipsoids in common log-length coordinates.
"""
from dataclasses import dataclass

import numpy as np

from ....joint import lines
from ....optics import projective
from ....panels import need
from .. import gram

ARMS = ("schur", "novelty", "aspect")
IDENTITY = np.eye(3)
# Orthonormal shape coordinates (drop the uniform scale direction).
CONTRAST = np.array([[1.,-1.,0.],[1.,1.,-2.]])/np.sqrt([[2.],[6.]])


def physical_jacobian(pose, order):
    """Pixel derivatives at fixed lengths for the three translations.

    Pose.differential changes length as well as distance in its disparity
    column. Compensate exactly before eliminating translation and rotation.
    The remaining columns are in units of log L, log W, log H.
    """
    points, jac, _ = pose.differential()
    _, image = projective.optical(pose.cam, points, jac)
    image[...,2] += image[...,6:] @ (pose.side/pose.cam["baseline_mm"])
    image[...,6:] = image[...,6:][...,order]*(pose.side[order]/pose.displacement())
    return image


def precision(points):
    """Unit localization variance per coordinate. No artificial hidden points."""
    j = np.asarray(points).reshape(-1,9)
    free = j[:,:6]
    shape = j[:,6:]
    coeff, _, rank, _ = np.linalg.lstsq(free,shape,rcond=None)
    need(rank==6,"ambiguous_rigid_pose")
    q = shape - free @ coeff
    val = np.linalg.svd(q, compute_uv=False)
    need(val[-1]>1.e-8*val[0] and val[0]>0., "unmeasured_axis")
    return q.T @ q


@dataclass(frozen=True)
class Observation:
    spans: np.ndarray
    p: np.ndarray

    @classmethod
    def read(cls, model, cam):
        pose = projective.Pose.read(model["corners"], cam)
        order = [1,2,0] if pose.side[1]>=pose.side[2] else [2,1,0]
        dims = pose.side[order]
        need(np.allclose(dims,model["dims"]) and dims[0]>1.08*dims[1],
             "ambiguous_axis")
        visible = np.unique(np.array([edge[:2] for edge in lines.visible(pose.points(),cam)]))
        need(len(visible)>=6, "one_visible_plane")
        j = physical_jacobian(pose,order)
        return cls(dims,precision(j[:,visible]))


def excess(current, neighbor):
    """Only transfer precision exceeding the current directional precision.

    C = LL^T. In current-whitened coordinates, one unit of information
    per direction is already available. Subtract it from each proposed
    direction and stop at zero: equal or weaker views add no strength.
    """
    root = np.linalg.cholesky(current)
    q = np.linalg.inv(root)
    value, vector = np.linalg.eigh(q @ neighbor @ q.T)
    delta = np.maximum(value-1.,0.)
    delta[delta <= 1.e-10] = 0.
    modes = root @ vector
    return (modes*delta) @ modes.T


def solve(items, method):
    need(method in ARMS and len(items)>1, "no_direct_print")
    z = np.log(np.stack([ob.spans for ob in items]))
    need(np.ptp(z,axis=0).max() < np.log(1.18), "inconsistent_rigid_spans")
    project = CONTRAST if method=="aspect" else IDENTITY
    # Marginalize the scale for the contrast trial. Conditional precision
    # on a known scale would incorrectly give a weak view extra confidence.
    p = [np.linalg.inv(project @ np.linalg.inv(i.p) @ project.T) for i in items]
    total = p[0].copy()
    rhs = np.zeros(len(project))
    for other, change in zip(p[1:],z[1:]-z[0]):
        contribution = other if method=="schur" else excess(p[0],other)
        total += contribution
        rhs += contribution @ (project @ change)
    delta = project.T @ np.linalg.solve(total,rhs)
    need(np.isfinite(delta).all() and np.max(abs(delta))<np.log(1.18),
         "inconsistent_rigid_spans")
    need(np.linalg.norm(delta)>1.e-10,"no_new_direction")
    out = items[0].spans*np.exp(delta)
    need(out[0]>=out[1], "axis_flip")
    return out


def evaluate(items, method, model, cam):
    spans = solve(items,method)
    return gram.support(model, spans, cam)
