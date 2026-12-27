"""A confidence ellipsoid for the already accepted local fit.

Re-sampling an edge can replace a good fit with a different equally plausible
edge of the print. In this variant the existing station estimate stays the
centre of its local likelihood. The Q6, floor and contour Jacobians supply
the correlated precision. Dense registration is the only *new* gradient.
"""
import cv2
import numpy as np
from ...panels import need


def factor(view):
    e, g, w, soft = view.packet.linearize(view.pose, (1.,1.,1.))
    h = (g.T * (w*w / np.hypot(1., e/soft))) @ g
    need(np.all(np.isfinite(h)), "invalid_information")
    # A vanishingly small diagonal only protects the numerical square root.
    return np.linalg.cholesky(h+1.e-10*np.eye(9)).T


def displacement(first, now, order):
    a, b = first.displacement(), now.displacement()
    baseline = first.cam["baseline_mm"]
    dx = now.center[:2]/b-first.center[:2]/a
    theta = cv2.Rodrigues(now.axes.T @ first.axes)[0].ravel()
    size = now.side/b-first.side/a
    residual = np.r_[dx, baseline*(1./b-1./a), theta, size]
    # Left increments of exp(theta) on SO(3), inverse left Jacobian.
    skew = np.cross(theta, np.eye(3)).T
    norm = np.linalg.norm(theta)
    need(norm < .20, "large_local_rotation")
    coeff = (1./12. if norm < 1.e-4 else
             (1.-.5*norm/np.tan(.5*norm))/(norm*norm))
    jac = np.eye(9)
    jac[3:6,3:6] += -.5*skew + coeff*(skew@skew)
    jac[6:, 2] = now.side/baseline
    jac[6:, 6:] = np.eye(3)[:, order]/b
    return residual, jac


def linearize(view, factor, pose, order):
    dx, jac = displacement(view.pose, pose, order)
    error = factor @ dx
    j = factor @ jac
    # View-level robust influence. One bad tangent cannot dominate a set
    # of physically consistent observations merely because its image is big.
    q = np.sqrt(1. + (error @ error)/9.)
    return (j.T @ j)/q, (j.T @ error)/q, 9.*(q-1.)
