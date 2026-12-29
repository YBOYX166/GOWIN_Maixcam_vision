"""Analytical differentiation of the existing two-view corner fit.

The objective, units, robust loss, normalization and bounds are those of
joint.bundle.adjust at one iteration. No sample is added by this Jacobian.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from .. import measure
from ..panels import need
from ..joint import bundle, lines
from . import projective as geo


class Linearization:
    def __init__(self,chart,eyes,q,mask,start):
        self.local = bundle.Local(chart,start)
        self.cam = chart.cam
        self.edges = lines.extract(eyes,start,self.cam,4.)
        self.points = bundle.quantized_observations(self.cam,start,q,mask)
        self.last = self.pair = None

    def value(self,x):
        if self.last is not None and np.array_equal(x,self.last):
            return self.pair
        loc = self.local
        matrix, diff = cv2.Rodrigues(x[3:6]*loc.rad)
        rot = diff.reshape(3,3,3)*loc.rad
        dv = np.einsum("ij,kaj->iak", loc.axes, rot)
        axes = loc.axes@matrix.T
        length = loc.sizes+loc.scale*x[6:]
        center = loc.center*(1.+loc.delta*x[2]/loc.center[2])+np.array([*x[:2],0.])*loc.scale
        pose = geo.Pose(center,axes,length,self.cam)
        pts = pose.points()
        jac = np.zeros((8,3,9))
        jac[:,:,:2] = np.eye(3)[:,:2]*loc.scale
        jac[:,:,2] = loc.center*(loc.delta/loc.center[2])
        jac[:,:,3:6] = np.einsum("ki,iaj->kaj",geo.BITS*length,dv)
        jac[:,:,6:] = loc.scale*axes.T*geo.BITS[:,None,:]
        uv, grad = geo.optical(self.cam,pts,jac)
        edge, a = geo.strokes(self.edges,uv,grad)
        depth, b = geo.native(pose,self.points,pts,jac,dv)
        prior = loc.prior(x,pts)
        c = np.zeros((len(prior),9))
        c[:3,3:6] = np.cross(dv[0].T,loc.chart.n*loc.relation).T/.0087
        c[3] = loc.chart.n@jac[::2].mean(0)/max(3.,.007*loc.center[2])
        c[4,2] = 1./.22
        c[5:7,:2] = np.eye(2)/3.
        c[7:10,3:6] = np.eye(3)/(.10*loc.width)
        c[10:,6:] = np.eye(3)/5.
        v = np.concatenate([(edge/self.edges.spread).ravel(),depth*self.points.inverse_sigma,prior])
        j = np.vstack(((a/self.edges.spread[:,None]).reshape(-1,9),b*self.points.inverse_sigma[:,None],c))
        self.last = x.copy()
        self.pair = v,j
        return v,j


def adjust(chart,eyes,q,mask,box,*,require_two_walls=False):
    start = np.asarray(box["corners"])
    op = Linearization(chart,eyes,q,mask,start)
    # bootstrap.evaluate requires both vertical faces. These counts are
    # fixed at the original rays and returned unchanged as metrics["tiles"].
    if require_two_walls:
        need(min(op.points.counts[1:]) >= 3, "unverified_short_side")
    model = op.local
    lower = -np.r_[6., 6., min(.65, .06*model.center[2]/model.delta),
                   np.repeat(.12*model.width,3), np.minimum(.14*model.sizes/model.scale,12.)]
    # Scipy may rescale inputs in-place for a robust loss, so hand it copies.
    result = least_squares(lambda x:op.value(x)[0].copy(), np.zeros(9),
                           jac=lambda x:op.value(x)[1].copy(), bounds=(lower,-lower),
                           loss="soft_l1", f_scale=.6, x_scale="jac", max_nfev=30,
                           ftol=1.e-5, xtol=1.e-5)
    need(result.success and not result.active_mask.any(),"not_converged")
    c = model.model(result.x)
    pts, edges, cam = op.points, op.edges, op.cam
    uv0, uv1 = lines.projection(start,cam), lines.projection(c,cam)
    output = measure.geometry(lines.basis(c)[1][[1,2,0]],c,cam)
    return output,dict(lines=int(len(np.unique(edges.edges,axis=0))),tiles=pts.counts,
                       native_before_px=float(np.median(abs(pts.error(start,cam)))),
                       native_after_px=float(np.median(abs(pts.error(c,cam)))),
                       optical_before_px=float(np.median(abs(edges.distance(uv0)))),
                       optical_after_px=float(np.median(abs(edges.distance(uv1)))),
                       pixel_shift=float(np.linalg.norm(uv1-uv0,axis=2).max()),
                       correction=result.x.tolist())
