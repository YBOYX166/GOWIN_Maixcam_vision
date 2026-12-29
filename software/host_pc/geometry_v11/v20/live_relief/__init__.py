"""Visible, measured surfaces while a three-pose acquisition is in progress.

Use the existing lock and support plane. Only 4 or 8-pixel spaced *native*
Q6 rays enter the fit. The other eye's field of view, reliability and depth
are checked again on the current exposure. No silhouette completion, box
dimensions, depth-map edits, identity or authority to measure.
"""
from dataclasses import dataclass

import numpy as np

from ...panels import need, rays, unit
from .. import hd_probe, wire

MIN = 24


def line(x, z, weight):
    """Weighted least squares with a well-defined singularity test."""
    total = weight.sum()
    need(total >= 3, "few_inliers")
    mean = weight @ x / total
    centered = x-mean
    scatter = (weight*centered) @ centered
    need(scatter > 1.e-10, "no_horizontal_extent")
    slope = ((weight*centered) @ z) / scatter
    return np.array([slope, weight @ z/total - mean*slope])


def fit(x, z):
    need(len(x)>=MIN and np.ptp(x)>.012, "thin_wall")
    w = np.ones_like(x)
    for width in (.35,.22,.14,.12):
        m = line(x,z,w)
        error = m[0]*x+m[1]-z
        w = 1./(1.+(error/width)**2)
    return m


def predict(models, u):
    if len(models)==1:
        return np.zeros(u.shape, np.int8), models[0][0]*u+models[0][1]
    a, b = models
    left,right = a[0]*u+a[1], b[0]*u+b[1]
    return (right<left).astype(np.int8), np.minimum(left,right)


def partition(u, d):
    """Compare a wall with a *visible* convex corner. No forced right angle.

    Once the table is level, each vertical wall is affine in u = X / Z.
    The visible front of a convex corner has the lower inverse depth of
    the two extrapolated walls. Prefix moments propose a split, then fit
    both planes robustly and reject a split that one plane explains.
    """
    one = (fit(u,d),)
    if len(u)<2*MIN:
        return one
    order = np.argsort(u)
    x,z = u[order],d[order]
    base = x.mean()
    x = x-base
    moments = np.cumsum([x,z,x*x,x*z,z*z],axis=1)
    end = moments[:,-1:]
    n = np.arange(MIN,len(x)-MIN+1)
    left = moments[:,n-1]

    def loss(arr, count):
        sx,sz,sxx,sxz,szz = arr
        sq = sxx-sx*sx/count
        gain = (sxz-sx*sz/count)**2/np.maximum(sq,1.e-12)
        return np.where(sq>1.e-9,szz-sz*sz/count-gain,np.inf)

    split = int(n[np.argmin(loss(left,n)+loss(end-left,len(x)-n))])
    a,b = order[:split],order[split:]
    if min(np.ptp(u[a]),np.ptp(u[b]))<=.012:
        return one
    try:
        pair = fit(u[a],d[a]), fit(u[b],d[b])
    except ValueError:
        return one
    v,w = pair
    if not v[0]>w[0] or abs(unit(v)@unit(w))>.25:
        return one
    side, envelope = predict(pair,u)
    if min(np.sum(side==0),np.sum(side==1))<MIN:
        return one
    cost = lambda z: np.mean(np.log1p(((d-z)/.14)**2))
    return pair if cost(envelope)<.68*cost(predict(one,u)[1]) else one


@dataclass(frozen=True)
class Surface:
    """Points stay attached to the original ray; never infer hidden faces."""
    shape: tuple
    camera: tuple
    x: np.ndarray
    y: np.ndarray
    side: np.ndarray
    beam: np.ndarray
    estimated: np.ndarray
    initial: np.ndarray
    slopes: tuple
    groups: tuple

    def errors(self,q,conf):
        """Never censor an outlier with its own residual before scoring."""
        need(q.shape==conf.shape==self.shape and q.dtype==np.uint16
             and conf.dtype==np.uint8,"wrong_q6")
        current = q[self.y,self.x]
        good = wire.reliable(current, conf[self.y,self.x])
        now = current.astype(float)/64.
        good &= (now-self.camera[0]>2.) & (self.x-now>=5)
        return good, now, now-self.estimated

    def confirm(self,q,conf):
        good, now, error = self.errors(q,conf)
        for ids in self.groups:
            residual = np.abs(error[ids][good[ids]])
            need(len(residual)>=max(12,len(ids)*.50) and
                 np.count_nonzero(residual<.32)>=.70*len(residual) and
                 np.median(residual)<.22,"surface_conflict")
        usable = good & (np.abs(error)<.32)
        return usable, now

    def points(self,q,conf):
        """The fitted plane smooths geometry only at currently supported rays."""
        active, raw = self.confirm(q,conf)
        c,fb = self.camera
        beam = self.beam[active]
        return dict(pixels=np.column_stack((self.x[active],self.y[active])),
                    side=self.side[active],
                    native_mm=beam*(fb/(raw[active]-c))[:,None],
                    surface_mm=beam*(fb/(self.estimated[active]-c))[:,None],
                    metric_authorized=False,visible_only=True)


def build(cam,down,mask,q,conf):
    """Use isolated sample positions for fitting and rendering.

    mask indexes grid centres in the trigger frame. Only the first grid
    informs the wall equations. The second grid is shifted by a quarter
    stride. It must support the result independently at the same time.
    """
    cam = hd_probe.camera(cam)
    size = cam["height"],cam["width"]
    step = 8 if size==hd_probe.HD else 4
    need(q.shape==conf.shape==size and q.dtype==np.uint16 and conf.dtype==np.uint8,
         "invalid_frame")
    need(mask.shape==(size[0]//step,size[1]//step) and mask.dtype==np.bool_,"mask_shape")
    down = unit(np.asarray(down,float))
    need(down.shape==(3,) and down[1]>.72 and abs(down[0])<.25,"support_slope")
    right = unit(np.array([1.,0.,0.])-down[0]*down)
    forward = np.cross(right,down)
    orient = np.stack((right,down,forward))
    row,col = np.nonzero(mask)
    need(2*MIN<=len(row)<=mask.size//2,"ambiguous_foreground")

    def cloud(offset):
        x = col*step+step//2+offset
        y = row*step+step//2-offset
        raw = q[y,x]
        d = raw.astype(float)/64.
        ok = wire.reliable(raw,conf[y,x]) & (d-cam["d_cx"]>2.) & (x-d>=5.)
        x,y,d = x[ok],y[ok],d[ok]
        need(len(x)>=MIN,"few_rays")
        beam = rays(np.column_stack((x,y)),cam)
        r,v,z = (beam @ orient.T).T
        need(z.min()>.15,"behind")
        return x,y,beam,r/z,v/(d-cam["d_cx"]),z,d

    _,_,_,u,yworld,z,d = cloud(0)
    top, low = np.percentile(yworld,[5.,95.])
    span = low-top
    need(span*cam["fx"]*cam["baseline_mm"]>10.,"flat")
    belt = (yworld>top+.14*span)&(yworld<low-.06*span)
    models = partition(u[belt],(d[belt]-cam["d_cx"])/z[belt])
    x,y,beam,u,yworld,z,d = cloud(step//4)
    side, norm = predict(models,u)
    expected = norm*z+cam["d_cx"]
    # Only show the interior band actually measured, including its
    # mismatches in the independent support test. Use model depth here
    # so a bad raw value cannot remove itself from the residual sample.
    keep = (expected>cam["d_cx"]+2.) & (expected<96.) & (x-expected>=5.)
    position = yworld*(d-cam["d_cx"])/np.maximum(expected-cam["d_cx"],.01)
    keep &= (position>top+.14*span)&(position<low-.06*span)
    groups = tuple(np.flatnonzero(side[keep]==i) for i in range(len(models)))
    for ids in groups:
        need(len(ids)>=MIN and np.ptp(x[keep][ids])>=3*step and np.ptp(y[keep][ids])>=3*step,
             "insufficient_area")
    surface = Surface(size,(cam["d_cx"],cam["fx"]*cam["baseline_mm"]),
                      x[keep],y[keep],side[keep],beam[keep],expected[keep],d[keep],models,groups)
    surface.confirm(q,conf)
    return surface
