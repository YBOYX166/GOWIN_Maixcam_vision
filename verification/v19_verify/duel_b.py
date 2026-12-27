"""Gravity-chart cuboid estimator for the independent B development arm.

The horizon and camera height are obtained from measured floor disparity. A
candidate wall is intersected with that plane, never with a supplied range or
a size prior. A fold may lead to a second wall, or to the back edge of a lid.
The native observations on all visible faces and the two perspective images
are then fitted as a single rigid body with a soft support-plane factor.
"""
import numpy as np
import cv2
from scipy.optimize import least_squares

from geometry_v11 import burst, field_corner, measure, panels
from geometry_v11.joint import lines
from geometry_v11.optics import bootstrap, native, support
from geometry_v11.panels import need
from geometry_v11.quality import visibility, solid_evidence


def _edge_energy(values):
    """Integrate a common transition polarity. Never use a brighter single eye."""
    mutual = np.minimum(abs(values[0]), abs(values[1])) * (values[0] * values[1] > 0.)
    vote = np.sqrt(np.minimum(36., mutual)) * np.sign(values[0])
    return np.maximum(np.maximum(0., vote).mean(-1), np.maximum(0., -vote).mean(-1))


def _peaks(grid, energy, ok, gap, cap=4):
    pos = np.r_[True, energy[1:] >= energy[:-1]] & np.r_[energy[:-1] >= energy[1:], True]
    keep = []
    for i in np.argsort(-np.where(ok & pos, energy, 0.)):
        if len(keep) >= cap or not ok[i] or not pos[i] or energy[i] < 1.:
            break
        if not any(abs(grid[i]-x) < gap for x, _ in keep):
            offset = 0.
            if 0 < i < len(grid)-1:
                a, b, c = energy[i-1:i+2]
                offset = .5*(grid[i+1]-grid[i])*(c-a)/max(1.e-6, 2.*b-a-c)
            keep.append((grid[i]+offset, energy[i]))
    return keep


def _chart_rims(chart, ev, p):
    """Natively levelled rays. Horizontal edges are straight in elevation."""
    span = p.right-p.left
    pad = min(45., max(14., .12*span))
    x = np.arange(p.left-pad, p.right+pad, .5)
    a = p.at(x)
    need(a.min() > 1., "wall_out_of_range")
    mm_px = chart.B/p.intercept
    z = np.arange(-8.*mm_px, p.height*1.5, .5*mm_px)
    need(32 < len(z) < 2304, "unresolved_vertical_extent")
    # Avoid allocating a full extrapolated 3D cloud.
    heights = np.linspace(.12, .91, 57)*p.height
    xh = np.linspace(p.left, p.right, 79)[5:-5]
    def derivative(position, elevation, vertical):
        delta = []
        for eye, img in enumerate(ev.eyes):
            q = p.at(position)
            y = (chart.h-elevation[:, None])*q/chart.B
            dx, dy = (1.25, 0.) if vertical else (0., 1.25)
            f, v = chart.sample(img, position+dx, y+dy, q, eye)
            g, w = chart.sample(img, position-dx, y-dy, q, eye)
            delta.append((f-g)*(v & w))
        return np.asarray(delta)
    vertical = _edge_energy(derivative(x, heights, True).transpose(0,2,1))
    levels = _edge_energy(derivative(xh, z, False))
    width = max(12., .175*span)
    outer = [_peaks(x, vertical, abs(x-x0) < width, 3., 3) for x0 in (p.left, p.right)]
    bottom = _peaks(z, levels, abs(z) < 4.*mm_px, 2.*mm_px, 1)
    sky = _peaks(z, levels, (z > .70*p.height) & (z < 1.36*p.height), 2.5*mm_px, 5)
    need(all(outer) and sky and bottom, "no_joint_floor_and_cap")
    (xl, sl), (xr, sr) = [e[0] for e in outer]
    need(xr-xl >= 44. and min(sl,sr) >= 1.9 and sky[0][1] > 2.1 and
         bottom[0][1] > 1.8, "weak_boundary")
    hinges = _peaks(x, vertical, (x > xl+10.) & (x < xr-10.), 4., 7)
    return (xl, xr), hinges, bottom[0], sky


def _uv(c, cam):
    """Vectorized, rectified projection with the right camera's own centre."""
    h = c[..., 2]
    uv = c[..., :2]/np.maximum(1., h[..., None])*[cam["fx"], cam["fy"]]+[cam["cx"],cam["cy"]]
    right = uv.copy()
    right[..., 0] -= cam["fx"]*cam["baseline_mm"]/np.maximum(1.,h)+cam["d_cx"]
    return np.stack((uv,right))


def _edge_scores(eyes, cam, vertices, pairs):
    """Joint left/right energy sampled over matching *physical* 3D locations."""
    pairs = np.asarray(pairs)
    t = np.linspace(.08, .92, 23)[:, None]
    rim = vertices[:,pairs]
    uv = _uv(rim,cam)
    vec = uv[..., 1, :]-uv[..., 0, :]
    length = np.linalg.norm(vec,axis=-1)
    unit = vec[..., ::-1]*[-1.,1.]/np.maximum(1.,length[...,None])
    pos = _uv(rim[:,:,0,None]*(1.-t)+rim[:,:,1,None]*t,cam)
    h, w = eyes[0].shape
    near = np.all((pos>2.)&(pos<[w-3.,h-3.]),axis=(0,-1))
    samples = []
    for img,center,normal in zip(eyes,pos,unit):
        def look(xy):
            f = xy.astype("f").reshape(-1,xy.shape[-2],2)
            return cv2.remap(img,f,None,cv2.INTER_LINEAR).astype(float).reshape(xy.shape[:-1])
        samples.append(look(center+1.5*normal[:,:,None])-look(center-1.5*normal[:,:,None]))
    scores = _edge_energy(np.asarray(samples)*near[None])
    return scores*(length.min(0)>3.5)


def _lid(chart, ev, wall, x, foot, sky):
    """Ray/floor intersections supply the scale. Search actual transverse depth."""
    f, b = chart.F, chart.B
    lo, hi = x
    da = wall.at(np.array(x))
    a = da * (chart.h-foot[0])/chart.h
    base = (np.array(x)[:,None]*chart.u+f*chart.t)*b/a[:,None]-chart.h*chart.n
    broad = base[1]-base[0]
    rear = np.cross(chart.n, broad)
    rear *= np.sign(rear@chart.t)/np.linalg.norm(rear)
    # A view from outside the front width belongs to the two-wall hypothesis.
    near_width = -base[0]@broad / (broad@broad)
    need(-.08 < near_width < 1.08, "visible_side")
    top = [s for s in sky if s[0] < chart.h and s[1] >= .5*sky[0][1]]
    need(top, "camera_below_lid")
    span = np.geomspace(.08, 2.2, 129)*np.linalg.norm(broad)
    h = np.repeat([(s[0]-foot[0])*chart.h/(chart.h-foot[0]) for s in top],len(span))
    d = np.tile(span,len(top))
    v = (base[0] + lines.COEFFICIENTS[None,:,0,None]*h[:,None,None]*chart.n
         + lines.COEFFICIENTS[None,:,1,None]*broad + lines.COEFFICIENTS[None,:,2,None]*d[:,None,None]*rear)
    uv = _uv(v,chart.cam)
    diff = uv[:,:,3]-uv[:,:,1]
    normal = diff[...,::-1]*[-1.,1.]/np.maximum(1., np.linalg.norm(diff,axis=-1)[...,None])
    gap = abs(np.sum((uv[:,:,5]-uv[:,:,1])*normal,axis=-1))
    ok = np.all((uv>1.) & (uv<[638.,478.]),axis=(0,2,3)) & (gap.min(0)>3.75)
    energy = _edge_scores(ev.eyes,chart.cam,v,[(0,2),(1,3),(5,7),(1,5),(3,7)])
    # Require a common back edge in the two eyes. Reward the transverse runs
    # but avoid a hard dependency on a short or unresolvable far-side segment.
    ok &= (energy[:,:3].min(1)>1.55) & (energy[:,3:].max(1)>1.2)
    score = energy@np.array([.2,.7,1.,.35,.35])
    need(ok.any(), "unresolved_lid")
    i = int(np.argmax(np.where(ok,score,-np.inf)))
    away = ok & (abs(np.log(d/d[i]))>.16)
    need(not away.any() or score[away].max()<score[i]-.3, "competing_lids")
    return v[i], "top", score[i]


def _side(chart, ev, wall, x, hinges, foot, sky):
    """Intersect rays at the floor for both walls with a shared closest corner."""
    lo, hi = x
    f, b = chart.F, chart.B
    q, valid = ev.observed
    rows, cols = np.nonzero(valid & (q>0))
    u, y, a = chart.chart(np.c_[cols,rows],q[rows,cols]/64.)
    inner = ((u>lo+4.) & (u<hi-4.) & (y>max(0.,(chart.h-wall.height)*wall.intercept/b))
             & (y<(chart.h-wall.height*.2)*wall.intercept/b))
    take = np.flatnonzero(inner)
    need(len(take)>45, "no_vertical_native_data")
    take = take[::max(1,len(take)//240)]
    u, a = u[take],a[take]
    candidates, prior = [], []
    for mid,strength in hinges:
        if strength < 1.6:
            continue
        # Parameterize two horizontal axes by the angle of the far-right
        # direction around the middle viewing ray, then intersect each ray.
        yaw = np.linspace(.11, np.pi*.5-.11, 38)-np.arctan(mid/f)
        s, c = np.sin(yaw), np.cos(yaw)
        l, r = s+c*mid/f, c-s*mid/f
        def relative(xx):
            return np.where(xx<mid,(c[:,None]*xx/f+s[:,None])/l[:,None],
                            (c[:,None]-s[:,None]*xx/f)/r[:,None])
        pred = relative(u)
        peak = np.median(a[None,:]/np.maximum(pred,.1),axis=1)
        errors = np.abs(peak[:,None]*pred-a)
        agree = np.mean(np.maximum(0.,1.-(errors/.66)**2),axis=1)
        abc = np.asarray([lo,mid,hi])
        disp = relative(abc)*peak[:,None]
        good = (agree>.46) & (np.min(disp,axis=1)>1.)
        if not good.any():
            continue
        base = (abc[:,None]*chart.u+f*chart.t)*(b/disp[good])[:,:,None]-chart.h*chart.n
        p, o, w = base.transpose(1,0,2)
        for z, rank in sky[:2]:
            if rank < .55*sky[0][1]:
                continue
            h = chart.h-(chart.h-z)*wall.intercept/np.mean(disp[good],axis=1)
            vol = (o[:,None,:] + lines.COEFFICIENTS[None,:,0,None]*h[:,None,None]*chart.n
                   + lines.COEFFICIENTS[None,:,1,None]*(p-o)[:,None,:]
                   + lines.COEFFICIENTS[None,:,2,None]*(w-o)[:,None,:])
            candidates.append(vol)
            prior.append(agree[good])
    need(candidates, "no_orthogonal_hinge")
    vertices = np.concatenate(candidates)
    uv = _uv(vertices,chart.cam)
    ok = np.all((uv>1.) & (uv<[638.,478.]),axis=(0,2,3))
    strengths = _edge_scores(ev.eyes,chart.cam,vertices,[(0,2),(0,4),(1,3),(1,5),
                                                          (0,1),(2,3),(4,5)])
    ok &= (strengths[:,2:4].mean(1)>1.5) & (strengths[:,:2].mean(1)>1.3) & (strengths[:,4:].min(1)>1.15)
    need(ok.any(), "unsupported_contact")
    score = strengths@np.array([.6,.6,.35,.35,.55,.25,.25])+3.*np.concatenate(prior)
    i = int(np.argmax(np.where(ok,score,-np.inf)))
    return vertices[i], "sides", score[i]


def _cold(frames, cam, trace):
    motion = burst.check([(f["raw_left"].copy(),f["raw_right"].copy()) for f in frames])
    need(motion<=1.,"motion")
    ev = native.Evidence(frames)
    chart, _ = support.fit(ev, cam, motion)
    q, valid = ev.observed
    v,u = np.nonzero(valid)
    x,y,a = chart.chart(np.c_[u,v],q[v,u]/64.)
    rise = chart.h*a/chart.B-y
    cloud = field_corner.Cloud(x,y,a,rise).select((rise>7.) & (y>0.) & (a>0.))
    p = bootstrap.planes(chart,cloud)[0]
    ends, hinges, foot, sky = _chart_rims(chart,ev,p)
    proposals = []
    for fn,args in ((_lid,(foot,sky)),(_side,(hinges,foot,sky))):
        try:
            proposals.append(fn(chart,ev,p,ends,*args))
        except measure.NUMERIC as exc:
            trace[fn.__name__] = str(exc)
    need(proposals, "no_supported_ground_model")
    need(len(proposals)==1, "competing_ground_models")
    v, family, response = proposals[0]
    trace.update(mode=family, response=float(response))
    return chart, ev, v, family

def _plane_samples(chart,ev,v):
    """One robust distance sample per on-face spatial support block."""
    cam = chart.cam
    q, stable = ev.observed
    F = chart.F*chart.B
    normal, _ = lines.basis(v)
    uv = _uv(v,cam)[0]
    mask = lines.facing(v,cam)
    samples=[]
    for k,bit in enumerate(lines.BITS):
        if not mask[:,k].any():
            continue
        a,b = lines.BITS[lines.BITS!=bit]
        first = bit if mask[1,k] else 0
        polygon = uv[first + np.array([0,a,a+b,b])]
        margin = np.zeros(q.shape,"u1")
        cv2.fillConvexPoly(margin,np.rint(polygon*16).astype("i"),1,shift=4)
        margin = cv2.distanceTransform(margin,cv2.DIST_L2,3)
        y,x = np.nonzero((margin>=7.) & stable)
        if len(x)<16:
            continue
        rays=panels.rays(np.c_[x,y],cam)
        scale=normal[k]@v[first]
        if abs(scale)<1.:
            continue
        q6 = q[y,x]/64.-cam["d_cx"]
        predicted=F*(rays@normal[k])/scale
        err=q6-predicted
        groups=(x//12)+(y//12)*64
        order=np.argsort(groups)
        blocks=np.split(order,np.flatnonzero(np.diff(groups[order]))+1)
        for ids in blocks:
            if len(ids)<7:
                continue
            chosen=ids[np.argsort(err[ids])[len(ids)//2]]
            if abs(err[chosen])>.8:
                continue
            samples.append((rays[chosen],q6[chosen],first,k))
    need(len(samples)>=5,"missing_depth_patches")
    ray,code,first,k=map(np.asarray,zip(*samples))
    return ray,code,first.astype(int),k.astype(int)


def _bundle(chart,ev,base,trace):
    """A joint regularized solve in the tangent plane, not eight free corners.

    The camera height, horizon and roll can move within their measured
    uncertainty. Each wall shares the same vanishing directions and every
    base vertex lies exactly in the same fitted support plane.
    """
    cam=chart.cam
    axes,dims=lines.basis(base)
    vertical=axes[0]
    need(vertical@chart.n>.95,"unstable_gravity")
    scale=base[:,2].mean()/chart.F
    needed_scale=chart.F*chart.B
    radius=np.linalg.norm(dims)/scale
    def from_parameters(p):
        # Native translation, orientation and sizes all parameterized in
        # image-equivalent pixels to avoid the singularity at axial views.
        size=dims*np.exp(p[6:]*scale/dims)
        rotation=cv2.Rodrigues(p[3:6]/radius)[0]
        axes_new=axes@rotation.T
        center=base.mean(0)+p[:3]*scale
        corners=center+((lines.COEFFICIENTS-.5)*size)@axes_new
        return corners, axes_new
    param=np.zeros(9)
    corners=base
    for radius_px in (4.,2.5):
        line=lines.extract(ev.eyes,corners,cam,radius_px)
        rays,q,first,k=_plane_samples(chart,ev,corners)
        def fun(p):
            v,n=from_parameters(p)
            height=-n[0]@v[0]
            plane_d=np.einsum("ij,ij->i",n[k],v[first])
            plane_ray=np.einsum("ij,ij->i",n[k],rays)
            range_err=(needed_scale*plane_ray/plane_d-q)/.20
            geometric=line.distance(_uv(v,cam))/line.spread
            support_err=np.r_[(height-chart.h)/(.005*chart.h),
                               (n[0]-chart.n)/np.deg2rad(.23)]
            return np.r_[support_err,range_err,geometric.ravel()]
        fit=least_squares(fun,param,loss="soft_l1",ftol=1.e-5,xtol=1.e-5,max_nfev=14)
        need(fit.status>0 and abs(fit.x).max()<.5*radius,"bad_geometry")
        param=fit.x
        corners,_=from_parameters(param)
    singular=np.linalg.svd(fit.jac,compute_uv=False)
    need(singular[-1]>.025,"unobservable_dimension")
    trace.update(rank_floor=float(singular[-1]),native_blocks=len(q),
                 line_pairs=len(line.edges),rms=float(np.sqrt(np.mean(fit.fun**2))))
    need(trace["rms"]<2.2,"support_conflict")
    return corners


def solve(frames,cam,maps,initial,baseline):
    """Independent comparison, no fall back to a prior answer on rejection."""
    trace={"cold":initial is None}
    try:
        if initial is None:
            chart, ev, base, method=_cold(frames,cam,trace)
        else:
            chart,ev=initial.chart,initial.evidence
            base=np.asarray(initial.proposal["corners"],float)
            method=initial.proposal["method"]
        vertices=_bundle(chart,ev,base,trace)
        _,dims=lines.basis(vertices)
        result=measure.geometry(dims[[1,2,0]],vertices,cam)
        visibility.check(frames,cam,result)
        solid_evidence.check(dict(result,method=method),cam,ev.eyes,ev.observed)
        return result,trace
    except measure.NUMERIC as exc:
        return {"reason":str(exc)[:90] or "bad_geometry"},trace
