"""Diagnostic for a nearly frontal box with a lid too thin for native Q6.

Only the visible foreground wall estimates the four primary corners.  The
top-back edge and two vanishing edge segments never enter that wall fit.  A
calibrated inverse projection then tests how its projected back endpoints
terminate in each of the two eyes and two temporal halves.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np
import cv2
from scipy.optimize import least_squares

from geometry_v11 import burst, field_corner, measure, panels
from geometry_v11.joint import current, lines
from geometry_v11.optics import native, support, bootstrap
from geometry_v11.panels import need
from geometry_v11.quality import visibility, solid_evidence
from geometry_v11.v19 import discover_compact
import duel_b as old

PARENT = "bf8afbb9152600b019aa3a4fe79f99141bc306d7c8bd747ee85ed94557515bda"
need(sha256(Path(old.__file__).read_text(encoding="utf-8").encode()).hexdigest()==PARENT,
     "unsealed_parent")


def _front_seed(chart,ev):
    q, valid = ev.observed
    y,x=np.nonzero(valid)
    need(len(y)>=64,"insufficient_returns")
    u,v,d=chart.chart(np.c_[x,y],q[y,x]/64.)
    rise=chart.h*d/chart.B-v
    cloud=field_corner.Cloud(u,v,d,rise).select((rise>7.)&(v>0.)&(d>0.))
    wall=bootstrap.planes(chart,cloud)[0]
    ends,_,foot,sky=old._chart_rims(chart,ev,wall)
    x=np.asarray(ends)
    factor=(chart.h-foot[0])/chart.h
    base=(x[:,None]*chart.u+chart.F*chart.t)*chart.B/(wall.at(x)*factor)[:,None]-chart.h*chart.n
    w=base[1]-base[0]
    v=(sky[0][0]-foot[0])/factor*chart.n
    need(v@chart.n<chart.h,"top_below_horizon_required")
    position=-base[0]@w/(w@w)
    need(-.08<position<1.08,"side_face_visible")
    return base[0]+lines.COEFFICIENTS[:4,:2]@np.stack((v,w))


def _front_witness(cam,ev,c):
    """Median residual sample per *actual* 11-pixel support block."""
    q, valid=ev.observed
    pixels=old._uv(c,cam)[0,[0,1,3,2]]
    polygon=np.zeros_like(q,"u1")
    cv2.fillConvexPoly(polygon,np.rint(pixels*16).astype("i"),1,shift=4)
    interior=cv2.erode(polygon,np.ones((15,15),"u1"),borderValue=0)
    y,x=np.nonzero(valid & (interior!=0))
    need(len(y)>48,"missing_front_support")
    rays=panels.rays(np.c_[x,y],cam)
    n=np.cross(c[1]-c[0],c[2]-c[0])
    fb=cam["fx"]*cam["baseline_mm"]
    disparity=q[y,x]/64.-cam["d_cx"]
    residual=disparity-fb*(rays@n)/(n@c[0])
    cells=(x//11)+(y//11)*64
    rank=np.argsort(cells)
    keep=[]
    for ids in np.split(rank,np.flatnonzero(np.diff(cells[rank]))+1):
        if len(ids)>=8:
            chosen=ids[np.argsort(residual[ids])[len(ids)//2]]
            if abs(residual[chosen])<=.8:
                keep.append(chosen)
    need(len(keep)>=12 and np.ptp(x[keep])>.5*np.ptp(pixels[:,0]) and
         np.ptp(y[keep])>.5*np.ptp(pixels[:,1]),"inadequate_face_extent")
    return rays[keep],disparity[keep]


def _front_rim(cam,eyes,c):
    edges=np.array([[0,1],[2,3],[0,2],[1,3]])
    samples=np.linspace(.055,.945,49)
    rim=c[edges]
    xyz=rim[:,0,None]+(rim[:,1,None]-rim[:,0,None])*samples[:,None]
    uv=old._uv(xyz,cam)
    vec=uv[:,:,-1]-uv[:,:,0]
    normal=vec[...,::-1]*[-1.,1.]/np.linalg.norm(vec,axis=-1,keepdims=True)
    offset=np.arange(-7.,7.01,.25)
    pixel=uv[:,:,:,None]+offset[:,None]*normal[:,:,None,None,:]
    response=np.stack([lines.sample(im,xy) for im,xy in zip(eyes,pixel)])
    slope=response[:,:,:,8:]-response[:,:,:,:-8]
    coord=offset[4:-4]
    value=np.where(slope[0]*slope[1]>0., np.sign(slope[0])*np.minimum(abs(slope[0]),abs(slope[1])),0.)
    plus=np.minimum(24.,np.maximum(0.,value)).mean(1)
    minus=np.minimum(24.,np.maximum(0.,-value)).mean(1)
    selection=np.argmax(np.maximum(plus,minus)*np.exp(-.5*(coord/3.5)**2),axis=-1)
    sign=np.where((plus>minus)[np.arange(4),selection],1.,-1.)
    weight=np.maximum(0.,slope*sign[None,:,None,None])**2
    weight*=abs(coord-coord[selection,None,None])<2.25
    shift=(weight@coord)/np.maximum(1.e-9,weight.sum(-1))
    strength=np.sqrt(np.min(weight.max(-1),axis=0))
    valid=(abs(shift[0]-shift[1])<1.5)&(strength>5.)
    need(valid.mean(1).min()>.42,"weak_foreground_rims")
    i,j=np.nonzero(valid)
    target=uv[:,i,j]+normal[:,i]*shift[:,i,j,None]
    return edges[i],target


def _fit_front(chart,ev,c):
    cam=chart.cam
    fb=chart.F*chart.B
    z=c[:,2].mean()/chart.F
    vec=c[[1,2]]-c[0]
    size=np.linalg.norm(vec,axis=1)
    scale=np.linalg.norm(size)/z
    def motion(p):
        axes=vec*np.exp(p[6:,None]*z/size[:,None])@cv2.Rodrigues(p[3:6]/scale)[0].T
        normal=np.cross(*axes)
        pts=c.mean(0)+p[:3]*z+(lines.COEFFICIENTS[:4,:2]-.5)@axes
        return pts, axes[0]/np.linalg.norm(axes[0]), normal/np.linalg.norm(normal)
    p0=np.zeros(8)
    front=c.copy()
    for step in range(2):
        rays,depth=_front_witness(cam,ev,front)
        ij,uv=_front_rim(cam,ev.eyes,front)
        def f(p):
            pts,up,n=motion(p)
            proj=old._uv(pts,cam)
            u,v=proj[:,ij[:,0]],proj[:,ij[:,1]]
            normal=(v-u)[...,::-1]*[-1.,1.]/np.linalg.norm(v-u,axis=2,keepdims=True)
            d=(fb*(rays@n)/(n@pts[0])-depth)/.18
            pixels=np.sum((uv-u)*normal,axis=2)
            return np.r_[d,pixels.ravel(),(up-chart.n)/np.deg2rad(.3),
                         (-up@pts[0]-chart.h)/(.006*chart.h)]
        fit=least_squares(f,p0,loss="soft_l1",ftol=1.e-6,xtol=1.e-6,max_nfev=30)
        need(fit.success and np.linalg.svd(fit.jac,compute_uv=False)[-1]>.05,"singular_front")
        p0=fit.x
        front,_,rear=motion(p0)
    need(rear@chart.t>.6,"frontal_view_required")
    return front,rear,dict(front_blocks=len(rays),front_rms=float(np.sqrt(np.mean(fit.fun**2))))


def _pose_budget(chart,front,axis,depth_range):
    """Projection-only feasibility. No second capture or size is supplied.

    Each candidate is centred laterally in front of the rig, without varying
    the distance along chart.t. Report the least usable side projection
    across eyes, endpoints and both ends of the observed thickness range.
    Increasing depth holds the *visible* front face fixed.
    """
    cam=chart.cam
    eye_mid=np.array([.5*chart.B,0.,0.])
    output={}
    for angle in (-50,-40,-30,-15,15,30,40,50):
        rotation=cv2.Rodrigues(chart.n*np.deg2rad(float(angle)))[0]
        widths=[]
        sensitivities=[]
        for w in depth_range:
            v=np.vstack((front,front+w*axis))
            center=v.mean(0)
            centered=center+chart.u*((eye_mid-center)@chart.u)
            box=(v-center)@rotation.T+centered
            sides=lines.facing(box,cam)
            if not sides[:,1].any() or not sides[0,2]:
                break
            start=2 if sides[1,1] else 0
            uv=old._uv(box,cam)
            if ((uv<7.) | (uv>[632.,472.])).any():
                break
            ray=uv[:,start+1]-uv[:,start]
            normal=ray[:,::-1]*[-1.,1.]/np.linalg.norm(ray,axis=1,keepdims=True)
            rim=uv[:,[start,start+1]]
            outer=uv[:,[start+4,start+5]]
            widths.append(float(np.abs(np.sum((outer-rim)*normal[:,None],axis=-1)).min()))
            shifted=old._uv(box[[start+4,start+5]]+rotation@axis,cam)
            sensitivities.append(float(np.abs(np.sum((shifted-outer)*normal[:,None],axis=-1)).min()))
        if len(widths)==len(depth_range):
            output[str(angle)]=[min(widths),min(sensitivities)]
    return output


def _qwall(chart, ev, seed):
    """Wall-only levelled native range solve independent of upper-lid texture."""
    rays,depth=_front_witness(chart.cam,ev,seed)
    plane_basis=np.stack([chart.u,chart.t])
    design=rays@plane_basis.T
    w=np.ones(len(depth))
    for _ in range(6):
        coeff,_,rank,_=np.linalg.lstsq(design*w[:,None],depth*w,rcond=None)
        need(rank==2,"front_too_small")
        w=1./np.hypot(1.,(design@coeff-depth)/.18)
    n=coeff@plane_basis
    mag=np.linalg.norm(n)
    rear=n/mag
    need(rear@chart.t>.6,"frontal_view_required")
    u=np.cross(rear,chart.n)
    if u@chart.u<0.:
        u=-u
    ground=rear*chart.F*chart.B/mag-chart.n*chart.h
    # Solve only along the ground intersection, the front span and the rise.
    def view(p):
        return ground+p[0]*u+lines.COEFFICIENTS[:4,:2]@np.stack([p[2]*chart.n,p[1]*u])
    p0=[seed.mean(0)@u,np.linalg.norm(seed[2]-seed[0]),np.linalg.norm(seed[1]-seed[0])]
    rect=seed
    for _ in range(2):
        ij,target=_front_rim(chart.cam,ev.eyes,rect)
        def fun(p):
            uv = old._uv(view(p),chart.cam)
            delta=uv[:,ij[:,1]]-uv[:,ij[:,0]]
            normal=delta[...,::-1]*[-1.,1.]/np.linalg.norm(delta,axis=2,keepdims=True)
            return np.sum((target-uv[:,ij[:,0]])*normal,axis=2).ravel()
        fit=least_squares(fun,p0,loss="soft_l1")
        need(fit.success and min(fit.x[1:])>0., "missing_front")
        p0=fit.x
        rect=view(p0)
    return rect,rear


def _contour(eyes,cam,front,rear):
    """Find the strongest termination on the more observable receding side.

    Choose the end by projection leverage before sampling any brightness. Rays
    closest to the lid vanishing point cannot locate that endpoint reliably.
    A geometrically different bright interior line is not pooled with the
    end along the better observed side.
    """
    span=np.linalg.norm(front[2]-front[0])
    trial=np.geomspace(.035,2.5,512)*span
    corners=front[None,[1,3]]+trial[:,None,None]*rear
    back=old._uv(corners,cam)
    start=old._uv(front[[1,3]],cam)
    baseline=start[:,1]-start[:,0]
    direction=baseline/np.linalg.norm(baseline,axis=1,keepdims=True)
    sign=direction[:,::-1]*[-1.,1.]
    derivative=back[:,1]-back[:,0]
    shift=np.abs(np.sum(derivative*direction[:,None],axis=-1))
    end=int(np.argmax(np.min(shift,axis=0)))
    gap=abs(np.sum((back-start[:,None])*sign[:,None,None],axis=-1))
    inside=np.all((back>15.)&(back<[624.,464.]),axis=(0,2,3))
    valid=(gap.min((0,2))>3.5) & inside
    need(valid.sum()>=20,"lid_unresolved")
    output=[]
    for img,uv in zip(eyes,back):
        a,b=uv[:,0],uv[:,1]
        h=(b-a)/np.linalg.norm(b-a,axis=1,keepdims=True)
        n=h[:,::-1]*[-1.,1.]
        stations=np.linspace(.035,.965,92)
        edge=a[:,None]+(b-a)[:,None]*stations[:,None]
        image=img.astype('f')
        def edge_response(p,delta):
            p1=(p+delta*n[:,None]).astype('f')
            p2=(p-delta*n[:,None]).astype('f')
            return (cv2.remap(image,p1,None,cv2.INTER_LINEAR)-
                    cv2.remap(image,p2,None,cv2.INTER_LINEAR))
        gradient=edge_response(edge,1.5)
        strength=np.stack([np.sqrt(np.maximum(0.,gradient*s)).mean(axis=1)
                           for s in [1.,-1.]])
        polarity=1. if strength[0,valid].max()>=strength[1,valid].max() else -1.
        energy=strength[int(polarity<0.)]
        peak=np.argmax(np.where(valid,energy,-np.inf))
        need(energy[peak]>2., "weak_lid")
        dist=np.linspace(2.,13.,12)
        tangent=h*(1. if end else -1.)
        profile=uv[:,end,None]+tangent[:,None]*np.r_[-dist,dist][:,None]
        signal=np.sqrt(np.maximum(0.,polarity*edge_response(profile,1.25)))
        stop=signal[:,:12].mean(1)-signal[:,12:].mean(1)
        eligible=valid & (energy>.6*energy[peak])
        junction=np.argmax(np.where(eligible,stop,-np.inf))
        need(stop[junction]>1.,"no_far_termination")
        low,high=max(0,junction-1),min(len(trial)-1,junction+1)
        jac=(back[:,high,end]-back[:,low,end])/(trial[high]-trial[low])
        derivative=np.abs(np.sum(jac*direction,axis=1)).min()
        output.append((trial[junction],trial[peak],stop[junction],gap[:,junction,:].min(),derivative))
    return np.array(output)


def _lid_native(ev,cam,corners):
    """Coverage only. Do not interpolate weak Q6 at the top boundary."""
    axes,_=lines.basis(corners)
    polygon=old._uv(corners,cam)[0,[1,3,7,5]]
    q,valid=ev.observed
    mask=np.zeros(q.shape,"u1")
    cv2.fillConvexPoly(mask,np.rint(polygon*16).astype("i"),1,shift=4)
    dist=cv2.distanceTransform(mask,cv2.DIST_L2,3)
    result=[]
    for margin in (3.,5.5):
        y,x=np.nonzero((dist>margin)&valid)
        count=0
        if len(y):
            pred=cam["fx"]*cam["baseline_mm"]*(panels.rays(np.c_[x,y],cam)@axes[0])/(axes[0]@corners[1])
            count=int(np.sum(abs(q[y,x]/64.-cam["d_cx"]-pred)<.8))
        result.append([len(y),count])
    return result


def _candidate(frames,cam,trace):
    motion=burst.check([(fr["raw_left"].copy(),fr["raw_right"].copy()) for fr in frames])
    need(motion<=1.,"surface_moved")
    ev=native.Evidence(frames)
    chart,_=support.fit(ev,cam,motion)
    seed=_front_seed(chart,ev)
    front,normal,details=_fit_front(chart,ev,seed)
    alt,axis=_qwall(chart,ev,seed)
    trace.update(details)
    trace["axis_gap_deg"]=float(np.rad2deg(np.arccos(np.clip(normal@axis,-1.,1.))))
    values=[]
    for wall,extrude in [(front,normal),(alt,axis)]:
        halves=[]
        for group in [frames[:4],frames[4:]]:
            eyes=tuple(np.mean([f[ch] for f in group],axis=0) for ch in ("left","right"))
            halves.append(_contour(eyes,cam,wall,extrude))
        values.append(np.vstack(halves))
    summary=np.array(values)
    trace.update(head_mm=summary[:,:,0].tolist(),ridge_mm=summary[:,:,1].tolist(),
                 end_energy=summary[:,:,2].tolist(), gap_px=summary[:,:,3].tolist(),
                 lever_px_mm=summary[:,:,4].tolist())
    width=np.median(summary[1,:,0])
    extent=np.ptp(summary[:,:,0])/width
    trace["spatial_disagreement_pct"]=float(100.*extent)
    corners=np.vstack((alt,alt+width*axis))
    trace["native_inliers_3_55"]=_lid_native(ev,cam,corners)
    extent_mm = np.array([np.min(summary[:,:,:2]),np.max(summary[:,:,:2])])
    trace["projected_turns_only"]=_pose_budget(chart,alt,axis,extent_mm)
    _,dims=lines.basis(corners)
    model=measure.geometry(dims[[1,2,0]],corners,cam)
    proposal=dict(model,method="top")
    refit=current.Refit(chart,ev.eyes,*ev.observed,proposal)
    visibility.check(frames,cam,proposal)
    solid_evidence.check(proposal,cam,ev.eyes,ev.observed,refit=refit)
    discover_compact.temporal_conflict(ev,refit)
    need(extent<.025 and np.ptp(summary[:,:,:2])/width<.05,"unstable_depth")
    return model


def solve(frames,cam,maps,initial,baseline):
    stats={"role":"front_only_lid_test","release":False}
    if initial is not None or baseline is not None:
        return dict(reason="already_nominated"),stats
    try:
        return _candidate(frames,cam,stats),stats
    except measure.NUMERIC as exc:
        return dict(reason=str(exc)[:90] or "no_supported_lid"),stats
