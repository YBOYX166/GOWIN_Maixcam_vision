"""Alternative support-plane bootstrap for rejected stereo model proposals only.

The earlier wall seed can follow an unrelated vertical stripe. Here we test
the *end* of a strut against competing exterior locations at both ends of the
shared ground line and on the top skyline. The two eyes see the same physical
segment endpoints; a profile that continues past them is a contradiction.
"""
from hashlib import sha256
from pathlib import Path
import numpy as np
import cv2

from geometry_v11 import burst, field_corner, field_solve, measure
from geometry_v11.joint import current, facets, lines, uprights
from geometry_v11.optics import native, support, bootstrap
from geometry_v11.panels import need
from geometry_v11.quality import visibility, solid_evidence
from geometry_v11.v19 import discover_compact
import duel_b as old

BASE_DIGEST = "bf8afbb9152600b019aa3a4fe79f99141bc306d7c8bd747ee85ed94557515bda"
need(sha256(Path(old.__file__).read_text(encoding="utf-8").encode()).hexdigest() == BASE_DIGEST,
     "unsealed_parent")


def _initial(chart, ev, wall):
    """Generate multiple orientations, not just the strongest vertical ridge."""
    f,b=chart.F,chart.B
    ends, hinges, foot, sky = old._chart_rims(chart,ev,wall)
    x0, x1 = ends
    need(42.<x1-x0<chart.F, "missing_width")
    radius = min(50., max(14., .25*(x1-x0)))
    x = np.arange(x0-radius,x1+radius,.5)
    q = wall.at(x)
    yt = np.linspace(.06,.94,51)*wall.height
    y = (chart.h-yt[:,None])*q/b
    deriv = []
    for eye,img in enumerate(ev.eyes):
        u,v = chart.sample(img,x+1.25,y,q,eye)
        r,s = chart.sample(img,x-1.25,y,q,eye)
        deriv.append((u-r)*(v&s))
    energy = old._edge_energy(np.asarray(deriv).transpose(0,2,1))
    vertical = old._peaks(x,energy,(x>x0-radius)&(x<x1+radius), 3.5,15)
    options=[[item for item in vertical if abs(item[0]-x)<radius and item[1]>1.55][:4]
             for x in ends]
    hinges = [item for item in vertical if x0+7.<item[0]<x1-7. and item[1]>1.6][:8]
    return ends, options, hinges,foot, sky


def _struts(chart,ev,wall,options,hinges,sky):
    f,b=chart.F,chart.B
    q,stable = ev.observed
    rows,cols=np.nonzero(stable & (q>0))
    u,y,a=chart.chart(np.c_[cols,rows],q[rows,cols]/64.)
    inner=(y>max(0.,(chart.h-wall.height)*wall.intercept/b)) & (y<(chart.h-wall.height*.16)*wall.intercept/b)
    u,a=u[inner],a[inner]
    values=[]
    strengths=[]
    for x0,e0 in options[0]:
        for x1,e1 in options[1]:
            take=np.flatnonzero((u>x0+3.)&(u<x1-3.))
            if len(take)<45:continue
            take=take[::max(1,len(take)//240)]
            x,d=u[take],a[take]
            for xm, em in hinges:
                if not x0+9.<xm<x1-9.:
                    continue
                yaw = np.linspace(.11,np.pi*.5-.11,41)-np.arctan(xm/f)
                s,c = np.sin(yaw),np.cos(yaw)
                l,r = s+c*xm/f,c-s*xm/f
                def ref(xx):
                    return np.where(xx<xm,(c[:,None]*xx/f+s[:,None])/l[:,None],
                                    (c[:,None]-s[:,None]*xx/f)/r[:,None])
                predicted = ref(x)
                peak = np.median(d/np.maximum(predicted,.1),axis=1)
                err = abs(peak[:,None]*predicted-d)
                vote = np.mean(np.maximum(0., 1.-(err/.5)**2),axis=1)
                roots = np.asarray([x0,xm,x1])
                qhat = ref(roots)*peak[:,None]
                ok = (qhat.min(1)>1.)&(vote>.48)
                if not ok.any():continue
                foot = (roots[:,None]*chart.u+f*chart.t)*(b/qhat[ok])[:,:,None]-chart.h*chart.n
                p,o,w=foot.transpose(1,0,2)
                for z,e in sky[:2]:
                    if e<sky[0][1]*.6:continue
                    height = chart.h-(chart.h-z)*wall.intercept/qhat[ok].mean(1)
                    item = o[:,None,:]+lines.COEFFICIENTS[None,:,0,None]*height[:,None,None]*chart.n
                    item += lines.COEFFICIENTS[None,:,1,None]*(p-o)[:,None,:]+lines.COEFFICIENTS[None,:,2,None]*(w-o)[:,None,:]
                    values.append(item)
                    strengths.append(vote[ok])
    need(values,"missing_wall_pair")
    return np.concatenate(values),np.concatenate(strengths)


def _transitions(eyes,cam,vs,pairs):
    """Paired edge run and its continuation ahead of both endpoints."""
    rim=old._uv(vs[:,pairs],cam)
    spans = rim[...,1,:]-rim[...,0,:]
    ln = np.linalg.norm(spans,axis=-1)
    unit = spans/np.maximum(1.,ln[...,None])
    normal = unit[...,::-1]*[-1.,1.]
    tip = np.linspace(2.,8.,7)
    near = np.minimum(tip,.45*ln[...,None])
    outside = np.minimum(tip,.75*ln[...,None])
    core = ln[...,None]*np.linspace(.12,.88,17)
    pos = np.concatenate((-outside, near, ln[...,None]-near, ln[...,None]+outside, core),axis=-1)
    xy = rim[...,0,None,:]+unit[...,None,:]*pos[...,None]
    def read(image,coords):
        return cv2.remap(image,coords.astype('f').reshape(-1,coords.shape[-2],2),
                         None,cv2.INTER_LINEAR).astype(float).reshape(coords.shape[:-1])
    grads=np.stack([read(im,p+1.3*n[...,None,:])-read(im,p-1.3*n[...,None,:])
                    for im,p,n in zip(eyes,xy,normal)])
    mag=np.sqrt(np.minimum(36.,np.minimum(abs(grads[0]),abs(grads[1]))))
    signed=mag*(grads[0]*grads[1]>0.)*np.sign(grads[0])
    signed*=np.all((xy>2.)&(xy<[637.,477.]),axis=(0,-1))
    polarity=np.sign(np.sum(signed[...,28:],axis=-1))
    response=signed*polarity[...,None]
    start=np.mean(response[...,7:14]-response[...,:7],axis=-1)
    end=np.mean(response[...,14:21]-response[...,21:28],axis=-1)
    return np.maximum(0.,response[...,28:]).mean(axis=-1),start,end


def _walls(chart,ev,wall,obs):
    _,options,hinges,_,sky=obs
    candidates,consensus=_struts(chart,ev,wall,options,hinges,sky)
    links=np.asarray([(0,2),(0,4),(1,3),(1,5),(0,1),(2,3),(4,5)])
    uv = old._uv(candidates,chart.cam)
    ok = np.all((uv>3.)&(uv<[636.,476.]),axis=(0,2,3))
    samples = [_transitions(ev.eyes,chart.cam,candidates[j:j+96],links)
               for j in range(0,len(candidates),96)]
    response,start,end=(np.concatenate(group) for group in zip(*samples))
    ok &= (response[:,:2].mean(1)>1.3) & (response[:,2:4].mean(1)>1.6) & (response[:,4:].min(1)>1.1)
    metric=np.minimum(3.,response)
    endpoint=np.minimum(4., np.stack((end[:,0]+start[:,5],end[:,1]+start[:,6],
                                     end[:,2]+end[:,5],end[:,3]+end[:,6]),axis=1))
    score=metric.mean(1)+.60*endpoint.mean(1)+1.8*consensus
    need(ok.any(),"no_supported_crossing")
    return candidates[ok],score[ok],response[ok],endpoint[ok],consensus[ok]


def _time_transfer(ev,cam,corners):
    """Distinguish two supported sides from a single plane using held faces.

    The geometric direction comes from independent projective line evidence.
    Do not use the very short wall to *measure* an accurate 3D normal. Fit
    a free upright panel on one face only, test it on the other face in the
    opposite half-window. A crease must beat the continuation each way with
    the expected sign, e.g. a crease in printed artwork cannot alone decide.
    """
    parts=discover_compact.observations(ev,cam,corners)
    votes=[]
    for k in (0,1):
        for half in (0,1):
            x,d,_=parts[k][half]
            valid,q,p=parts[1-k][1-half]
            w=np.ones(len(x))
            for _ in range(5):
                plane,_,rank,_=np.linalg.lstsq(x*w[:,None], d*w, rcond=None)
                need(rank==2,"degenerate_plane")
                w=1./np.hypot(1.,(x@plane-d)/.18)
            extrapolation=valid@plane-q
            gain=np.median(extrapolation)-np.median(abs(p-q))
            votes.append([float(gain),float(np.mean(extrapolation>0.))])
    return np.array(votes)


def _hinge(frames,cam,corners):
    """Test the noncollinear contact line in both eyes and both temporal halves.

    A single straight panel touching a plane always gives a straight line in
    a pinhole image. Compare the cross-validated hinge against a free straight
    continuation of the long contact. An intensity change inside the panel
    can neither define a new vanishing line nor break contact with the floor.
    """
    uv = old._uv(corners,cam)
    a,b=2,4
    if np.linalg.norm(uv[0,0]-uv[0,a]) > np.linalg.norm(uv[0,0]-uv[0,b]):
        a,b = b,a
    pairs=np.array([(0,a),(0,b),(1,a+1),(1,b+1),(0,1),(a,a+1),(b,b+1)])
    positions=np.linspace(.08,.92,27)
    mid=uv[:,0]
    outer=uv[:,b]
    direction=outer-mid
    norm=direction[:,::-1]*[-1.,1.]/np.linalg.norm(direction,axis=1)[:,None]
    angle=np.sign(np.sum((uv[:,a]-mid)*norm,axis=-1))
    norm*=angle[:,None]
    runs=[]
    for frames_half in (frames[:4],frames[4:]):
        eyes=tuple(np.mean([f[ch] for f in frames_half],axis=0).astype("u1") for ch in ("left","right"))
        result=lines.extract(eyes,corners,cam,2.5)
        response,start,end=_transitions(eyes,cam,corners[None],pairs)
        # Both endpoints of each exterior vertical must be supported by
        # termination of the transverse line or the associated vertical.
        tip=np.minimum(end[0,:2]+start[0,5:], end[0,2:4]+end[0,5:])
        data=np.asarray(lines.visible(corners,cam))[:,:2]
        seam=np.flatnonzero((data==[0,1]).all(axis=1))
        support=result.paired[seam[0]] if seam.size else 0.
        # Along the short floor line localize contrast in the still calibrated
        # images. A large shift from the proposed line cannot support it.
        pts=uv[:,0,None]+(uv[:,a,None]-uv[:,0,None])*positions[:,None]
        domain=np.linspace(-2.,2.,17)
        profile=pts[:,:,None,:]+domain[:,None]*norm[:,None,None,:]
        deriv=np.stack([lines.sample(im,p+1.2*n)-lines.sample(im,p-1.2*n)
                        for im,p,n in zip(eyes,profile,norm)])
        sign=np.sign(np.median(deriv[:,:,len(domain)//2]))
        paired=np.minimum(sign*deriv[0],sign*deriv[1])
        active=(paired.max(1)>3.)&(positions>.31)
        need(active.sum()>=6, "empty_contact")
        # Compare median displacement to the straight-wall prediction.
        shift=(np.maximum(0.,deriv*sign)**2)
        off=(shift@domain)/np.maximum(1.e-6,shift.sum(-1))
        signed=np.sum((pts-mid[:,None])*norm[:,None],axis=-1)
        gain=np.median((abs(signed+off)-abs(off))[:,active],axis=1)
        runs.append([float(support),float(tip.min()),float(gain.min()),
                     float(np.mean(active)),float(response[0,:2].min())])
    return np.array(runs)


def _validated(frames,chart,ev,candidate,columns):
    cam=chart.cam
    stats={}
    corners=old._bundle(chart,ev,candidate,stats)
    _,dims=lines.basis(corners)
    model=measure.geometry(dims[[1,2,0]],corners,cam)
    proposal=dict(model,method="facets")
    view=lines.facing(corners,cam)
    need(view[0,1:].all() and not view[1,0],"not_two_uprights")
    hinge=_hinge(frames,cam,corners)
    # Majority run on the shared vertical and the actual short contact.
    # The two-end termination and kink tests are independent of Q6.
    need(hinge[:,0].min()>.5,"weak_shared_crease")
    need(hinge[:,1].min()>1. and hinge[:,2].min()>1.,"continuing_contour")
    need(hinge[:,3].min()>.5 and hinge[:,4].min()>1.,"weak_floor_kink")
    outline=facets.outlines(chart,ev.eyes,proposal)
    need(outline["boundary"]>.28 and outline["corner"]>.25 and
         outline["short_arc"]>.15 and outline["fold"]>.12,"weak_outer_profile")
    need(max(facets.continuation(chart,columns,corners))<=4,"extends_outside")
    transfer=_time_transfer(ev,cam,corners)
    need(np.min(transfer[:,0])>2./64. and np.min(transfer[:,1])>.75,"indistinct_single_plane")
    field_solve.witness(corners,frames,cam)
    refit=current.Refit(chart,ev.eyes,*ev.observed,proposal)
    visibility.check(frames,cam,proposal)
    solid_evidence.check(proposal,cam,ev.eyes,ev.observed,refit=refit)
    discover_compact.temporal_conflict(ev,refit)
    # The original sparse single-wall test is reported separately. This
    # experiment deliberately uses time/face transfers plus both camera
    # contact tests. It does not change production release qualification.
    sparse=facets.flat_challenge(cam,corners,*ev.observed)
    stats.update(hinge=hinge.tolist(),transfer=transfer.tolist(),
                 single_panel_gain_px=sparse["gain_px"],
                 old_single_panel_ok=sparse["gain_px"]>2./64.)
    return model,stats


def _recover(frames,cam,trace):
    motion=burst.check([(fr["raw_left"].copy(),fr["raw_right"].copy()) for fr in frames])
    need(motion<=1.,"surface_moved")
    ev=native.Evidence(frames)
    chart,_=support.fit(ev,cam,motion)
    q,valid=ev.observed
    y,x=np.nonzero(valid)
    need(len(x)>=64,"sparse_disparity")
    u,v,d=chart.chart(np.c_[x,y],q[y,x]/64.)
    rise=chart.h*d/chart.B-v
    cloud=field_corner.Cloud(u,v,d,rise).select((rise>7.)&(v>0.)&(d>0.))
    wall=bootstrap.planes(chart,cloud)[0]
    obs=_initial(chart,ev,wall)
    # A thin projected lid with no paired crease is a different geometry.
    # It must not obtain a second upright through print on the wide face.
    need(obs[2],"missing_crease")
    candidates,score,_,_,_=_walls(chart,ev,wall,obs)
    trace["sampled"]=len(candidates)
    columns=uprights.accumulate(chart,*ev.observed)
    best=score.max()
    visited=[]
    accepted=[]
    rejected={}
    for i in np.argsort(-score):
        if score[i]<best*.85:
            break
        signature=old._uv(candidates[i],cam)[0,[0,2,4],0]
        if any(np.max(abs(signature-prior))<3. for prior in visited):
            continue
        need(len(visited)<18, "unresolved_candidates")
        visited.append(signature)
        try:
            item,stats=_validated(frames,chart,ev,candidates[i],columns)
        except measure.NUMERIC as exc:
            reason=str(exc)[:72] or "invalid"
            rejected[reason]=rejected.get(reason,0)+1
            continue
        accepted.append((item,stats))
    trace.update(hypotheses=len(visited),rejected=rejected,accepted=len(accepted))
    need(accepted,"no_corroborated_hinge")
    chosen,stats=accepted[0]
    for rival,_ in accepted[1:]:
        change=np.abs(np.log(np.array(rival["dims"])/chosen["dims"]))
        shift=np.linalg.norm(np.array(rival["xyz"])-chosen["xyz"])
        need(change.max()<.075 and shift<.025*chosen["rig_range_mm"],"competing_solids")
    trace.update(stats)
    return chosen


def solve(frames,cam,maps,initial,baseline):
    """New nominations only. Prior successes are not re-estimated or copied."""
    trace={"role":"secondary_two_wall","release":False}
    if initial is not None or baseline is not None:
        return dict(reason="already_nominated"),trace
    try:
        return _recover(frames,cam,trace), trace
    except measure.NUMERIC as exc:
        return dict(reason=str(exc)[:90] or "no_cold_support"), trace
