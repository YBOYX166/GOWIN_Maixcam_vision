"""Exterior support bound from independent stereo silhouettes (no blank).

The rigid fit describes average surfaces. A bowed outer flap or a slightly
rounded corner can leave some material outside that fit. The measured visible
plane stays fixed. A displaced tangent in either eye bounds an unseen end
plane along that surface. Both eyes and both halves must confirm the same
protruding run; an upper bound on uncertainty is subtracted before expansion.
"""
from itertools import product
import numpy as np
from geometry_v11 import measure
from geometry_v11.joint import lines, current
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import slabs, solid_evidence, visibility
from geometry_v11.v19 import acquire, refine

S = np.arange(-6.,6.125,.25)
OFF = S[4:-4]


def map_eye(maps,eye):
    a = maps[:,:,eye]
    index = a>>8
    uv = np.stack((index%640+(a&15)/16.,index//640+((a>>4)&15)/16.),axis=-1)
    ok = (a!=0xffffffff)&np.all((uv>=1.)&(uv<[638.,478.]),axis=-1)
    return np.where(ok[:,:,None],uv,-100.).astype('f')


def read_strip(raw,mapping,xy):
    q = np.stack([lines.sample(mapping[:,:,i],xy) for i in (0,1)],axis=-1)
    return lines.sample(raw,q), np.all((q>1.)&(q<[638.,478.]),axis=(1,2))


def transitions(signal):
    # Signed gradient ridge at the dominant coherent orientation. Estimate
    # independent subpixel crossings, not the maximum over all four views.
    diff = signal[...,8:]-signal[...,:-8]
    vote = diff/np.hypot(diff,10.)
    likelihood = vote.mean(axis=(0,1))
    peak = np.argmax(abs(likelihood))
    sign = np.sign(likelihood[peak])
    merit = abs(likelihood[peak])
    rivals = abs(OFF-OFF[peak])>2.5
    if merit<.42 or abs(OFF[peak])>3.75 or np.max(abs(likelihood[rivals]))>.85*merit:
        raise ValueError("ambiguous_profile")
    ridge = np.maximum(sign*diff,0.)**2
    window = abs(OFF-OFF[peak])<2.
    ridge[...,~window] = 0.
    mass = np.maximum(1.e-10,ridge.sum(axis=-1))
    center = (ridge@OFF)/mass
    strong = (np.max(ridge,axis=-1)>100.) & (abs(center-OFF[peak])<1.35)
    stable = np.max(abs(center[:2]-center[2:]),axis=0)<.45
    return center, strong.all(axis=0)&stable

def bound(uv,xyz,cam,n,offset,out,eye):
    # n dot (project(p + t*out) - uv) = offset. Solve for t without
    # assuming weak perspective, or using a symmetric orthographic camera.
    delta = uv-[cam["cx"]-eye*cam["d_cx"],cam["cy"]]
    rate = (out[:2]*[cam["fx"],cam["fy"]])@n - (delta@n+offset)*out[2]
    t = offset*xyz[:,2]/np.maximum(rate,1.e-12)
    return t,rate/xyz[:,2]


def segment(v,cam,i,j,out,views):
    uv = lines.projection(v,cam)
    delta = uv[:,j]-uv[:,i]
    length = np.linalg.norm(delta,axis=1)
    count = min(80,int(length.min()/3.))
    need(count>=8,"short_segment")
    normal = delta[:,::-1]*[-1.,1.]/length[:,None]
    normal *= np.sign(((uv[:,i]-uv.mean(1))*normal).sum(1))[:,None]
    t = np.linspace(.08,.92,count)
    xyz = v[i]+(v[j]-v[i])*t[:,None]
    points = lines.projection(xyz,cam)
    sampled = [read_strip(raw,mapping,points[eye,:,None,:]+S[None,:,None]*normal[eye])
               for eye,raw,mapping in views]
    shift,usable = transitions(np.array([k[0] for k in sampled]))
    usable &= np.all([k[1] for k in sampled],axis=0)
    x,jac = map(np.array, zip(*(bound(points[e],xyz,cam,normal[e],shift[k],out,e)
                               for k,(e,_,_) in enumerate(views))))
    high = jac.max(0)
    usable &= (jac.min(0)>.5*high)&(high>0.)&(np.ptp(x,axis=0)*high<.9)
    need(usable.sum()>=count*.55 and np.ptp(t[usable])>.55,"weak_arc")
    need(np.min(jac[:,usable])>0.,"not_outer")
    # Bound on a persistent protrusion. Allow a full station to be corrupted.
    run = max(4,int(np.ceil(.20*count)))
    options = []
    for a in range(count-run+1):
        use = usable[a:a+run]
        if use.sum()<run-1:
            continue
        value = x[:,a:a+run][:,use]
        local = jac[:,a:a+run][:,use]
        lower = np.median(value,axis=1).min()
        spread = np.median(abs(value-np.median(value)))
        bound_mm = lower-np.hypot(.25/local.min(),1.4826*spread)
        options.append((bound_mm,float(high[a:a+run].max())))
    need(options,"broken_arc")
    return max(options)

def propose(frames,maps,pose,info):
    v,cam = pose.points(),pose.cam
    seen = lines.facing(v,cam)
    mapping = [map_eye(maps,e) for e in (0,1)]
    views = [(e,np.mean([f[("raw_left","raw_right")[e]] for f in part],axis=0,dtype="f"),
              mapping[e]) for part,e in product((frames[:4],frames[4:]),(0,1))]
    expansion = np.zeros((2,3))
    arcs = 0
    for i,j,outer in lines.visible(v,cam):
        if not outer:
            continue
        missing = [(int(bool(i&b)),a) for a,b in enumerate(lines.BITS)
                   if b!=(i^j) and not seen[int(bool(i&b)),a]]
        if len(missing)!=1 or missing[0]==(0,0):
            continue
        end,axis = missing[0]
        out = pose.axes[axis]*(2*end-1)
        try:
            move,rate = segment(v,cam,i,j,out,views)
            need(pose.side[axis]*rate>=16. and move*rate<3. and
                 move<.06*pose.side[axis],"short_lever")
        except measure.NUMERIC:
            continue
        arcs += 1
        expansion[end,axis] = max(expansion[end,axis],move)
    info.update(confirmed=arcs, growth_mm=expansion.sum(0).tolist())
    need(expansion.max()>.0,"no_confirmed_overhang")
    c = pose.center+.5*(expansion[1]-expansion[0])@pose.axes
    result = pg.Pose(c,pose.axes,pose.side+expansion.sum(0),cam)
    need(np.array_equal(lines.facing(result.points(),cam),seen),"visibility_change")
    return result


def solve(frames,cam,maps,initial,baseline):
    info = {}
    try:
        need(baseline is not None and initial is not None,"no_metric_anchor")
        pose = pg.Pose.read(baseline.proposal["corners"],cam)
        candidate = propose(frames,maps,pose,info)
        ev,chart = baseline.evidence,baseline.chart
        system = slabs.preparation(chart,ev.eyes,*ev.observed,initial.proposal,photometry=False)
        budget = refine._cost(system,system.seed)
        err = np.median(abs(system.data.error(system.seed.points(),cam)))
        check = dict(before=err,objective=[budget,budget])
        box,_ = refine._admit(system,candidate,baseline.proposal,check)
        if baseline.zones is not None:
            baseline.zones.disjoint(box)
        engine = current.Refit(chart,ev.eyes,*ev.observed,box)
        visibility.check(frames,cam,box)
        solid_evidence.check(box,cam,ev.eyes,ev.observed,refit=engine)
        acquire.half_check({},ev,engine,review=True)
        return box,info
    except measure.NUMERIC as exc:
        return dict(reason=str(exc)[:80] or "invalid"),info
