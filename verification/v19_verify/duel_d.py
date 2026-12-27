"""Limited-rank stereo support function. Move a plane only along its normal.

The metric planes that face both cameras keep their orientation and intercept.
For the other endpoints of the box, a projected tangent is a measurement of
a single parallel slab. A tangent is accepted only if it exits the silhouette
in *both* eyes and the two disjoint halves identify it at the same position.
No global scale, camera pose or aspect ratio is selected by the image loss.
"""
import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import current, lines
from geometry_v11.panels import need
from geometry_v11.quality import solid_evidence, visibility
from geometry_v11.v19 import acquire

_SIGNS = lines.COEFFICIENTS
_B = lines.BITS


def observations(v, cam, eyes):
    """Profile the normal displacement of each occluding rectilinear edge."""
    span, sz = lines.basis(v)
    seen = lines.facing(v, cam)
    edges = []
    for i, j, outer in lines.visible(v, cam):
        if not outer:
            continue
        # One visible panel meets one hidden plane on this boundary.
        axes = [k for k,b in enumerate(_B) if b != (i^j)]
        hidden = [k for k in axes if not seen[int(bool(i&_B[k])),k]]
        if len(hidden)!=1:
            continue
        k = hidden[0]
        s = int(bool(i&_B[k]))
        if (k == 0 and not s):
            continue  # contact shadows must never shift the base
        edges.append((i,j,k,s))
    need(edges, "no_free_planes")
    i,j,k,s = np.array(edges).T
    pv = lines.projection(v,cam)
    start = pv[:,i]
    t = pv[:,j]-start
    L = np.linalg.norm(t,axis=-1)
    t = t/np.maximum(1.,L[...,None])
    norm = t[...,[1,0]]*[-1.,1.]
    norm *= np.where(np.sum((start-pv.mean(1)[:,None])*norm,axis=-1)<0,-1.,1.)[...,None]
    frac = np.linspace(.12,.88,40)
    xyz = v[i,None]*(1-frac[None,:,None])+v[j,None]*frac[None,:,None]
    mapped = lines.projection(xyz,cam)
    low = lines.projection(xyz-span[k,None]*.5,cam)
    high = lines.projection(xyz+span[k,None]*.5,cam)
    jac = ((high-low)*norm[:,:,None]).sum(-1)
    dd = np.linspace(-6.,6.,49)
    xy = mapped[:,:,:,None]+dd[None,None,None,:,None]*norm[:,:,None,None]
    inframe = np.all((xy>1.)&(xy<np.array([638.,478.])),axis=(0,2,3,4))
    images = np.array([[lines.sample(im,m) for im,m in zip(pair,xy,strict=True)] for pair in eyes])
    # Soft derivative sign retains diffuse silhouette support. Compare multiple
    # optical offsets, but do not identify a stripe using its amplitude alone.
    d = images[...,8:]-images[...,:-8]
    domain = dd[4:-4]
    soft = d/np.hypot(12.,d)
    evidence = soft.mean(3)
    for e,(a,b,axis,end) in enumerate(edges):
        if not inframe[e] or L[:,e].min()<18.:
            continue
        m = jac[:,e]
        mbar = np.median(m)
        if abs(mbar)*sz[axis]<12. or np.min(m/mbar)<.6:
            continue
        score = evidence[:,:,e]
        avg = score.mean((0,1))
        loc = int(np.argmax(np.abs(avg)))
        sign = np.sign(avg[loc])
        mass = avg[loc]*sign
        if mass<.5 or abs(domain[loc])>3.25:
            continue
        rivals = np.abs(avg[np.abs(domain-domain[loc])>2.])
        if np.max(rivals)>.82*mass:
            continue
        # Half x eye x station. Refine normal offset in each view separately.
        y = sign*soft[:,:,e]
        at = np.abs(domain-domain[loc])<=1.5
        good = (y[...,at].max(-1)>.45)
        strength = np.maximum(0.,sign*d[:,:,e])**2 * at
        offsets = (strength@domain)/np.maximum(1.,strength.sum(-1))
        q = (offsets/m[None])
        ok = np.all(good, axis=(0,1))
        if ok.sum()<20 or np.ptp(frac[ok])<.52:
            continue
        med = np.median(q[:,:,ok],axis=2)
        center = np.median(med)
        spread = np.median(abs(q[:,:,ok]-center))*abs(mbar)
        if np.ptp(med)*abs(mbar)>.8 or spread>.65:
            continue
        # A short line with weak leverage cannot overrule a longer arc.
        weight = min(16.,L[:,e].min()/10.) * (mbar*mass)**2 / (.2+spread**2)
        yield axis,end,float(center),float(weight),float(mbar)


def bounded(v, cam, eyes, trace):
    axes, sz = lines.basis(v)
    cloud = {}
    for axis, end, shift, w, j in observations(v,cam,eyes):
        cloud.setdefault((axis,end),[]).append([shift,w,j])
    trace["supported"] = len(cloud)
    lo, hi = np.zeros(3), np.zeros(3)
    for (axis,end),rows in cloud.items():
        x,w,m = np.array(rows).T
        if max(abs(m))*np.ptp(x)>1.:
            continue
        # Treat the old hull as one more measurement with 1 px uncertainty.
        delta = (x@w)/(w.sum()+max(m**2))
        if abs(delta) > .06*sz[axis] or abs(delta)*max(abs(m))>3.:
            continue
        (lo,hi)[end][axis] = delta
    trace["extent_delta"] = (hi-lo).tolist()
    need(np.max(abs(hi-lo))>.025,"unresolved_endpoints")
    out = v+(_SIGNS*(hi-lo)+lo)@axes
    need(np.array_equal(lines.facing(out,cam),lines.facing(v,cam)), "visibility_changed")
    return measure.geometry((sz+hi-lo)[[1,2,0]],out,cam)


def solve(frames,cam,maps,initial,baseline):
    info = {}
    try:
        need(baseline is not None,"no_established_planes")
        v = np.array(baseline.proposal["corners"])
        eyes = [[np.stack([t[k] for t in half]).mean(0,dtype='f')
                 for k in ("left","right")] for half in (frames[:4],frames[4:])]
        model = bounded(v,cam,eyes,info)
        updated = dict(model,method=baseline.proposal["method"])
        if baseline.zones is not None:
            baseline.zones.disjoint(updated)
        ev,chart = baseline.evidence,baseline.chart
        engine=current.Refit(chart,ev.eyes,*ev.observed,updated)
        visibility.check(frames,cam,updated)
        solid_evidence.check(updated,cam,ev.eyes,ev.observed,refit=engine)
        acquire.half_check({},ev,engine,review=True)
        return model,info
    except measure.NUMERIC as exc:
        return {"reason":str(exc)[:85] or "unresolved"}, info
