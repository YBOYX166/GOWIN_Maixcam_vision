"""Current-frame proof near an independently acquired plane.

A proposal is an orientation and a broad field of view, never a coordinate.
The position is one untouched E99 hardware word, with its matching Q6 and
cross-check flags, for the current exposure alone.
"""
from types import SimpleNamespace
import cv2
import numpy as np
from .. import panels as p
from ..panels import need
from . import patch_witness as witness, chart_search
from .chart_contact import layer_test, flanks


def interior(x,y,good):
    """Find a support point, allowing an unprinted centre.

    Maximize the weakest nearby quadrant among the currently supported
    positions. A global split at the middle of the bounding rectangle can
    lie outside every printed region. All four quadrants remain mandatory.
    """
    w,h=float(x[-1]-x[0]),float(y[-1]-y[0])
    r=min(42.,max(14.,.4*min(w,h)))
    row,col=np.nonzero(good)
    prefix=np.pad(good.astype("i4"),((1,0),(1,0))).cumsum(0).cumsum(1)
    i,j=x[col],y[row]
    l,rgt=np.searchsorted(x,i-r),np.searchsorted(x,i+r,side="right")
    t,b=np.searchsorted(y,j-r),np.searchsorted(y,j+r,side="right")
    def count(Y,X,V,U):
        return prefix[V,U]-prefix[Y,U]-prefix[V,X]+prefix[Y,X]
    weakest=np.minimum.reduce((count(t,l,row,col),count(t,col+1,row,rgt),
             count(row+1,l,b,col),count(row+1,col+1,b,rgt)))
    ok=weakest>=9
    need(ok.any(),"partial_patch")
    score=((i-.5*(x[0]+x[-1]))/w)**2+((j-.5*(y[0]+y[-1]))/h)**2
    best=np.argmax(np.where(ok, np.minimum(weakest,25)/25.-score,-1.))
    return np.array([i[best],j[best]],float)


def fit(data, cam, hypothesis):
    q,c = data[2:]
    n = np.asarray(hypothesis["normal"],float)
    off = hypothesis["distance"]
    lo,hi = np.asarray(hypothesis["bounds"],float)
    need((lo>=0.).all() and (hi<np.array(q.shape[::-1])).all() and min(hi-lo)>=24.,
         "bad_search_bounds")
    a,b,k = chart_search.coeff(cam,n,off)
    x = np.unique(np.rint(np.linspace(lo[0],hi[0],49)).astype(int))
    y = np.unique(np.rint(np.linspace(lo[1],hi[1],37)).astype(int))
    area = np.ix_(y,x)
    code = c[area]
    disp = q[area]/64.
    usable = ((code & 211)==195)&(disp>=2.)&(disp<96.)
    pred = a*x + b*y[:,None] + k
    candidate = usable&(abs(pred-disp)<np.clip(.027*pred,.32,.65))
    need(candidate.sum()>=88 and candidate.sum()>=.60*usable.sum(),"unconfirmed_area")
    row,col = np.nonzero(candidate)
    samples = np.column_stack([x[col],y[row],disp[row,col]])
    normal,distance,noise = p.pencil(samples,cam)
    need(noise<.24 and abs(normal[1])<.55 and normal[2]>.35 and
         np.linalg.norm(normal-n)<.11,"changed_orientation")
    a,b,k = chart_search.coeff(cam,normal,distance)
    plane = a*x+b*y[:,None]+k
    diff = abs(disp-plane)
    good = candidate&(diff<np.clip(.02*disp,.17,.39))
    center = interior(x,y,good)
    need(good.sum()>=.6*usable.sum() and np.max(abs(pred-plane))<.55,"new_layer")
    return SimpleNamespace(normal=normal,distance=distance,samples=samples,center=center)


def locate(data,cam,payload,hypothesis):
    patch = fit(data,cam,hypothesis)
    return _locate(data,cam,payload,patch,witness.stereo(data,cam,patch))


def _locate(data,cam,payload,patch,stereo):
    ref,lo,hi,inv,corr = stereo
    layer_test(data,lo,hi,inv)
    evidence = flanks(data,ref,lo,hi,inv)
    rec = witness.choose(data,cam,payload,patch.center,lo,hi,inv)
    need((lo<=rec["uv"]).all() and (rec["uv"]<=hi).all(),"outside_patch")
    return dict(record=rec,normal=patch.normal.tolist(),edge_counts=evidence,correlation=corr,
                component=dict(window=np.r_[np.floor(lo),np.ceil(hi)].astype(int).tolist()))


def inside_test(data,poly,coeff):
    """Challenge an extended contour against measured regions *inside* it.

    Never trust an edge solely because a second line on a background has
    contrast. Examine a strip one eighth of a face inside all four edges.
    """
    q,c = data[2:]
    t = np.linspace(.14,.86,25)
    side = (poly[:,None,:]*(1.-t[:,None])+np.roll(poly,-1,axis=0)[:,None,:]*t[:,None])
    opposite = np.roll(side,2,axis=0)[:,::-1]
    sample = np.array([.055,.093,.13])
    xy = side[:,:,None,:]+(opposite-side)[:,:,None,:]*sample[:,None]
    x,y = np.rint(xy).astype(int).transpose(3,0,1,2)
    pred = x*coeff[0]+y*coeff[1]+coeff[2]
    measured = q[y,x]/64.
    good = ((c[y,x]&211)==195)&(measured>=2.)&(measured<96.)
    match = good&(abs(pred-measured)<np.clip(.03*pred,.36,.75))
    count = good.sum((1,2))
    need(not ((count>=20)&(match.sum((1,2))<.33*count)).any(),"outside_face")


def eye_test(data, xy, pred):
    """Judge binocular agreement on the measured plane, independent of its four lines."""
    left,right,q,c = data
    x,y = np.rint(xy).astype(int).T
    disp = q[y,x] / 64.
    good = (((c[y,x]&0xd3)==0xc3)&(x-disp>3.)&(disp>=2.)&(disp<96.)&
            (abs(disp-pred)<np.clip(.02*pred,.25,.55)))
    need(good.sum()>=45,"weak_plane")
    xi,yi = x,y
    x,y,d = x[good],y[good],disp[good]
    j = x-d
    i = j.astype(int)
    def agree(a,b):
        u = a.astype(float)-np.mean(a)
        v = b-np.mean(b)
        x2,y2 = u@u, v@v
        return (min(x2,y2) > .08*max(x2,y2) and
                (u@v) > .48*np.sqrt(x2*y2))
    def pair(one,two):
        return one[y,x],two[y,i]*(1.-(j-i))+two[y,i+1]*(j-i)
    u,v=pair(left,right)
    if max(np.var(u),np.var(v))<16. or agree(u,v):
        return
    # Demosaicing and repeated print can alias differently in the two
    # pinholes. Low-pass only the validation luma at the same Q6 bearing.
    # No displacement is searched. A flat low-pass signal proves nothing.
    filtered=[cv2.GaussianBlur(z,(7,7),1.35) for z in (left,right)]
    coarse=pair(*filtered)
    if min(map(np.var,coarse))>16. and agree(*coarse):
        return
    # On separate printed regions the reliable-depth mask itself selects
    # only the high-frequency ink. Test the large-scale layout including
    # the gaps on the same calibrated plane, without filling a single Q6.
    r=xi-pred
    need(r.min()>2. and r.max()<638.,"cropped_warp")
    ix=r.astype(int)
    a=filtered[0][yi,xi].astype(float)
    b=filtered[1][yi,ix]*(1.-(r-ix))+filtered[1][yi,ix+1]*(r-ix)
    a-=a.mean()
    b-=b.mean()
    power=a@a,b@b
    need(min(power)>len(a)*36. and min(power)>.15*max(power) and
         a@b>.68*np.sqrt(power[0]*power[1]),"inconsistent_images")


def confirm(data,cam,face):
    poly = np.asarray(face["left"],float)
    n = np.asarray(face["normal"],float)
    off = n@face["xyz"]
    rel = chart_search.coeff(cam,n,off)
    layer_test(data,poly.min(0),poly.max(0),rel)
    inside_test(data,poly,rel)
    i = np.linspace(.09,.91,32)[None,:,None]
    j = np.linspace(.09,.91,24)[:,None,None]
    xy = ((1.-j)*((1.-i)*poly[0]+i*poly[1])+j*((1.-i)*poly[3]+i*poly[2]))
    xy = np.rint(xy.reshape(-1,2))
    eye_test(data,xy,xy@rel[:2]+rel[2])
    return face
