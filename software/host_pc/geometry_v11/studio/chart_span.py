"""Locate a measured point on a partial front, with both flanks and one rim.

The open side may meet an unknown surface. No height, thickness, complete
plane, parcel identity, or volume can be inferred. The three lines below
authorize local evidence only. The returned record must be read from the
current hardware payload. Coordinates are never taken from a prediction.
"""
from types import SimpleNamespace
import numpy as np
from .. import panels as p, measure
from ..panels import need
from ..field_lab import panel
from . import chart_contact, chart_envelope, patch_witness, chart_obstruction, chart_strips


def propose(data,cam,patch,rotation):
    xy=patch.xy@rotation
    lo,hi=np.percentile(xy,[.5,99.5],axis=0)
    need(min(hi-lo)>=24.,"small_band")
    x=[]
    for s in (-1,1):
        x.append(chart_envelope.signal(data,cam,patch,rotation,lo,hi,0,s))
    need(x[1]-x[0]>=24.,"narrow_band")
    need(np.mean((xy[:,0]<x[0]-3.)|(xy[:,0]>x[1]+3.))<.05,"inside_print")
    # Store search limits, including the actually sampled vertical interval.
    # Neither endpoint of this interval is a measured object height.
    observed=np.percentile(xy[:,1],[5.,95.])
    need(np.ptp(observed)>=20.,"thin_band")
    guides=[]
    for s in (-1,1):
        try:y=chart_envelope.signal(data,cam,patch,rotation,lo,hi,1,s)
        except measure.NUMERIC:continue
        if np.mean((xy[:,1]-y)*s>3.)>.05:continue
        guides.append((s,float(y)))
    need(guides,"two_flanks_only")
    return dict(axis=(patch.basis@rotation)[:,0].tolist(),origin=patch.center.tolist(),
                limits=list(map(float,x)),interval=observed.tolist(),guides=guides)


def verify_lines(data,cam,patch,prior):
    n=patch.normal
    eye=p.unit(np.array(prior["origin"]))
    need(n@eye>.2,"invalid_chart")
    center=eye*(patch.distance/(eye@n))
    axis=np.asarray(prior["axis"])
    axis=p.unit(axis-(axis@n)*n)
    basis=np.stack((axis,np.cross(n,axis)),axis=1)
    scale=center[2]/cam["fx"]
    frame=SimpleNamespace(center=center,basis=basis,scale=scale)
    top,base=prior["interval"]
    a,b=prior["limits"]
    left,right=chart_strips.scans(data,cam,frame,[a,top],[b,base],posts=True)
    l,r=left[0],right[0]
    need(min(r-l,base-top)>=20. and max(abs(left[1]),abs(right[1]))<.075 and
         abs(left[1]-right[1])<.07,"skewed_posts")
    rim=None
    for side,y in prior["guides"]:
        try:
            row=panel.scan(data,cam,frame,np.eye(2),[l,y],[r,y],1,side,5.)
            need(abs(row[1])<.075 and abs(row[1]-.5*(left[1]+right[1]))<.06,"not_orthogonal")
            need((side==-1 and row[0]<=top+2.) or (side==1 and row[0]>=base-2.),
                 "interior_rim")
        except measure.NUMERIC:continue
        rim=side,row[0]
        break
    need(rim is not None,"missing_cross_edge")
    return frame,l,r,top,base,rim


def evidence(data,cam,patch,frame,l,r,top,base,rim):
    q,c=data[2:]
    ys=np.linspace(top,base,19)
    dx=np.arange(-70,71,2,dtype=float)
    xs=np.r_[l+dx[dx<0],np.linspace(l,r,max(23,int(np.ceil(r-l))+1)),r+dx[dx>0]]
    xyz=frame.center+frame.scale*(frame.basis[:,0]*xs[:,None]+frame.basis[:,1]*ys[:,None,None])
    p0=p.project(xyz,cam)
    xx,yy=np.rint(p0).astype(int).transpose(2,0,1)
    valid=(xx>=1)&(xx<=638)&(yy>=1)&(yy<=478)
    x,y=np.clip(xx,0,639),np.clip(yy,0,479)
    d=q[y,x]/64.
    flags=c[y,x]
    valid&=((flags&18)==2)&(d>=2.)&(d<96.)
    pred=cam["fx"]*cam["baseline_mm"]/xyz[:,:,2]+cam["d_cx"]
    tol=np.clip(.034*pred,.44,1.25)
    same=valid&(abs(d-pred)<tol)
    behind=valid&(d<pred-tol)
    core=(xs>=l)&(xs<=r)
    chart_obstruction.check(data,cam,patch,frame,l,r,top,base)
    # The visible surface has to carry distributed measurements. A
    # blank middle may separate markings, never a clearer, deeper object.
    confirmed=same&((flags&210)==194)
    screen=behind&((flags&211)==195)
    i1=core&(xs>=l+.12*(r-l))&(xs<=r-.12*(r-l))
    need(not chart_contact.blocked(screen[:,i1],flags[:,i1],d[:,i1],0.),
         "open_gap")
    hit=confirmed[:,core]
    need(np.mean(hit.sum(1)>=3)>=.47 and np.mean(hit.any(0))>=.26,"sparse_rays")
    # On the left, the nearer silhouette hides a strip of background
    # in the right camera. Compare only rays outside it in BOTH eyes.
    seats=[]
    for bound,sign in ((l,-1),(r,1)):
        j=int(np.argmin(abs(xs-bound)))
        dx=sign*(xs-bound)
        band=(dx>=8.)&(dx<=np.maximum(29.,pred[:,j,None]+24.))
        ray=sign*(p0[:,:,0]-d-(p0[:,j,0]-pred[:,j])[:,None])
        paired=behind&band&(ray>=3.)
        retreat=paired.sum(1)
        continuation=(band&confirmed).sum(1)
        need(float(np.mean(continuation>=3))<.40,"continued_flank")
        eligible=(retreat>=3)&(retreat>continuation)
        need(eligible.sum()>=8,"unconfirmed_flank")
        seats.append(int(eligible.sum()))
    ends=np.c_[[l,r],[rim[1],rim[1]]]
    metric=frame.center+frame.scale*ends@frame.basis.T
    uv=[p.project(metric,cam,i) for i in (0,1)]
    need(all((v>=6.).all() and (v<[634.,474.]).all() for v in uv),"cropped_rim")
    return seats+[len(ys)],dict(edge="top" if rim[0]<0 else "bottom",
              left=uv[0].tolist(),right=uv[1].tolist())


def observe(data,cam,payload,patch,proposal):
    return _observe(data,cam,payload,patch,proposal,patch_witness.stereo(data,cam,patch))


def _observe(data,cam,payload,patch,proposal,stereo):
    _,lo,hi,inv,corr=stereo
    frame,l,r,t,b,rim=verify_lines(data,cam,patch,proposal)
    counts,segment=evidence(data,cam,patch,frame,l,r,t,b,rim)
    point=patch_witness.choose(data,cam,payload,patch.center,lo,hi,inv)
    need((lo<=point["uv"]).all() and (point["uv"]<=hi).all(),"outside_band")
    # A point on another part of the same plane cannot witness this area.
    local=(np.asarray(point["xyz_mm"])-frame.center)@frame.basis/frame.scale
    need(l+4.<=local[0]<=r-4. and t<=local[1]<=b,"unobserved_sample")
    return dict(record=point,normal=patch.normal.tolist(),correlation=corr,
                component=dict(window=np.r_[np.floor(lo),np.ceil(hi)].astype(int).tolist()),
                edge_counts=counts,rim=segment)
