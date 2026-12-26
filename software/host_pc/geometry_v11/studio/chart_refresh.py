"""This-exposure refit of an independently observed front.

The same number of disparity probes near an edge must work for both a
small far rectangle and a large unprinted margin. Use two local bands AND
an interior band normalized by the opposite edge. A line with no evidence
of a finite depth break cannot on its own locate a parcel.
"""
from types import SimpleNamespace
import numpy as np
from .. import panels as p, visible
from ..panels import need
from . import chart_steps, chart_strips


def perimeter(data,cam,world,n,depth,sigma,scale):
    q,c=data[2:]
    # Index the opposite edge in reverse, so samples share one normal.
    a=np.linspace(.1,.9,49)
    base=world[:,None,:]*(1.-a[:,None])+np.roll(world,-1,axis=0)[:,None,:]*a[:,None]
    span=np.roll(base,2,axis=0)[:,::-1,:]-base
    unit=span/np.linalg.norm(span,axis=2)[:,:,None]
    local=np.array([6.,9.,-12.,-17.,-22.])
    xyz=np.concatenate((base[:,:,None,:]+scale*unit[:,:,None,:]*local[:,None],
                        base[:,:,None,:]+span[:,:,None,:]*np.array([.105,.16])[:,None]),axis=2)
    xy=p.project(xyz,cam)
    x,y=np.rint(xy).astype(np.int32).transpose(3,0,1,2)
    valid=(x>=0)&(x<640)&(y>=0)&(y<480)
    x=np.clip(x,0,639)
    y=np.clip(y,0,479)
    measured=q[y,x]/64.
    good=valid&((c[y,x]&18)==2)&(measured>0.)&(measured<96.)
    pred=(cam["fx"]*cam["baseline_mm"]/depth*(n[0]*(x-cam["cx"])/cam["fx"]+
          n[1]*(y-cam["cy"])/cam["fy"]+n[2])+cam["d_cx"])
    diff=measured-pred
    tol=max(.6,3.5*sigma)
    same=(abs(diff)<=tol)&good
    nearby=same[:,:,:2].any(2)
    inner=nearby|(same[:,:,5:]&((c[y[:,:,5:],x[:,:,5:]]&210)==194)).any(2)
    continues=same[:,:,2:5].any(2)
    farther=(good[:,:,2:5]&(diff[:,:,2:5]<-tol)).any(2)
    result=[dict(inside=float(i),continues=float(j),farther=float(k)) for i,j,k in
            zip(inner.mean(1),continues.mean(1),farther.mean(1))]
    need((farther.mean(1)>.25).sum()>=2,"missing_depth_break")
    need((inner.mean(1)>.2).sum()>=3,"unsupported_perimeter")
    need(continues.mean(1).max()<.5,"continued_surface")
    return result


def refit(data,cam,anchor,seed):
    poly=np.asarray(anchor["left"],float)
    need(poly.shape==(4,2) and np.isfinite(poly).all() and poly.min()>=3 and
         (poly<np.array([637,477])).all(),"invalid_panel")
    q,c=data[2:]
    x=np.linspace(.07,.93,43)[None,:,None]
    y=np.linspace(.07,.93,33)[:,None,None]
    uv=(1.-y)*((1.-x)*poly[0]+x*poly[1])+y*((1.-x)*poly[3]+x*poly[2])
    X,Y=np.rint(uv).astype(int).transpose(2,0,1)
    d=q[Y,X]/64.
    ok=((c[Y,X]&210)==194)&(d>0.)&(d<96.)
    need(ok.sum()>=90,"weak_interior")
    n,depth,sigma=p.pencil(np.column_stack([X[ok],Y[ok],d[ok]]),cam)
    need(sigma<.35,"unreliable_interior")
    expected=cam["fx"]*cam["baseline_mm"]/depth*(n[0]*(X-cam["cx"])/cam["fx"]+
                 n[1]*(Y-cam["cy"])/cam["fy"]+n[2])+cam["d_cx"]
    good=ok&(abs(d-expected)<max(.4,2.8*sigma))
    need(good.sum()>.74*ok.sum(),"mixed_interior")
    r,t=np.nonzero(good)
    quarters=(t>=21).astype(int)+2*(r>=16).astype(int)
    need(np.bincount(quarters,minlength=4).min()>=8,"missing_quarter")
    ray=p.rays(poly,cam)
    need((ray@n).min()>.1,"grazing_front")
    xyz=ray*(depth/(ray@n))[:,None]
    center=xyz.mean(0)
    scale=center[2]/cam["fx"]
    right=p.unit(xyz[1]+xyz[2]-xyz[0]-xyz[3])
    basis=np.column_stack([right,np.cross(n,right)])
    coords=(xyz-center)@basis/scale
    half=(coords*np.array([[-1.,-1.],[1.,-1.],[1.,1.],[-1.,1.]])).mean(0)
    need(min(half)>8.5 and scale>0.,"folded_bounds")
    chart=SimpleNamespace(center=center,basis=basis,scale=scale)
    offsets,angles,w,quality=np.array(chart_strips.scans(data,cam,chart,-half,half)).T
    shift=np.average(angles,weights=w)
    need(abs(shift)<.045 and max(abs(angles))<.095,"moving_border")
    l,r,t,b=chart_steps.margins(data,cam,chart,offsets,shift)
    need(min(r-l,b-t)>=17.,"small_face")
    z=np.array([[l,t],[r,t],[r,b],[l,b]])
    mid=z.mean(0)
    corners=center+scale*(mid+(z-mid)@p.rotate(shift).T)@basis.T
    views=[p.project(corners,cam,i) for i in (0,1)]
    need(all(np.isfinite(k).all() and k.min()>=4. and (k<[636.,476.]).all()
             for k in views),"truncated_image")
    exterior=perimeter(data,cam,corners,n,depth,sigma,scale)
    bounds=np.r_[views[0].min(0),views[0].max(0)]
    return dict(left=views[0].tolist(),right=views[1].tolist(),corners=corners.tolist(),
           normal=n.tolist(),n=int(good.sum()),sigma_px=sigma,observed=[(r-l)*scale,(b-t)*scale],
           xyz=corners.mean(0).tolist(),exterior=exterior,contrast=quality.tolist(),
           proposal_iou=visible.correspondence(bounds,seed),thickness_observed=False)
