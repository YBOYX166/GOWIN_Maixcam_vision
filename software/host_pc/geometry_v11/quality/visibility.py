"""Independent disproof from the two original images and unsmoothed Q6.

The first test follows the visible wall out to the edge of the stereo field.
The second requires an actually better explanation of the left image at the
observed nearer disparity. Missing or weak samples are not filled in.
"""
import cv2
import numpy as np
from ..joint import lines
from .. import panels
from ..panels import need
from .occlusion import depths


def reaches_border(raw,cam,v,uv):
    h,w=raw[0]["disp_q"].shape
    fb=cam["fx"]*cam["baseline_mm"]
    center=uv.mean(0)
    output=[]
    for i,j,outer in lines.visible(v,cam):
        if not outer or i^j!=1:continue
        a,b=uv[i],uv[j]
        edge=b-a
        norm=np.linalg.norm(edge)
        need(norm>6.,"unresolved_outer_edge")
        n=np.array([edge[1],-edge[0]])/norm
        if n@(a-center)<0:n=-n
        t=np.linspace(.17,.83,31)
        line=a+t[:,None]*edge
        d0=cam["d_cx"]+fb*((1.-t)/v[i,2]+t/v[j,2])
        # Limit of common rectified support. At the left it is the right
        # camera that runs out of pixels first. Exclude the Census radius.
        xcap=np.where(n[0]>0,w-4,d0+3.)
        ycap=h-4 if n[1]>0 else 3.
        remaining=np.minimum((xcap-line[:,0])/n[0] if abs(n[0])>.001 else np.inf,
                             (ycap-line[:,1])/n[1] if abs(n[1])>.001 else np.inf)
        # Test along the whole path, with samples at most three pixels apart.
        low=float(remaining.min())
        if low>2*11:
            output.append(dict(edge=[int(i),int(j)],margin=low,continues=0.))
            continue
        steps=np.arange(0.,2*11+1,2.)
        distances=remaining[:,None]-steps
        probes=line[:,None,:]+distances[:,:,None]*n
        x,y=np.rint(probes).astype(int).transpose(2,0,1)
        support=(x>=0)&(x<w)&(y>=0)&(y<h)&(distances>=5.)
        d,valid=depths(raw,x.clip(0,w-1),y.clip(0,h-1))
        present=support&valid&(d>=d0[:,None]-.5)
        # Require continuous supporting depth *up to the field limit*.
        # An isolated reflection, background texture, or a broken line fails.
        path=(present.sum(1)>=np.maximum(3,support.sum(1)*.66)) & present[:,:2].any(1)
        path&=(np.ptp(np.where(present,d,d0[:,None]),axis=1)<
               np.maximum(1.5,.12*d0))
        output.append(dict(edge=[int(i),int(j)],margin=low,continues=float(path.mean())))
    return output


def face_witness(raw,cam,v,uv,*,depth_sampler=None):
    sample = depths if depth_sampler is None else depth_sampler
    normals,_=lines.basis(v)
    faces=lines.facing(v,cam)
    h,w=raw[0]["disp_q"].shape
    fb=cam["fx"]*cam["baseline_mm"]
    output=[]
    for k,bit in enumerate(lines.BITS):
        if not faces[:,k].any():continue
        a,b=lines.BITS[lines.BITS!=bit]
        first=bit if faces[1,k] else 0
        poly=uv[first+np.array([0,a,a+b,b])]
        start=np.floor(poly.min(0)).astype(int).clip(0,[w-1,h-1])
        xmax,ymax=np.ceil(poly.max(0)).astype(int).clip(0,[w-1,h-1])
        left,top=start
        mask=np.zeros((ymax-top+1,xmax-left+1),"u1")
        cv2.fillConvexPoly(mask,np.rint((poly-start)*32.).astype("i"),1,shift=5)
        core=cv2.erode(mask,np.ones((11,11),"u1"),borderType=cv2.BORDER_CONSTANT,borderValue=0)
        y,x=np.nonzero(core)
        if len(x)<64:continue
        u,s=x+left,y+top
        d,good=sample(raw,u,s)
        target=cam["d_cx"]+fb*(panels.rays(np.c_[u,s],cam)@normals[k])/(normals[k]@v[first])
        # Need competing depth layers *inside the same projected face*.
        close=good&(d>target+np.maximum(1.25,.08*target))
        same=good&(abs(d-target)<.75)
        if min(close.sum(),same.sum())<max(24,.025*len(x)):continue
        # Compare two projected images, on precisely the same pixels. Use
        # a median common offset for global exposure, applied to both.
        def mapped(values):
            return np.pad(values,(0,(-len(values))%512)).astype("f").reshape(-1,512)
        def error(delta,frame):
            ix=u-delta
            gray=cv2.remap(frame["right"],mapped(ix),mapped(s),cv2.INTER_LINEAR)
            return frame["left"][s,u].astype("f")-gray.ravel()[:len(x)]
        both=(u-d>2)&(u-target>2)&(u-target<w-2)
        votes=np.zeros(len(x),"u1")
        for frame in (raw[0],raw[-1]):
            e=error(target,frame)
            offset=np.median(e[same])
            noise=1.4826*np.median(abs(e[same]-offset))
            flat=abs(e-offset)
            closer=abs(error(d,frame)-offset)
            # The measured nearer match must actually explain the anomaly.
            votes+=(both&close&(flat>max(18.,6.*noise))&(closer<.5*flat)).astype("u1")
        marked=close&(votes==2)
        depth=np.zeros_like(mask)
        depth[y,x]=close
        filled=cv2.morphologyEx(depth,cv2.MORPH_CLOSE,np.ones((5,5),"u1"))
        n,labels,stats,_=cv2.connectedComponentsWithStats(filled,8)
        supporting=labels[y[marked],x[marked]]
        if n<2 or not len(supporting):continue
        winner=1+np.argmax(np.bincount(supporting,minlength=n)[1:])
        near=labels[y,x]==winner
        count=int((marked&near).sum())
        span=float(max(stats[winner,2]/mask.shape[1],stats[winner,3]/mask.shape[0]))
        # A local logo cannot supply a full curtain of directional parallax.
        hits=marked&near
        spread=0. if count<2 else max(np.ptp(x[hits])/mask.shape[1],np.ptp(y[hits])/mask.shape[0])
        output.append(dict(face=k,pixels=len(x),closer=float((near&close).mean()),
                           aligned=count,fraction=float(count/len(x)),span=span,extent=float(spread)))
    return output


def audit(raw,cam,model,*,depth_sampler=None):
    v=np.asarray(model["corners"],float)
    need(len(raw)==8 and v.shape==(8,3) and np.isfinite(v).all() and v[:,2].min()>0.,"invalid_hull")
    p=panels.project(v,cam)
    return dict(sides=reaches_border(raw,cam,v,p),
                interior=face_witness(raw,cam,v,p,depth_sampler=depth_sampler))


def check(raw,cam,model,*,depth_sampler=None):
    test=audit(raw,cam,model,depth_sampler=depth_sampler)
    need(not any(t["continues"]>.5 for t in test["sides"]),"side_reaches_border")
    need(not any(t["closer"]>.025 and t["span"]>.38 and t["extent"]>.25 and
                 t["aligned"]>=16 and t["fraction"]>.005 for t in test["interior"]),"occluding_layer")
    return test
