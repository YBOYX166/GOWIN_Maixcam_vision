"""Small independent analytic motion fixtures. No movie or optical suite input.

A pinhole ground/wall scene and a random printed cuboid. Rasterize only
the visible planes of the cuboid, with independent luminance / confidence
noise on consecutive exposures. Q6 is *analytic*, not a measured RTL result.
"""
import os
from pathlib import Path
import sys
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS",
          "NUMEXPR_NUM_THREADS","OPENCV_FOR_THREADS_NUM"):
    os.environ[k]="1"
import numpy as np
import cv2
cv2.setNumThreads(1)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software"/"host_pc"))
from geometry_v11.v20.turn_witness import Track
from geometry_v11.v20 import wire

H,W = 720,1280


def paper(seed):
    rng=np.random.default_rng(seed)
    img=np.full((256,256),172,"u1")
    for _ in range(105):
        x,y=map(int,rng.integers(4,241,2))
        u,v=map(int,rng.integers(3,25,2))
        col=int(rng.integers(35,115))
        if rng.integers(0,2):
            cv2.rectangle(img,(x,y),(x+u,y+v),col,-1)
        else:
            cv2.circle(img,(x,y),max(2,u//3),col,2)
    return cv2.GaussianBlur(img,(3,3),.55)


class Rig:
    def __init__(self,seed=3):
        rng=np.random.default_rng(seed)
        fx=rng.uniform(930.,1180.)
        self.cam=c=dict(width=W,height=H,fx=fx,fy=fx*1.005,cx=636.,cy=362.,
                        d_cx=.11,baseline_mm=30.)
        self.fb=c["fx"]*c["baseline_mm"]
        self.center=np.array([c["cx"],c["cy"]])
        self.f=np.array([c["fx"],c["fy"]])
        dist=rng.uniform(1090.,1760.)
        level=rng.uniform(520.,720.)
        self.sides=rng.uniform([170.,275.,145.],[280.,410.,205.])
        center_y=level-self.sides[0]/2.
        pitch=np.arctan2(center_y,dist)+rng.uniform(-.04,.04)
        cp,sp=np.cos(pitch),np.sin(pitch)
        base=np.array([[1.,0.,0.],[0.,cp,sp],[0.,-sp,cp]])
        self.x,self.g,self.z=base
        self.origin=np.array([rng.uniform(-.055,.055)*dist,center_y,dist])@base
        self.angles=rng.choice([-1,1])*np.radians(np.array([21.,44.,68.])+rng.uniform(-2.,2.,3))
        self.tiles=[[paper(seed*41+j+11*other) for j in range(3)] for other in (0,1)]
        self.white=np.full((H,W),102,"u1")
        self.white[::51]=119
        self.white[:,::43]=85
        den=((np.arange(H)-c["cy"])*cp/c["fy"]+sp)/level
        far=1./(dist*2.2)
        ground=self.fb*np.maximum(den,far)
        self.floor=np.broadcast_to(np.rint((ground+c["d_cx"])*64).astype("u2")[:,None],(H,W))
        self.trusted=np.full((H,W),0x82,"u1")
        self.random=np.random.default_rng(seed+1207)
        self.old=None
        self.cache=None

    def project(self,angle,*,other=0,scale=1.,shift=0.):
        if angle is None:
            return self.white,self.floor,self.trusted,(500,270,770,430)
        c,s=np.cos(angle),np.sin(angle)
        axes=np.array([-self.g,c*self.x+s*self.z,-s*self.x+c*self.z])
        center=self.origin+shift*self.x
        spans=self.sides*np.array([1.,scale,1.])
        gray,q=self.white.copy(),self.floor.copy()
        bounds=[]
        for j,normal in enumerate(axes):
            distance=center@normal
            if abs(distance)<spans[j]/2.:
                continue
            midpoint=center-np.sign(distance)*normal*spans[j]/2.
            side=np.arange(3)!=j
            xyz=midpoint+np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])@(
                axes[side]*spans[side,None])
            poly=xyz[:,:2]*self.f/xyz[:,2,None]+self.center
            x,y,w,h=cv2.boundingRect(poly.astype("f"))
            if min(x,y,W-x-w,H-y-h)<12:
                raise ValueError("unobservable lab fixture")
            bounds.append((x,y,x+w,y+h))
            uv=poly-[x,y]
            src=np.array([[0,0],[255,0],[255,255],[0,255]],"f")
            T=cv2.getPerspectiveTransform(src,uv.astype("f"))
            color=cv2.warpPerspective(self.tiles[other][j],T,(w,h),borderMode=cv2.BORDER_REPLICATE)
            mask=cv2.fillConvexPoly(np.zeros((h,w),"u1"),np.rint(uv).astype("i4"),1).astype(bool)
            yy,xx=np.mgrid[y:y+h,x:x+w]
            ray=(normal[0]*(xx-self.center[0])/self.f[0]
                 +normal[1]*(yy-self.center[1])/self.f[1]+normal[2])
            disp=self.fb*ray/(midpoint@normal)+self.cam["d_cx"]
            gray[y:y+h,x:x+w][mask]=color[mask]
            q[y:y+h,x:x+w][mask]=np.rint(64.*disp[mask]).astype("u2")
        b=np.array(bounds)
        rect=tuple(map(int,[*b[:,:2].min(0)-4,*b[:,2:].max(0)+4]))
        return gray,q,self.trusted,rect

    def frame(self,angle,*,other=0,scale=1.,shift=0.,occluded=False):
        args=(angle,other,scale,shift)
        if args!=self.old:
            self.cache=self.project(angle,other=other,scale=scale,shift=shift)
            self.old=args
        gray,q,conf,rect=self.cache
        preview,measured,flags=gray.copy(),q.copy(),conf.copy()
        x,y,r,b=rect
        a=np.s_[y:b,x:r]
        rng=self.random
        noise=lambda n:rng.integers(-n,n+1,(b-y,r-x),dtype="i2")
        preview[a]=((gray[a]+noise(4)+8)//17*17).astype("u1")
        measured[a]=(q[a]+noise(9)).astype("u2")
        blank=noise(20)
        flags[a][blank>15]=0x10
        measured[a][blank< -18]=65535
        if occluded:
            preview[a]=85
            measured[a]=65535
            flags[a]=0
        return preview,measured,flags


def create(seed,*,dwell,turns=25,scenario="turn"):
    rig=Rig(seed)
    a,b,c=rig.angles
    seq=[]
    ranges=[]
    for i,heading in enumerate((a,b,c)):
        if scenario=="stationary":
            heading=a
        begin=len(seq)
        for j in range(dwell):
            seq.append(dict(angle=heading, other=int(scenario=="swap" and i>=1)))
        ranges.append((begin,begin+10))
        if i==2:
            break
        for j in range(turns):
            t=(j+1.)/(turns+1.)
            change=t*t*(3.-2.*t)
            angle=(a if scenario=="stationary" else
                   heading+change*(rig.angles[i+1]-heading))
            seq.append(dict(angle=angle,other=int(scenario=="swap" and i>=1)))
    k=ranges[1][0]+dwell//2+5
    if scenario=="empty":
        seq[k]=dict(angle=None)
    elif scenario=="occlusion":
        seq[k]=dict(angle=b,occluded=True)
    elif scenario=="flex":
        for j in range(turns):
            seq[dwell+j]["scale"]=1.+.24*np.sin((j+1.)*np.pi/(turns+1.))**2
    elif scenario=="slide":
        for j in range(turns):
            seq[dwell+j]["shift"]=210.*(j+1.)/(turns+1.)
        for o in seq[dwell+turns:]:
            o["shift"]=210.
    return rig,seq,ranges


def depth_stress(rng,q,flags):
    """4x4 correlated return holes/noise on all surfaces, including rear wall."""
    def expand(table):
        return cv2.resize(table,(W,H),interpolation=cv2.INTER_NEAREST)
    size=(H//4,W//4)
    valid=q<6144
    error=expand(np.rint(rng.normal(0.,.2*64,size)).astype("i2"))
    dirty=expand(rng.integers(0,100,size,dtype="u1"))
    q[~valid]=0
    cv2.add(q,error,q,dtype=cv2.CV_16U)
    np.minimum(q,6143,out=q)
    q[~valid]=65535
    flags[dirty<22]=16
    active=dirty>=98
    q[active]=rng.integers(1,6144,size=np.count_nonzero(active),dtype="u2")


def decoded(seq,images,*,start=0):
    """Recreate a complete LIVE payload for decoder/clock negative tests.
    No UDP, no device. Header fields stand for an already validated stream.
    """
    from zlib import crc32
    preview,q,conf=images
    data=np.empty(wire.COUNT//2,wire.PAIR)
    encoded=(np.where(q==65535,6144,q).astype("u2")
             |((conf&0x02).astype("u2")<<12)
             |((conf&0x10).astype("u2")<<10)
             |((conf&0x80).astype("u2")<<8))
    data["words"][:]=encoded.reshape(-1,2)
    compact=preview.reshape(-1,2)>>4
    data["display"][:]=compact[:,0] | (compact[:,1]<<4)
    arrays=wire.unpack(data,False)
    for output,source in zip((arrays[3],arrays[0],arrays[1]),images,strict=True):
        assert np.array_equal(output,source)
    invalid=wire.COUNT-int(np.count_nonzero((q>0)&(q<6144)))
    excluded=wire.COUNT-int(np.count_nonzero(arrays[2]))
    profile=wire.Profile(0x06000001,3,10,False,("127.0.0.1",52010))
    tick=seq*648686
    arrival=tick/27.e6
    return wire.Frame(profile,(seq+start)&wire.MASK32,tick,1,830,830,
                      crc32(data),invalid,excluded,550123,arrival,
                      arrival+.02,0,*arrays)
