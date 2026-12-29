"""Y8 verification-only D96 photometry, independent of box shape and depth.

Inputs are two images and integer sensor sites. No native disparities,
model parameters, object identity, fitted plane or labels enter the search.
All variants produce candidates, NEVER modify receiver data or authorize a box.
"""
from dataclasses import dataclass
import numpy as np

R=5
DIAM=2*R+1
PIXELS=DIAM**2
COUNT=96
BATCH=64
DELTA=np.arange(-R,R+1,dtype=np.int64)
# Two symmetric /5 shear proposals cover one pixel of motion on either
# side of the central row. No plane or sign is supplied to the algorithm.
TILT=np.array([0,1,-1],np.int8)
DISP=np.arange(COUNT)


@dataclass(frozen=True)
class Pick:
    code: np.ndarray       # Q6 or -1 for unavailable
    slope: np.ndarray      # numerator, denominator 5
    strength: np.ndarray
    lead: np.ndarray


@dataclass(frozen=True)
class Result:
    plain: Pick
    slopes: Pick
    paired: np.ndarray


def check(ok,reason):
    if not ok:
        raise ValueError(reason)


def cells(u):
    return np.lib.stride_tricks.sliding_window_view(u,DIAM,axis=-1)


def sums(u):
    # The strip contains one spare integer candidate at both ends.
    return np.sum(cells(u),axis=-1,dtype=np.int32)[:,:,::-1]


def costs(a,b,x,y):
    """Three curves per site. All moments before normalization are exact.

    For d and row offset j, displaced right pixels have coordinate
    x+i-d-j*s/5. Interpolate once. Interpolation of squared intensities
    would be wrong, so retain products between adjacent right pixels.
    """
    h,w=a.shape
    v=y[:,None,None]+DELTA[None,:,None]
    l=a[v,x[:,None,None]+DELTA].astype(np.int32)
    strip=x[:,None,None]+np.arange(-COUNT-R,R+2)
    z=b[v,np.clip(strip,0,w-1)].astype(np.int32)
    # r[...,1:-1] indexes d=0..95. Clipped samples never compete.
    r=sums(z)
    rr=sums(z*z)
    rl=np.einsum("byk,bydk->byd",l,cells(z)[:,:,::-1,:],optimize=False)
    adjacent=sums(z[:,:,:-1]*z[:,:,1:])
    lsum=np.sum(l,axis=(1,2))[:,None]
    lv=PIXELS*np.sum(l*l,axis=(1,2))[:,None]-lsum*lsum
    eligible=(x[:,None]-DISP>=R+1)&(x[:,None]-DISP<w-R-1)
    scores=np.full((len(x),len(TILT),COUNT),-2.,np.float64)
    for i,shift in enumerate(TILT):
        # subwindow for pair d-1,d (negative) or d,d+1 (positive)
        t=(shift*DELTA)[None,:,None]
        move=(t>=0)
        dx=np.abs(t)
        rest=R-dx
        def interp(m):
            return np.sum(rest*m[:,:,1:-1]+dx*np.where(move,m[:,:,2:],m[:,:,:-2]),axis=1)
        mass=interp(r)
        cross=interp(rl)
        energy=np.sum(rest**2*rr[:,:,1:-1]+dx**2*np.where(move,rr[:,:,2:],rr[:,:,:-2])
                      +2*dx*rest*np.where(move,adjacent[:,:,1:],adjacent[:,:,:-1]),axis=1)
        rv=PIXELS*energy-mass*mass
        cov=PIXELS*cross-lsum*mass
        # Reject effectively constant patches. Tests use Y8 units.
        valid=eligible&(lv>=PIXELS**2)&(rv>=(R*PIXELS)**2)
        den=np.sqrt(np.maximum(1.,lv.astype(float)*rv))
        np.divide(cov,den,where=valid,out=scores[:,i])
    return scores


def peak(scores):
    """Choose a slope and an integer, refine only on that same slope."""
    n=len(scores)
    row=np.arange(n)
    winner=np.argmax(scores.reshape(n,-1),axis=1)
    slope,d=np.divmod(winner,COUNT)
    best=scores[row,slope,d]
    before=scores[row,slope,np.maximum(0,d-1)]
    after=scores[row,slope,np.minimum(COUNT-1,d+1)]
    second=np.max(np.where(np.abs(DISP-d[:,None])>1,scores.max(axis=1),-2.),axis=1)
    curve=2*best-before-after
    three=(d>0)&(d<COUNT-1)&(before>=-1.000001)&(after>=-1.000001)
    ok=(best>0)&three&(curve>0.)
    frac=np.divide(after-before,2*curve,where=ok,out=np.zeros(n))
    q=np.rint((d+np.clip(frac,-.5,.5))*64).astype(np.int32)
    return Pick(np.where(ok,q,-1),TILT[slope],best,np.where(second>-2.,best-second,0.))


def fixed(p):
    # A standalone optical cross-check. Always report the unfiltered
    # alternatives too, to expose the cost of imposing these conditions.
    return (p.code>=0)&(p.strength>=.80)&(p.lead>=.10)


def candidates(a,b,x,y):
    check(isinstance(a,np.ndarray) and isinstance(b,np.ndarray) and a.ndim==2
          and a.shape==b.shape and a.dtype==b.dtype==np.uint8 and min(a.shape)>=13,"Y8_pair")
    h,w=a.shape
    x,y=np.asarray(x),np.asarray(y)
    check(x.ndim==1 and x.shape==y.shape and x.dtype.kind in "iu"
          and y.dtype.kind in "iu" and np.all((x>=R)&(x<w-R)&(y>=R)&(y<h-R)),"coordinates")
    x=x.astype(np.int64,copy=False)
    y=y.astype(np.int64,copy=False)
    def empty():
        return Pick(np.full(len(x),-1,np.int32),np.zeros(len(x),np.int8),
                    np.full(len(x),-2.),np.zeros(len(x)))
    plain,slopes=empty(),empty()
    paired=np.zeros(len(x),bool)
    for start in range(0,len(x),BATCH):
        part=slice(start,start+BATCH)
        u,v=x[part],y[part]
        c=costs(a,b,u,v)
        for target,source in ((plain,peak(c[:,:1])),(slopes,peak(c))):
            for attr in ("code","slope","strength","lead"):
                getattr(target,attr)[part]=getattr(source,attr)
        valid=np.flatnonzero(fixed(source))
        if not len(valid):
            continue
        # Center on the nearest integer in the right view, then flip
        # both images to search the opposite epipolar direction.
        loc=w-1-u[valid]+(source.code[valid]+32)//64
        reverse=peak(costs(b[:,::-1],a[:,::-1],loc,v[valid]))
        paired[valid+start]=fixed(reverse)&(np.abs(reverse.code-source.code[valid])<=32)
    return Result(plain,slopes,paired)
