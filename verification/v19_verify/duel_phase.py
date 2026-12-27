"""Subpixel phase constraints on a rigid solid, without a second depth map.

A rectangle on an already observed surface is rectified in both raw eyes by
the *same* physical plane. Each complex frequency of the two apodized
intensity patches constrains the perturbation of the plane. The fit cannot
choose an independent disparity for a patch. A shared vertical residual
belongs to the pair of cameras, not to the width of the target.
"""
from dataclasses import dataclass
import numpy as np
import cv2

from geometry_v11 import measure
from geometry_v11.panels import need
from geometry_v11.joint import lines, bundle, current
from geometry_v11.optics import projective as pg
from geometry_v11.quality import visibility, solid_evidence
from geometry_v11.v19 import acquire, refine


R = 7
N = 2*R+1
V, U = np.mgrid[-R:R+1, -R:R+1].astype(float)
# Squared cosine taper and its exact spatial derivatives in the finite window.
TAPER = np.outer(np.hanning(N), np.hanning(N))
TAPER /= TAPER.sum()
D_TAPER = np.stack([-np.pi/(2*R) * np.sin(np.pi*x/R) *
                    (.5+.5*np.cos(np.pi*y/R)) / R**2 for x,y in ((U,V),(V,U))])
BAND = ((U**2+V**2 >= 2.) & (U**2+V**2 <= 25.) & ((V>0.) | ((V==0)&(U>0.))))
FREQ = np.stack((U[BAND], V[BAND]), axis=1) * (2.*np.pi/N)


def coefficients(patch):
    """Remove constant offsets; compensate for movement through the taper.

    d/ds FFT[W(x) I(x+s)] = i*w*FFT[W I] - FFT[W' I]. Remove the
    derivative of the weighted mean too. This matters at low frequencies.
    """
    def fft(v):
        return np.fft.fftshift(np.fft.fft2(v),axes=(-1,-2))[...,BAND]
    image = patch-(patch*TAPER).sum((-2,-1),keepdims=True)
    carrier = fft(image*TAPER)
    drift = image[:,None]*D_TAPER
    nuisance = fft(drift-drift.sum((-2,-1),keepdims=True)*TAPER)
    derivative = 1j*FREQ*carrier[...,None]-nuisance.transpose(0,2,1)
    return carrier, derivative


def phase(left,right):
    a,da = coefficients(left)
    b,db = coefficients(right)
    ab = np.abs(a)*np.abs(b)
    # The effective frequency of each translated image depends on how
    # its texture is distributed inside the tapered area. Symmetric fit.
    omega = .5*sum((dc*c.conj()[...,None]).imag /
                    np.maximum(1.e-8,np.abs(c)[...,None]**2) for c,dc in ((a,da),(b,db)))
    angle = np.angle(b*a.conj())
    power = np.sum(ab,axis=1)
    energy = np.sqrt(np.sum(abs(a)**2,axis=1)*np.sum(abs(b)**2,axis=1))
    coherence = (ab*np.cos(angle)).sum(1)/np.maximum(energy,1.e-8)
    keep = ((np.linalg.norm(omega,axis=2)<np.pi) & (ab>.01*power[:,None]) &
            (abs(angle)<1.4) & (np.minimum(abs(a),abs(b))>.35))
    valid = (keep.sum(1)>=5)&(coherence>.65)
    factor = np.where(keep & valid[:,None], ab, 0.)
    w = factor/np.maximum(1.e-8, factor.sum(1)[:,None])
    return angle,omega,w


def lookup(words,u,v):
    i = np.floor(u).astype(int)
    frac = u-i
    a,b = words[v,i],words[v,i+1]
    def decode(x):
        idx=x>>8
        return np.stack([idx%640.+(x&15)/16.,idx//640+((x>>4)&15)/16.],axis=-1)
    xy = decode(a)*(1.-frac[...,None])+decode(b)*frac[...,None]
    valid = (a!=0xffffffff)&(b!=0xffffffff)&((xy>=4.)&(xy<[635.,475.])).all(-1)
    return xy.astype('f'),valid.all((-2,-1))


def patches(pose,data,maps):
    cam = pose.cam
    indices = data.index
    vertices = pose.points()
    pixels = lines.projection(vertices,cam)
    axis = data.ray[:,3].astype(int)
    xy = np.rint(data.ray[:,:2]*[cam["fx"],cam["fy"]]+[cam["cx"],cam["cy"]]).astype(int)
    floors = xy//N
    preference = np.sum((xy%N-R)**2,axis=1)
    # A single ray per nonoverlapping grid bin. Do not count its
    # surrounding pixels as independent evidence.
    order = np.lexsort((preference, floors[:,0], floors[:,1]))
    distinct = np.r_[True, np.any(np.diff(floors[order],axis=0)!=0,axis=1)]
    i = order[distinct]
    xy, axis = xy[i],axis[i]
    a = pose.axes
    distance = np.einsum("ij,ij->i",a,vertices[indices])
    observed = np.asarray(data.counts)>0
    need(np.all(abs(distance[observed])>.25),"grazing_surface")
    coeff = a*((cam["baseline_mm"]*cam["fx"])/np.where(observed,distance,1.))[:,None]
    scale = np.c_[coeff[:,0]/cam["fx"],coeff[:,1]/cam["fy"]]
    du,dv = scale[axis].T
    depth = data.code[i]+data.error(vertices,cam)[i]+cam["d_cx"]
    valid = (depth>1.) & (depth<95.) & (abs(du)<.5) & (abs(dv)<.5)
    for k,bit in enumerate(lines.BITS):
        m = np.flatnonzero(axis==k)
        if not len(m):
            continue
        s,t=lines.BITS[lines.BITS!=bit]
        for eye in (0,1):
            quad = pixels[eye,indices[k]+np.array([0,s,s+t,t])]
            seg = np.roll(quad,-1,axis=0)-quad
            normals = seg[:,[1,0]]*[-1.,1.]/np.maximum(1.e-9,np.linalg.norm(seg,axis=1)[:,None])
            nx,ny = normals.T
            margin = 2.+R*(abs(nx*(1.-eye*scale[k,0]))+abs(ny-eye*nx*scale[k,1]))
            dist = xy[m]@normals.T-eye*depth[m,None]*nx-np.sum(quad*normals,axis=1)
            valid[m] &= ((dist>margin).all(1)|(dist<-margin).all(1))
    rows = np.flatnonzero(valid)
    need(len(rows)>=6,"few_interior_cells")
    def add(z):
        return z[rows,None,None]
    u,v = add(xy[:,0])+U,(add(xy[:,1])+V).astype(int)
    r = u-(add(depth)+U*add(du)+V*add(dv))
    need(np.all((r>=0)&(r<639)&(u>=0)&(u<639)&(v>=0)&(v<480)), "clipped_patch")
    left,l = lookup(maps[:,:,0],u,v)
    right,h = lookup(maps[:,:,1],r,v)
    ok = l&h
    rows = rows[ok]
    need(len(rows)>=6,"few_raw_cells")
    cells = bundle.Interior(indices,data.ray[i[rows]],depth[rows]-cam["d_cx"],
                            np.ones(len(rows)),np.bincount(axis[rows],minlength=3))
    return cells, left[ok],right[ok],du[rows],dv[rows],np.sum(floors[i[rows]],axis=1)%2


def patch_values(frames, field, xy):
    image = np.mean([f[field] for f in frames],axis=0,dtype='f')
    return cv2.remap(image, xy.reshape(-1,N,2),None,cv2.INTER_LANCZOS4).reshape(xy.shape[:-1])


@dataclass
class Spectrum:
    cells: bundle.Interior
    angle: np.ndarray
    gx: np.ndarray
    gy: np.ndarray
    weight: np.ndarray
    fold: np.ndarray

    @classmethod
    def observe(cls, samples, frames):
        cells,l,r,du,dv,fold = samples
        a = patch_values(frames,"raw_left",l)
        b = patch_values(frames,"raw_right",r)
        angle,omega,w = phase(a,b)
        gx = omega[:,:,0]/(1.-du[:,None])
        gy = omega[:,:,1]+dv[:,None]*gx
        # One cell, not one independent observation per Fourier coefficient.
        valid = ((w*gx**2).sum(1)>.15)
        w[~valid]=0.
        ids = cells.ray[:,3].astype(int)
        mass = np.bincount(ids,weights=np.sum(w*gx**2,axis=1))
        w /= (.095**2+.03**2*mass[ids,None])
        return cls(cells,angle,gx,gy,w,fold)

    def residual(self, pose, vertical):
        diff = self.cells.error(pose.points(),pose.cam)
        y = self.cells.ray[:,[2,0,1]]@vertical
        return self.gx*diff[:,None]+self.gy*y[:,None]-self.angle

    def normal(self, pose, vertical, free, use):
        diff, deriv = pg.native(pose,self.cells,*pose.differential())
        a = self.gx[...,None]*(deriv@free)[:,None,:]
        b = self.gy[...,None]*self.cells.ray[:,None,[2,0,1]]
        jac = np.concatenate((a,b),axis=2)
        err = self.gx*diff[:,None]+b@vertical-self.angle
        w = self.weight*use[:,None]/np.hypot(1.,err/.14)
        J = jac.reshape(-1,jac.shape[2])
        return (J.T*w.ravel())@J,J.T@(w*err).ravel()

    def test(self, seed, model, vertical, use):
        # Hold the fitted y correction fixed. Vertical drift on its own
        # must never be counted as support for a new physical model.
        w = self.weight*use[:,None]
        need(np.count_nonzero(w.sum(1))>=3, "no_test_support")
        def value(pose):
            return np.average(np.hypot(.14,self.residual(pose,vertical))-.14,weights=w)
        return value(seed),value(model)


def fit(seed,chart,data,ridges,spec,free,uses):
    pose=seed
    prior=np.array([2.,2.,.20,.03,4.,4.,4.,.30,.40,.40])
    total=np.zeros(len(prior))
    axis=data.ray[:,3].astype(int)
    w=data.inverse_sigma**2
    w=w/(1.+np.bincount(axis, weights=w)[axis]*.03**2)
    for _ in range(6):
        p,g,dn = pose.differential()
        uv,du = pg.optical(seed.cam,p,g)
        _,h,rhs = ridges.normal(uv,du,free)
        q,dq=pg.native(pose,data,p,g,dn)
        height,dh=pg.ground(chart,pose,p,g,dn)
        for e,j,t,r in ((q,dq,w,.18),(height,dh,np.ones(4),2.)):
            u=j@free
            v=u.T*(t/np.hypot(1.,e/r))
            h += v@u
            rhs += v@e
        hh=np.diag(prior**-2)
        gg=hh@total
        hh[:7,:7]+=h
        gg[:7]+=rhs
        for s,use in zip(spec,uses,strict=True):
            a,b=s.normal(pose,total[7:],free,use)
            hh+=a/len(spec)
            gg+=b/len(spec)
        step=np.linalg.solve(hh,-gg)
        if np.linalg.norm(step/prior)<1.e-4:
            break
        total+=step
        pose=pose.step(free@step[:7])
    need(np.max(abs(total[7:]))<=.85 and abs(total[2])<=.40,"outside_phase_model")
    return pose,total[7:]


def solve(frames,cam,maps,initial,baseline):
    info={}
    try:
        need(initial is not None and baseline is not None and initial.trace.get("floor_observed"),
             "no_measured_support")
        seed=pg.Pose.read(baseline.proposal["corners"],cam)
        p=seed.points()
        ev,chart=baseline.evidence,baseline.chart
        obs=bundle.quantized_observations(cam,p,*ev.observed)
        need(np.count_nonzero(obs.counts)>=2,"no_surface_pair")
        sample=patches(seed,obs,maps)
        a,b=[Spectrum.observe(sample,half) for half in (frames[:4],frames[4:])]
        signals=(a.weight.sum(1)>0)&(b.weight.sum(1)>0)
        info["coherent_cells"]=np.bincount(a.cells.ray[signals,3].astype(int),minlength=3).tolist()
        need(min(np.bincount(a.fold[signals],minlength=2))>=3,"texture_unavailable")
        ridges=refine._Edges([refine._ridges(ev.eyes,p,cam)])
        free=np.column_stack([np.eye(9)[:,:3],np.r_[np.zeros(3),seed.axes[0],np.zeros(3)],np.eye(9)[:,6:]])
        info["test"]=[]
        for train,test,t in ((a,b,0),(b,a,1)):
            use=signals&(a.fold==t)
            pose,v=fit(seed,chart,obs,ridges,[train],free,[use])
            before,after=test.test(seed,pose,v,signals&~use)
            info["test"].append([before,after])
        need(all(y<x for x,y in info["test"]),"unconfirmed_phase_gain")
        pose,v=fit(seed,chart,obs,ridges,[a,b],free,[signals,signals])
        info["vertical"]=v.tolist()
        info["pooled"]=[s.test(seed,pose,v,signals) for s in (a,b)]
        need(all(y<x for x,y in info["pooled"]),"one_sided_gain")
        q=pose.points()
        need(np.array_equal(lines.facing(q,cam),lines.facing(p,cam)),"changed_faces")
        need(np.linalg.norm(pose.axes[0]-chart.n)<np.deg2rad(3.),"changed_vertical")
        old=np.asarray(initial.proposal["corners"])
        for anchor in (p,old):
            shift=np.max(np.linalg.norm(lines.projection(q,cam)-lines.projection(anchor,cam),axis=2))
            ratio=pose.side/lines.basis(anchor)[1]
            need(shift<=4. and np.max(abs(np.log(ratio)))<=np.log(1.08),"changed_hull")
        cost=np.median(abs(obs.error(q,cam)))
        need(cost<=min(.28,np.median(abs(obs.error(p,cam)))+.045),"new_depth_conflict")
        item=measure.geometry(pose.side[[1,2,0]],q,cam)
        proposed=dict(item,method=baseline.proposal["method"])
        if baseline.zones is not None:
            baseline.zones.disjoint(proposed)
        engine=current.Refit(chart,ev.eyes,*ev.observed,proposed)
        visibility.check(frames,cam,proposed)
        solid_evidence.check(proposed,cam,ev.eyes,ev.observed,refit=engine)
        acquire.half_check({},ev,engine,review=True)
        return item,info
    except measure.NUMERIC as exc:
        return {"reason":str(exc)[:88] or "phase_unavailable"},info
