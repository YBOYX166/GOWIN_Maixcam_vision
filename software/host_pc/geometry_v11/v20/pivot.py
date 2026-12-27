"""Condense a calibrated static fit to a small, correlated pose observation.

Each view is fitted independently. Only 8 scalars, an 8x8 information
summary and corners cross the pose boundary. No texture or depth images.
The optional common pivot hypothesis must be explicitly requested. It is
an experimental cross-check, never a source of current XYZ or a new pose.
"""
from dataclasses import dataclass
import numpy as np

from ..optics import adjust, projective
from ..joint import bundle, lines
from ..panels import need
from ..quality import repeat_projection, replicate
from . import multiview as mv


@dataclass(frozen=True)
class Factors:
    value: tuple
    covariance: tuple
    correction: tuple
    corners: tuple
    intrinsic: tuple
    view: replicate.Measurement

    def portable(self):
        # No pixel data, corner images or measured truth is serialized.
        return dict(value=self.value,covariance=self.covariance,
                    correction=self.correction,corners=self.corners,
                    intrinsic=self.intrinsic)

    @classmethod
    def restore(cls, note, cam):
        from .. import measure
        dims=note["value"][:3]
        points=note["corners"]
        check=dict(measure.geometry(dims, points, cam), method="facets")
        return cls(tuple(note["value"]),tuple(map(tuple,note["covariance"])),
                   tuple(note["correction"]),tuple(map(tuple,points)),tuple(note["intrinsic"]),
                   replicate.Measurement.read(check,cam))


def signature(cam):
    return tuple(cam[k] for k in ("fx","fy","cx","cy","baseline_mm","d_cx")) + (
        cam.get("width",640),cam.get("height",480))


def coordinates(pose):
    """Shared L/W/H, up-vector tangent, projected pivot and inverse range.

    Use fx for both pivot components to keep the square-pixel displacement
    convention of Pose.step. In these coordinates, d(centre)/d(pixel shift)
    and d(inverse range)/d(disparity shift) are exactly 1 at the origin.
    """
    cam=pose.cam
    up=pose.axes[0]
    need(up[1]<-.45,"not_upright")
    order=[1,2,0] if pose.side[1]>=pose.side[2] else [2,1,0]
    unit=pose.displacement()
    pivot=np.r_[pose.center[:2],cam["baseline_mm"]]/unit
    values=np.r_[pose.side[order],up[[0,2]],pivot]
    a=np.zeros((8,9))
    a[:3,2]=-values[:3]*unit/cam["baseline_mm"]
    a[:3,6:]=np.eye(3)[order]*unit
    a[3:5,3:6]=np.cross(np.eye(3),up).T[[0,2]]
    a[5:,:3]=np.eye(3)
    return values,a


def observe(model, cam, support, ev):
    view=replicate.Measurement.read(model,cam)
    vertices=np.asarray(model["corners"],float)
    pose=projective.Pose.read(vertices,cam)
    # One chart measured in this exposure group. No gravity borrowed
    # from another shot, box name, nominal angle or reference distance.
    from ..field_corner import Chart
    floor=Chart((support["normal"],support["height_mm"]),cam)
    stroke=lines.extract(ev.eyes,vertices,cam,4.)
    inside=bundle.quantized_observations(cam,vertices,*ev.observed)
    packet=adjust.Packet(stroke,inside,floor)
    e,j,w,s=packet.linearize(pose,(1.,1.,1.))
    robust=w*w/np.sqrt(1.+(e/s)**2)
    prior=np.array([6.,6.,.36,.10,.10,.10,9.,9.,9.])
    h=(j.T*robust)@j+np.diag(prior**-2)
    value,a=coordinates(pose)
    # Marginalize each private yaw and the unshared pose variables.
    # Preserve the off-diagonal scale/length/normal terms between views.
    local=a@np.linalg.solve(h,a.T)
    cov=(local+local.T)*.5
    correction=-(a@np.linalg.solve(h,(j.T*robust)@e))
    need(np.isfinite(cov).all() and np.isfinite(correction).all() and
         np.linalg.eigvalsh(cov).min()>0.,"singular_pose")
    return Factors(tuple(value.tolist()),tuple(map(tuple,cov.tolist())),
                   tuple(correction.tolist()),tuple(map(tuple,vertices.tolist())),
                   signature(cam),view)


def solve(visits,cam,*,mode="pivot",correct=False):
    """Block IRLS in the jointly observed coordinates.

    'shape' shares only edge lengths. 'upright' also shares gravity.
    'pivot' additionally assumes rotation around a stationary centre.
    An 8% size screen is insufficient to establish either physical claim.
    """
    need(len(visits)==replicate.COUNT and all(v.intrinsic==signature(cam) for v in visits),
         "different_profile")
    count={"shape":3,"upright":5,"pivot":8}.get(mode)
    need(count is not None,"unsupported_mode")
    check=replicate.compare([v.view for v in visits])
    need(check["ok"],check["reason"])
    v=np.asarray([r.value for r in visits])
    centres=v[:,5:]
    need(np.isfinite(v).all() and np.all(v[:,7]>0.),"invalid_input")
    if count>=5:
        # Tilt and roll must be compatible with the same fixed camera.
        need(np.linalg.norm(np.ptp(v[:,3:5],axis=0))<=np.sin(np.radians(2.)),
             "different_vertical")
    if count==8:
        # Check both eye centres, using the existing allowed projection
        # displacement. Never align independent placements by dimensions.
        for j,r in enumerate(visits):
            mv.novelty([p.view for p in visits[:j]],r.view)
        for eye in (0.,1.):
            xy=(centres[:,:2]-np.c_[centres[:,2]*eye,np.zeros(len(visits))])
            xy[:,1]*=cam["fy"]/cam["fx"]
            need(np.linalg.norm(np.ptp(xy,axis=0))<=repeat_projection.MAX_MOVE_PX,
                 "pivot_moved")
        need(np.ptp(v[:,7])<=.5,"pivot_depth_changed")
    z=v[:,:count].copy()
    if correct:
        z+=np.asarray([r.correction for r in visits])[:,:count]
    cov=np.asarray([r.covariance for r in visits])[:,:count,:count].copy()
    # A common subpixel edge floor caps the influence of any one face.
    blur=cam["baseline_mm"]/v[:,7]
    cov[:,:3,:3]+=np.eye(3)[None,:,:]*(.25*blur[:,None,None])**2
    need(np.isfinite(cov).all() and np.linalg.eigvalsh(cov).min()>0.,"singular_pose")
    weight=np.linalg.inv(cov)
    center=np.median(z,axis=0)
    for _ in range(12):
        error=z-center
        sq=np.einsum("ij,ijk,ik->i",error,weight,error)
        factor=1./np.sqrt(1.+sq/count)
        h=weight*factor[:,None,None]
        step=np.linalg.solve(h.sum(axis=0),np.einsum("ijk,ik->j",h,error))
        center+=step
        if np.linalg.norm(step)<1.e-6:
            break
    dims=center[:3]
    need(dims[0]>=dims[1] and np.min(dims)>0. and np.isfinite(dims).all(),"crossed_axes")
    proof=repeat_projection.check([r.corners for r in visits],dims,cam)
    return dict(dims=dims.tolist(), volume_cm3=float(np.prod(dims)/1000.),
                projection=proof, compatible=proof["compatible"],kind=mode,
                corrected=correct,diagnostic_only=True,accuracy_verified=False)
