"""Pick a complementary upright pose after accepting a static measurement.

This is a view planner, never evidence of measurement accuracy. A rotation
is about the vertical through the centre of the footprint, not a camera
movement. Test both calibrated eyes, all eight corners and the complete
turn. Do not ask the operator to change a box, lens or camera setting.
"""
import numpy as np
from .. import measure
from ..joint import lines
from ..optics.projective import Pose
from ..panels import need


# 11x11 native support and guard space on each end of an observable face.
MIN_SPAN = 22.
MIN_ANGLE = 15.
TOLERANCE = 5
STEP = .5
CANDIDATES = np.r_[np.arange(-60, -9, 5), np.arange(10, 61, 5)]
LIMIT = int((60+TOLERANCE)/STEP)
SWEEP = np.arange(-LIMIT, LIMIT+1)*STEP
THETA = np.deg2rad(SWEEP)
C,S = np.cos(THETA)[:,None,None],np.sin(THETA)[:,None,None]


def turn(points, axis):
    parallel = (points@axis)[:,None]*axis
    return parallel + (points-parallel)*C + np.cross(axis,points)*S


def aperture(xy):
    """Smallest altitude to either opposing edge of a projected quadrilateral."""
    ab = np.roll(xy,-1,axis=-2)-xy
    ac = np.roll(xy,1,axis=-2)-xy
    area = abs(ab[...,0]*ac[...,1]-ab[...,1]*ac[...,0])
    return np.min(area/np.maximum(1.e-8,np.maximum(
        np.linalg.norm(ab,axis=-1),np.linalg.norm(ac,axis=-1))),axis=(-1,-2))


def sweep(corners, cam, previous):
    pose = Pose.read(corners,cam)
    order = [1,2,0] if pose.side[1]>=pose.side[2] else [2,1,0]
    measure.geometry(pose.side[order],corners,cam)
    up = pose.axes[0]
    need(up[1]<-.45 and np.isfinite(list(cam[k] for k in
         ("fx","fy","baseline_mm","cx","cy","d_cx"))).all()
         and min(cam["fx"],cam["fy"],cam["baseline_mm"])>0., "unsupported_projection")
    axes = turn(pose.axes,up)
    pts = pose.center+turn(pose.points()-pose.center,up)
    z = pts[:,:,2]
    safe = np.min(z,axis=1)>60.
    z = np.maximum(60.,z)
    q = cam["fx"]*cam["baseline_mm"]/z+cam["d_cx"]
    left = pts[:,:,:2]*[cam["fx"],cam["fy"]]/z[:,:,None]+[cam["cx"],cam["cy"]]
    xy = np.stack((left,left.copy()),axis=1)
    xy[:,1,:,0] -= q
    safe &= np.all((q>1.)&(q<94.),axis=1)
    border = [cam.get("width",640)-8.,cam.get("height",480)-8.]
    safe &= np.all((xy>=8.)&(xy<border),axis=(1,2,3))
    # A valid final orientation cannot be reached through a clipped one.
    reachable = safe.copy()
    reachable[:LIMIT+1] = np.logical_and.accumulate(safe[LIMIT::-1])[::-1]
    reachable[LIMIT:] = np.logical_and.accumulate(safe[LIMIT:])

    eyes = np.array([[0.,0.,0.],[cam["baseline_mm"],0.,0.]])
    d = np.einsum("eij,ejk->eik",axes,(eyes[None]-pts[:,0,None,:]).transpose(0,2,1))
    # For each upright wall the two optical centres must be on the
    # same outside half-space. Track the narrower of both visible walls.
    spans = []
    for k in (1,2):
        stride = 4 if k==1 else 2
        front = d[:,k].max(1)<0.
        back = d[:,k].min(1)>pose.side[k]
        ids = (back.astype(int)<<k)[:,None]+[0,1,1+stride,stride]
        polygon = xy.transpose(0,2,1,3)[np.arange(len(xy))[:,None],ids].transpose(0,2,1,3)
        spans.append(np.where(front|back,aperture(polygon),0.))
    width = np.minimum(*spans)

    delta = pose.center-eyes.mean(0)
    facing = abs(axes[:,order]@(delta/np.linalg.norm(delta)))
    refs = np.asarray([v.facing for v in previous])
    need(refs.shape in ((1,3),(2,3)) and np.isfinite(refs).all() and
         np.allclose(facing[LIMIT],refs[-1]),"pose_mismatch")
    angular = np.rad2deg(np.arccos(np.clip(facing@refs.T,-1.,1.)))
    # The three-shot protocol needs one sufficiently different pair, not
    # three pairs 15 degrees apart. Still prefer a genuinely new bearing
    # to going back to the first direction.
    values = np.max(angular,axis=1)
    nearest = np.min(angular,axis=1)
    # Name a screen end only when moving it backwards is unambiguous in
    # both eyes. Positive rotation moves the right side away for a level rig.
    bottom = xy[LIMIT,:,::2,0]
    backwards = np.ones(len(xy),bool)
    for screen in bottom:
        lo,hi = int(screen.argmin())*2,int(screen.argmax())*2
        backwards &= ((z[:,hi]-z[LIMIT,hi])*SWEEP>0.) & ((z[:,lo]-z[LIMIT,lo])*SWEEP<0.)
    return reachable,backwards,width,values,nearest


def options(corners,cam,previous):
    """Compute the same feasibility checks for every requested turn."""
    safe,away,span,angle,nearest=sweep(corners,cam,previous)
    ids=(LIMIT+np.rint(CANDIDATES/STEP).astype(int))[:,None]
    radius=int(TOLERANCE/STEP)
    check=ids+np.arange(-radius,radius+1)
    valid=(safe&away)[check].all(1)
    width=np.min(span[check],axis=1)
    separation=np.min(angle[check],axis=1)
    return valid,width,separation,np.min(nearest[check],axis=1)


def suggest(corners,cam,previous):
    """Return only a turn, never an invented set of sides or a pass/fail."""
    try:
        safe,width,angle,nearest=options(corners,cam,previous)
        ok = np.flatnonzero(safe & (width>=MIN_SPAN) & (angle>=MIN_ANGLE)
                            & (abs(CANDIDATES)>=MIN_ANGLE+TOLERANCE))
        if not len(ok):
            return None
        if len(previous)>1:
            # Prefer a different relative view of the narrow side. A
            # left/right mirror may give the same folded viewing direction.
            useful = np.minimum(nearest, MIN_ANGLE)
            ok = ok[useful[ok] >= useful[ok].max()-STEP]
        # Maximise worst-case aperture across views under the pose constraint.
        # Treat a difference smaller than a pixel as a tie; turn less.
        near = ok[width[ok]>=width[ok].max()-1.]
        best = min(near,key=lambda i:(abs(CANDIDATES[i]),-angle[i],-width[i]))
        step=int(CANDIDATES[best])
        return dict(away="right" if step>0 else "left",angle_deg=abs(step),
                    min_face_px=int(np.floor(width[best])),separation_deg=int(np.floor(angle[best])),
                    tolerance_deg=TOLERANCE,simulated=True,accuracy_verified=False)
    except measure.NUMERIC:
        return None
