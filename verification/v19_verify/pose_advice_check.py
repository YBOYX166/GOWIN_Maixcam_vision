"""Independent rendering of proposed commands on *numerical* E97 boxes only.

No new observations are taken. A reachable simulated destination is not a
new measurement. Test a denser angle lattice than the guide; use a matrix
exponential, an independent face-area formula and separate camera centres.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys

import dev_roll as d
from dev_roll import np,require,cv2
import duel_repeat
from geometry_v11.quality import pose_advice as plan
from geometry_v11.optics.projective import Pose
from geometry_v11 import measure


def identity():
    return {str(Path(p).relative_to(d.ROOT).as_posix()):sha256(Path(p).read_bytes()).hexdigest()
            for p in (__file__,plan.__file__,plan.lines.__file__,measure.__file__,
                      duel_repeat.__file__,sys.modules[Pose.__module__].__file__)}


def turn(pose, angle):
    R=cv2.Rodrigues(np.deg2rad(angle)*pose.axes[0])[0]
    return Pose(pose.center,pose.axes@R.T,pose.side,pose.cam)


def visible(pose, delta, previous):
    cam=pose.cam
    step=np.sign(delta)*.25
    sweep=np.arange(0,delta+step*20+step/2,step)
    turns=np.stack([cv2.Rodrigues(np.deg2rad(a)*pose.axes[0])[0] for a in sweep])
    v=pose.center+(pose.points()-pose.center)@turns.transpose(0,2,1)
    Z=v[:,:,2]
    if Z.min()<=60.:
        return "clip",0.,0.
    q=cam["fx"]*cam["baseline_mm"]/Z+cam["d_cx"]
    if q.min()<=1. or q.max()>=94.:
        return "disparity",0.,0.
    target=np.flatnonzero(abs(sweep-delta)<=5.)
    eyes=np.array([[0.,0.,0.],[cam["baseline_mm"],0.,0.]])
    axis=pose.axes@turns[target].transpose(0,2,1)
    sides=axis[:,[1,2]]
    both=np.einsum("nki,ei->nke",sides,eyes-pose.center)
    med=pose.side[1:]*.5
    out=np.where((both>med[None,:,None]).all(2),1,
                 np.where((both< -med[None,:,None]).all(2),0,-1))
    if np.any(out<0):
        return "missing_wall",0.,0.
    widths=[]
    for index,eye in enumerate(eyes):
        pts=v-eye
        uv=pts[:,:,:2]/Z[:,:,None]*[cam["fx"],cam["fy"]]+[cam["cx"]-index*cam["d_cx"],cam["cy"]]
        if (uv<8.).any() or (uv>=[632.,472.]).any():
            return "clip",0.,0.
        x=uv[0,::2,0]
        far,near=(x.argmax(),x.argmin()) if delta>0 else (x.argmin(),x.argmax())
        if np.any(Z[target,2*far]<=Z[0,2*far]) or np.any(Z[target,2*near]>=Z[0,2*near]):
            return "wrong_turn",0.,0.
        for k,step in enumerate((4,2)):
            start=out[:,k]*(2<<k)
            quad=uv[target[:,None],start[:,None]+[0,1,step+1,step]]
            # Distances from both opposite endpoints to each finite side's
            # supporting line, using arclength-normalised line coefficients.
            ab=np.roll(quad,-1,axis=1)-quad
            normal=ab[:,:,[1,0]]*[1.,-1.]/np.maximum(1.e-8,np.linalg.norm(ab,axis=2)[:,:,None])
            for i in (2,3):
                diff=np.roll(quad,-i,axis=1)-quad
                widths.append(np.min(abs((diff*normal).sum(-1))))
    width=min(widths)
    if width<22.:
        return "narrow",width,0.
    mid=pose.center-eyes.mean(0)
    order = [1,2,0] if pose.side[1]>=pose.side[2] else [2,1,0]
    dirs=np.abs(axis[:,order]@mid)/np.linalg.norm(mid)
    angles=[np.rad2deg(np.arccos(np.clip(dirs@v.facing,-1.,1.))) for v in previous]
    separation=np.min(np.max(angles,axis=0))
    return ("ok" if separation>=15. else "similar"),width,separation


def evaluate(model,cam):
    p=Pose.read(model["corners"],cam)
    prev=[duel_repeat.readout(model,cam)]
    fixed={}
    for angle in (-35,35):
        result,width,sep=visible(p,angle,prev)
        fixed[str(angle)]=dict(status=result,span=width,separation=sep)
    guide=[]
    for index in (0,1):
        command=plan.suggest(p.points(),cam,prev)
        if command is None:
            break
        amount=command["angle_deg"]*(1 if command["away"]=="right" else -1)
        verdict,width,sep=visible(p,amount,prev)
        require(verdict=="ok" and width>=command["min_face_px"]-1.e-5 and
                sep>=command["separation_deg"]-1.e-5,"invalid proposed rotation")
        guide.append(command)
        p=turn(p,amount)
        size=p.side[[1,2,0]]
        model=measure.geometry(size,p.points(),cam)
        prev.append(duel_repeat.readout(model,cam))
    return dict(fixed=fixed,steps=guide)


def run(name):
    src=identity()
    p=d.read(name)
    require(p["type"]=="duel_e97_v1" and p["route"]=="action" and
            p["blind"] is p["board"] is p["accuracy_verified"] is False and
            p["development_only"] is True and len(p["rows"])==27,"unsupported profile")
    results=[]
    for r in p["rows"].values():
        require(r["solo"]==r["refine"],"inconsistent control")
        if "dims" in r["solo"]:
            results.append(evaluate(r["solo"],p["camera"]))
    counts=Counter(len(x["steps"]) for x in results)
    print("simulated rotations per model",counts)
    for a in ("-35","35"):
        print("fixed",a,Counter(x["fixed"][a]["status"] for x in results))
    print("either fixed",sum(any(y["status"]=="ok" for y in x["fixed"].values()) for x in results))
    require(src==identity() and len(results)==19 and "grade" not in sys.modules and
            "joint_score" not in sys.modules,"scope")
    d.save("pose_advice",dict(type="pose_sweep",items=results,source=src,name=name,
           anchors=sha256(d.path(name).read_bytes()).hexdigest(),planned=True,
           development_only=True,board=False,blind=False,accuracy_verified=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("name")
    run(**vars(p.parse_args()))
