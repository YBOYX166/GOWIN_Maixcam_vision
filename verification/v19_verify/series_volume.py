"""Competing three-visit estimators that preserve a robust observed volume.

No assigned tolerance, box identity, pose group, scene file or true dimension
enters the geometry. Do not report a volume that differs from L*W*H.
"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys

import dev_roll as d
from dev_roll import np,require
import triple_projection as audit

METHODS = ("median","typical_visit","volume","shape")


def correct(x,bounds,target):
    """Least L-infinity log adjustment subject to the interval per edge."""
    low,high=bounds
    a,b=float((low-x).min()),float((high-x).max())
    for _ in range(50):
        t=.5*(a+b)
        if np.clip(x+t,low,high).sum()<target:
            a=t
        else:
            b=t
    result=np.exp(np.clip(x+.5*(a+b),low,high))
    require(abs(np.log(result).sum()-target)<1.e-9,"lost volume")
    return result


def hypotheses(dims):
    require(dims.shape==(3,3) and np.all(np.isfinite(dims)) and dims.min()>0. and
            (dims[:,0]>=dims[:,1]).all(), "invalid models")
    a=np.log(dims)
    bounds=a.min(0),a.max(0)
    V=a.sum(1)
    center=float(np.median(V))
    # In a tie do not choose according to the order of the visits.
    ordered=dims[np.lexsort((dims[:,2],dims[:,1],dims[:,0],V))]
    sides=np.median(dims,axis=0)
    contrasts=a-a.mean(axis=1,keepdims=True)
    ratios=np.median(contrasts,axis=0)
    log_shape=ratios-ratios.mean()+center/3.
    answers=dict(median=sides,typical_visit=ordered[1],
                 volume=correct(np.log(sides),bounds,center),
                 shape=correct(log_shape,bounds,center))
    # A nearly square base may have no labelled direction. Never swap the
    # upright edge with one of the two support axes.
    for key,row in answers.items():
        if row[0]<row[1]:
            answers[key]=row[[1,0,2]]
    return answers


def version():
    return {**audit.version(),Path(__file__).name:sha256(Path(__file__).read_bytes()).hexdigest()}


def run(name):
    src=version()
    triples,control=audit.prior(name)
    outputs=[]
    for row in triples["rows"]:
        if "rows" not in row["action"]:
            outputs.append(None)
            continue
        dims=np.array([control["rows"][k]["solo"]["dims"] for k in row["ids"]])
        answer=hypotheses(dims)
        require(np.allclose(answer["median"],row["action"]["rows"]["median"]),"changed reference")
        outputs.append(answer)
    require(src==version() and "grade_repeat" not in sys.modules and "joint_score" not in sys.modules,
            "prediction scope")
    d.save("volume_pred",dict(type="consistent_volume",name=name,methods=list(METHODS),source=src,
           prior=sha256(d.path(name).read_bytes()).hexdigest(),outputs=outputs,
           development_only=True,operator_confirmed=False,accuracy_verified=False,blind=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("name")
    run(**vars(p.parse_args()))
