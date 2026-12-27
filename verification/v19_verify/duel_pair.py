"""Propose a repeat measurement from at most one optical mate per pose.

Use a direct face match, never annotations or size-based retrieval. Both
poses must explain the same rigid lengths with their own native observations.
No automated identity claim. This is a development what-if on photographed poses.
"""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import dev_roll as d
import duel_mv as mv
from duel_mv import np, affinity, bv, tr
from geometry_v11 import measure
from geometry_v11.panels import need
from geometry_v11.optics import native, support
from geometry_v11 import burst
from geometry_v11.joint import lines

ARMS = ("two", "joint")
METHODS = ("refine", *ARMS)


def source():
    return {**mv.source(), str(Path(__file__).resolve().relative_to(d.ROOT).as_posix()):
        sha256(Path(__file__).read_bytes()).hexdigest()}


def propose(views):
    dim = mv.common_size(views)
    return [mv.reposition(view,dim) for view in views]


def rank(link):
    return link["left_inliers"]*link["hull"]*link["right_ncc"]


def pair_views(snap,link):
    return [replace(snap[link["i"]],order=np.arange(3)),
            replace(snap[link["j"]],order=mv.axis_map(link))]


def read_anchors(name,plan,camera):
    p=d.read(name)
    d.require(p["type"]=="mv_pooled" and p["source"]==mv.source()
              and p["grid"]==plan.digest and p["blind"] is p["board"] is False
              and p["operator_confirmed"] is False, "unmatched base")
    keys,base,methods,views,features=[],[],[],[],[]
    for k,frames,cam in tr.control.samples():
        d.require(k not in keys and cam==camera and
                  all(plan.check(f.tobytes())==0 for f in frames),"input changed")
        model=p["rows"][k]["refine"]
        keys.append(k)
        base.append(model)
        feature,view,method=None,None,None
        if "dims" in model:
            # Regenerate the release family, never infer it from object size or
            # from a directory. Reject drift from the sealed release baseline.
            _,state,again=tr.anchors(frames,cam)
            d.require(model==again and state is not None,"changed initial pose")
            method=state.proposal["method"]
            try:
                ev=state.evidence
                view=bv.Snapshot.observe(state.chart,ev.eyes,*ev.observed,state.proposal)
                feature=affinity.encode(frames,cam,model)
            except measure.NUMERIC:
                view=None
        features.append(feature)
        views.append(view)
        methods.append(method)
    return keys,base,methods,views,affinity.pairs(features)


def fits(views,links):
    by_pose=[[] for _ in views]
    attempts=[]
    for link in links:
        i,j=link["i"],link["j"]
        pair=pair_views(views,link)
        for m in (i,j):
            by_pose[m].append((rank(link),len(attempts)))
        job=dict(ids=(i,j),support={k:link[k] for k in
                ("left_inliers","hull","right_ncc","quadrants","roof","turns_ccw_j")})
        for method in ARMS:
            try:
                if method=="two":
                    out=propose(pair)
                else:
                    mv.common_size(pair)
                    out=[r[0] for r in bv.solve(pair)]
                need(np.allclose(out[0]["dims"],out[1]["dims"],atol=1e-6,rtol=0.),"unequal_dims")
                job[method]=out
            except measure.NUMERIC as exc:
                job[method]=[dict(reason=str(exc)[:84]) for _ in (i,j)]
        attempts.append(job)
    return by_pose,attempts


def qualify(keys,base,methods,views,by_pose,attempts):
    for i,(key,frames,cam) in enumerate(tr.control.samples()):
        d.require(key==keys[i],"changed development order")
        if not by_pose[i]:
            continue
        ev=native.Evidence(frames)
        for _,idx in by_pose[i]:
            job=attempts[idx]
            off=job["ids"].index(i)
            for method in ARMS:
                model=job[method][off]
                if "reason" in model:
                    continue
                try:
                    job[method][off]=mv.validate(frames,views[i].packet.chart,base[i],model,ev,methods[i])
                except measure.NUMERIC as exc:
                    job[method][off]=dict(reason=str(exc)[:90] or "refused")
    rows={}
    for i,key in enumerate(keys):
        eligible=sorted(by_pose[i],reverse=True)
        job=None
        if eligible and (len(eligible)==1 or eligible[0][0]>eligible[1][0]):
            job=attempts[eligible[0][1]]
        row=dict(refine=base[i],decision={},views=2 if job else 1)
        for method in ARMS:
            row[method]=base[i]
            why="no_independent_pose"
            if job is not None:
                why=next((m["reason"] for m in job[method] if "reason" in m),"used")
                if why=="used":
                    row[method]=job[method][job["ids"].index(i)]
            row["decision"][method]=why
        rows[key]=row
    for job in attempts:
        job["ids"]=[keys[k] for k in job["ids"]]
    return rows


def main(name):
    d.require(tr.ungraded() and native.connect(),"unverified")
    ident=source()
    plan,_,cam=tr.setup()
    data=read_anchors(name,plan,cam)
    keys,base,methods,views,links=data
    by_pose,attempts=fits(views,links)
    rows=qualify(keys,base,methods,views,by_pose,attempts)
    for method in ARMS:
        print(method,Counter(r["decision"][method] for r in rows.values()),
              "pairs",sum(all("dims" in m for m in p[method]) for p in attempts),len(attempts))
    d.require(len(rows)==27 and ident==source() and tr.ungraded(),"changed inputs")
    d.save("pairview_pred",dict(type="pair_view",source=ident,grid=plan.digest,
           rows=rows,methods=list(METHODS),pairs=attempts,blind=False,board=False,
           operator_confirmed=False,development_only=True,accuracy_verified=False,
           input_hash=sha256(d.path(name).read_bytes()).hexdigest()))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("name")
    main(**vars(parser.parse_args()))
