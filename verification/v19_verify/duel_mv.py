"""Pooled, development-only diagnostic. Each pose retains its own depth and edges.

Only independently matched faces can supply a second observation. A repeated
print cannot identify physical objects. Live adoption requires a deliberate
same-item session and must not use an automatic cross-session history.
"""
from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from itertools import combinations
from collections import Counter
import dev_roll as d
import duel_run as tr
import multi_view_affinity as affinity

from geometry_v11 import measure
from geometry_v11.joint import current, lines
from geometry_v11.optics import native, projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import bundle_views as bv, solid_evidence, visibility
from geometry_v11.v19 import acquire

np = d.np
ARMS = ('bundle', 'extent')
METHODS = ('refine', *ARMS)


def source():
    return d.version(Path(__file__),Path(affinity.__file__),Path(tr.__file__),
                     Path(tr.control.__file__),native.SO,native.TAG,
                     tr.grid_cache.MODULE,tr.grid_cache.STAMP,*tr.control.cold_kernel.paths())


def axis_map(link):
    # No size-based identity, or size-based edge assignment.
    first=np.array(link["face_i"],int)
    second=np.roll(link["face_j"],-link["turns_ccw_j"])
    tags={}
    for a,b in ((0,1),(1,2),(2,3),(3,0)):
        u,v=int(first[a]^first[b]),int(second[a]^second[b])
        need(u in (1,2,4) and v in (1,2,4) and tags.get(u,v)==v,"nonrigid_match")
        tags[u]=v
    need(len(set(tags.values()))==len(tags)==2,"nonbijective_match")
    tags[7-sum(tags.keys())]=7-sum(tags.values())
    need(tags[1]==1,"changed_base")
    return np.array([tags[i].bit_length()-1 for i in (1,2,4)])


def cliques(n,links):
    # No transitive closure. All selected edges must agree on the axis mapping.
    lookup={(x["i"],x["j"]):x for x in links}
    graph=[set() for _ in range(n)]
    for i,j in lookup:
        graph[i].add(j)
        graph[j].add(i)

    def visit(r,p,x):
        if not p and not x and len(r)>1:
            yield tuple(sorted(r))
        for i in sorted(p):
            yield from visit(r|{i},p&graph[i],x&graph[i])
            p.remove(i)
            x.add(i)

    result=[None]*n
    ranked=[[] for _ in range(n)]
    for ids in visit(set(),set(range(n)),set()):
        quality=0.
        order={ids[0]:np.arange(3)}
        for i,j in combinations(ids,2):
            hit=lookup[i,j]
            quality+=hit["right_ncc"]*hit["hull"]*hit["left_inliers"]
            permutation=axis_map(hit)[order[i]]
            if j in order and not np.array_equal(order[j],permutation):
                break
            order[j]=permutation
        else:
            for i in ids:
                ranked[i].append((len(ids),quality,ids,order))
    for i,valid in enumerate(ranked):
        if valid:
            valid.sort(key=lambda item:item[:2],reverse=True)
            if len(valid)==1 or valid[0][:2]!=valid[1][:2]:
                result[i]=valid[0][2:]
    return result


def leverage(view):
    uv=lines.projection(view.pose.points(),view.pose.cam)
    scale=[]
    for j in view.order:
        bit=1<<j
        a=np.flatnonzero((np.arange(8)&bit)==0)
        scale.append(np.median(np.linalg.norm(uv[:,a+bit]-uv[:,a],axis=-1)))
    return np.array(scale)


def common_size(views):
    vals=np.array([v.lengths(v.pose) for v in views])
    need(np.max(np.ptp(np.log(vals),axis=0))<np.log(1.18),"incompatible_views")
    # Pixel samples on a straight edge are correlated; use linear rather
    # than quadratic weights to limit the dominance of a close-up shot.
    w=np.array([leverage(v) for v in views])
    log=np.log(vals)
    mu=np.median(log,axis=0)
    for _ in range(8):
        q=w/np.hypot(1.,(log-mu)*50.)
        mu=(q*log).sum(axis=0)/q.sum(axis=0)
    return np.exp(mu)


def reposition(view,size):
    # Keep three lengths constant. Cancel the apparent scaling component
    # of the disparity derivative in both the Jacobian and the update.
    seed=view.pose
    size=size[np.argsort(view.order)]
    lengths=size-seed.side
    seen=lines.facing(seed.points(),seed.cam)
    center=seed.center+.5*(lengths*(seen[0].astype(float)-seen[1].astype(float)))@seed.axes
    p=pg.Pose(center,seed.axes,size,seed.cam)
    history=np.zeros(6)
    prior=np.array([4.,4.,.22,.012,.012,.012])
    for _ in range(8):
        e,J,w=view.residual(p,(1.,1.,1.))
        j=J[:,:6].copy()
        j[:,2]+=J[:,6:]@(size/seed.cam["baseline_mm"])
        h=(j.T*w)@j+np.diag(prior**-2)
        dx=np.linalg.solve(h,-((j.T*w)@e+history/prior**2))
        p=p.step(np.r_[dx,dx[2]*size/seed.cam["baseline_mm"]])
        history+=dx
        if np.linalg.norm(dx/prior)<.0005:
            break
    need(np.max(abs(size-p.side))<1.e-6,"slipped_dimension")
    return measure.geometry(size[[1,2,0]],p.points(),p.cam)

def proposals(snapshots,assignments):
    cache={}
    for i,valid in enumerate(assignments):
        if valid is None:
            yield dict.fromkeys(ARMS,dict(reason="no_independent_view"))
            continue
        group,order=valid
        if group not in cache:
            results={k:{} for k in group}
            views=[replace(snapshots[k],order=order[k]) for k in group]
            try:
                size=common_size(views)
                for idx,v in zip(group,views,strict=True):
                    results[idx]["extent"]=reposition(v,size)
                for idx,(p,_) in zip(group,bv.solve(views),strict=True):
                    results[idx]["bundle"]=p
            except measure.NUMERIC as error:
                for candidate in results.values():
                    for arm in ARMS:
                        candidate.setdefault(arm,dict(reason=str(error)[:90]))
            cache[group]=results
        yield cache[group][i]


def validate(frames,chart,base,model,ev,method):
    cam=chart.cam
    a=np.asarray(base["corners"])
    b=np.asarray(model["corners"])
    shift=np.linalg.norm(lines.projection(a,cam)-lines.projection(b,cam),axis=-1)
    need(shift.max()<=4. and np.max(abs(np.log(np.array(model["dims"])/base["dims"])))<=np.log(1.08),
         "outside_hull")
    need(np.array_equal(lines.facing(a,cam),lines.facing(b,cam)),"changed_observation")
    need(np.linalg.norm(lines.basis(b)[0][0]-chart.n)<np.deg2rad(3.),"changed_vertical")
    proposed=dict(model,method=method)
    engine=current.Refit(chart,ev.eyes,*ev.observed,proposed)
    visibility.check(frames,cam,proposed)
    solid_evidence.check(proposed,cam,ev.eyes,ev.observed,refit=engine)
    acquire.half_check({},ev,engine,review=True)
    q=engine.patch
    native_q=np.median(abs(q.predict(b)-q.reference))
    need(native_q<=min(.28,np.median(abs(q.predict(a)-q.reference))+.045),"new_depth_conflict")
    return tr.shape(model,cam)


def predict():
    d.require(tr.ungraded() and native.connect(),"unsealed prediction")
    ident=source()
    plan,maps,camera=tr.setup()
    views,features,order,methods,base=[],[],[],[],{}
    for key,frames,cam in tr.control.samples():
        d.require(key not in base and cam==camera and
                  all(plan.check(f.tobytes())==0 for f in frames),"input changed")
        _,state,old=tr.anchors(frames,cam)
        order.append(key)
        base[key]=old
        observation,feature,method=None,None,None
        if state is not None:
            try:
                method=state.proposal["method"]
                ev=state.evidence
                observation=bv.Snapshot.observe(state.chart,ev.eyes,*ev.observed,state.proposal)
                feature=affinity.encode(frames,cam,old)
            except measure.NUMERIC:
                observation=None
        views.append(observation)
        features.append(feature)
        methods.append(method)
    links=affinity.pairs(features)
    assignments=cliques(len(views),links)
    candidates=dict(zip(order,proposals(views,assignments),strict=True))
    del features
    rows={}
    for i,(key,frames,cam) in enumerate(tr.control.samples()):
        d.require(key==order[i] and cam==camera,"changed development roll")
        row={"refine":base[key]}
        trial=candidates[key]
        diag={}
        ev=native.Evidence(frames) if assignments[i] else None
        for name in ARMS:
            model=trial[name]
            if "reason" not in model:
                try:
                    model=validate(frames,views[i].packet.chart,base[key],model,ev,methods[i])
                except measure.NUMERIC as exc:
                    model={"reason":str(exc)[:87] or "refused"}
            diag[name]=model.get("reason","used")
            row[name]=model if "dims" in model else base[key]
        row["decision"]=diag
        row["views"]=len(assignments[i][0]) if assignments[i] else 1
        rows[key]=row
    d.require(ident==source() and len(rows)==27 and tr.ungraded(),"changed solver")
    print("paired",len(links),"groups",Counter(r["views"] for r in rows.values()))
    for arm in ARMS:
        print(arm,Counter(r["decision"][arm] for r in rows.values()))
    d.save("multiview_pred",dict(type="mv_pooled",grid=plan.digest,source=ident,rows=rows,
           methods=list(METHODS),blind=False,board=False,development_only=True,
           appearance_pairs=len(links),operator_confirmed=False,accuracy_verified=False))


if __name__=="__main__":
    predict()
