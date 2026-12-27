"""Disjoint two- and three-view tests with equal observation sets per arm."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import dev_roll as d
from dev_roll import np, require
import duel_tri as tri
from duel_tri import mv,rep,affinity,tr,measure,native,replicate
from geometry_v11.panels import need
from geometry_v11.joint import lines
import print_rigidity as rigid

ARMS=("balanced","marking")
METHODS=("refine",*ARMS)


def version():
    return dict(tri.version(),**{Path(p).relative_to(d.ROOT).as_posix():
                sha256(Path(p).read_bytes()).hexdigest() for p in (__file__,rigid.__file__)})


def disjoint(links):
    strengths = {(x["i"],x["j"]):x["hull"]*x["right_ncc"]*x["left_inliers"] for x in links}
    busy,result=set(),[]
    for ids in sorted(strengths,key=strengths.get,reverse=True):
        if not busy.isdisjoint(ids) or any(w==strengths[ids] and pair!=ids and
                not set(pair).isdisjoint(ids) for pair,w in strengths.items()):
            continue
        busy.update(ids)
        result.append(ids)
    return result


def held(links,sources,models,cam):
    # The other halves of the two video streams. None of this provisionally
    # held-out print texture is fed into the feature optimizer.
    result=[]
    for edge in links:
        for field,part,eye in (("left",slice(4,None),0),("right",slice(None,4),1)):
            patches=[]
            for i,ids in zip((edge.first,edge.second),edge.ids,strict=True):
                quads=lines.projection(np.asarray(models[i]["corners"]),cam)
                image=np.mean([f[field] for f in sources[i][part]],axis=0,dtype="f")
                patches.append(affinity._field(affinity._patch(image,quads[eye,ids])))
            value=affinity._challenge(*patches,np.eye(3,2))
            need(value and value[0]>=.62 and value[1]>=2,"unconfirmed_print")
            result.append(value[0])
    return np.mean(result)


def estimate(group,cache,features,links,cam,prepared):
    shapes=[cache[i][0] for i in group]
    views=[rep.readout(s,cam) for s in shapes]
    if len(group)==3:
        report=replicate.compare(views)
        need(report["ok"],report["reason"])
    else:
        a,b=views
        need(max(abs(np.log(np.array(a.spans)/b.spans)))<=np.log(1.08),"different_shapes")
        direction=abs(np.dot(a.facing,b.facing))
        need(direction<=np.cos(np.deg2rad(15.)) or max(a.distance/b.distance,b.distance/a.distance)>=1.2,
             "similar_pose")
    for i in group:
        if i not in prepared:
            model,frames=cache[i]
            prepared[i]=tri.full_view(frames,cam,model)
    states=[prepared[i] for i in group]
    pairs={}
    for i,j in combinations(range(len(group)),2):
        link=links[group[i],group[j]]
        need(np.array_equal(mv.axis_map(link)[states[i][1].order],states[j][1].order),
             "wrong_axis")
        pairs[i,j]=link
    joint=rigid.Binding.bind(states,pairs,[features[i] for i in group])
    frames=[f for _,_,f in states]
    outcomes={}
    for name in ARMS:
        try:
            models=joint.models(name=="marking")
            if name=="marking":
                now=held(joint.links,frames,models,cam)
                need(now>=held(joint.links,frames,shapes,cam),"print_not_improved")
            approved=[]
            for (state,view,data),trigger in zip(states,models,strict=True):
                approved.append(mv.validate(data,state.chart,state.proposal,trigger,state.evidence,
                                             state.proposal["method"]))
            outcomes[name]=approved
        except measure.NUMERIC as exc:
            outcomes[name]=str(exc)[:80] or "unsupported_model"
    return outcomes


def test(name):
    p=d.read(name)
    require(tr.ungraded() and native.connect() and p["type"]=="duel_e97_v1" and
            tr.identity(p["route"])==p["source"] and p["blind"] is p["board"] is False and
            p["development_only"] is True and len(p["rows"])==27, "wrong control")
    src=version()
    plan,_,cam=tr.setup()
    require(p["grid_digest"]==plan.digest and p["camera"]==cam,"calibration")
    keys,features,cache,prior=[],[],{},{}
    for i,(key,frames,camera) in enumerate(tr.control.samples()):
        require(key not in prior and cam==camera and all(plan.check(f.tobytes())==0 for f in frames),
                "grid check")
        keys.append(key)
        prior[key]=tr.shape(p["rows"][key]["refine"],cam)
        shapes=affinity.encode(frames,cam,prior[key])
        features.append(shapes)
        if shapes:
            cache[i]=prior[key],frames
    matches=affinity.pairs(features)
    lookup,_,triples=tri.independent(matches)
    work={"pair":disjoint(matches),"triple":triples}
    prepared,studies={},{}
    for mode,selected in work.items():
        rows={k:dict(dict.fromkeys(METHODS,m),decision=dict.fromkeys(ARMS,"no_association"))
              for k,m in prior.items()}
        for group in selected:
            try:
                result=estimate(group,cache,features,lookup,cam,prepared)
            except measure.NUMERIC as e:
                result=dict.fromkeys(ARMS,str(e)[:80] or "unresolved")
            for label,records in result.items():
                for n,i in enumerate(group):
                    row=rows[keys[i]]
                    if isinstance(records,str):
                        row["decision"][label]=records
                    else:
                        row["decision"][label]="used"
                        row[label]=records[n]
        for label in ARMS:
            print(mode,label,Counter(r["decision"][label] for r in rows.values()))
        studies[mode]=dict(rows=rows,selected=[[keys[i] for i in g] for g in selected])
    require(all(d.digest(frames)==keys[i] for i,(_,frames) in cache.items()) and
            src==version() and tr.ungraded() and len(prior)==27,"prediction mutated")
    d.save("marking_pred",dict(type="optical_ties",methods=list(METHODS),sources=src,studies=studies,
           anchors=name,sha=sha256(d.path(name).read_bytes()).hexdigest(),direct=len(matches),
           development_only=True,board=False,blind=False,operator_confirmed=False,accuracy_verified=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("name")
    test(**vars(p.parse_args()))
