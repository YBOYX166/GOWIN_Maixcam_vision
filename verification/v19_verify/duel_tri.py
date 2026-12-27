"""Symmetric three-shot test. A shared result must pass all three native views.

Rebuild optically supported triplets from a sealed single-shot control. No
reuse of a picture for two physical visits. Not an identity classifier or a
simulation of a confirmed user session. Overlaps are excluded by the same
selection for every arm, before evaluating any dimension or fitting cost.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import dev_roll as d
import duel_mv as mv
import duel_repeat as rep
from duel_mv import np, affinity, bv, tr
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.panels import need
from geometry_v11.quality import replicate
from geometry_v11.v19 import acquire

ARMS = ("median", "extent")
METHODS = ("refine", *ARMS)


def version():
    return dict(mv.source(),**{str(Path(p).relative_to(d.ROOT).as_posix()):
                sha256(Path(p).read_bytes()).hexdigest() for p in [__file__,mv.__file__,rep.__file__]})


def independent(links):
    # Pre-rank by the weakest direct link. Each exposure can influence at
    # most one result, no single-link chains, no substitution after refusal.
    values = {(p["i"],p["j"]):p for p in links}
    keys = sorted({k for pair in values for k in pair})
    triples = []
    for group in combinations(keys,3):
        edges = list(combinations(group,2))
        if not all(e in values for e in edges):
            continue
        weights = [values[e]["hull"]*values[e]["right_ncc"]*values[e]["left_inliers"] for e in edges]
        triples.append(((min(weights),sum(weights)),group))
    busy, selected = set(), []
    for merit, group in sorted(triples,reverse=True):
        if not busy.isdisjoint(group) or any(z==merit and g!=group and not set(g).isdisjoint(group)
                                              for z,g in triples):
            continue
        busy.update(group)
        selected.append(group)
    return values,len(triples),selected


def check_positions(snapshots,size):
    results = []
    for state,view,frames in snapshots:
        cam = view.pose.cam
        model = mv.reposition(view,size)
        need(np.allclose(model["dims"], size, atol=1.e-6, rtol=0.),"dimension_reorder")
        results.append(mv.validate(frames,state.chart,state.proposal,model,
                                   state.evidence,state.proposal["method"]))
    return results


def full_view(frames, cam, frozen):
    # Reacquire only members of the optical triangles. A differing result,
    # including a temporal veto, is not a new shared measurement.
    seed = acquire.cold(frames,cam,uprights=True,temporal_guard=True)
    state = acquire.reviewed(seed,frames,"refine")
    need(tr.shape(state.proposal,cam)==frozen,"changed_single")
    ev = state.evidence
    return state,bv.Snapshot.observe(state.chart,ev.eyes,*ev.observed,state.proposal),frames

def shared(group,links,values,cam):
    visits = [rep.readout(model,cam) for model,_ in values]
    report = replicate.compare(visits)
    need(report["ok"],report.get("reason","incompatible_view"))
    data = [full_view(frames,cam,model) for model,frames in values]
    by_index = dict(zip(group,[v for _,v,_ in data],strict=True))
    for i,j in combinations(group,2):
        order = mv.axis_map(links[i,j])[by_index[i].order]
        need(np.array_equal(order,by_index[j].order),"misassociated_axes")
    outcomes = {}
    for arm in ARMS:
        try:
            size = (np.asarray(report["median_mm"]) if arm=="median"
                    else mv.common_size([x[1] for x in data]))
            outcomes[arm] = check_positions(data,size)
        except measure.NUMERIC as exc:
            outcomes[arm] = str(exc)[:72] or "no_common_size"
    return outcomes


def trial(name):
    p = d.read(name)
    d.require(tr.ungraded() and native.connect() and p["type"]=="duel_e97_v1" and
              p["source"]==tr.identity(p["route"]) and p["blind"] is p["board"] is False
              and p["development_only"] is True and len(p["rows"])==27, "unverified anchors")
    source = version()
    plan,_,cam = tr.setup()
    d.require(cam==p["camera"] and p["grid_digest"]==plan.digest,"calibration")
    keys,rows,features,cache = [],{},[],{}
    for key,frames,camera in tr.control.samples():
        d.require(key not in rows and camera==cam and all(plan.check(f.tobytes())==0 for f in frames),
                  "invalid input")
        prior = tr.shape(p["rows"][key]["refine"],cam)
        descriptor = None
        if "dims" in prior:
            try:
                descriptor = affinity.encode(frames,cam,prior)
            except measure.NUMERIC:
                pass
            if descriptor:
                cache[key] = (prior,frames)
        features.append(descriptor)
        keys.append(key)
        rows[key] = dict(dict.fromkeys(METHODS,prior),decision=dict.fromkeys(ARMS,"no_triplet"))
    matches = affinity.pairs(features)
    del features
    links,all_count,chosen = independent(matches)
    del matches
    for ids in chosen:
        try:
            outcomes = shared(ids,links,[cache[keys[i]] for i in ids],cam)
        except measure.NUMERIC as err:
            outcomes = dict.fromkeys(ARMS,str(err)[:72] or "ineligible")
        for method,results in outcomes.items():
            for i,k in enumerate(ids):
                row = rows[keys[k]]
                if isinstance(results,str):
                    row["decision"][method]=results
                else:
                    row["decision"][method]="used"
                    row[method]=results[i]
    d.require(all(d.digest(data)==key for key,(_,data) in cache.items()),"mutation")
    cache.clear()
    d.require(len(rows)==27 and tr.ungraded() and source==version(),"changed input")
    print("Direct pairs, triangles, independent triangles",len(links),all_count,len(chosen))
    for m in ARMS:
        print(m,Counter(r["decision"][m] for r in rows.values()))
    d.save("triplet_pred",dict(type="triplet_diagnostic",methods=list(METHODS),rows=rows,source=source,
           inputs=sha256(d.path(name).read_bytes()).hexdigest(),grid=plan.digest,direct=len(links),
           selected=[[keys[i] for i in group] for group in chosen],triangles=all_count,
           operator_confirmed=False,board=False,development_only=True,blind=False,accuracy_verified=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("name")
    trial(**vars(parser.parse_args()))
