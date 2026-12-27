"""Upper bound on three-visit opportunity, using only the frozen print graph.

No identities, annotations, per-view labels, images or camera operation.
Do not infer that a valid set is one physical carton. This check cannot
observe vertex permutations or user-confirmed session continuity.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"gram"))
from predict_gram import previous, d, ungraded
from geometry_v11.v20.registration import guard

np = d.np


def coverage(run,seal):
    d.require(ungraded(),"grading_process")
    baseline,graph,cam = previous(run,seal)
    valid = {uid:m for uid,m in baseline.items() if "dims" in m}
    stats = Counter()
    hits = set()
    for group in combinations(valid,3):
        if not all(v in graph[u] for u,v in combinations(group,2)):
            continue
        stats["3_direct_links"]+=1
        models = [valid[u] for u in group]
        spans = np.stack([m["dims"] for m in models])
        if (spans.max(0)/spans.min(0) > 1.+guard.mv.MAX_SPREAD).any():
            continue
        stats["compatible_spans"]+=1
        if (spans[:,0]/spans[:,1] <= 1.+guard.mv.MAX_SPREAD).any():
            continue
        stats["distinguishable_base"]+=1
        yaw = []
        for m in models:
            p = guard.leverage.projective.Pose.read(m["corners"],cam)
            direction = p.center - [.5*cam["baseline_mm"],0.,0.]
            u,v = abs((p.axes @ direction)[1:])
            yaw.append(np.degrees(np.arctan2(u,v) if p.side[1]>=p.side[2] else np.arctan2(v,u)))
        if min(np.diff(sorted(yaw))) < guard.mv.MIN_SEPARATION:
            continue
        stats["independent_bearings"]+=1
        try:
            for m in models:
                guard.leverage.Observation.read(m,cam)
        except guard.measure.NUMERIC:
            continue
        stats["observable"]+=1
        hits.update(group)
    print({k:stats[k] for k in ("3_direct_links","compatible_spans","distinguishable_base",
                                "independent_bearings","observable")})
    print("at most",len(hits),"of",len(valid),"valid poses; zero proven identities")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("run")
    p.add_argument("seal")
    coverage(**vars(p.parse_args()))
