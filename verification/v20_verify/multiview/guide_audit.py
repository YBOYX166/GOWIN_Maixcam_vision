"""Measure strict guide eligibility separately from retrospective estimator accuracy."""
from itertools import combinations
import sys
import predict as p
from predict import require, readout
from geometry_v11.v20 import multiview as mv
from geometry_v11.quality import repeat_projection, pose_advice


def sources():
    return p.code(sys.modules[__name__], mv, repeat_projection, pose_advice)


def run():
    spec = sources()
    models, cam = p.control()
    items = {k:readout(v,cam) for k,v in models.items()}
    rows = []
    for ids in combinations(sorted(models),3):
        row = dict(ids=ids, reason="incomplete")
        group = [items[k] for k in ids]
        if all(group):
            try:
                for j, m in enumerate(group):
                    mv.novelty(group[:j], m)
                out = mv.summarize(group, [models[k]["corners"] for k in ids], cam)
                row.update(reason="" if out["show_model"] else out["projection"]["reason"],
                           projection=out["projection"], bearings=out["views_deg"],
                           dims=out["median_mm"])
            except ValueError as exc:
                row.update(reason=str(exc))
        rows.append(row)
    require(len(rows)==2925 and spec==sources() and "grade_repeat" not in sys.modules,
            "prediction scope")
    p.save("guide",dict(rows=rows,source=spec,control=p.SOURCE,blind=False,
                         true_session=False,development_only=True))


def grade(name):
    from collections import Counter
    def errors(x,y):
        ratio=p.np.asarray(x)/y
        return 100.*p.np.abs(p.np.r_[ratio,ratio.prod()]-1.)
    import grade_repeat
    data = p.load(name)
    models,_ = p.control()
    require(not data["blind"] and not data["true_session"] and data["development_only"]
            and data["source"]==sources() and data["control"]==p.SOURCE and
            [tuple(r["ids"]) for r in data["rows"]]==list(combinations(sorted(models),3)),
            "invalid input")
    targets=grade_repeat.targets()
    tally = Counter()
    for r in data["rows"]:
        ids=r["ids"]
        if set(ids)-targets.keys() or len({targets[k][0] for k in ids})!=1:
            continue
        tally["all"] += 1
        tally[r["reason"] or "possible"] += 1
        if r["reason"]:
            continue
        err = errors(r["dims"],targets[ids[0]][0])
        limit = min(targets[k][1] for k in ids)
        tally["sides"] += int(max(err[:3])<limit)
        tally["plus_volume"] += int(max(err)<limit)
    print(dict(tally))
    p.save("guide_summary",dict(control=p.sha(p.OUT/name),count=dict(tally),
                               independent=False,proof_of_real_session=False,blind=False))


if __name__=="__main__":
    run() if len(sys.argv)==1 else grade(sys.argv[1])
