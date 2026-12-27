"""Score sealed predictions. Equal-size classes do not establish physical identity."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import sys

import predict as p
from predict import np, require, e
import grade_repeat


def errors(x, y):
    ratio = np.array(x)/y
    return 100.*np.abs(np.r_[ratio, ratio.prod()]-1.)


def score(name):
    seal = p.load(name)
    models, cam = p.control()
    require(seal["type"]=="v20_multiview" and seal["control_sha"]==p.SOURCE and
            seal["source"]==p.code() and seal["development_only"] and not seal["blind"]
            and not seal["accuracy_verified"] and not seal["operator_confirmed"]
            and [tuple(r["ids"]) for r in seal["rows"]]==list(combinations(sorted(models),3)),
            "unverified trial")
    targets = grade_repeat.targets()
    status, returns = Counter(), defaultdict(list)
    for row in seal["rows"]:
        ids = row["ids"]
        if set(ids)-targets.keys() or len({targets[k][0] for k in ids})!=1:
            continue
        status[row["reason"] or "valid"] += 1
        if row["reason"]:
            continue
        require(set(row["estimates"])==set(e.METHODS), "missing arm")
        truth=targets[ids[0]][0]
        limits = [targets[k][1] for k in ids]
        base = errors(row["estimates"]["median"], truth)
        for m,x in row["estimates"].items():
            returns[m].append((truth, limits, base, errors(x,truth)))
    report = {}
    print(dict(status))
    for m in e.METHODS:
        s, v, paired, changes, classes = 0, 0, [0,0], [0,0,0,0], defaultdict(Counter)
        for truth, limits, baseline, err in returns[m]:
            for j,n in enumerate((3,4)):
                old, new = max(baseline[:n]), max(err[:n])
                classes[truth][str(n)] += int(new < min(limits))
                paired[j] += sum(int(new < l) for l in limits)
                changes[2*j] += int(new < min(limits) <= old)
                changes[2*j+1] += int(old < min(limits) <= new)
            s += int(max(err[:3])<min(limits))
            v += int(max(err)<min(limits))
        vals = np.asarray([t[-1] for t in returns[m]])
        stats = dict(strict=[s, v], paired=paired, wins_losses=changes,
                     size_pass=[list((d["3"],d["4"])) for d in (classes[t] for t in sorted(classes))],
                     p50=np.median(vals,0).round(3).tolist(),
                     p90=np.percentile(vals,90,axis=0).round(3).tolist())
        report[m]=stats
        print(m, stats["strict"], paired, changes, stats["p50"])
    p.save("optical_grade", dict(input_sha=p.sha(p.OUT/name), scorer=p.sha(Path(__file__)),
           report=report, status=dict(status), independent=False, blind=False))


if __name__=="__main__":
    score(sys.argv[1])
