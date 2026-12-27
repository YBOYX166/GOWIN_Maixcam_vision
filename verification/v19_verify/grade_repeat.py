"""Post-seal analysis of equal-dimension triples. Not independent trials."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import dev_roll as d
from dev_roll import np, require
import duel_repeat as trial
from joint_score import sealed, lab, history


def targets():
    roster, early, gauges, sizes, empty, _ = sealed(history.JOINT_PRED, archived_e97=True)
    values = {}
    for key, row in roster.items():
        if key in empty:
            continue
        if key in early:
            tier, obj, _ = early[key]["key"]
            spans = tuple(map(float,sizes[obj]))
        else:
            tier = int(gauges[key]["dist_tier_mm"])
            spans = tuple(float(gauges[key][u+"_mm"]) for u in "LWH")
        values[row["sensor_sha256"]] = (spans, lab.LIMITS[tier])
    require(len(values)==21, "missing targets")
    return values


def score(name):
    p = d.read(name)
    require(p["source"]==trial.code() and p["type"]=="triple_diagnostic" and
            p["live"] is p["operator_confirmed"] is p["accuracy_verified"] is p["blind"] is False
            and p["development_only"] is True and p["methods"]==list(trial.METHODS), "wrong receipts")
    for receipt in p["inputs"].values():
        models = d.read(receipt["name"])
        require(receipt["digest"]==sha256(d.path(receipt["name"]).read_bytes()).hexdigest(),
                "incorrect source seal")
    require(list(combinations(sorted(models["rows"]),3)) == [tuple(r["ids"]) for r in p["rows"]],
            "omitted triples")
    values = targets()
    triples = []
    for row in p["rows"]:
        if set(row["ids"]) - set(values):
            continue
        reality = [values[k] for k in row["ids"]]
        if len(set(r[0] for r in reality))==1:
            triples.append((row,reality[0][0],min(r[1] for r in reality)))
    print("Equal-size classes, number of triples", sorted(Counter(s for _,s,_ in triples).values()))
    out = {}
    for route in p["inputs"]:
        out[route] = {}
        failures = Counter(r[route].get("reason","eligible") for r,_,_ in triples)
        print(route, failures)
        for method in trial.METHODS:
            pool = []
            for r,truth,cap in triples:
                dims = r[route].get("rows",{}).get(method)
                if dims is None:
                    continue
                s = np.array(dims)/truth
                error = abs(np.r_[s,s.prod()]-1.)*100.
                pool.append((truth, error, max(error[:3])<cap,max(error)<cap))
            sides = Counter(k for k,_,ok,_ in pool if ok)
            totals = [n for k,n in sorted(Counter(k for _,k,_ in triples).items())]
            counts = [sides[k] for k in sorted(set(k for _,k,_ in triples))]
            result = dict(n=len(triples), returned=len(pool), sides=sum(counts),
                          size_totals=totals, size_pass=counts, four=sum(int(x[3]) for x in pool),
                          median=np.round(np.median([x[1] for x in pool],axis=0),3).tolist() if pool else None)
            print(method, result)
            out[route][method] = result
    d.save("repeat_grade",dict(type="triple_grade",name=name,
           prediction=sha256(d.path(name).read_bytes()).hexdigest(),
           grader=sha256(Path(__file__).read_bytes()).hexdigest(),summary=out,independent=False,
           operator_confirmed=False,accuracy_verified=False,blind=False,development_only=True))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("name")
    score(**vars(parser.parse_args()))
