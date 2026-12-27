"""Score only the sealed selection. Never choose a solver on a per-truth basis."""
import argparse
import json
from pathlib import Path
import numpy as np

import turn_resolve as policy
from turn_resolve import CHANGES, PATHS, compare, digest, require
from rotation_grade import metric, score
from rotation import plan, write


def summary(items, names, passed):
    out = {}
    for name in names:
        cases = [r[name] for r in items if "false_positive" not in r[name]]
        e = [v["errors_pct"] for v in cases if "errors_pct" in v]
        correct = [i for i,v in enumerate(cases) if v[passed]]
        refs = [i for i,r in enumerate([r for r in items if "false_positive" not in r[name]])
                if r["primary"][passed]]
        out[name] = dict(total=len(cases),returned=len(e),
                         sides=sum(v.get("sides",v.get("pass_sides",False)) for v in cases),
                         passed=len(correct),gained=sorted(set(correct)-set(refs)),
                         lost=sorted(set(refs)-set(correct)),
                         false=sum(row[name].get("false_positive",False) for row in items),
                         p50=np.median(e,0).round(4).tolist() if e else [],
                         p90=np.percentile(e,90,axis=0).round(4).tolist() if e else [])
    return out


def grade(groups,roster):
    images,series = [],[]
    for group,(items,_,_) in zip(groups,roster,strict=True):
        for f,model in zip(items,group["models"],strict=True):
            images.append({n:score(f,model[n]) for n in CHANGES})
        series.append({n:metric(items[0],group["tracks"][n]) for n in PATHS})
    totals=dict(single=summary(images,CHANGES,"pass_all"),multi=summary(series,PATHS,"four"))
    for unit,rows in totals.items():
        print(unit, "returned/sides/pass/false | gain/lost | p50")
        for k,v in rows.items():
            print(k,*(v[n] for n in ("returned","sides","passed","false")),
                  "|",len(v["gained"]),len(v["lost"]),"|",v["p50"])
    return dict(images=images,series=series,totals=totals)


def main(name,seal):
    root=compare.folder_name(name)
    path=root/"selection.json"
    require(digest(path)==seal,"unsealed_selection")
    src=json.loads(path.read_bytes())
    require(src["sources"]==policy.sources() and not src["physical"] and not src["blind"]
            and digest(root/"predictions.json")==src["sensors"],"input_changed")
    totals=grade(src["groups"],list(plan(src["batch"])))
    totals.update(source=seal,scorer=digest(Path(__file__)))
    print("GRADE", write(root/"score.json",totals))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("seal")
    a=p.parse_args()
    main(a.name,a.seal)
