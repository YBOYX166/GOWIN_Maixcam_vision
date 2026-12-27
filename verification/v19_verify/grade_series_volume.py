"""Fixed-population assessment of series volume. No decision made by this file."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import dev_roll as d
from dev_roll import np, require
import grade_repeat
from grade_repeat_paired import assess
import series_volume as test


def run(name):
    p=d.read(name)
    require(p["type"]=="consistent_volume" and p["source"]==test.version() and
            p["development_only"] and p["blind"] is p["operator_confirmed"] is
            p["accuracy_verified"] is False and p["methods"]==list(test.METHODS)
            and sha256(d.path(p["name"]).read_bytes()).hexdigest()==p["prior"],"unbound")
    tv,control=test.audit.prior(p["name"])
    targets=grade_repeat.targets()
    counts={k:Counter() for k in p["methods"]}
    for r,answers in zip(tv["rows"],p["outputs"],strict=True):
        ids=r["ids"]
        require((answers is None)==("rows" not in r["action"]),"changed gate")
        if set(ids)-set(targets) or len({targets[i][0] for i in ids})>1:
            continue
        for k in counts:
            counts[k]["all"]+=1
        if answers is None:
            continue
        spans=np.asarray([control["rows"][i]["solo"]["dims"] for i in ids])
        expected=np.median(np.prod(spans,axis=1))
        truth=targets[ids[0]][0]
        caps=[targets[i][1] for i in ids]
        for method,stat in counts.items():
            dims=np.asarray(answers[method])
            require(np.all(dims>=spans.min(0)-1.e-7) and np.all(dims<=spans.max(0)+1.e-7)
                    and (method=="median" or np.isclose(dims.prod(),expected,rtol=1.e-9)),"range")
            stat["returned"]+=1
            for label,cap in [("strict",min(caps)),*(("own",z) for z in caps)]:
                old=assess(answers["median"],truth,cap)
                new=assess(dims,truth,cap)
                for metric,x,y in zip(("sides","four"),old,new):
                    stat[label+"_"+metric]+=int(y)
                    stat[label+"_"+metric+"_loss"]+=int(x and not y)
    for method,record in counts.items():
        print(method,dict(record))
    d.save("volume_grade",dict(type="consistent_volume_grade",prediction=sha256(d.path(name).read_bytes()).hexdigest(),
           source={Path(f).name:sha256(Path(f).read_bytes()).hexdigest() for f in
                   (__file__,grade_repeat.__file__,assess.__code__.co_filename)},
           counts=counts,independent=False,operator_confirmed=False,blind=False,
           accuracy_verified=False,development_only=True))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("name")
    run(**vars(p.parse_args()))
