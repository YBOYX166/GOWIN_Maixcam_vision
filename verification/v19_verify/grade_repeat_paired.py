"""One-shot versus three visits, scored for each possible reference member.

Read seals only. Each visit is reused in many triples; there are NOT 198
independent experiments. Pick the same tolerance for a single measurement
and the median. No distances, pose substitutions, new images or label-based
choices between methods.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import dev_roll as d
from dev_roll import np,require
import triple_projection as judge
import grade_repeat


def assess(size, truth, cap):
    if size is None:
        return False, False
    ratio=np.asarray(size)/truth
    err=abs(np.r_[ratio,ratio.prod()]-1.)*100.
    return bool(max(err[:3])<cap),bool(max(err)<cap)


def score(name):
    prior=d.read(name)
    require(prior["type"]=="triple_reprojection" and prior["source"]==judge.version() and
            prior["blind"] is prior["accuracy_verified"] is prior["operator_confirmed"] is False and
            prior["development_only"] and prior["prior"]==
            sha256(d.path(prior["name"]).read_bytes()).hexdigest(),"seal mismatch")
    combo,models=judge.prior(prior["name"])
    targets=grade_repeat.targets()
    out={}
    for trial,check in zip(combo["rows"],prior["checks"],strict=True):
        ids=trial["ids"]
        if set(ids)-set(targets) or len({targets[i][0] for i in ids})!=1:
            continue
        truth=targets[ids[0]][0]
        med=trial["action"].get("rows",{}).get("median")
        require((med is not None)==(check is not None),"missing projection")
        cat="none" if check is None else ("aligned" if check["compatible"] else "warning")
        for i in ids:
            original=models["rows"][i]["solo"].get("dims")
            for kind,limit in (("own",targets[i][1]),("strict",min(targets[k][1] for k in ids))):
                before=assess(original,truth,limit)
                after=assess(med,truth,limit)
                for scope in ("all",cat):
                    record=out.setdefault(kind+"_"+scope,Counter())
                    record["visits"]+=1
                    for k,old,new in zip(("sides","volume_also"),before,after,strict=True):
                        record[k+"_single"]+=int(old)
                        record[k+"_median"]+=int(new)
                        record[k+"_gain"]+=int(new and not old)
                        record[k+"_loss"]+=int(old and not new)
    for key,row in out.items():
        print(key,dict(row))
    d.save("repeat_paired_grade",dict(type="overlapping_series",input_name=name,
           receipt=sha256(d.path(name).read_bytes()).hexdigest(),profile=out,independent=False,
           operator_confirmed=False,blind=False,board=False,development_only=True,
           source={Path(k).name:sha256(Path(k).read_bytes()).hexdigest() for k in
                   (__file__,grade_repeat.__file__)}))


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("name")
    score(**vars(cli.parse_args()))
