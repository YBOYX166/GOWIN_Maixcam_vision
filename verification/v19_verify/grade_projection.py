"""Grade the sealed numeric diagnostic. Combinations overlap within cartons."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path

import dev_roll as d
import triple_projection as trial
import grade_repeat


def score(name):
    p = d.read(name)
    d.require(p["type"] == "triple_reprojection" and p["source"] == trial.version()
              and p["blind"] is p["accuracy_verified"] is p["operator_confirmed"] is False
              and p["development_only"] and p["prior"] ==
              sha256(d.path(p["name"]).read_bytes()).hexdigest(), "wrong prediction")
    combos, _ = trial.prior(p["name"])
    values = grade_repeat.targets()
    counts, valid = Counter(), Counter()
    for row, check in zip(combos["rows"], p["checks"], strict=True):
        median = row["action"].get("rows", {}).get("median")
        d.require((median is None) == (check is None), "omission")
        if set(row["ids"]) - set(values):
            continue
        group = [values[k] for k in row["ids"]]
        if len(set(item[0] for item in group)) != 1:
            continue
        counts["n"] += 1
        if median is None:
            counts["no_summary"] += 1
            continue
        ratio = d.np.array(median)/group[0][0]
        errs = abs(d.np.r_[ratio, ratio.prod()]-1.)*100.
        limit = min(item[1] for item in group)
        flag = check["reason"] or "compatible"
        counts[flag] += 1
        if max(errs[:3]) < limit:
            valid[flag+"_sides"] += 1
        if max(errs) < limit:
            valid[flag+"_volume_also"] += 1
    print(counts, valid)
    d.save("reproj_grade", dict(type="reproj_grade", name=name,
           pred=sha256(d.path(name).read_bytes()).hexdigest(), counts=counts, successes=valid,
           source={Path(f).name:sha256(Path(f).read_bytes()).hexdigest()
                   for f in (__file__, grade_repeat.__file__)}, independent=False,
           blind=False, operator_confirmed=False, accuracy_verified=False, development_only=True))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name")
    score(**vars(parser.parse_args()))
