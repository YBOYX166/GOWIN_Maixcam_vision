"""Display only aggregate diagnostics, never a replacement qualification gate."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean


def read(directory, expected):
    data = (directory/"diagnostics.json").read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError("changed_score")
    doc = json.loads(data)
    manifest = (directory/"manifest.json").read_bytes()
    if sha256(manifest).hexdigest() != doc["input"] or doc["diagnostic_only"] is not True:
        raise ValueError("changed_manifest")
    sources = json.loads(manifest)
    if (sources["synthetic"], sources["physical"], sources["blind"]) != (True,False,False):
        raise ValueError("wrong_type")
    cases = doc["results"]
    if len(cases) != 7 or sum(k["same"] for k in cases.values()) != 5:
        raise ValueError("incomplete")
    return sources["suites"], cases


def describe(cases):
    same = [row for row in cases.values() if row["same"]]
    def stage(key):
        errors = [(p, r["limit_pct"]) for r in same for p in r[key]["errors"]]
        if len(errors) != 15:
            raise ValueError("denominator")
        values = [p for p, _ in errors if p is not None]
        return dict(valid=len(values),
                    mean_pct=[round(mean(x),4) for x in zip(*values, strict=True)],
                    max_pct=[round(max(x),4) for x in zip(*values, strict=True)],
                    five_views=sum(bool(p and max(p)<t) for p,t in errors),
                    five_groups=sum(r[key]["five"] for r in same),
                    live_groups=sum(r[key]["live"] for r in same))
    return dict(initial=stage("initial"), linked=stage("linked"),
                accepted=sum(r["accepted"] for r in same),
                swaps=sum(r["wrong_merge"] for r in cases.values()),
                empty=sum(r["false_empty"] for r in cases.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("seals", nargs=2)
    args = p.parse_args()
    if not args.run.isascii() or not args.run.isalnum():
        p.error("use an alphanumeric run tag")
    root = Path(__file__).resolve().parents[3]/".sim_out/v20/optical_warp"
    ref, cases = read(root/"prediction_constrained01",
                      "6378ad0d2f7887b1cbede11c2209c95f4310f4d262f77049498aab0eea27eef2")
    base = {k:(v["limit_pct"],v["same"]) for k,v in cases.items()}
    print("reference", describe(cases))
    for arm, seal in zip(("hgt","ray"), args.seals, strict=True):
        suites, trial = read(root/("prediction_"+arm+args.run),seal)
        if ref != suites or base != {k:(v["limit_pct"],v["same"]) for k,v in trial.items()}:
            raise ValueError("different_experiment")
        print(arm, describe(trial))
