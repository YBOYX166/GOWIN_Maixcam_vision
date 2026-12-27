"""Produce all estimates before reading any label or forming identity groups."""
import json
from datetime import datetime
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"verification/v19_verify"))
import dev_roll as d
from dev_roll import np, require
from duel_repeat import readout
from geometry_v11.quality.replicate import compare
import estimators as e

ACTION = "duel_action_pred_20261227_131551_242631.json"
SOURCE = "8a96891c275d9aa1122640d0aca78935995a2137bf6cc3cca59d688746e8ebbf"
OUT = ROOT / ".sim_out/v20/multi"


def sha(file):
    return sha256(file.read_bytes()).hexdigest()


def code(*more):
    import duel_repeat
    from geometry_v11.joint import lines
    from geometry_v11.optics import projective
    from geometry_v11.quality import replicate
    modules = [e, duel_repeat, lines, projective, replicate, *more]
    paths = [Path(__file__), *(Path(x.__file__) for x in modules)]
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def save(label, result):
    OUT.mkdir(parents=True, exist_ok=True)
    name = label + datetime.now().strftime("_%Y%m%d_%H%M%S_%f.json")
    data = json.dumps(result, allow_nan=False, default=d.plain, sort_keys=True).encode("ascii")
    f = OUT / name
    require(f.resolve() == f, "redirected")
    with f.open("xb") as fp:
        fp.write(data)
    with f.with_suffix(".sha256").open("x", encoding="ascii") as fp:
        fp.write(sha(f)+"\n")
    print(name, sha(f))
    return name


def load(name):
    f = OUT / name
    require(f.parent == OUT and f.resolve() == f and f.suffix == ".json" and
            sha(f) == f.with_suffix(".sha256").read_text("ascii").strip(), "receipt mismatch")
    return json.loads(f.read_bytes())


def control():
    r = d.read(ACTION)
    require(sha(d.path(ACTION)) == SOURCE and r["development_only"] and len(r["rows"])==27
            and r["route"]=="action" and not r["accuracy_verified"] and not r["blind"]
            and not r["board"] and all(v["refine"]==v["solo"] for v in r["rows"].values()),
            "invalid reference")
    return {k:v["solo"] for k,v in r["rows"].items()}, r["camera"]


def run():
    before = code()
    models, cam = control()
    obs = {k:readout(v,cam) for k,v in models.items()}
    strength = {k:e.support(v["corners"],cam) for k,v in models.items() if obs[k]}
    trials = []
    for ids in combinations(sorted(models), 3):
        items = [obs[k] for k in ids]
        status = compare(items) if all(items) else {"ok":False,"reason":"incomplete"}
        rec = dict(ids=ids, reason=status["reason"])
        if status["ok"]:
            rec.update(estimates=e.estimate(np.array([m.spans for m in items]),
                                           np.stack([strength[k] for k in ids])))
        trials.append(rec)
    require("grade_repeat" not in sys.modules and "joint_score" not in sys.modules
            and len(trials)==2925 and code()==before, "prediction scope")
    return save("optical",dict(type="v20_multiview",control_sha=SOURCE,source=before,
                rows=trials,development_only=True,blind=False,operator_confirmed=False,
                accuracy_verified=False))


if __name__=="__main__":
    run()
