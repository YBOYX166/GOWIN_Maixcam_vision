"""Compare every diagnostic field on already sealed public inputs.

No scoring schedules or real files are needed. A historical plan is a
test vector, never a new exposure. Includes pair ablations and negatives.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"constrained"))
import predict as ref
from predict import require, hd, io, work, peak, wire, digest
from geometry_v11.v20 import review_once as new

SOURCE = "2477b134f6bdeb3565171852e7855e9a6d65ed6e8c7fac6f663ee23665a45bd7"


def trials():
    root = ref.mobile.dest("prediction_constrained01")
    manifest = root/"manifest.json"
    require(digest(manifest)==SOURCE,"changed_plan_source")
    header = io.read(manifest)
    require(header["suites"] == ref.SUITES and header["synthetic"] is True
            and header["physical"] is False and header["blind"] is False,"non_development")
    records = dict(header["trials"])
    require(len(records)==7,"trial_count")
    for name in ref.SUITES:
        live = []
        for i, f, c, tag in ref.inputs(name):
            require(ref.psutil.virtual_memory().available > 2520*2**20, "memory")
            if i%4==0:
                path = root/f"{name}_{i//4}.json"
                require(records.pop(path.name)==digest(path),"changed_result")
                data = io.read(path)
            require(data["cam"]==c and data["slots"][i]==tag and data["source"]==ref.SUITES[name],
                    "mismatched_exposure")
            if i%4!=3:
                live.append([(k["disp_q"].copy(),k["conf"] & wire.CONF_LIVE) for k in f[8:]])
            del f
            if i%4==2:
                yield work.Plan(data["frozen"].encode(),data["digest"]),live,data["decision"]
                live = []
    require(not records and digest(manifest)==SOURCE,"incomplete")


def bench():
    ref.isolated()
    sums = sha256()
    elapsed = [[],[]]
    controls = Counter()
    for i,(plan, exposure, expected) in enumerate(trials()):
        reads = (work.review,new.review)
        for j in (i%2,1-i%2):
            start = perf_counter()
            result = reads[j](plan,exposure,independent=True)
            elapsed[j].append((perf_counter()-start)*1000.)
            require(hd._plain(result)==expected,"different_evidence")
        detail = result["detail"]
        controls.update(detail["vetoes"])
        sums.update(bytes.fromhex(plan.digest))
        peak()
    ref.isolated()
    require(len(elapsed[0])==len(elapsed[1])==7,"incomplete")
    print("7/7 all fields identical", sums.hexdigest(), peak(), "MiB")
    print("original / new ms median", *[round(median(a),2) for a in elapsed])
    print("total", *[round(sum(a),2) for a in elapsed],
          "faster", sum(b<a for a,b in zip(*elapsed,strict=True)))
    print(dict(controls))


if __name__=="__main__":
    bench()
