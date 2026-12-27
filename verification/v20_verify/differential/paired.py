"""Locked development inputs. Measure drift and timing before considering use."""
from pathlib import Path
from statistics import median
from time import perf_counter
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/p) for p in ("constrained","analytic_walk")]
import predict as ref
from predict import hd, require, digest, io, peak, wire, np
from geometry_v11.v20 import edge_fit, review_once, differential
from cost import stops, PLAN

BASE = "c1129137b54032810968a269cbdf675a03fcd276911c00e757a0a45d8b537e2d"


def groups():
    root = ref.mobile.dest("prediction_rebin01")
    path = root/"manifest.json"
    require(digest(path)==BASE,"reference_digest")
    meta = io.read(path)
    require(meta["suites"]==ref.SUITES and meta["arm"]=="rebin" and
            meta["synthetic"] and not meta["physical"] and not meta["blind"], "source_kind")
    for name,sha in meta["versions"].items():
        require(digest(ref.ROOT/name)==sha,"changed_reference_code")
    names = dict(meta["trials"])
    for key in ref.SUITES:
        group, live = [], []
        for i,frames,c,tag in ref.inputs(key):
            require(ref.psutil.virtual_memory().available > 2450*2**20,"memory")
            if i%4 == 0:
                f = root/f"{key}_{i//4}.json"
                require(digest(f)==names.pop(f.name),"changed_input")
                orig = io.read(f)
            require(orig["slots"][i]==tag and orig["cam"]==c and orig["source"]==ref.SUITES[key],
                    "exposure_order")
            if i%4!=3:
                group.append(edge_fit.refit(frames[:8],c))
                live.append([(a["disp_q"].copy(),a["conf"] & wire.CONF_LIVE) for a in frames[8:]])
            del frames
            if i%4 == 2:
                yield group,live,orig["digest"],orig["decision"]
                group,live = [],[]
    require(not names and digest(path)==BASE,"incomplete_slots")
    group,live = [],[]
    for frames,checks,c in stops():
        group.append(edge_fit.refit(frames,c))
        del frames
        live.append(checks)
    yield group,live,PLAN,None


def compare(plans):
    old,new = [x.unpack() for x in plans]
    for tag in ("cam","independent","continuity","diagnostic_only"):
        require(old[tag]==new[tag],"changed_"+tag)
    require(new["linearization"]=="fixed_pairs_13","missing_gradient")
    biggest = np.zeros(4)
    for k,fit in old["fits"].items():
        opt = new["fits"][k]
        for tag in ("reason","stability","transfer","associations"):
            require(fit.get(tag)==opt.get(tag), "solver_gate_"+tag)
        def fingerprints(row):
            return [(a["axis"],a["eye"],a["i"],a["j"],a["count"]) for a in row.get("print_check",[])]
        require(fingerprints(fit)==fingerprints(opt),"changed_holdout_count")
        if k=="shape":
            require(fit==opt,"changed_shape")
        for a,b in zip(fit["candidates"],opt["candidates"],strict=True):
            diff = lambda key: abs(np.asarray(a[key])-np.asarray(b[key])).max()
            biggest = np.maximum(biggest, (diff("dims"),diff("corners"),diff("rig_range_mm"),
                                           max(diff("left"),diff("right"))))
    return biggest


def main():
    ref.isolated()
    times = [[],[]]
    maxima = np.zeros(4)
    released = 0
    for i,(views,live,seal,prev) in enumerate(groups()):
        plans = [None,None]
        for j in (i%2,1-i%2):
            post = (edge_fit,differential)[j]
            t = perf_counter()
            plans[j] = post.freeze(views,confirmed=True,same_support=True)
            times[j].append((perf_counter()-t)*1000.)
        require(plans[0].digest==seal,"changed_reference_fit")
        changes = compare(plans)
        maxima = np.maximum(changes,maxima)
        # No holdout is used to update either plan.
        if prev is None:
            prev = ref.work.review(plans[0],live,independent=True)
            require(prev["accepted"],"lost_analytic_control")
        now = hd._plain(review_once.review(plans[1],live,independent=True))
        for key in ("accepted","reason","legacy_ok","seeds","continuity","metric_authorized"):
            require(prev[key]==now[key],"changed_"+key)
        for key in ("vetoes","independent","checks","windows"):
            require(prev["detail"][key]==now["detail"][key],"changed_"+key)
        released += int(now["accepted"])
        require(("views" in now)==now["accepted"], "unqualified")
        print(i+1,round(times[0][-1],1),round(times[1][-1],1),
              "max corner mm",round(float(changes[1]),8),now["reason"],peak(),flush=True)
    require(len(times[0])==8 and released==1,"population")
    require(np.all(maxima < [.01,.02,.01,.01]),"excessive_movement")
    ref.isolated()
    print("max abs LWH/corner/range mm, L-R px", maxima)
    print("first 7 median/total ms",[(round(median(t[:7]),2),round(sum(t[:7]),2)) for t in times])
    print("faster",sum(b<a for a,b in zip(*times,strict=True)),"/8")


if __name__=="__main__":
    main()
