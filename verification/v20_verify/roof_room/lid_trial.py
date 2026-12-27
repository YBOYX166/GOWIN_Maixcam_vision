"""Locked split: solve 4+4, freeze, then evaluate on the unseen *exposures*.

Only the public synthetic development streams. The last three stereo
intensity pairs exist here on disk, not on the normal LIVE transport.
No revisions to the baseline, held data or eligibility.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"constrained"))
import predict as ref
from predict import digest, hd, io, np, require, wire, write
from geometry_v11.v20.roof_room import transfer as tr

BASE = "c1129137b54032810968a269cbdf675a03fcd276911c00e757a0a45d8b537e2d"
SCORE = "5ceb23f818ab12bdef75d238273f46a4ea0f04b46b0999f5c71ce82fb6b70ad5"
OLD = ref.mobile.dest("prediction_rebin01")
ARMS = ("base","raw","gated")
tr.cv2.setNumThreads(1)


def budget():
    require(ref.peak()<300 and ref.psutil.virtual_memory().available>2800*2**20,"memory")


def sources():
    return {str(p.relative_to(ref.ROOT).as_posix()):digest(p)
            for p in (Path(__file__).resolve(),Path(tr.__file__).resolve(),ref.HERE/"assess.py")}


def images(frames):
    out = []
    for field in ("left","right"):
        total = np.zeros((720,1280),dtype="u2")
        for f in frames:
            total += f[field]
        avg = ((total+len(frames)//2)//len(frames)).astype("u1")
        avg.flags.writeable = False
        out.append(avg)
    return out


def groups(held=False):
    manifest = OLD/"manifest.json"
    require(digest(manifest)==BASE,"reference_digest")
    meta = io.read(manifest)
    require(meta["suites"]==ref.SUITES and meta["arm"]=="rebin" and
            meta["synthetic"] and not meta["physical"] and not meta["blind"], "source_kind")
    for name,sha in meta["versions"].items():
        require(digest(ref.ROOT/name)==sha,"changed_reference_code")
    names = dict(meta["trials"])
    for suite in ref.SUITES:
        first,second,live = [],[],[]
        for i,frames,cam,tag in ref.inputs(suite):
            budget()
            block,where = divmod(i,4)
            name = f"{suite}_{block}"
            if where==0:
                path = OLD/(name+".json")
                require(digest(path)==names.pop(path.name),"changed_input")
                row = io.read(path)
                plan = ref.work.Plan(row["frozen"].encode(),row["digest"]).unpack()
                require(plan["cam"]==cam and plan["diagnostic_only"] is True,"changed_plan")
            require(row["slots"][i]==tag and row["cam"]==cam and
                    row["source"]==ref.SUITES[suite],"exposure_order")
            if where<3:
                if held:
                    first.append(images(frames[8:]))
                    live.append([(f["disp_q"].copy(),f["conf"] & wire.CONF_LIVE) for f in frames[8:]])
                else:
                    first.append(images(frames[:4]))
                    second.append(images(frames[4:8]))
            del frames
            if where==3:
                yield name,suite,block,cam,plan["fits"]["linked"]["candidates"],first,second,live
                first,second,live = [],[],[]
        require(not first,"incomplete_group")
    require(not names and digest(manifest)==BASE,"incomplete_slots")


def predict(folder):
    ref.isolated()
    locks = sources()
    require(not folder.exists(),"already_sealed")
    results = {}
    for name,_,_,cam,boxes,train,check,_ in groups():
        start = perf_counter()
        entry = tr.propose(boxes,cam,train,check)
        entry["ms"] = round((perf_counter()-start)*1000,2)
        results[name] = entry
        del train,check
    ref.isolated()
    budget()
    require(locks==sources() and len(results)==7,"changed_sources")
    folder.mkdir()
    target = folder/"manifest.json"
    write(target,io.text(hd._plain(dict(synthetic_only=True,authorized=False,source=BASE,
                                        versions=locks,results=results))))
    print("SEALED",digest(target),"MiB",ref.peak(),"trials",len(results),flush=True)


def witness(models,cam,images,fit):
    if fit is None:
        return "no_fit"
    try:
        lids = tr.pose(models,cam)
        grid = tr.charts(lids,cam)
        proof = tr.stats(grid,tr.optical(grid,images,cam),fixed=fit["column"])
        require(abs(proof["delta_mm"]-fit["delta_mm"])<1.e-7,"changed_axis")
        if proof["reason"]=="ok" and tr.wall_test(lids,cam,grid,images,fit["column"])<.10:
            return "competing_wall"
        return proof["reason"]
    except (ValueError,tr.cv2.error,np.linalg.LinAlgError) as exc:
        return str(exc)[:80]


def score(folder,seal):
    path = folder/"manifest.json"
    target = folder/"diagnostics.json"
    require(not target.exists() and digest(path)==seal and
            digest(OLD/"diagnostics.json")==SCORE,"changed_prediction_or_graded")
    doc = io.read(path)
    require(doc["versions"]==sources() and doc["source"]==BASE and doc["synthetic_only"]
            and not doc["authorized"],"wrong_source")
    table = doc["results"]
    # All candidate generation was sealed before opening the schedules.
    import assess, shift_grade, material_grade
    reference = io.read(OLD/"diagnostics.json")["results"]
    reasons,checked = Counter(),Counter()
    errors = {k:[] for k in ARMS}
    counts = {k:Counter() for k in ARMS}
    guard = Counter()
    for key,suite,block,cam,models,held,_,native in groups(held=True):
        budget()
        schedule = assess.schedule(suite)
        truth = [e["object"] for e in schedule["slots"][4*block:4*block+3]]
        tier = schedule["tier"]
        limit = {2000:2.,3000:3.}[tier]
        record = table[key]
        frozen = reference[key]
        require(not (record["metric_authorized"] or record["release"])
                and not frozen["wrong_merge"] and not frozen["false_empty"],"authority")
        fit = record.get("fit")
        check = witness(models,cam,held,fit)
        if not frozen["same"]:
            guard["swaps"]+=1
            guard["untrusted_suggestions"]+=int(record["proposal"])
            continue
        require(len(models)==3 and all(truth),"incomplete_geometry")
        reasons[record["reason"]]+=1
        checked[check]+=1
        guard["proposals"]+=int(record["proposal"])
        guard["checked_proposals"]+=int(record["proposal"] and check=="ok")
        shift = fit["delta_mm"] if fit else 0.
        guard["has_peak"]+=int(fit is not None)
        guard["moved"]+=int(shift!=0.)
        for arm in ARMS:
            step = shift if arm=="raw" or (arm=="gated" and record["proposal"]) else 0.
            candidates = tr.raised(models,cam,step) if step else models
            values = []
            ready = []
            for obj,model,planes in zip(truth,candidates,native,strict=True):
                estimate = shift_grade.geometry(model,cam)
                err = (shift_grade.compare(obj,estimate)["errors_pct"] if suite=="shift_walk"
                       else material_grade.compare(obj,estimate,limit)["errors"])
                values.append(err)
                proof = ref.work._one(model,cam,ref.work._fields(planes,3))
                ready.append(bool(proof["strict"]))
            if arm=="base":
                require(np.allclose(values,frozen["linked"]["errors"],rtol=0.,atol=1.e-8)
                        and all(ready)==frozen["linked"]["live"],"baseline_mismatch")
            errors[arm].extend(values)
            counts[arm]["passed_groups"]+=int(np.max(values)<limit)
            counts[arm]["q6_stops"]+=sum(ready)
            counts[arm]["q6_groups"]+=int(all(ready))
        del native,held
    require(len(table)==7 and guard["swaps"]==2 and
            all(len(x)==15 for x in errors.values()),"wrong_denominator")
    for k,e in errors.items():
        a = np.array(e)
        base = np.array(errors["base"])
        counts[k]["median_pct"] = np.round(np.median(a,axis=0),4).tolist()
        counts[k]["max_height_pct"] = round(float(a[:,2].max()),4)
        counts[k]["height_groups_better_worse"] = [int(np.count_nonzero(
            (a[::3,2]-base[::3,2])*sign>1.e-6)) for sign in (-1,1)]
    result = dict(source=seal,reference=SCORE,synthetic_only=True,authorized=False,
                  fit_reasons=reasons,independent_image_reasons=checked,guard=guard,
                  arms=counts,proposal_median_ms=float(np.median([e["ms"] for e in table.values()])))
    require(digest(path)==seal and sources()==doc["versions"],"changed_during_grade")
    budget()
    write(target,io.text(hd._plain(result)))
    print("SCORED",digest(target),"MiB",ref.peak())
    print(io.text(hd._plain(result)))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("run")
    p.add_argument("--score")
    args = p.parse_args()
    folder = ref.mobile.dest("prediction_lid"+args.run)
    if args.score:
        score(folder,args.score)
    else:
        predict(folder)
