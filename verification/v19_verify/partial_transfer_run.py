"""Offline gallery-to-refusals study. No access to roles, labels or grades."""
from collections import Counter
from time import perf_counter
import sys
import dev_roll as d
import duel_run as common
import precision_benchmark as control
import partial_transfer_manifest as seal
import partial_transfer as trial


def run():
    d.require(common.ungraded() and "partial_transfer_score" not in sys.modules,
              "separate prediction process required")
    base = seal.baseline()
    plan,maps,camera = common.setup()
    d.require(base["camera"]==camera and base["grid_digest"]==plan.digest and
              common.native.connect(), "camera mismatch")
    source = seal.source()
    gallery,ids,queries,seen = [],[],[],set()
    rows={}
    for key,frames,cam in control.samples():
        d.require(len(frames)==8 and d.digest(frames)==key and key not in seen and
                  key in base["rows"] and camera==cam and not maps.flags.writeable and
                  d.np.array_equal(plan.plan,maps.ravel()) and
                  all(plan.check(f.tobytes())==0 for f in frames), "unverified observations")
        seen.add(key)
        model = base["rows"][key]["refine"]
        if "dims" in model:
            group = trial.enroll(frames,dict(cam),model)
            gallery.append(group)
            ids.append(key)
            rows[key]=dict(single=model,assisted=model,pose_only=dict(reason="gallery_only"),
                           attempted=False,templates=len(group))
        else:
            # Eight immutable groups stay solely in memory until enrollment
            # has finished. Group order and identifiers never enter matching.
            queries.append((key,frames))
    d.require(seen==set(base["rows"]) and len(gallery)==19 and len(queries)==8,
              "unexpected query list")
    for uid,frames in queries:
        start = perf_counter()
        pred,trace = trial.solve(frames,dict(camera),gallery)
        elapsed=1000.*(perf_counter()-start)
        index=trace.pop("source_index",None)
        predicted=common.shape(pred,camera)
        rows[uid]=dict(single=base["rows"][uid]["refine"],pose_only=predicted,
                       attempted=True,anchor=ids[index] if index is not None else None,
                       assisted=predicted,diagnostic=common.clean(trace),elapsed_ms=elapsed)
        d.require(d.digest(frames)==uid,"query mutation")
        print("query",pred.get("reason","pose"),trace,flush=True)
    seal.validate(base,rows)
    d.require(source==seal.source() and common.ungraded() and base==seal.baseline(),
              "unsealed code or labels loaded")
    print("gallery",len(gallery),"faces",sum(map(len,gallery)),
          Counter(r["pose_only"].get("reason","pose") for r in rows.values()))
    d.save("partial_transfer_pred",dict(type=seal.KIND,source=source,baseline=seal.DIGEST,
           methods=list(seal.METHODS),rows=rows,development_only=True,board=False,
           blind=False,accuracy_verified=False,offline_gallery=True,checked=27*8))


if __name__=="__main__":
    run()
