"""Score-only counterfactual. No camera, geometry fit, write or trial selection.

All 7 public synthetic cases and their predictions are sealed *before*
opening any synthetic schedule. Object coordinates never enter an estimator.
A second, isolated check asks how often a correct cuboid itself is rejected.
"""
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"constrained"))
import assess
from predict import SUITES, hd, inputs, io, mobile, np, peak, psutil, require, wire, work, digest

SEAL = "2477b134f6bdeb3565171852e7855e9a6d65ed6e8c7fac6f663ee23665a45bd7"
SCORE = "6378ad0d2f7887b1cbede11c2209c95f4310f4d262f77049498aab0eea27eef2"


def budget():
    require(peak() < 300 and psutil.virtual_memory().available > 2500*2**20,
            "memory_budget")


def exact(body, cam):
    # The renderer stores corners in the left rectified reference frame.
    # The true right centre need not equal the fitted stereo baseline.
    g = work.hd_probe.geometry({"corners":body["corners"]},cam)
    for key in ("corners","xyz","dims"):
        require(np.allclose(g[key], body[key], atol=1e-5, rtol=0.), "axis_convention")
    return dict(g, method="walls")


def name_by_axis(box):
    c = np.asarray(box["corners"])
    spans = np.linalg.norm(c[[2,4]]-c[0], axis=1)
    # Normal parallel to the long side => the end face is narrow.
    return ("roof","end","wide") if spans[0]>=spans[1] else ("roof","wide","end")


def mask_only(probe, q, trusted, prior):
    """Coverage ablation, *not* an alternative verdict or a depth map.

    Preserve the observed set of usable addresses exactly. On those sparse
    samples only, ask if perfect quantized codes could meet per-face coverage.
    Also count the optimistic ceiling with every probe address available.
    """
    faces = {}
    for face, observed in zip(probe.faces,prior["faces"],strict=True):
        y,x = face.y,face.x
        got = q[y,x]
        inside = (trusted[y,x] & (got>0) & (got<work.hd_probe.Q_MAX)
                  & (got > probe.delta*64) & (x-got/64.>=5))
        # Reindex only y. Keep x unchanged for the disparity-domain bounds.
        # The 2-D scratch has one row for each sampled image row.
        iy = y-y.min()
        test = replace(face,y=iy)
        codes = np.zeros((1+iy.max(),1+x.max()),dtype=np.uint16)
        flags = np.zeros(codes.shape,dtype=bool)
        codes[iy,x] = np.rint(face.expected*64).astype(np.uint16)
        flags[iy,x] = inside
        good = test.inspect(codes,flags,probe.delta)
        flags[iy,x] = True
        full = test.inspect(codes,flags,probe.delta)
        require(good["valid"]==observed["valid"] and full["valid"]==len(x),
                "invalid_geometric_bounds")
        faces[face.axis] = (good["ok"],full["ok"])
    return faces


def inspect(box, cam, native, counts, tier, stop, *, frozen=None):
    result = work._one(box, cam, native)
    if frozen is not None:
        require(hd._plain(result)==frozen, "changed_linked_gate")
    prior = work.hd_probe.prepare_q6(cam,box)
    scope, area = work.upright.window.support(box,cam)
    axis = name_by_axis(box)
    passed = []
    for item, row in zip(native, result["frames"], strict=True):
        q,flags = item["disp_q"],item["conf"]
        trusted = wire.reliable(q, flags)
        ok = row["old"]==row["full"]==row["border"]=="ok"
        passed.append(ok)
        counts["all"] += 1
        counts["frame_ok"] += int(ok)
        counts["border_fail"] += int(row["border"]!="ok")
        if not ok:
            counts["reject_tier_"+str(tier)] += 1
            counts["reject_stop_"+str(stop+1)] += 1
        for key, probe in (("old",prior),("full",scope)):
            obs = probe(q,trusted)
            require(obs["reason"]==row[key], "wrong_frame")
            if obs["ok"]:
                counts[key+"_pass"] += 1
                continue
            counts[key+"_"+obs["reason"]] += 1
            faces = mask_only(probe,q,trusted,obs)
            for f in obs["faces"]:
                if f["conflict"]:
                    counts[key+"_conflict_"+axis[f["face"]]] += 1
                    if f["face"]==0 and area.get(0,0)==0:
                        counts[key+"_roof_zero_footprint"] += 1
            for k in {1,2}-set(obs["supported"]):
                covered,possible = faces.get(k,(False,False))
                cause = "depth" if covered else ("mask" if possible else "coverage")
                counts[key+"_missing_"+axis[k]+"_"+cause] += 1
            # Even where neither wall is missing, any conflict still vetoes.
    require(result["strict"]==all(passed), "frame_visit_mismatch")
    counts["visits_ok"] += int(result["strict"])
    return passed


def audit():
    budget()
    dest = mobile.dest("prediction_constrained01")
    require(digest(dest/"diagnostics.json")==SCORE,"changed_grade")
    trials = assess.read_bundle(dest,SEAL)
    budget()
    sealed = io.read(dest/"diagnostics.json")
    require(sealed["input"]==SEAL and sealed["diagnostic_only"] is True and len(trials)==7,
            "not_sealed")
    out = {k:Counter() for k in ("linked","exact","paired")}
    for source in SUITES:
        labels = assess.schedule(source)
        slots = labels["slots"]
        outcomes = defaultdict(list)
        seen = set()
        for i, frames, cam, receipt in inputs(source):
            budget()
            idx,stop = divmod(i,4)
            row,plan = trials[source,idx]
            require(i==len(seen) and receipt==row["slots"][i] and cam==row["cam"],
                    "changed_receipt")
            seen.add(i)
            grade = sealed["results"][source+"_"+str(idx)]
            target = slots[i]["object"]
            require((target is None)==(stop==3), "control_order")
            if not grade["same"] or stop==3:
                del frames
                continue
            require(grade["linked"]["five"],"missing_passing_geometry")
            live = [(f["disp_q"].copy(),f["conf"] & wire.CONF_LIVE) for f in frames[8:]]
            del frames
            native = work._fields(live,3)
            cand = plan.unpack()["fits"]["linked"]["candidates"][stop]
            saved = row["decision"]["detail"]["checks"]["linked"][stop]
            a = inspect(cand,cam,native,out["linked"],labels["tier"],stop,frozen=saved)
            b = inspect(exact(target,cam),cam,native,out["exact"],labels["tier"],stop)
            for c,t in zip(a,b,strict=True):
                out["paired"][("both_pass" if c else "linked_failed") if t else
                              ("exact_failed" if c else "both_failed")] += 1
            for key,flags in (("linked",a),("exact",b)):
                outcomes[idx,key].extend(flags)
                if stop==2:
                    require(len(outcomes[idx,key])==9,"incomplete_group")
                    out[key]["groups_ok"] += int(all(outcomes[idx,key]))
                    out[key]["groups"] += 1
            del native,live
        require(len(seen)==len(slots), "missing_slot")
    require(all(out[k]["groups"]==5 and out[k]["all"]==45 for k in ("linked","exact"))
            and sum(out["paired"].values())==45,"wrong_denominator")
    require(digest(dest/"manifest.json")==SEAL and digest(dest/"diagnostics.json")==SCORE,
            "changed_files")
    budget()
    return dict(synthetic_only=True,diagnostic_only=True,authorized=False,
                source=SEAL,score=SCORE,**out)


if __name__ == "__main__":
    data = json.dumps(audit(),sort_keys=True,allow_nan=False,separators=(",",":"))
    print(data)
    print("AUDIT", sha256(data.encode()).hexdigest(), peak(), "MiB")
