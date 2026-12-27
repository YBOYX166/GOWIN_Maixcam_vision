"""Current-view challenge of *all* numerical arms. Never select by performance.

Input: independent frozen numerical predictions only. The same real current-
exposure vetoes apply to every proposal. No saved image, template or descriptor.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"leverage"))
import predict_directions as info
import predict_gram as algebra
from observations import native, samples, ungraded, tr, measure
from predict import d, directory, write, sha, checkpoint, duel_mv

METHODS = (*algebra.METHODS,*info.METHODS[1:])


def version():
    return dict(info.version(),**{p.relative_to(d.ROOT).as_posix():sha(p) for p in HERE.glob("*.py")})


def read(run, seal):
    path = directory(run)/"predictions.json"
    marker = path.with_suffix(".sha256")
    d.require(path.resolve()==path and marker.resolve()==marker and
              sha(path)==seal==marker.read_text("ascii").strip(),"invalid_source_digest")
    return json.loads(path.read_bytes())


def proposals(gram_run, gram_seal, info_run, info_seal):
    a, b = read(gram_run,gram_seal), read(info_run,info_seal)
    d.require(a["kind"]=="v20_numeric_gram" and b["kind"]=="v20_leverage"
              and a["source"]==algebra.code() and b["source"]==info.version()
              and a["checked_exposures"]==216 and b["read_exposures"]==0 and
              a["prior"]==b["prior"] and a["prior_sha256"]==b["prior_sha256"],
              "different_previous_experiment")
    baseline, graph, cam = algebra.previous(a["prior"],a["prior_sha256"])
    planned = {uid:dict(refine=base, reasons={}) for uid,base in baseline.items()}
    for packet, names, reasons in ((a,algebra.METHODS,"decision"),(b,info.METHODS,"reasons")):
        d.require(set(packet["rows"])==set(baseline) and packet["methods"]==list(names)
                  and packet["development_only"] and not any(packet[v] for v in
                      ("blind","board","current_pixels_rechecked","publishable")),
                  "unexpected_provenance")
        for uid, row in packet["rows"].items():
            d.require(row["refine"]==baseline[uid] and row["support"]==sorted(graph[uid]),
                      "direct_association_changed")
            for name in names[1:]:
                why = row[reasons][name]
                model = row[name]
                if why=="used":
                    d.require(graph[uid] and tr.shape(model,cam)==model, "unverified_shape")
                    expect, _ = algebra.gram.support(baseline[uid],model["dims"],cam)
                    d.require(d.np.allclose(expect["corners"],model["corners"]), "unknown_geometry")
                else:
                    d.require(model==baseline[uid],"unverified_alternative")
                planned[uid][name] = model
                planned[uid]["reasons"][name] = why
    return planned, cam


def independent():
    return ungraded() and not any(k in sys.modules for k in
           ("grade_directions","grade_gram","grade_challenge"))


def main(run, **inputs):
    d.require(independent() and not directory(run).exists(), "graded_or_existing")
    frozen = version()
    plan, expected = proposals(**inputs)
    checkpoint()
    d.require(native.connect(), "native_evidence")
    checkpoint()
    rows = {}
    times = {k:[] for k in METHODS[1:]}
    start = perf_counter()
    for uid, frames, cam in samples():
        checkpoint()
        d.require(uid not in rows and cam==expected,"mismatched_camera")
        trial = plan[uid]
        initial, current, base = tr.anchors(frames,dict(cam))
        d.require(base==trial["refine"],"anchor_changed")
        row = dict(refine=base, reasons={})
        if current is not None:
            ev = native.Evidence(frames)
        for name in METHODS[1:]:
            decision = trial["reasons"][name]
            if decision!="used":
                row[name], row["reasons"][name] = base, decision
                continue
            d.require(current is not None, "new_model_without_pixels")
            t = perf_counter()
            try:
                candidate = trial[name]
                verified = duel_mv.validate(frames,current.chart,base,candidate,
                                            ev,current.proposal["method"])
            except measure.NUMERIC as exc:
                row[name], row["reasons"][name] = base, "pixel:"+str(exc)[:72]
            else:
                d.require(candidate==verified,"modified_geometry")
                row[name], row["reasons"][name] = candidate, "used"
            times[name].append(1000.*(perf_counter()-t))
        if current is not None:
            del ev
        rows[uid] = row
        del frames, current, initial
        if len(rows)%6==0:
            print("checked",len(rows),round(perf_counter()-start,1),flush=True)
    elapsed = perf_counter()-start
    d.require(frozen==version() and independent() and set(rows)==set(plan), "changed_run")
    for name in METHODS[1:]:
        print(name, Counter(r["reasons"][name] for r in rows.values()),d.summary(times[name]))
    out = directory(run)
    out.mkdir(exist_ok=False,parents=True)
    write(out/"predictions.json", dict(kind="v20_registration_challenge", source=frozen,
          inputs=inputs, checked_exposures=216, rows=rows, seconds=elapsed,
          elapsed_ms=times, methods=METHODS, current_pixels_rechecked=True,
          operator_confirmed=False, development_only=True, board=False, blind=False, publishable=False))


if __name__=="__main__":
    p = ArgumentParser()
    for k in ("run","gram_run","gram_seal","info_run","info_seal"):
        p.add_argument(k)
    main(**vars(p.parse_args()))
