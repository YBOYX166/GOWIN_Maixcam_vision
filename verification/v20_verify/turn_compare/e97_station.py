"""Check the registered VGA worker on the fixed 27 E97 development bursts.

This is the numeric arm alone. Independent legacy stops are not continuous
E99 sessions and are never eligible for publishing a joint measurement.
One pass over pixels, private local numerical file, separate scoring process.
"""
from collections import Counter
from pathlib import Path
from time import perf_counter, sleep
import json
import sys

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"registration"/"gram"))
from predict_gram import previous, d, sha, write, ungraded
from observations import native, samples, tr
from geometry_v11 import measure
from geometry_v11.v20.reentry import stationary
from geometry_v11.v20.turn_compare import fit, identity

CONTROL = ("first01", "32edc8ec8cd0386f795af6096f7471ecf3adb0039b61836c448b430a5dae808f")
METHODS = ("refine", "ordinary", "compact")
SCOPE = dict(physical_approval=False, blind=False, independent_visits=True, real_dev=True)
need = d.require


def version():
    files = [Path(__file__), Path(stationary.__file__), Path(fit.__file__),
             Path(identity.__file__), Path(fit.__file__).parent/"__init__.py"]
    return {str(f.relative_to(d.ROOT).as_posix()):sha(f) for f in files}


def memory():
    m = psutil.Process().memory_info()
    peak = getattr(m, "peak_wset", m.rss)/2**20
    need(peak < 280., "peak_mib=%.1f" % peak)
    stop = perf_counter()+180
    while psutil.virtual_memory().available <= 1600*2**20:
        need(perf_counter() < stop, "low_memory")
        sleep(3.)
    return round(peak, 1)


def path(tag):
    need(tag.isascii() and tag.isdigit() and len(tag) == 2, "number_required")
    p = d.ROOT/".sim_out"/"v20"/"turn_compare"/tag/"predictions.json"
    need(p == p.resolve(), "wrong_path")
    return p


def predict(tag):
    need(d.np.__version__ == "2.0.2" and native.connect() and ungraded(), "prediction_process")
    models, graph, camera = previous(*CONTROL)
    target = path(tag)
    target.parent.mkdir(parents=True, exist_ok=True)
    need(not target.exists() and not target.with_suffix(".sha256").exists(), "already_saved")
    start = version()
    rows, seen = {}, {}
    totals = Counter()
    ms = []
    for uid, raw, cam in samples():
        memory()
        need(cam == camera and uid not in rows and uid in models and ungraded(), "changed_roll")
        t = perf_counter()
        handoff = []
        candidate, detail = stationary.reconstruct(raw, cam, compact=True, handoff=handoff)
        ms.append(1000.*(perf_counter()-t))
        source = detail.get("source")
        combined = detail["combined"]
        new = (dict(reason=combined) if candidate is None else tr.shape(candidate, cam))
        # 'compact' is entered only after the ordinary detector reports
        # missing_views. Verify that counterfactual on every recovered case.
        old = new
        if source == "measured_compact":
            other, info = stationary.reconstruct(raw, cam)
            need(other is None and info["combined"] == "missing_views", "unexpected_fallback")
            old = dict(reason=info["combined"])
            totals["recovered"] += int(candidate is not None)
        rows[uid] = dict(refine=models[uid], ordinary=old, compact=new)
        if candidate is not None and detail.get("floor_observed"):
            try:
                evidence = fit.checked_anchor(handoff[0][1], candidate, cam)[1]
                descriptor = identity.extract(raw, candidate, cam, evidence=evidence)
                info = fit.observe(raw, candidate, cam, evidence=evidence)
                del evidence
                seen[uid] = (candidate, descriptor, info)
                totals["sidecars"] += 1
            except measure.NUMERIC:
                totals["refused_sidecars"] += 1
        del raw, handoff
        if len(rows) % 9 == 0:
            print("DEV", len(rows), memory(), flush=True)
    need(ungraded() and rows.keys() == models.keys() and len(rows) == 27, "incomplete")
    # All triangles in the previously sealed *appearance* graph, never by
    # object name, size, distance or success. Test independent checks only.
    from itertools import combinations
    for a,b,c in combinations(models, 3):
        if b not in graph[a] or c not in graph[a] or c not in graph[b]:
            continue
        totals["archive_cycles"] += 1
        if not all(k in seen for k in (a,b,c)):
            continue
        entries = tuple(seen[k] for k in (a,b,c))
        boxes, prints, infos = zip(*entries)
        try:
            g, count = identity.link(prints, boxes, camera)
            fit._cycle(g)
            fit._records(boxes, infos, camera)
            totals["relinked"] += int(count == 3)
        except measure.NUMERIC:
            totals["refused_cycles"] += 1
    need(start == version() and ungraded(), "code_change")
    write(target, dict(**SCOPE, control=CONTROL, methods=METHODS, source=start, rows=rows,
                       counters=dict(totals), worker_ms=d.np.percentile(ms, [50,95]).round(2).tolist(),
                       peak_mib=memory()))


def score(tag, digest):
    need(sys.flags.no_user_site and d.np.__version__ == "1.26.4" and ungraded(), "scoring_process")
    p = path(tag)
    need(p.with_suffix(".sha256").read_text("ascii").strip() == sha(p) == digest, "wrong_seal")
    sealed = json.loads(p.read_bytes())
    models, _, _ = previous(*CONTROL)
    rows = sealed.pop("rows")
    need(sealed["source"] == version() and sealed["control"] == list(CONTROL)
         and sealed["methods"] == list(METHODS)
         and all(sealed[k] == v for k,v in SCOPE.items())
         and {k:r["refine"] for k,r in rows.items()} == models, "different_source")
    import grade
    need(Path(grade.__file__).resolve() == d.DRIVER/"grade.py", "scoring_module")
    from field_lab_score import LIMITS
    table = grade.evaluate(rows, METHODS)
    scores = {}
    for m in METHODS:
        objects = [r for r in table if r["role"] != "empty"]
        scores[m] = dict(returned=sum("estimate" in r[m] for r in objects),
                         sides=sum(bool(r[m]["pass_sides"]) for r in objects),
                         four=sum(bool(r[m]["pass_sides"] and r[m]["rel_pct"][3] <
                                       LIMITS[r["tier"]]) for r in objects),
                         five=sum(bool(r[m].get("pass_all")) for r in objects),
                         false=sum(bool(r[m]["false"]) for r in table if r["role"] == "empty"))
    print(json.dumps(dict(scores=scores, counters=sealed["counters"], worker_ms=sealed["worker_ms"],
                          peak_mib=sealed["peak_mib"], seal=digest), sort_keys=True))


if __name__ == "__main__":
    {"predict":predict,"score":score}[sys.argv[1]](*sys.argv[2:])
