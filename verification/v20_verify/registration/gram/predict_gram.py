"""Use only the first sealed, label-free numerical prediction and graph.

No pixel function is called. Direct associations are frozen upstream. No
arbitrary histories, graph closure, source-by-score or projection search.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from predict import directory, d, sha, sources, tr, write, ungraded
from geometry_v11.v20.registration import gram
from geometry_v11 import measure

METHODS = ("refine",*gram.ARMS)


def code():
    paths = {Path(gram.__file__), *HERE.glob("*.py")}
    return dict(sources(),**{f.relative_to(d.ROOT).as_posix():sha(f) for f in paths})


def previous(run, digest):
    path = directory(run)/"predictions.json"
    stamp = path.with_suffix(".sha256")
    d.require(path.resolve()==path and stamp.resolve()==stamp and sha(path)==digest==
              stamp.read_text("ascii").strip(), "wrong_prior_prediction")
    pred = json.loads(path.read_bytes())
    d.require(pred["kind"]=="v20_photometric_registration" and pred["source"]==sources()
              and pred["checked_exposures"]==216 and pred["development_only"]
              and not any(pred[k] for k in ("accuracy_verified","operator_confirmed","blind","board"))
              and not pred["fit"]["publishable"] and len(pred["rows"])==27, "not_development")
    models = {k:row["refine"] for k,row in pred["rows"].items()}
    neighbors = {k:set() for k in models}
    for u,v in pred["fit"]["candidate_edges"]:
        d.require(u!=v and v not in neighbors[u] and "dims" in models[u] and
                  "dims" in models[v], "invalid_appearance_link")
        neighbors[u].add(v)
        neighbors[v].add(u)
    return models, neighbors, pred["camera"]


def main(run, parent, seal):
    d.require(ungraded() and "grade_gram" not in sys.modules, "grading_in_predictor")
    baseline, graph, cam = previous(parent, seal)
    version = code()
    rows, times = {}, {k:[] for k in gram.ARMS}
    for key, model in baseline.items():
        docs = [key,*sorted(graph[key])]
        row = dict(refine=model, decision={}, support=docs[1:], shift_px={})
        try:
            d.require(graph[key],"no_direct_print")
            observations = [gram.Item.read(baseline[k],cam) for k in docs]
        except measure.NUMERIC as exc:
            for k in gram.ARMS:
                row[k] = model
                row["decision"][k] = str(exc)[:72]
        else:
            for method in gram.ARMS:
                t = perf_counter()
                try:
                    spans = gram.solve(observations,method)
                    output, shift = gram.support(model,spans,cam)
                    row[method] = tr.shape(output,cam)
                    row["decision"][method] = "used"
                    row["shift_px"][method] = shift
                except measure.NUMERIC as exc:
                    row[method] = model
                    row["decision"][method] = str(exc)[:72]
                times[method].append(1000.*(perf_counter()-t))
        rows[key] = row
    d.require(ungraded() and version==code() and "grade_gram" not in sys.modules, "changed_estimator")
    for method in gram.ARMS:
        print(method, Counter(v["decision"][method] for v in rows.values()),d.summary(times[method]))
    out = directory(run)
    out.mkdir(parents=True, exist_ok=False)
    write(out/"predictions.json", dict(kind="v20_numeric_gram", prior=parent, prior_sha256=seal,
          source=version, rows=rows, methods=METHODS, checked_exposures=216, operator_confirmed=False,
          current_pixels_rechecked=False, publishable=False, development_only=True, blind=False,
          board=False, elapsed_ms=times))


if __name__=="__main__":
    parser=ArgumentParser()
    for key in ("run","parent","seal"):
        parser.add_argument(key)
    main(**vars(parser.parse_args()))
