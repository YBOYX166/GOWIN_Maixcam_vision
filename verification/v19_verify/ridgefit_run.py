"""Fixed-configuration 36-scene control and immutable 27-burst developer replay."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
import time

import dev_roll as d
from geometry_v11 import measure
from geometry_v11.v19 import acquire
import shape_run as shared
import ridgefit_model as model

SOURCES = ("analytic", "development")
METHODS = ("refine", "diagnostic", "admitted")
sha = shared.sha


def manifest(scope):
    d.require(scope in SOURCES, "unapproved suite")
    source = shared.source()
    for stem in ("graph", "solve", "model", "run"):
        p = Path(__file__).resolve().with_name("ridgefit_"+stem+".py")
        source[p.relative_to(d.ROOT).as_posix()] = sha256(p.read_bytes()).hexdigest()
    return dict(type="ridgefit_plan", source=source, scope=scope, n=shared.TOTAL[scope],
                methods=list(METHODS), dimensions=7, no_reference=True,
                diagnostic_not_publishable=True, compact=scope == "analytic",
                no_model_fallback=True, roi_only=True, hardware=False, blind=False, accuracy_verified=False)


def checked(name):
    d.require(re.fullmatch(r"ridgefit_plan_\d{8}_\d{6}_\d{6}\.json", name), "unexpected plan")
    plan = d.read(name)
    d.require(plan == manifest(plan["scope"]), "changed sources or protocol")
    return plan


def predict(frames, camera, *, compact):
    d.require(set(camera) == set(measure.PARAMS), "camera contract")
    trace = {}
    start = time.perf_counter()
    try:
        state = acquire.cold(frames, dict(camera), trace=trace, uprights=False, compact=compact)
    except measure.NUMERIC as exc:
        return dict({name:dict(reason=str(exc)[:72]) for name in METHODS},
                    cold_ms=1000.*(time.perf_counter()-start), audit=dict(stage="cold"))
    t = time.perf_counter()
    audit = dict(stage="ridgefit", entry=trace["source"])
    try:
        candidate = model.solve(state, frames, audit)
        audit["stage"] = "released"
    except measure.NUMERIC as exc:
        candidate = dict(reason=str(exc)[:72])
        if isinstance(exc, (FloatingPointError, d.np.linalg.LinAlgError, d.cv2.error)):
            audit["numerical_exception"] = type(exc).__name__
    elapsed = 1000.*(time.perf_counter()-t)
    diagnostic = audit.pop("unreleased", candidate)
    # Control is evaluated last and never provided to the experiment.
    control = shared.base._review(state, frames, "refine")
    return dict(refine=control, diagnostic=diagnostic, admitted=candidate, audit=audit,
                cold_ms=1000.*(t-start), extra_ms=elapsed)


def replay(name):
    plan = checked(name)
    d.require(shared.base.native.connect(), "native kernel unavailable")
    rows = {}
    for token, frames, cam in shared.exposures(plan["scope"]):
        d.require(d.digest(frames) == token and token not in rows, "invalid input identity")
        row = predict(frames, cam, compact=plan["compact"])
        d.require(d.digest(frames) == token, "sensor mutation")
        for method in METHODS:
            shared.validate(row[method], cam)
        rows[token] = row
        if len(rows) % 6 == 0:
            print("groups", len(rows), flush=True)
    d.require(len(rows) == plan["n"] and checked(name) == plan, "incomplete or changed protocol")
    for m in METHODS:
        print(m, dict(Counter(row[m].get("reason", "model") for row in rows.values())))
    print("solve ms", d.summary([r["extra_ms"] for r in rows.values() if "extra_ms" in r]))
    return d.save("ridgefit_predictions", dict(type="ridgefit_predictions", plan=name,
                  plan_sha=sha(name), scope=plan["scope"], methods=plan["methods"],
                  rows=rows, hardware=False, blind=False, accuracy_verified=False, images=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", choices=SOURCES)
    action.add_argument("--run")
    args = cli.parse_args()
    if args.freeze:
        d.save("ridgefit_plan", manifest(args.freeze))
    else:
        replay(args.run)
