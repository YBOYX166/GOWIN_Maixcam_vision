"""Seal a geometry-only prediction before reading any labels. No code injection."""
from argparse import ArgumentParser
from importlib import import_module
from pathlib import Path
import re
import sys
from time import perf_counter
import shift_reader as public
from shift_reader import io, ROOT, HERE, write, require, digest, text
from geometry_v11.v20 import hd, perimeter, turnset, upright


def no_labels():
    forbidden = {"shift_motion", "shift_grade", "shift_stage", "recipe", "radiance",
                 "stage", "material_grade"}
    require(not any(name.rsplit(".", 1)[-1] in forbidden for name in sys.modules),
            "separate_generation_prediction_grading")


def sources():
    software = ROOT/"software"/"host_pc"
    paths = {HERE/k for k in ("shift_reader.py", "shift_predict.py", "shift_grade.py")}
    for mod in list(sys.modules.values()):
        name = getattr(mod, "__file__", None)
        if name:
            f = Path(name)
            if f.suffix == ".py" and f.is_relative_to(software):
                paths.add(f)
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(paths)}


def solver(name, method, api):
    require(re.fullmatch(r"[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*",name)
            and re.fullmatch(r"[a-z][a-z0-9_]*",method), "solver_name")
    require((name in ("faceprint","upright")) == (api == "pivot-control"),
            "fixed_pivot_reference_must_be_explicit")
    module = import_module("geometry_v11.v20."+name)
    loc = Path(module.__file__)
    require(loc == loc.resolve() and loc.is_relative_to(ROOT/"software/host_pc/geometry_v11/v20"),
            "outside_package")
    call = getattr(module, method)
    require(callable(call), "missing_estimator")
    options = {"plain":{}, "confirmed":dict(confirmed=True), "rig":dict(confirmed=True, fixed=True),
               "ground":dict(confirmed=True, same_support=True),
               "pivot-control":dict(confirmed=True, fixed=True)}
    return call, options[api]


def execute(source, call, args, *, standing=False):
    scans, receipts, cam = [], [], None
    estimate = control = None
    for index, samples, current, tag in source:
        require(index == len(receipts) and tag not in receipts, "slot_order")
        if cam is None:
            cam = dict(current)
        require(cam == current, "changed_intrinsics")
        receipts.append(tag)
        if index < 3:
            scans.append(samples)
        if index == 2:
            turnset.bind(scans,[{} for _ in scans],cam)
            t0 = perf_counter()
            out = call(tuple(scans),dict(cam),**args)
            elapsed = (perf_counter()-t0)*1e3
            # Freeze this result before even requesting the independent empty image.
            require(type(out) is dict and type(out.get("accepted")) is bool
                    and len(out["seeds"]) == 3 and all("model" in x for x in out["seeds"])
                    and out.get("diagnostic_only") is True and out.get("accuracy_verified") is False
                    and isinstance(out.get("reason"),str),"incomplete_solver_contract")
            if out["accepted"]:
                require(len(out["views"]) == 3 and len(out["detail"]["print_check"]) >= 4,
                        "missing_poses_or_print_evidence")
            else:
                require("views" not in out, "refused_view_leak")
            estimate = text(hd._plain(dict(out, ms=elapsed)))
            scans.clear()
        if index == 3:
            require(estimate is not None, "control_before_solver")
            control = (upright.acquire(samples, dict(cam)) if standing else
                       perimeter.propose(samples, dict(cam), None)["acquire"])
    require(len(receipts) == 4 and estimate is not None and control is not None, "partial_suite")
    import json
    return dict(cam=cam, slots=receipts, poses=[json.loads(estimate)], empty=[hd._plain(control)])


def predict(suite, seal, output, estimator, method, api):
    dest = public.dest(output)
    require(not dest.exists(), "new_prediction_name_required")
    call, args = solver(estimator, method, api)
    no_labels()
    start, record = public.receipt(suite,seal)
    before = sources()
    result = execute(public.load(suite,seal),call,args,
                     standing=(api=="ground" or estimator=="upright"))
    no_labels()
    require(public.receipt(suite,seal) == (start,record) and record["slots"] == result["slots"]
            and before == sources(), "changed_during_prediction")
    payload = dict(suite=suite,source=seal,initial=record["initial"],versions=before,
                   synthetic=True,physical=False,blind=False,estimator=estimator,method=method,
                   api=api,**result)
    body = text(payload)
    require(len(body.encode("utf-8")) < 262144,"oversize_prediction")
    dest.mkdir()
    file = dest/"triad.json"
    write(file,body)
    print("MEASUREMENT", output, digest(file), flush=True)


if __name__ == "__main__":
    p = ArgumentParser()
    for key in ("suite","seal","output"):
        p.add_argument(key)
    p.add_argument("--estimator",required=True,help="in geometry_v11.v20, package or package.module")
    p.add_argument("--method",default="estimate")
    p.add_argument("--api",choices=("plain","confirmed","rig","ground","pivot-control"),default="plain")
    predict(**vars(p.parse_args()))
