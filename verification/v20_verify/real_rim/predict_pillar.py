"""Separate structural nomination after the ungraded isolated-region replay."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import memory_guard as guard

if __name__ == "__main__":
    guard.restrict()

import predict_vga as first
from predict_vga import d, native, observations, require, tr, registration, measure, rr
from geometry_v11.v20.real_rim import pillar

INITIAL = "ccae9b1db231f1b877b7dae870bb88df6095010f6ae10393fa63701062e76c6c"
INITIAL_VERSION = "17a16c3de7dfbd4107744e4a4be87b515c7cc7f28a7e6c92c9b1d470ec87f86d"
ARMS = ("refine", "direct", "contact", *pillar.ARMS, "optional")


def source():
    record = dict(core=first.source())
    controls = d.ROOT / "verification/v11_verify"
    record["controls"] = {k: registration.sha(controls / (k+".py")) for k in
                          ("field_terminal_score", "e97_archive", "field_receipts")}
    cold = tr.control.cold_kernel
    if cold.library() is not None:
        paths = (*cold.paths(), cold.SOURCE)
        record["cold"] = [registration.sha(p) for p in paths]
    record["lab"] = [registration.sha(p) for p in sorted((d.CORE/"field_lab").glob("*.py"))]
    return sha256(json.dumps(record, sort_keys=True).encode("ascii")).hexdigest()


def initial_version():
    # Verify the exact original implementation, omitting only sources added
    # after its predictions were sealed. The new hash includes those too.
    files = registration.sources()
    code = [first.HERE/k for k in ("memory_guard.py", "toy.py", "predict_vga.py", "grade_vga.py")]
    code += [d.CORE/"v20/real_rim"/k for k in ("__init__.py", "contact.py")]
    code += list((d.CORE/"v20/perimeter").glob("*.py"))
    code += [d.CORE/"v20/hd_probe.py", d.CORE/"v20/wire.py", d.CORE/"optics/rays.cpp"]
    for p in code:
        files[p.relative_to(d.ROOT).as_posix()] = registration.sha(p)
    return sha256(json.dumps(files, sort_keys=True).encode("ascii")).hexdigest()


def initial():
    path = first.output("native01")/"prediction.json"
    require(path.resolve() == path, "origin_alias")
    b = path.read_bytes()
    require(sha256(b).hexdigest() == INITIAL, "original_seal")
    record = json.loads(b)
    require(record["source"] == INITIAL_VERSION == initial_version() and
            record["prediction_numpy"] == "2.0.2" and record["methods"] == list(first.ARMS)
            and len(record["rows"]) == 27 and record["kind"] == "E97-vga-rim-1"
            and record["development_only"] is True, "original_lineage")
    return record


def optional(view, frames, base, rigid):
    # Keep this policy separate from the blind-to-baseline nomination.
    if "dims" not in rigid:
        return base, "no_alternative"
    if "dims" not in base:
        if base["reason"] == "missing_views":
            return tr.shape(rigid, view.chart.cam), "additional"
        return base, "incumbent_veto"
    try:
        proposal = rr.correspond(base, rigid, view.chart.cam)
        updated = registration.duel_mv.validate(
            frames, view.chart, base, proposal, view.ev, rigid["method"])
        return updated, "verified_update"
    except measure.NUMERIC as exc:
        return base, rr.refused(exc)["reason"]


def estimate(frames, cam):
    start = perf_counter()
    try:
        view = rr.VGA(frames, dict(cam))
        models = pillar.measure_view(view, frames)
    except measure.NUMERIC as exc:
        view = None
        models = {k: rr.refused(exc) for k in pillar.ARMS}
    return view, models, 1000.*(perf_counter()-start)


def replay(name, link_native01):
    require(not sys.flags.no_user_site and sys.dont_write_bytecode and
            d.np.__version__ == "2.0.2" and first.ungraded(), "prediction_process")
    require(Path(observations.__file__).resolve() == first.REG/"observations.py" and
            Path(registration.__file__).resolve() == first.REG/"predict.py" and
            native.connect() and d.cv2.getNumThreads() == 1, "solver_binding")
    path = first.output(name)
    require(not path.exists(), "choose_unused_run")
    version = source()
    earlier = initial() if link_native01 else None
    timing = {"refine": [], "both_rim": []}
    rows, expected = {}, None
    guard.free()
    for key, frames, cam in observations.samples():
        guard.free()
        require(first.ungraded() and len(frames) == 8 and key not in rows and
                key == d.digest(frames) and (expected is None or cam == expected) and
                (not earlier or key in earlier["rows"]), "roll_unchanged")
        expected = dict(cam)
        view, models, elapsed = estimate(frames, cam)
        row = {arm: tr.shape(r, cam) for arm, r in models.items()}
        # Only now join the old acquisition, for reporting and the explicit
        # deployment-policy comparator. No previous result enters estimate().
        old = earlier["rows"][key] if earlier else first.solve(frames, dict(cam))
        row.update({k: old[k] for k in ARMS[:3]})
        for k in timing:
            timing[k].append(old["ms"][k])
        updated, status = optional(view, frames, row["refine"], models["rigid"])
        rows[key] = dict(row, optional=updated, decision=status, ms=elapsed)
        del view, frames
        guard.peak()
    require(len(rows) == 27 and first.ungraded() and source() == version, "incomplete")
    for arm in ARMS:
        print(arm, dict(Counter(row[arm].get("reason", "returned") for row in rows.values())))
    print("policy", dict(Counter(row["decision"] for row in rows.values())))
    timing = {k: d.summary(samples) for k, samples in timing.items()}
    timing["both_pillar"] = d.summary([r["ms"] for r in rows.values()])
    print("per 8 pairs p50 p90 p95 max ms", timing)
    path.mkdir(parents=True, exist_ok=False)
    record = dict(kind="E97-vga-rim-2", methods=ARMS, rows=rows, prediction_numpy=d.np.__version__,
                  held_out=False, accuracy_verified=False, development_only=True,
                  source=version, original=INITIAL if earlier else None,
                  timing=timing, peak=guard.peak())
    print("peak", record["peak"], "sealed", first.write(path/"prediction.json", record))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name", metavar="run")
    parser.add_argument("--link-native01", action="store_true")
    replay(**vars(parser.parse_args()))
