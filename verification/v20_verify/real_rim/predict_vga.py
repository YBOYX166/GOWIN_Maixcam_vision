"""Single-use E97 VGA development replay. No paths, labels or images accepted."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from time import perf_counter

import memory_guard as guard

if __name__ == "__main__":
    guard.restrict()
HERE = Path(__file__).resolve().parent
REG = HERE.parent/"registration"
sys.path.insert(0, str(REG))
import observations
from observations import d, native, tr, measure, ungraded
import predict as registration
from geometry_v11.v20 import real_rim as rr

ROOT = d.ROOT
OUT = ROOT/".sim_out/v20/real_rim"
ARMS = ("refine", *rr.ARMS, "supplement", "validated")
require = d.require


def source():
    files = registration.sources()
    for folder in (HERE, d.CORE/"v20/perimeter", d.CORE/"v20/real_rim"):
        for p in folder.glob("*.py"):
            files[p.relative_to(ROOT).as_posix()] = registration.sha(p)
    for p in (d.CORE/"v20/hd_probe.py", d.CORE/"v20/wire.py", d.CORE/"optics/rays.cpp"):
        files[p.relative_to(ROOT).as_posix()] = registration.sha(p)
    return sha256(json.dumps(files, sort_keys=True).encode("ascii")).hexdigest()


def output(name):
    require(re.fullmatch(r"[a-z][a-z0-9_]{0,32}", name), "unsafe_run")
    path = OUT/name
    require(path.resolve() == path, "redirected_output")
    return path


def write(path, record):
    require(path.resolve() == path and path.with_suffix(".sha256").resolve() ==
            path.with_suffix(".sha256"), "redirected_result")
    raw = json.dumps(record, default=d.plain, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("ascii")
    with path.open("xb") as f:
        f.write(raw)
    token = sha256(path.read_bytes()).hexdigest()
    require(token == sha256(raw).hexdigest(), "write_integrity")
    with path.with_suffix(".sha256").open("x", encoding="ascii") as f:
        f.write(token+"\n")
    return token


def solve(frames, camera):
    # Nominate and measure without baseline, nominal range, archives or previous shots.
    start = perf_counter()
    models = rr.propose(frames, dict(camera))
    row = {key: tr.shape(value, camera) for key, value in models.items()}
    split = perf_counter()
    _, state, old = tr.anchors(frames, dict(camera))
    stop = perf_counter()
    if "reason" in old:
        old = rr.refused(old["reason"])
    row["refine"] = old
    contact = row["contact"]
    # Two deliberately different policies. Supplement never replaces a solid.
    row["supplement"] = old if "dims" in old else contact
    row["validated"] = old
    check = "no_pair"
    if "dims" in old and "dims" in contact:
        require(state is not None, "unpaired_baseline")
        try:
            update = rr.correspond(old, contact, camera)
            row["validated"] = registration.duel_mv.validate(
                frames, state.chart, old, update, state.evidence, state.proposal["method"])
            check = "applied"
        except measure.NUMERIC as exc:
            check = rr.refused(exc)["reason"]
    return dict(row, validation=check,
                ms=dict(both_rim=(split-start)*1000., refine=(stop-split)*1000.))


def replay(name):
    require(not sys.flags.no_user_site and sys.dont_write_bytecode and
            d.np.__version__ == "2.0.2" and ungraded(), "prediction_process")
    require(Path(observations.__file__).resolve() == REG/"observations.py" and
            Path(registration.__file__).resolve() == REG/"predict.py" and
            native.connect() and d.cv2.getNumThreads() == 1, "solver_binding")
    path = output(name)
    require(not path.exists(), "choose_unused_run")
    version = source()
    rows, expected = {}, None
    guard.free()
    for key, frames, camera in observations.samples():
        guard.free()
        require(ungraded() and len(frames) == 8 and key not in rows and key == d.digest(frames)
                and (expected is None or camera == expected), "replay_integrity")
        expected = dict(camera)
        rows[key] = solve(frames, camera)
        del frames
        guard.peak()
    require(len(rows) == 27 and version == source() and ungraded(), "unsealed_run")
    for arm in ARMS:
        print(arm, dict(Counter(row[arm].get("reason", "returned") for row in rows.values())))
    print("validation", dict(Counter(row["validation"] for row in rows.values())))
    timing = {k: d.summary([r["ms"][k] for r in rows.values()]) for k in ("refine", "both_rim")}
    print("per 8 pairs p50 p90 p95 max ms", timing)
    path.mkdir(parents=True, exist_ok=False)
    record = dict(kind="E97-vga-rim-1", methods=ARMS, rows=rows, prediction_numpy=d.np.__version__,
                  held_out=False, accuracy_verified=False, development_only=True,
                  source=version, timing=timing, peak=guard.peak())
    print("peak", record["peak"], "sealed", write(path/"prediction.json", record))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run")
    replay(parser.parse_args().run)
