"""Keep the all-faces attempt and test failure isolation before any scoring."""
from argparse import ArgumentParser
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
from time import perf_counter

from metric_fit import (d, info, graph, read, ungraded, validate, PREVIOUS, ARMS,
                        directory, sha, sources, write, room, mv)
from geometry_v11.v20.metric_views import consensus

HERE = Path(__file__).resolve().parent


def hashes():
    paths = (Path(__file__), HERE/"pool_grade.py", Path(consensus.__file__), HERE/"test_pool.py")
    return dict(sources(), **{p.relative_to(d.ROOT).as_posix(): sha(p) for p in paths})


def sealed(path, digest):
    stamp = path.with_suffix(".sha256")
    d.require(path.resolve() == path and stamp.resolve() == stamp and
              sha(path) == digest == stamp.read_text("ascii").strip(), "wrong_antecedent")
    return json.loads(path.read_bytes())


def prior(run, digest):
    data = sealed(directory(run)/"predictions.json", digest)
    d.require(data["scope"] == "e97_dev" and data["checked"] == 216
              and data["prior"] == list(PREVIOUS) and data["arms"] == list(ARMS)
              and data["sources"] == sources() and not any(data[k] for k in
              ("operator_confirmed", "blind", "board", "publishable", "physical_identity")),
              "changed_antecedent")
    controls, links, cam = info.previous(*PREVIOUS)
    d.require(controls == {k: v["refine"] for k, v in data["rows"].items()}, "wrong_reference")
    return controls, links, cam


def main(run, old_run, digest):
    room()
    dest = directory(run)
    d.require(ungraded() and not dest.exists(), "wrong_process")
    d.require(d.np.__version__ == "2.0.2" and d.cv2.getNumThreads() == 1, "numeric_environment")
    fixed = hashes()
    controls, old_links, cam = prior(old_run, digest)
    start = perf_counter()
    keys, originals, visits, camera, _ = read()
    d.require(camera == cam and controls == dict(zip(keys, originals, strict=True)), "baseline_changed")
    t0 = perf_counter()
    room()
    attempts, links, stats = consensus.diagnose(visits)
    expected = {frozenset((k, u)) for k, group in old_links.items() for u in group}
    d.require({frozenset((keys[a], keys[b])) for a, b in links} == expected, "changed_links")
    t1 = perf_counter()
    room()
    rows = validate(keys, originals, visits, cam, attempts)
    elapsed = [t0-start, t1-t0, perf_counter()-t1]
    d.require(set(rows) == set(controls) and hashes() == fixed and ungraded(), "incomplete")
    print("baseline/rulers/recheck seconds", d.np.round(elapsed, 3))
    print("geometry, contour attempts", stats)
    for mode in mv.ARMS:
        print(mode, Counter(v["decision"][mode] for v in rows.values()))
    if os.name == "nt":
        m = (ctypes.c_ulonglong*9)()
        m[0] = ctypes.sizeof(m)
        d.require(ctypes.windll.kernel32.K32GetProcessMemoryInfo(
            ctypes.c_void_p(-1), m, ctypes.sizeof(m)), "missing_memory")
        print("peak resident MiB", round(m[1]/2**20, 2))
    dest.mkdir(parents=True, exist_ok=False)
    write(dest/"predictions.json", dict(scope="e97_dev", sources=fixed, rows=rows, prior=PREVIOUS,
          checked=216, arms=mv.ARMS, operator_confirmed=False, blind=False, board=False,
          publishable=False, physical_identity=False, elapsed_s=elapsed, diagnostic=stats,
          original_run=old_run, original_seal=digest))


if __name__ == "__main__":
    p = ArgumentParser()
    for k in ("run", "old_run", "digest"):
        p.add_argument(k)
    main(**vars(p.parse_args()))
