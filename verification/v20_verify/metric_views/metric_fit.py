"""Build one immutable anonymous development comparison. No imports of scoring."""
from argparse import ArgumentParser
from collections import Counter
import ctypes
import os
from pathlib import Path
import re
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "triad"))
import triangulate as graph
from triangulate import info, PREVIOUS, d, sha, triad
from observations import read, ungraded, memory
from predict import validate, write
from geometry_v11 import measure
from geometry_v11.v20 import metric_views as mv, registration

ARMS = ("refine", "closed", *mv.ARMS)
OUT = d.ROOT / ".sim_out/v20/metric_views"


def directory(run):
    d.require(re.fullmatch("[a-z0-9_]{1,32}", run), "invalid_name")
    path = OUT / run
    d.require(path.resolve() == path, "aliased_path")
    return path


def sources():
    files = [Path(__file__), HERE/"metric_grade.py", *Path(mv.__file__).parent.glob("*.py")]
    return dict(graph.version(), **{p.relative_to(d.ROOT).as_posix(): sha(p) for p in files})


def room():
    d.require(memory() > 2.5, "postpone_low_ram")
    if os.name == "nt":
        info = (ctypes.c_ulonglong*8)()
        info[0] = ctypes.sizeof(info)
        d.require(ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(info) and info[4] > 7*1024**3,
                  "postpone_low_commit")


def control(uid, keys, prior, baseline, cam):
    try:
        model, _ = triad.propose(uid, prior, baseline, cam, "closed")
        supporters = {k for pair in triad.triangles(uid, prior) for k in pair}
        return registration.Trial(model, tuple(i for i, key in enumerate(keys) if key in supporters), {})
    except measure.NUMERIC as exc:
        return mv.failed(exc)


def main(run):
    dest = directory(run)
    d.require(not dest.exists() and ungraded() and "metric_grade" not in sys.modules, "wrong_process")
    d.require(d.np.__version__ == "2.0.2" and d.cv2.getNumThreads() == 1, "numeric_environment")
    room()
    fixed = sources()
    baseline, prior, cam = info.previous(*PREVIOUS)
    start = perf_counter()
    keys, old, visits, camera, _ = read()
    d.require(camera == cam and dict(zip(keys, old, strict=True)) == baseline, "baseline_changed")
    t0 = perf_counter()
    room()
    trials, links = mv.diagnose(visits)
    expected = {frozenset((u, v)) for u, targets in prior.items() for v in targets}
    d.require({frozenset((keys[i], keys[j])) for i, j in links} == expected, "changed_links")
    t1 = perf_counter()
    for key, column in zip(keys, trials, strict=True):
        column["closed"] = control(key, keys, prior, baseline, cam)
    room()
    rows = validate(keys, old, visits, camera, trials)
    elapsed = [t0-start, t1-t0, perf_counter()-t1]
    d.require(set(rows) == set(baseline) and sources() == fixed and ungraded(), "incomplete")
    print("baseline/new methods/control+recheck seconds", d.np.round(elapsed, 3))
    for mode in ARMS[1:]:
        print(mode, Counter(r["decision"][mode] for r in rows.values()))
    if os.name == "nt":
        m = (ctypes.c_ulonglong*9)()
        m[0] = ctypes.sizeof(m)
        d.require(ctypes.windll.kernel32.K32GetProcessMemoryInfo(
            ctypes.c_void_p(-1), m, ctypes.sizeof(m)), "missing_memory")
        print("peak resident MiB", round(m[1]/2**20, 2))
    dest.mkdir(parents=True, exist_ok=False)
    write(dest/"predictions.json", dict(scope="e97_dev", sources=fixed, rows=rows, prior=PREVIOUS,
          checked=216, arms=ARMS, operator_confirmed=False, blind=False, board=False,
          publishable=False, physical_identity=False, elapsed_s=elapsed))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    main(parser.parse_args().run)
