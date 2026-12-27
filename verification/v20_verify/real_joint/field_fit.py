"""Anonymous E97 prediction. See docs/V20_REAL_JOINT.md for boundaries."""
from argparse import ArgumentParser
from collections import Counter
import ctypes
import os
from pathlib import Path
import re
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "metric_views"))
import metric_fit as base
from metric_fit import d, info, PREVIOUS, sha, write, ungraded
from geometry_v11.v20 import real_joint

ARMS = ("refine", "closed", *real_joint.ARMS)


def room():
    d.require(os.name == "nt", "requires_registered_lab")
    d.require(all(os.getenv(k + "_NUM_THREADS") == "1" for k in ("OMP", "OPENBLAS", "MKL"))
              and d.cv2.getNumThreads() == 1, "single_thread_only")
    base.room()
    status = (ctypes.c_ulonglong*8)()
    status[0] = ctypes.sizeof(status)
    d.require(ctypes.windll.kernel32.GlobalMemoryStatusEx(status) and status[4] > 8*1024**3,
              "postpone_low_commit")
    mem = (ctypes.c_ulonglong*9)()
    mem[0] = ctypes.sizeof(mem)
    d.require(ctypes.windll.kernel32.K32GetProcessMemoryInfo(
        ctypes.c_void_p(-1), mem, ctypes.sizeof(mem)), "missing_memory")
    d.require(mem[1] < 320*2**20, "resident_limit")
    return round(mem[1]/2**20, 2)


def directory(run):
    d.require(re.fullmatch("[a-z0-9_]{1,32}", run), "invalid_name")
    path = d.ROOT / ".sim_out/v20/real_joint" / run
    d.require(path.resolve() == path, "aliased_path")
    return path


def sources():
    files = [*HERE.glob("*.py"), *Path(real_joint.__file__).parent.glob("*.py"),
             Path(real_joint.consensus.__file__)]
    return dict(base.sources(), **{p.relative_to(d.ROOT).as_posix(): sha(p) for p in files})


def main(run):
    room()
    dest = directory(run)
    d.require(not dest.exists() and ungraded() and "field_check" not in sys.modules,
              "wrong_process")
    d.require(d.np.__version__ == "2.0.2", "numeric_environment")
    frozen = sources()
    baseline, prior, cam = info.previous(*PREVIOUS)
    start = perf_counter()
    keys, old, visits, camera, _ = base.read()
    d.require(camera == cam and dict(zip(keys, old, strict=True)) == baseline,
              "baseline_changed")
    t0 = perf_counter()
    room()
    trials, links = real_joint.diagnose(visits)
    expected = {frozenset((a, b)) for a, refs in prior.items() for b in refs}
    d.require({frozenset((keys[i], keys[j])) for i, j in links} == expected, "changed_links")
    t1 = perf_counter()
    for uid, column in zip(keys, trials, strict=True):
        column["closed"] = base.control(uid, keys, prior, baseline, cam)
    room()
    rows = base.validate(keys, old, visits, cam, trials)
    elapsed = [t0-start, t1-t0, perf_counter()-t1]
    d.require(len(rows) == 27 and set(rows) == set(baseline) and sources() == frozen
              and ungraded(), "incomplete")
    print("baseline/contact/recheck seconds", d.np.round(elapsed, 3))
    for mode in ARMS[1:]:
        print(mode, Counter(r["decision"][mode] for r in rows.values()))
    peak = room()
    print("peak resident MiB", peak)
    dest.mkdir(parents=True, exist_ok=False)
    write(dest/"predictions.json", dict(scope="e97_dev", sources=frozen, rows=rows, prior=PREVIOUS,
          checked=216, arms=ARMS, operator_confirmed=False, blind=False, board=False,
          publishable=False, physical_identity=False, elapsed_s=elapsed, peak_mib=peak))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    main(parser.parse_args().run)
