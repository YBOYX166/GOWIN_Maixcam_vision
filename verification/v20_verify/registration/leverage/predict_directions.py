"""A predeclared numeric-only comparison using the original print graph."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"gram"))
from predict_gram import previous, d, sha, directory, write, tr, ungraded, measure, code
from geometry_v11.v20.registration import leverage as opt

METHODS = ("refine",*opt.ARMS)


def version():
    stack = [Path(opt.__file__), *HERE.glob("*.py")]
    return dict(code(),**{p.relative_to(d.ROOT).as_posix():sha(p) for p in stack})


def main(run, parent, seal):
    d.require(ungraded() and "grade_directions" not in sys.modules, "unexpected_grading")
    fixed = version()
    baseline, graph, cam = previous(parent,seal)
    observations = {}
    unusable = {}
    for uid in baseline:
        if graph[uid]:
            try:
                observations[uid] = opt.Observation.read(baseline[uid],cam)
            except measure.NUMERIC as exc:
                unusable[uid] = str(exc)[:72]
    rows = {}
    times = {m:[] for m in opt.ARMS}
    for uid, first in baseline.items():
        links = sorted(graph[uid])
        row = dict(refine=first, support=links, reasons={}, shifts={})
        for arm in opt.ARMS:
            if not links:
                row[arm], row["reasons"][arm] = first, "no_direct_print"
                continue
            group = [uid,*links]
            if any(k not in observations for k in group):
                row[arm] = first
                row["reasons"][arm] = next(unusable[k] for k in group if k not in observations)
                continue
            start = perf_counter()
            try:
                proposal, shift = opt.evaluate([observations[k] for k in group],arm,first,cam)
                row[arm] = tr.shape(proposal,cam)
                row["reasons"][arm] = "used"
                row["shifts"][arm] = shift
            except measure.NUMERIC as exc:
                row[arm], row["reasons"][arm] = first, str(exc)[:72]
            times[arm].append((perf_counter()-start)*1000.)
        rows[uid] = row
    for k in opt.ARMS:
        print(k, Counter(r["reasons"][k] for r in rows.values()), d.summary(times[k]))
    d.require(ungraded() and "grade_directions" not in sys.modules and fixed==version(), "changed_solver")
    out = directory(run)
    out.mkdir(parents=True,exist_ok=False)
    write(out/"predictions.json",dict(kind="v20_leverage", source=fixed, prior=parent, prior_sha256=seal,
         methods=METHODS, rows=rows, elapsed_ms=times, current_pixels_rechecked=False,
         read_exposures=0, development_only=True, blind=False, board=False, publishable=False))


if __name__=="__main__":
    p = ArgumentParser()
    for k in ("run","parent","seal"):
        p.add_argument(k)
    main(**vars(p.parse_args()))
