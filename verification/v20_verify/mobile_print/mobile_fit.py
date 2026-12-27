"""Only E97 original development bursts. Do not import a scorer here."""

from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "triad"))
import triangulate as graph
from triangulate import info, PREVIOUS, d, sha
from observations import read, ungraded
from predict import validate
from geometry_v11.v20 import mobile_print as mobile
from geometry_v11.v20.faceprint import ties

ARMS = ("refine", *mobile.ARMS)


def sources():
    root = Path(mobile.__file__).parent
    stack = [
        Path(__file__),
        Path(ties.__file__),
        Path(ties.__file__).with_name("__init__.py"),
        *root.glob("*.py"),
    ]
    return dict(graph.version(), **{p.relative_to(d.ROOT).as_posix(): sha(p) for p in stack})


def run():
    fixed = sources()
    d.require(ungraded() and "mobile_grade" not in sys.modules, "scoring_process")
    controls, prior, cam = info.previous(*PREVIOUS)
    start = perf_counter()
    keys, original, visits, camera, _ = read()
    d.require(
        camera == cam and dict(zip(keys, original, strict=True)) == controls, "baseline_changed"
    )
    base = perf_counter()
    results, connected = mobile.propose(visits)
    # Same set of direct optical matches as the earlier control.
    expected = {frozenset((key, k)) for key, neighbors in prior.items() for k in neighbors}
    d.require(
        {frozenset((keys[link.i], keys[link.j])) for link in connected} == expected, "different_edges"
    )
    middle = perf_counter()
    rows = validate(keys, original, visits, cam, results)
    duration = perf_counter() - middle
    d.require(set(rows) == set(controls) and ungraded() and fixed == sources(), "incomplete")
    print("seconds", round(base - start, 2), round(middle - base, 2), round(duration, 2))
    for method in mobile.ARMS:
        print(method, Counter(r["decision"][method] for r in rows.values()))
    d.save(
        "v20_mobile",
        dict(
            scope="e97_dev",
            sources=fixed,
            rows=rows,
            prior=PREVIOUS,
            checked=216,
            arms=ARMS,
            operator_confirmed=False,
            blind=False,
            board=False,
            publishable=False,
            solve_ms=(middle - base) * 1000.0,
        ),
    )


if __name__ == "__main__":
    run()
