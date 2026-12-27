"""E97 single-stop roof diagnostic. No pose matching or camera calibration changes.

Store local diagnostic numbers in the fixed canonical order of the sealed
development roll. Scoring is a separate invocation. There are no picture
paths, per-image IDs, serial numbers or ground-truth labels in the artifact.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "continuity"))
import center_fit as ref
from center_fit import d, np, info, PREVIOUS, observations, req, ungraded, room, sha, write
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.quality import visibility, solid_evidence
from geometry_v11.v20 import levels, wire

ARMS = ("refine", "height_only", "rechecked")


def sources():
    deps = [
        Path(__file__),
        Path(levels.__file__),
        Path(wire.__file__),
        Path(levels.hd.__file__),
        Path(levels.lines.__file__),
        Path(levels.window_support.__code__.co_filename),
        Path(levels._floor.__code__.co_filename),
    ]
    return {**ref.bindings(), **{k.relative_to(d.ROOT).as_posix(): sha(k) for k in deps}}


def confirm(frames, cam, base, info):
    if info["height"] is None:
        return "no_proposal"
    try:
        model = levels.replace_height(base, dict(cam, width=640, height=480), info["height"])
        ev = native.Evidence(frames)
        visibility.check(frames, cam, model)
        solid_evidence.check(model, cam, ev.eyes, ev.observed)
        return "ok"
    except measure.NUMERIC as exc:
        return str(exc)[:72]


def solve(name):
    room()
    dest = ref.directory(name)
    req(
        not dest.exists() and ungraded() and np.__version__ == "2.0.2" and native.connect(),
        "prediction_only",
    )
    version = sources()
    base, _, cam = info.previous(*PREVIOUS)
    plan, _, registered = observations.tr.setup()
    req(cam == registered, "registration")
    answers = {}
    for uid, frames, c in observations.samples():
        room()
        req(
            uid in base
            and uid not in answers
            and c == cam
            and all(plan.check(f.tobytes()) == 0 for f in frames),
            "changed_input",
        )
        _, reply = levels.inspect(frames, dict(cam, width=640, height=480), base[uid])
        answers[uid] = dict(reply, recheck=confirm(frames, cam, base[uid], reply))
        del frames
    req(set(answers) == set(base) and len(answers) == 27 and ungraded() and version == sources(), "roll")
    peak = room()
    req(peak < 225, "memory")
    rows = [answers[key] for key in sorted(base)]
    dest.mkdir(parents=True, exist_ok=False)
    print(
        "peaks_mib",
        peak,
        "height",
        Counter(v["reason"] for v in rows),
        "extra",
        Counter(v["recheck"] for v in rows),
    )
    write(
        dest / "heights.json",
        dict(
            experiment="e97_parallel",
            arms=ARMS,
            prior=PREVIOUS,
            source=version,
            diagnostic_only=True,
            eligible=False,
            blind=False,
            rows=rows,
            peak=peak,
        ),
    )


def verify(name, seal):
    room()
    path = ref.directory(name) / "heights.json"
    tag = path.with_suffix(".sha256")
    req(ungraded() and sys.flags.no_user_site and np.__version__ == "1.26.4", "separate_scorer")
    req(
        path.resolve() == path
        and tag.resolve() == tag
        and sha(path) == seal == tag.read_text("ascii").strip(),
        "seal",
    )
    data = json.loads(path.read_bytes())
    req(
        data["diagnostic_only"]
        and not data["eligible"]
        and not data["blind"]
        and data["experiment"] == "e97_parallel"
        and data["prior"] == list(PREVIOUS)
        and data["arms"] == list(ARMS)
        and data["source"] == sources(),
        "signature",
    )
    base, _, cam = info.previous(*PREVIOUS)
    req(len(base) == len(data["rows"]) == 27, "incomplete")
    rows = {}
    for uid, value in zip(sorted(base), data["rows"], strict=True):
        model = base[uid]
        new = model
        if value["height"] is not None:
            req(value["reason"] == "ok" and "dims" in model, "invalid_height")
            new = levels.replace_height(model, dict(cam, width=640, height=480), value["height"])
            req(
                np.allclose(new["dims"][:2], model["dims"][:2])
                and np.allclose(new["corners"][::2], model["corners"][::2]),
                "moved_base",
            )
        else:
            req(value["reason"] != "ok" and value["recheck"] == "no_proposal", "missing_rejection")
        for value_to_check in (model, new):
            info.tr.shape(value_to_check, cam)
        rows[uid] = dict(
            refine=model, height_only=new, rechecked=new if value["recheck"] == "ok" else model
        )
    req(sha(path) == seal and ungraded(), "changed_inputs")
    return rows, data["rows"]


def grade_after(name, seal):
    rows, records = verify(name, seal)
    import grade

    req(Path(grade.__file__).resolve() == d.DRIVER / "grade.py", "wrong_grader")
    graded = grade.evaluate(rows, ARMS)
    from field_lab_score import LIMITS

    req([r["source"] for r in graded] == sorted(rows), "source_order")
    boxes = [r for r in graded if r["role"] != "empty"]
    matched = [r for r, v in zip(graded, records, strict=True) if v["height"] is not None]
    req(all(r["role"] != "empty" for r in matched) and len(boxes) == 21, "denominator")

    def tally(subset, k):
        def values(r, key):
            value = r[key]
            if "estimate" not in value:
                return np.zeros(4, bool)
            h = value["rel_pct"][2] < LIMITS[r["tier"]]
            ok = value["pass_sides"]
            v = abs(1.0 - np.prod(np.array(value["estimate"][:3]) / value["truth"][:3])) * 100.0
            return np.array([h, ok, ok and v < LIMITS[r["tier"]], value.get("pass_all", False)], bool)

        def flags(key):
            return np.array([values(r, key) for r in subset], bool).reshape(-1, 4)

        a, b = flags("refine"), flags(k)
        he = [r[k]["rel_pct"][2] for r in subset if "estimate" in r[k]]
        return dict(
            n=len(subset),
            modeled=len(he),
            measured=sum(r["role"] == "measured" for r in subset),
            passes=b.sum(0).tolist(),
            gain=(~a & b).sum(0).tolist(),
            lost=(a & ~b).sum(0).tolist(),
            median_p90_height=np.percentile(he, [50, 90]).round(4).tolist() if he else [],
        )

    result = {}
    for method in ARMS:
        result[method] = dict(
            all=tally(boxes, method),
            intersection=tally(matched, method),
            false=sum(bool(r[method]["false"]) for r in graded if r["role"] == "empty"),
        )
        print(method, result[method])
    write(
        ref.directory(name) / "height_summary.json",
        dict(
            aggregate=result,
            seal=seal,
            eligible=False,
            columns=["height", "sides", "sides_volume", "all_measured"],
            blind=False,
            peak=room(),
        ),
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--grade")
    options = parser.parse_args()
    if options.grade:
        grade_after(options.name, options.grade)
    else:
        solve(options.name)
