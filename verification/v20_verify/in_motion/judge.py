"""Independent synthetic scoring. Validate the chronological trace, input, code
and sealed predictions before importing any owner or geometry ground truth.
"""

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path
from scipy.spatial import ConvexHull
from ledger import mr, output, path, frozen, save, unchanged, ensure, pulses, np, digest, HERE
from geometry_v11.v20 import hd_probe
import alt

LIMIT = 1.5  # Ambitious five-value development goal at the intermediate distance.
KEYS = ("L", "W", "H", "volume", "midpoint_range")


def overlap(a, b):
    """Convex intersection of two rigid cuboids. Corner order is immaterial."""
    x, y = [ConvexHull(np.asarray(v, float)) for v in (a, b)]
    equations = np.unique(np.round(np.vstack((x.equations, y.equations)), 10), axis=0)
    planes = equations[np.array(list(combinations(range(len(equations)), 3)))]
    planes = planes[np.abs(np.linalg.det(planes[:, :, :3])) > 1.0e-9]
    vertices = np.linalg.solve(planes[:, :, :3], -planes[:, :, 3:4])[:, :, 0]
    v = vertices[np.max(vertices @ equations[:, :3].T + equations[:, 3], axis=1) < 2.0e-6]
    v = np.unique(v.round(6), axis=0)
    cross = ConvexHull(v).volume if len(v) >= 4 and np.linalg.matrix_rank(v - v[0]) == 3 else 0.0
    return min(1.0, float(cross / (x.volume + y.volume - cross)))


def validate_model(a, c):
    if a is None:
        return
    geometry = hd_probe.geometry(a, c)
    for k in ("dims", "volume_cm3", "rig_range_mm", "xyz", "corners", "left", "right"):
        left, right = np.asarray(a[k], float), np.asarray(geometry[k], float)
        ensure(
            left.shape == right.shape
            and np.isfinite(left).all()
            and np.allclose(left, right, atol=1.0e-5, rtol=1.0e-8),
            "inconsistent_" + k,
        )
    ensure(abs(np.prod(a["dims"]) - 1000.0 * a["volume_cm3"]) < 0.05, "bad_volume")
    ensure(not a.get("metric_authorized"), "not_an_official_result")


def measure(model, label):
    if model is None or label is None:
        return dict(
            measured=model is not None, correct_stop=label is not None, three=False, five=False
        )

    def vec(m):
        return np.asarray([*m["dims"], m["volume_cm3"], m["rig_range_mm"]], float)

    err = 100.0 * np.abs(vec(model) / vec(label) - 1.0)
    a, b = (np.asarray(k["corners"], float) for k in (model, label))
    from scipy.optimize import linear_sum_assignment

    ds = np.sum((a[:, None] - b[None, :]) ** 2, axis=-1)
    indices = linear_sum_assignment(ds)
    return dict(
        measured=True,
        correct_stop=True,
        errors_pct=err.tolist(),
        three=bool(np.max(err[:3]) < LIMIT),
        five=bool(np.max(err) < LIMIT),
        center_mm=float(np.linalg.norm(np.subtract(model["xyz"], label["xyz"]))),
        corner_rms_mm=float(np.sqrt(ds[indices].mean())),
        iou=overlap(a, b),
    )


def validate(doc, scan, meta):
    ensure(
        doc["synthetic"]
        and not doc["physical"]
        and not doc["blind"]
        and not doc["identity_verified"]
        and not doc["metric_authorized"],
        "bad_claim",
    )
    ensure(
        meta["source"] == doc["source"]
        and meta["first_index"] == 0
        and meta["frame_count"] == mr.COUNT
        and scan["shard"] is None,
        "partial_or_wrong_input",
    )
    alt.validate(doc, meta["cam"], validate_model)
    events = scan["session"]["events"]
    ensure(
        doc["counts"] == [11 if v["stationary"] and not v["incomplete"] else 0 for v in events],
        "unmatched_interval",
    )
    record = doc["temporal"]
    ensure(
        len(record["trace"]) == meta["frame_count"]
        and record["intervals"] == [[e["first"], e["last"]] for e in events],
        "missing_motion_trace",
    )
    result = record["result"]
    if result is not None:
        ensure(
            len(events) == 3 and not result["identity_verified"] and not result["metric_authorized"],
            "unverified_identity",
        )
        if result["compatible"]:
            ensure(
                len(result["bridges"]) == 2
                and result["request"] == record["intervals"]
                and not result["additional_veto"],
                "bad_time_witness",
            )
    rows = doc["result"]
    ensure(
        set(rows["single"]) == {"extent", "upright"}
        and set(doc["methods"])
        == set(rows["joint"])
        == {"pivot", "free", "bounded_pivot", "bounded_free"},
        "missing_comparison",
    )
    for batch in rows["single"].values():
        ensure(len(batch) == len(events), "missing_angle")
        for e, count in zip(batch, doc["counts"], strict=True):
            ensure(count == 11 or e["model"] is None, "unauthorized_estimate")
            validate_model(e["model"], meta["cam"])
    for name, fit in rows["joint"].items():
        ensure(
            not fit["metric_authorized"]
            and fit["diagnostic_only"]
            and not fit["identity_verified"]
            and not fit["current"],
            "unauthorized_join",
        )
        seeds = rows["single"][fit["initial"]]
        ensure(fit["initial"] == doc["methods"][name][0], "wrong_initial")
        if fit["accepted"]:
            ensure(
                len(seeds) == 3
                and all(e["model"] for e in seeds)
                and len(fit["detail"]["windows"]) == len(fit["views"]) == 3
                and len(fit["detail"]["print_check"]) >= 4,
                "unsupported_join",
            )
            legacy = all(e["window"]["legacy_ok"] for e in seeds) and all(
                w["legacy_ok"] for w in fit["detail"]["windows"]
            )
            ensure(
                fit["legacy_ok"] == legacy
                and fit["eligible"] == (legacy and not fit["continuity"]["additional_veto"]),
                "changed_gate",
            )
            for v in fit["views"]:
                validate_model(v, meta["cam"])
                ensure(np.allclose(v["dims"], fit["views"][0]["dims"], atol=1.0e-6), "not_shared")
        else:
            ensure(not fit["views"] and not fit["eligible"], "unverified_model")


def windows(scan, labels):
    events = scan["session"]["events"]
    hits = []
    truth = []
    for e in events:
        sequence = labels[e["first"] - 1 : e["last"]]
        prior = labels[e["issued"] - 1]
        stops = {v["stop"] for v in sequence}
        hit = next(iter(stops)) if len(stops) == 1 and len(sequence) == 11 else None
        observed = bool(hit is not None and e["stationary"] and not e["incomplete"])
        truth.append(sequence[0]["object"] if observed else None)
        hits.append(
            dict(
                issued=e["issued"],
                pose=hit,
                requested_when_still=prior["stop"] is not None,
                aligned=observed,
                complete=not e["incomplete"],
                retired=e["retired"],
                hidden_before_seal=e["retired"] is not None and e["retired"] <= e["seal"],
            )
        )
    outside = empty = held = 0
    for (_, _, v), p in zip(scan["timeline"], labels, strict=True):
        held += int(v > 0)
        if v:
            if p["phase"] == "empty":
                empty += 1
            if hits[v - 1]["pose"] is None or p["stop"] != hits[v - 1]["pose"]:
                outside += 1
    aligned = (
        len(hits) == 3 and [x["pose"] for x in hits] == [0, 1, 2] and all(x["aligned"] for x in hits)
    )
    return (
        dict(
            events=hits,
            all_three=aligned,
            held=held,
            held_outside_stop=outside,
            held_in_empty=empty,
            distinct_stops=len({x["pose"] for x in hits if x["aligned"]}),
        ),
        truth,
    )


def metrics(doc, scan, plan):
    selected, labels = windows(scan, plan["frames"])
    single = {}
    for k, batch in doc["result"]["single"].items():
        single[k] = [measure(e["model"], t) for e, t in zip(batch, labels, strict=True)]
    joint = {}
    for k, row in doc["result"]["joint"].items():
        valid = selected["all_three"] and row["accepted"]
        result = [measure(m, t) for m, t in zip(row["views"], labels, strict=True)] if valid else []
        joint[k] = dict(
            geometry=row["reason"],
            screen=row["eligibility_reason"],
            full_legacy=row["legacy_ok"],
            eligible=bool(valid and row["eligible"]),
            all_five=bool(valid and all(z["five"] for z in result)),
            views=result,
        )
    joint.update(alt.grade(doc, selected, labels, measure))
    motion = doc["temporal"]["result"]
    for row in joint.values():
        row["including_motion"] = bool(row["eligible"] and motion and motion["compatible"])
    return dict(
        temporal=motion,
        selection=selected,
        single=single,
        joint=joint,
        limit_pct=LIMIT,
        order=KEYS,
        physical=False,
        blind=False,
        metric_authorized=False,
    )


def grade(label, seal):
    d = output(label)
    pred = path(d, "geometry.json")
    doc = frozen(pred, seal)
    scan, meta = pulses(path(output(doc["scan"]), "scan.json"), doc["scan_sha"])
    unchanged(doc["versions"])
    validate(doc, scan, meta)
    ensure(not path(d, "quality.json").exists() and digest(pred) == seal, "new_grade_required")
    # All public inputs, predictions and implementation bindings passed.
    from movie_stage import private_plan

    score = metrics(doc, scan, private_plan(scan["suite"], meta["source"]))
    score.update(input=meta["source"], prediction=seal, scan=doc["scan_sha"])
    ensure(digest(pred) == seal, "modified_prediction")
    sig = save(d, "quality.json", score)
    print(score["selection"])
    for k, r in score["joint"].items():
        print(k, r["geometry"], r["screen"], r["all_five"])
    print("QUALITY", label, sig)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("seal")
    grade(**vars(ap.parse_args()))
