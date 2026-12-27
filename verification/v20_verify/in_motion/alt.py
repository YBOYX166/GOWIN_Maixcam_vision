"""Diagnostics for constrained plan. A rejected candidate is research-only."""

from ledger import ensure, np
from hashlib import sha256
import json


def validate(doc, c, check):
    rows = doc["constrained"]
    if doc["counts"] != [11, 11, 11]:
        ensure(rows == {"skipped": "incomplete_stops"}, "partial_fit")
        return
    payload = rows["frozen"]
    review = rows["review"]
    # The exact UTF-8 of the sealed pre-review plan, not a reserialized float string.
    ensure(sha256(payload.encode("utf-8")).hexdigest() == review["detail"]["frozen"], "changed_plan")
    head = json.loads(payload)
    ensure(
        head["cam"] == c
        and head["diagnostic_only"]
        and review["diagnostic_only"]
        and not review["metric_authorized"]
        and not review["identity_verified"],
        "bad_approval",
    )
    ensure(len(head["independent"]) == 3 and set(head["fits"]) == {"shape", "linked"}, "missing_fit")
    for r in head["independent"]:
        check(r["proposal"], c)
    for fit in head["fits"].values():
        models = fit["candidates"]
        ensure(
            (len(models) == 3 and fit["reason"] == "ok") or (not models and fit["reason"] != "ok"),
            "partials",
        )
        for v in models:
            check(v, c)
            ensure(np.allclose(v["dims"], models[0]["dims"], atol=1.0e-6), "inconsistent_shape")
    blockers = review["detail"]["vetoes"]
    if review["accepted"]:
        ensure(
            not blockers
            and review["legacy_ok"]
            and review["views"] == head["fits"]["linked"]["candidates"]
            and not review["continuity"]["additional_veto"]
            and head["fits"]["linked"]["transfer"] == "ok"
            and head["fits"]["linked"]["stability"] == "ok",
            "unsupported_release",
        )
    else:
        ensure("views" not in review and bool(blockers), "leak")


def grade(doc, selected, labels, measure):
    result = {}
    trial = doc["constrained"]
    for key in ("shape", "linked"):
        v = None
        if "review" in trial:
            v = trial["review"]
            t = json.loads(trial["frozen"])["fits"][key]
            candidates = t["candidates"]
        else:
            t = dict(reason=trial["skipped"])
            candidates = []
        values = (
            [measure(m, y) for m, y in zip(candidates, labels, strict=True)]
            if (selected["all_three"] and len(candidates) == 3)
            else []
        )
        result[key] = dict(
            geometry=t["reason"],
            views=values,
            all_five=bool(values and all(x["five"] for x in values)),
            eligible=bool(key == "linked" and v and v["accepted"] and selected["all_three"]),
            screen=",".join(v["detail"]["vetoes"]) or "ok" if v else "skipped",
            note="synthetic diagnostics including rejected candidates",
            full_legacy=bool(key == "linked" and v and v["legacy_ok"]),
        )
    return result
