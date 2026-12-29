"""Freeze the same 720p solver on raised, anonymized synthetic exposures.

Run after the three suites are complete. First consume ONLY the 8 static
pairs of every pose. All plans must be immutable before any follow-up test.
"""
from argparse import ArgumentParser
from time import perf_counter
import json
import sys

import contract as c
from contract import HERE, require, digest, read, text, write, io, SOURCES

sys.path.insert(0, str(HERE.parent/"constrained"))
import predict as base
from predict import work, hd, wire


def original():
    path = io.where("prediction_constrained01")/"manifest.json"
    require(base.SUITES == SOURCES and digest(path) == c.A_TRIAL
            and read(path)["versions"] == base.sources(), "not_the_original_estimator")


def ungraded():
    base.isolated()
    require(not any(m.split(".")[-1] in {"assess", "generate", "lift", "score_height"}
                    for m in sys.modules), "prediction_only")
    original()


def sources():
    return {f.name: digest(f) for f in (HERE/k for k in
            ("contract.py", "lift.py", "generate.py", "predict_height.py", "score_height.py"))}


def index(code, seal):
    path = c.folder(code)/"catalogue.json"
    require(digest(path) == seal and read(path) == c.catalogue(code), "bad_catalogue")
    return read(path)["receipts"]


def static(code, key, seal):
    visits, records, camera, tags = [], [], None, []
    total = 0.
    for i, frames, cam, tag in c.stream(code, key, seal):
        require(i == len(tags) and (camera is None or camera == cam) and tag not in tags,
                "wrong_static_binding")
        camera = cam
        tags.append(tag)
        t = perf_counter()
        prepared = work.prepare(frames[:8], cam)
        if i % 4 == 3:
            records[-1]["control"] = prepared.describe()
            total = 0.
        else:
            visits.append(prepared)
            if len(visits) == 3:
                plan = work.freeze(visits, confirmed=True, same_support=True, ablate=True)
                ms = round((total + perf_counter()-t)*1000, 2)
                records.append(dict(index=i//4, suite=key, cam=cam, source=seal,
                                    frozen=plan.payload.decode("utf-8"),
                                    digest=plan.digest, fit_ms=ms))
                visits.clear()
            total += perf_counter()-t
        del frames, prepared
    require(not visits and len(records)*4 == len(tags) == len(c.slots(key)), "lost_static")
    for row in records:
        row["slots"] = tags
    return records


def independent(code, key, seal, records, *, review=False):
    """Reproduce the old post-fit decision for each separate 8+3 hold."""
    n = len(c.slots(key))
    require(len(records)*4 == n and n > 0, "wrong_group_binding")
    tags = records[0]["slots"]
    require(len(tags) == len(set(tags)) == n and all(
        r["slots"] == tags and r["cam"] == records[0]["cam"] for r in records),
        "wrong_group_binding")
    views, taken, seen = [], 0, 0
    for i, frames, cam, tag in c.stream(code, key, seal):
        require(i == seen < n and len(frames) == 11, "live_source")
        seen += 1
        row = records[i//4]
        require((row["suite"], row["index"], row["source"], row["cam"], row["slots"][i])
                == (key, i//4, seal, cam, tag), "live_source")
        tail = [(k["disp_q"].copy(), k["conf"] & wire.CONF_LIVE) for k in frames[8:]]
        del frames
        if i % 4 != 3:
            views.append(tail)
            if len(views) != 3:
                continue
            plan = work.Plan(row["frozen"].encode("utf-8"), row["digest"])
            require(plan.unpack()["cam"] == cam, "wrong_plan_camera")
            result = work.review(plan, views, independent=True)
            require(result["detail"]["frozen"] == row["digest"]
                    and not any(result[s] for s in
                                ("accuracy_verified", "identity_verified", "metric_authorized")),
                    "diagnostic_only")
            views.clear()
            field = "decision"
        else:
            result = work._one(row["control"]["proposal"], cam, work._fields(tail, 3))
            field = "empty_check"
            taken += 1
        if review:
            require(hd._plain(result) == row[field], "replay_mismatch")
        else:
            require(field not in row, "duplicate_decision")
            row[field] = hd._plain(result)
    require(not views and taken == len(records) and seen == n, "missing_group")


def run(code, seal):
    ungraded()
    c.room()
    dest = c.folder(code)/"prediction"
    require(not dest.exists(), "already_predicted")
    versions = sources()
    seals = index(code, seal)
    rows = {k:static(code, k, seals[k]) for k in SOURCES}
    for key in SOURCES:
        independent(code, key, seals[key], rows[key])
    ungraded()
    require(versions == sources() and seals == index(code, seal), "changed_inputs")
    files = {}
    dest.mkdir()
    for key, group in rows.items():
        for row in group:
            name = f"{key}_{row['index']}.json"
            body = json.dumps(hd._plain(row), ensure_ascii=True, sort_keys=True,
                              separators=(",", ":"), allow_nan=False)
            require(len(body) < 260000, "oversized_record")
            write(dest/name, body)
            files[name] = digest(dest/name)
    path = dest/"manifest.json"
    require(len(files) == 7, "missing_condition")
    write(path, text(dict(**c.SCOPE, catalogue=seal, code=code, controls=c.A_TRIAL, files=files,
                          versions=versions, peak_mib=c.room())))
    print("SEALED", digest(path), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("code")
    parser.add_argument("seal")
    run(**vars(parser.parse_args()))
