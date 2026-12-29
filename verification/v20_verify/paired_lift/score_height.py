"""Score one sealed pair. No label is used before every held decision matches."""
from collections import Counter
from pathlib import Path
import json

import predict_height as predict
from predict_height import (ArgumentParser, c, hd, io, work, require, digest, read, text,
                           write, SOURCES)


def original_rows():
    """Reuse original model and grade, never re-run A or refit A."""
    predict.original()
    path = io.where("prediction_constrained01")
    index = read(path/"manifest.json")
    require(digest(path/"diagnostics.json") == c.A_RESULT and index["suites"] == SOURCES,
            "changed_original_score")
    scored = read(path/"diagnostics.json")
    require(scored["input"] == c.A_TRIAL, "wrong_original")
    files = dict(index["trials"])
    expected = {f"{k}_{i}.json" for k in SOURCES for i in range(len(c.slots(k))//4)}
    require(set(files) == expected and len(index["trials"]) == 7, "incomplete_original")
    out = {}
    for name, sha in files.items():
        require(digest(path/name) == sha, "original_changed")
        row = read(path/name)
        key = Path(name).stem
        require(row["suite"]+"_"+str(row["index"]) == key and
                row["source"] == SOURCES[row["suite"]], "wrong_control")
        out[key] = row, scored["results"][key]
    return out


def verified(code, seal):
    root = c.folder(code)/"prediction"
    meta = root/"manifest.json"
    require(digest(meta) == seal, "prediction_digest")
    raw = read(meta)
    expected = {f"{k}_{i}.json" for k in SOURCES for i in range(len(c.slots(k))//4)}
    require(all(raw[k] == v for k, v in c.SCOPE.items()) and raw["versions"] == predict.sources()
            and raw["code"] == code and raw["controls"] == c.A_TRIAL
            and isinstance(raw["files"], dict) and set(raw["files"]) == expected
            and len(raw["files"]) == 7, "prediction_scope")
    inputs = predict.index(code, raw["catalogue"])
    all_rows = {}
    for key in SOURCES:
        rows = []
        for j in range(len(c.slots(key))//4):
            name = f"{key}_{j}.json"
            require(digest(root/name) == raw["files"][name], "changed_outcome")
            row = read(root/name)
            rows.append(row)
            all_rows[key, j] = row
        predict.independent(code, key, inputs[key], rows, review=True)
    require(digest(meta) == seal and predict.index(code, raw["catalogue"]) == inputs,
            "replaced_experiment")
    return all_rows


def records(code, rows, baseline):
    # This is the first point at which the public synthetic schedules enter.
    from generate import design, header
    import assess
    binding = c.profile()
    scores = {}
    for name in SOURCES:
        raised = design(name, binding[1])
        require(c.check_start(code, name, binding=binding) == header(code, name, binding, raised),
                "changed_plan")
        for i in range(len(c.slots(name))//4):
            row = rows[name, i]
            plan = work.Plan(row["frozen"].encode("utf-8"), row["digest"])
            label = f"{name}_{i}"
            value = hd._plain(assess.evaluate(row, plan, raised))
            control, former = baseline[label]
            require(all(value[k] == former[k] for k in ("same", "limit_pct"))
                    and control["cam"] == row["cam"] and
                    all(a != b for a, b in zip(row["slots"], control["slots"], strict=True)),
                    "unpaired")
            scores[label] = row, value
    return scores


def outcomes(table):
    counts = Counter()
    flags = {k:[] for k in ("old", "full", "border", "frames", "stops", "live_groups",
                            "initial_live", "initial_frames", "joint_size", "numeric_five",
                            "accepted", "five_and_accepted")}
    conflicts = Counter()
    veto = Counter()
    errs = []
    for label in sorted(table):
        row, result = table[label]
        counts["groups"] += 1
        counts["false_empty"] += int(result["false_empty"] or result["empty_confirmed"])
        if not result["same"]:
            counts["false_swap"] += int(result["wrong_merge"])
            counts["swaps"] += 1
            continue
        counts["same"] += 1
        linked, gate = result["linked"], row["decision"]
        flags["accepted"].append(bool(gate["accepted"]))
        flags["numeric_five"].append(bool(linked["five"]))
        flags["five_and_accepted"].append(bool(linked["five"] and gate["accepted"]))
        flags["joint_size"].append(bool(linked["axes"]))
        flags["live_groups"].append(bool(linked["live"]))
        flags["initial_live"].append(bool(result["initial"]["live"]))
        if linked["worst"] is not None:
            errs.append(linked["worst"])
        veto.update(gate["detail"]["vetoes"])
        independent = gate["detail"]["independent"]
        checks = gate["detail"]["checks"]["linked"]
        require(len(checks) in (0, 3) and len(independent) == 3, "wrong_stop_count")
        for i in range(3):
            check = checks[i] if checks else dict(frames=[], strict=False)
            flags["stops"].append(bool(check["strict"]))
            points = check["frames"]
            initial = independent[i]["frames"]
            require(len(points) in (0, 3) and len(initial) in (0, 3), "wrong_frame_count")
            for j in range(3):
                fields = ("old", "full", "border")
                ok = bool(initial and all(initial[j][k] == "ok" for k in fields))
                flags["initial_frames"].append(ok)
                for k in fields:
                    flags[k].append(bool(points and points[j][k] == "ok"))
                flags["frames"].append(all(flags[k][-1] for k in fields))
                if not points:
                    conflicts["no_candidate"] += 1
                else:
                    r = points[j]
                    if r["old"] != "ok":
                        conflicts["sparse_"+r["old"]] += 1
                    if r["full"] != "ok":
                        conflicts["window_"+r["full"]] += 1
                    if 0 in r["conflict"]:
                        conflicts["full_roof"] += 1
    require((counts["groups"], counts["same"], counts["swaps"]) == (7, 5, 2)
            and len(flags["frames"]) == 45 and len(flags["stops"]) == 15,
            "wrong_denominator")
    worst = io.np.max(errs, axis=0).tolist() if len(errs) == 5 else None
    summary = dict(counts, **{k:sum(v) for k, v in flags.items()},
                   conflicts=dict(conflicts), vetoes=dict(veto), worst=worst)
    return summary, flags


def pair(a, b):
    require(a.keys() == b.keys() and all(
        a[label][1][field] == b[label][1][field]
        for label in a for field in ("same", "limit_pct")), "unpaired")
    a_summary, x = outcomes(a)
    b_summary, y = outcomes(b)
    require((a_summary["frames"], a_summary["stops"], a_summary["live_groups"],
             a_summary["numeric_five"], a_summary["accepted"]) == (33, 10, 1, 5, 0),
            "baseline_drift")
    both = {}
    for k in x:
        matched = list(zip(x[k], y[k], strict=True))
        both[k] = dict(n=len(matched), gain=matched.count((False, True)),
                       lost=matched.count((True, False)), kept=matched.count((True, True)))
    target = c.DESIGN["gates"]
    keys = dict(frame="frames", stop_groups="live_groups", numeric_five="numeric_five")
    optical = (all(b_summary[k] >= target[t] for t,k in keys.items())
               and all(b_summary[k] <= target[k] for k in ("false_swap","false_empty")))
    return dict(control=a_summary, raised=b_summary, paired=both,
                optical_goals=optical, metric_authorized=False)


def score(code, seal):
    predict.ungraded()
    dest = c.folder(code)/"score.json"
    require(not dest.exists(), "already_scored")
    versions = predict.sources()
    rows = verified(code, seal)
    predict.ungraded()
    controls = original_rows()
    measured = records(code, rows, controls)
    values = pair(controls, measured)
    require(digest(c.folder(code)/"prediction"/"manifest.json") == seal
            and versions == predict.sources(), "source_drift")
    summary = dict(**c.SCOPE, **values, input=seal, control_input=c.A_RESULT,
                   design=c.DESIGN, peak_mib=c.room(),
                   results={k:v for k, (_, v) in measured.items()})
    write(dest, text(summary))
    print(json.dumps(values, sort_keys=True, allow_nan=False))
    print("SCORED", digest(dest), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("code")
    parser.add_argument("seal")
    score(**vars(parser.parse_args()))
