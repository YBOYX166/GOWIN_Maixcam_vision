"""Recheck fixed 720p A models on the three held-out LIVE exposures.

The native route must reproduce the entire sealed decision. All other
routes only test the linked model's sensor gates. They cannot change the
independent vetoes, identity, empty controls or publication rights.
"""
from argparse import ArgumentParser

if __package__:
    from . import predict_votes as p
else:
    import predict_votes as p

a, np, require = p.a, p.np, p.require
METHODS = tuple(p.METHODS)
PARENT = "2477b134f6bdeb3565171852e7855e9a6d65ed6e8c7fac6f663ee23665a45bd7"
REFERENCE = "6378ad0d2f7887b1cbede11c2209c95f4310f4d262f77049498aab0eea27eef2"
SWAPS = {"material_mid/2", "material_ready/1"}
GATES = ("old", "full", "border")
GROUPS = tuple(f"{s}/{i}" for s in a.SUITES for i in range(1 if s == "shift_walk" else 3))


def _read(path, seal):
    require(path.resolve() == path and path.is_file() and p.digest(path) == seal, "changed_A_file")
    return a.io.read(path)


def controls(root):
    info = _read(root/"manifest.json", PARENT)
    require(info["synthetic"] and not info["physical"] and not info["blind"]
            and info["suites"] == a.SUITES and len(info["trials"]) == len(GROUPS) == 7,
            "wrong_A_scope")
    pins = {}
    for group, (file, seal) in zip(GROUPS, info["trials"], strict=True):
        require(file == group.replace("/", "_")+".json", "wrong_A_order")
        pins[group] = (root/file, seal)
    return pins


def frozen(group, pin):
    row = _read(*pin)
    suite, index = group.split("/")
    plan = a.work.Plan(row["frozen"].encode("utf8"), row["digest"])
    body = plan.unpack()
    models = body["fits"]["linked"]["candidates"]
    d = row["decision"]
    require(row["suite"] == suite and row["index"] == int(index)
            and row["source"] == a.SUITES[suite] and body["cam"] == row["cam"]
            and d["detail"]["frozen"] == plan.digest and body["diagnostic_only"]
            and d["diagnostic_only"] and not any(d[k] for k in
                ("identity_verified", "accuracy_verified", "metric_authorized"))
            and len(models) == len(d["detail"]["checks"]["linked"]) == 3
            and all(m["method"] == "walls" for m in models), "wrong_A_trial")
    return row, plan, models


def samples(frame, cam, codes, x, y):
    """Keep one private native Q6/flag pair and only sparse alternatives.

    The input alias may refer to an entire eleven-exposure acquisition.
    Do not retain any views of it. Require the identical address mask for
    every method, including depth offset and right image support.
    """
    require(frame.shape == (720, 1280) and frame.dtype == a.wire.DTYPE
            and not frame.flags.writeable and set(codes) == set(METHODS), "source_layout")
    require(x.shape == y.shape and x.ndim == 1 and len(x) <= 25000
            and x.dtype.kind in "iu" and y.dtype.kind in "iu"
            and np.all((0 <= x) & (x < 1280)) and np.all((0 <= y) & (y < 720)), "sites")
    x, y = x.astype(np.intp), y.astype(np.intp)
    require(np.all(np.diff(y*1280+x) > 0), "duplicate_or_reordered_sites")
    q, flags = frame["disp_q"].copy(), frame["conf"] & a.wire.CONF_LIVE
    q.flags.writeable = flags.flags.writeable = False
    before, conf = q[y, x], flags[y, x]
    require(np.array_equal(before, codes["native"]), "changed_native")
    values = {}
    for method in METHODS:
        v = codes[method]
        require(v.dtype == np.uint16 and v.shape == x.shape
                and np.all(a.wire.reliable(v, conf)) and np.all(v > 64.*cam["d_cx"])
                and np.all((v > 0) & (v < 6144) & (x-v/64. >= 5.)), "coverage_changed")
        values[method] = v.copy()
    return (q, flags), (x, y, values)


def alternative(native, sparse, method):
    """Never write to source arrays. Every non-candidate ray is unchanged."""
    q, flags = native
    if method == "native":
        return native
    x, y, values = sparse
    changed = q.copy()
    changed[y, x] = values[method]
    changed.flags.writeable = False
    return changed, flags


def proof(check):
    """Keep false three-frame results even if all individual tests pass."""
    frames = check["frames"]
    require(len(frames) == 3 and type(check["strict"]) is bool
            and all(all(type(f[k]) is str for k in GATES) for f in frames), "invalid_tail")
    ok = [all(f[k] == "ok" for k in GATES) for f in frames]
    require(not check["strict"] or all(ok), "inconsistent_strict")
    return dict(strict=check["strict"], reason=check["reason"], all_frames=all(ok),
                frames=[dict(f, passed=good) for f, good in zip(frames, ok, strict=True)])


def check_stop(model, cam, tail, expected, *, work=a.work):
    require(len(tail) == 3, "missing_frame")
    results = {}
    for method in METHODS:
        # At most three extra planes exist, regardless of the number of arms.
        pairs = [alternative(native, sparse, method) for native, sparse in tail]
        check = a.hd._plain(work._one(model, cam, work._fields(pairs, 3)))
        del pairs
        if method == "native":
            require(check == expected, "changed_linked_review")
        result = proof(check)
        for frame, (_, (x, _, values)) in zip(result["frames"], tail, strict=True):
            frame.update(sites=len(x), changed=int(np.count_nonzero(values[method] != values["native"])))
        results[method] = result
    return results


def group_record(row, group, stops):
    d, empty = row["decision"], row["empty_check"]
    return dict(scope="swap" if group in SWAPS else "same",
                parent=dict(frozen=row["digest"], accepted=d["accepted"], reason=d["reason"],
                            vetoes=d["detail"]["vetoes"], identity=d["continuity"]["reason"],
                            legacy=d["legacy_ok"], replayed=True),
                empty=dict(policy="unchanged_A", replayed=False, reason=empty["reason"],
                           proposed=row["control"]["proposal"] is not None, strict=empty["strict"]),
                stops=stops)


def replay(stream, pins):
    """Exhaust the generator, including its trailing source checks."""
    groups, count = {}, 0
    for idx, name, timestep, frame, cam, model, codes, x, y in stream:
        require(idx == count < 63, "frame_order")
        trial, local = divmod(count, 9)
        stop, tick = divmod(local, 3)
        group = GROUPS[trial]
        require(name == f"{group}/{stop}" and timestep == tick, "wrong_visit")
        if local == 0:
            row, plan, models = frozen(group, pins[group])
            stops, history = [], []
        require(cam == row["cam"] and model == models[stop], "changed_camera_or_model")
        if tick == 0:
            tail = []
        tail.append(samples(frame, cam, codes, x, y))
        del frame, codes, x, y
        if tick == 2:
            p.budget()
            expected = row["decision"]["detail"]["checks"]["linked"][stop]
            stops.append(check_stop(models[stop], cam, tail, expected))
            history.append([sample[0] for sample in tail])
            del tail
        if local == 8:
            # Recompute the original review including independent proposals,
            # all ablations, vetoes and identity, without altering the plan.
            got = a.work.review(plan, history, independent=True)
            require(a.hd._plain(got) == row["decision"], "changed_parent_veto")
            groups[group] = group_record(row, group, stops)
            del history, row, plan, models, got, stops
        count += 1
    require(count == 63 and tuple(groups) == GROUPS, "missing_holdout")
    return groups


def compare_reference(groups, previous):
    """Only read published diagnostic status fields. No numeric grading."""
    prior = previous["results"]
    require(previous["input"] == PARENT and previous["diagnostic_only"]
            and set(prior) == {name.replace("/", "_") for name in GROUPS}, "wrong_A_reference")
    for name, row in groups.items():
        old = prior[name.replace("/", "_")]
        parent, empty = row["parent"], row["empty"]
        require(old["same"] == (row["scope"] == "same") and
                all(old[k] == parent[k] for k in ("accepted", "identity", "legacy", "vetoes"))
                and old["wrong_merge"] == (not old["same"] and parent["accepted"])
                and old["false_empty"] == empty["proposed"]
                and old["empty_confirmed"] == empty["strict"]
                and empty["replayed"] is False, "changed_original_status")


def transitions(before, after):
    pairs = tuple(zip(before, after, strict=True))
    return dict(gained=sum(not was and now for was, now in pairs),
                lost=sum(was and not now for was, now in pairs))


def summarize(rows, method):
    def states(key):
        groups = [[stop[key] for stop in row["stops"]] for row in rows]
        stops = [stop for group in groups for stop in group]
        frames = [frame for stop in stops for frame in stop["frames"]]
        require(all(len(group) == 3 for group in groups) and
                all(len(stop["frames"]) == 3 for stop in stops), "wrong_denominator")
        return dict(frames=[f["passed"] for f in frames], stops=[s["all_frames"] for s in stops],
                    strict=[s["strict"] for s in stops],
                    groups=[all(s["all_frames"] for s in g) for g in groups],
                    groups_strict=[all(s["strict"] for s in g) for g in groups]), frames

    native, _ = states("native")
    new, frames = states(method)
    shift = {key:transitions(native[key], new[key]) for key in new}
    return dict(frames=len(frames), frames_ok=sum(new["frames"]),
                stops=len(new["stops"]), stops_ok=sum(new["stops"]), strict=sum(new["strict"]),
                groups=len(rows), groups_ok=sum(new["groups"]), groups_strict=sum(new["groups_strict"]),
                **{key:sum(f[key] == "ok" for f in frames) for key in GATES},
                old_full=sum(f["old"] == f["full"] == "ok" for f in frames),
                sites=sum(f["sites"] for f in frames), changed=sum(f["changed"] for f in frames),
                **shift["frames"], transitions=shift)


def aggregate(groups):
    require(set(groups) == set(GROUPS), "missing_group")
    totals = {}
    for name, row in groups.items():
        require(row["scope"] == ("swap" if name in SWAPS else "same")
                and len(row["stops"]) == 3 and all(set(s) == set(METHODS) for s in row["stops"]),
                "wrong_denominator")
        row["all_frames"] = {m:all(s[m]["all_frames"] for s in row["stops"]) for m in METHODS}
        row["all_strict"] = {m:all(s[m]["strict"] for s in row["stops"]) for m in METHODS}
    for scope, n in (("same", 5), ("swap", 2)):
        rows = [group for group in groups.values() if group["scope"] == scope]
        require(len(rows) == n, "wrong_denominator")
        totals[scope] = {m:summarize(rows, m) for m in METHODS}
        native = totals[scope]["native"]
        for stats in totals[scope].values():
            require(stats["frames"] == 9*n and stats["stops"] == 3*n
                    and stats["sites"] == native["sites"]
                    and stats["frames_ok"] == native["frames_ok"]+stats["gained"]-stats["lost"],
                    "coverage_or_transition")
    return totals


def audit(tag, seal):
    p.budget()
    require(METHODS and METHODS[0] == "native" and len(METHODS) == len(set(METHODS)), "methods")
    target = p.directory(tag)/"audit.json"
    require(not target.exists(), "already_audited")
    a.isolated()
    manifest = p.verified(tag, seal)
    root = a.mobile.dest("prediction_constrained01")
    pins = controls(root)
    groups = replay(p.data_rows(tag, manifest), pins)
    a.isolated()
    compare_reference(groups, _read(root/"diagnostics.json", REFERENCE))
    totals = aggregate(groups)
    controls_only = dict(groups=len(groups), replayed_empty=0,
                         proposed=sum(row["empty"]["proposed"] for row in groups.values()),
                         strict=sum(row["empty"]["strict"] for row in groups.values()),
                         accepted_same=sum(row["scope"] == "same" and row["parent"]["accepted"]
                                           for row in groups.values()),
                         accepted_swap=sum(row["scope"] == "swap" and row["parent"]["accepted"]
                                           for row in groups.values()))
    require(p.verified(tag, seal) == manifest and p.digest(root/"manifest.json") == PARENT
            and all(p.digest(path) == token for path, token in pins.values())
            and p.digest(root/"diagnostics.json") == REFERENCE, "changed_during_audit")
    a.isolated()
    report = dict(schema="paired_votes_A_review_v1", input=seal, parent=PARENT, reference=REFERENCE,
                  methods=list(METHODS), groups=groups, totals=totals, unchanged_controls=controls_only,
                  policy="linked_gates_only_original_vetoes_retained",
                  synthetic=True, physical=False, diagnostic_only=True, ground_truth=False,
                  identity_verified=False, accuracy_verified=False, metric_authorized=False,
                  authority=False, peak_mib=p.budget())
    token = p.export(target, a.hd._plain(report))
    print("AUDIT", tag, token, report["peak_mib"])
    for scope, methods in totals.items():
        for key, s in methods.items():
            print(scope, key, s["frames_ok"], s["stops_ok"], s["groups_ok"],
                  s["strict"], s["groups_strict"], s["gained"], s["lost"])
    return report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("tag")
    cli.add_argument("seal")
    audit(**vars(cli.parse_args()))
