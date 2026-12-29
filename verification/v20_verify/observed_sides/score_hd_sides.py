"""Replay every LIVE veto for an externally pinned optical snapshot before scoring.

Never replace the parent's acceptance, identity or authorization. A replacement
below is a diagnostic counterfactual only, including on accepted parent rows.
"""
from collections import Counter
import sys

if __package__:
    from . import hd_sides as source
else:
    import hd_sides as source

a, hd, io, np, require, work = source.a, source.hd, source.io, source.np, source.require, source.work
REFERENCE = "6378ad0d2f7887b1cbede11c2209c95f4310f4d262f77049498aab0eea27eef2"


def verified(tag, seal):
    path = source.directory(tag)/"sides.json"
    require(a.digest(path) == seal, "prediction_digest")
    bundle = io.read(path)
    records = bundle["records"]
    require(bundle == dict(**source.SCOPE, tag=tag, versions=source.versions(), records=records)
            and set(records) == set(source.NAMES), "prediction_scope")
    ledger = source.controls()
    frozen = {}
    for name, (row, bases, control) in ledger.items():
        r = records[name]
        require(r["source"] == control and len(r["observations"]) == 3, "wrong_source")
        models, reasons = source.proposals(bases, r["observations"], row["cam"])
        require(source.token((models, reasons)) == r["commitment"], "changed_candidate")
        frozen[name] = models, reasons
    return ledger, frozen, bundle


def _proof(check):
    require(isinstance(check, dict) and isinstance(check.get("strict"), bool)
            and len(check.get("frames", ())) == 3 and all(
                isinstance(row, dict) and {"old", "full", "border"} <= row.keys()
                for row in check["frames"]), "invalid_tail")
    flags = [all(f[k] == "ok" for k in ("old", "full", "border")) for f in check["frames"]]
    require(len(flags) == 3 and (not check["strict"] or all(flags)), "invalid_tail")
    return dict(strict=bool(check["strict"]), frames=flags, reason=check["reason"])


def replay(ledger, frozen):
    """One pass over 28 slots, with no labels and no fit adjustments."""
    all_checks = {k:[] for k in ledger}
    history = []
    for name, stop, frames, cam in source.streams(ledger):
        row, _, _ = ledger[name]
        data = [(f["disp_q"].copy(), f["conf"] & a.wire.CONF_LIVE) for f in frames[8:]]
        del frames
        tail = work._fields(data, 3)
        if stop == 3:
            require(not history, "unfinished_trial")
            got = work._one(row["control"]["proposal"], cam, tail)
            require(hd._plain(got) == row["empty_check"], "changed_empty_control")
            continue
        require(stop == len(history), "reused_live")
        history.append(data)
        if len(history) == 3:
            # Recompute the full parent decision, including its original
            # identity and veto policy, on the three independent tails.
            plan = work.Plan(row["frozen"].encode("utf8"), row["digest"])
            original = work.review(plan, history, independent=True)
            require(hd._plain(original) == row["decision"], "changed_parent_veto")
            history.clear()
        result = {"A":_proof(row["decision"]["detail"]["checks"]["linked"][stop])}
        for arm, model in frozen[name][0][stop].items():
            if model is None:
                result[arm] = None
                continue
            try:
                result[arm] = _proof(work._one(model, cam, tail))
            except work.measure.NUMERIC as ex:
                result[arm] = dict(strict=False, frames=[False]*3, reason=str(ex)[:80] or "unprobeable")
        all_checks[name].append(result)
    require(len(all_checks) == 7 and all(len(x) == 3 for x in all_checks.values()), "missing_hold")
    return all_checks


def policies(checks):
    """No fallback mixes a shared body with an independent pose."""
    used = [{k:bool(row[k] and row[k]["strict"]) for k in source.ARMS} for row in checks]
    if not all(row["shared_joint"] for row in used):
        for row in used:
            row["shared_joint"] = False
    return used


def errors(target, model):
    if model is None:
        return None
    def values(item):
        return np.array([*item["dims"], item["volume_cm3"], item["rig_range_mm"]])
    return (100.*abs(values(model)/values(target)-1.)).tolist()


def evaluate(item, proposals, records, checks, labels, original):
    row, bases, _ = item
    decision = row["decision"]
    objects = [s["object"] for s in labels["slots"][4*row["index"]:4*row["index"]+4]]
    require(len(objects) == 4 and all(objects[:3]) and objects[3] is None, "wrong_control_order")
    same = row["suite"] == "shift_walk" or len({o["identity"] for o in objects[:3]}) == 1
    if row["suite"] != "shift_walk":
        require(same == labels["groups"][row["index"]]["same_object"], "identity_binding")
    limit = {2000:2., 3000:3.}[labels["tier"]]
    require(same == original["same"] and limit == original["limit_pct"]
            and decision["accepted"] == original["accepted"] and decision["diagnostic_only"]
            and all(decision[k] is False for k in ("identity_verified", "accuracy_verified",
                                                 "metric_authorized")), "changed_A_status")
    used = policies(checks)
    poses = []
    for i, obs in enumerate(records["observations"]):
        attempts = {"A":bases[i], **proposals[0][i]}
        scores = {k:errors(objects[i], model) for k, model in attempts.items()} if same else {}
        if same:
            require(np.allclose(scores["A"], original["linked"]["errors"][i],
                                rtol=1.e-9, atol=1.e-9), "changed_A_errors")
        poses.append(dict(observed=obs["shape"] is not None, scaled=obs["pose"] is not None,
                          cause=obs["reason"], blocks=obs["tiles"], support=obs["support"],
                          static=proposals[1][i],
                          checks=checks[i], use_candidate=used[i], errors_pct=scores))
    return dict(same=same, limit_pct=limit, poses=poses, parent_accepted=decision["accepted"],
                parent_vetoes=decision["detail"]["vetoes"], identity=decision["continuity"]["reason"],
                empty_proposed=row["control"]["proposal"] is not None,
                empty_strict=row["empty_check"]["strict"], empty_policy="unchanged_A",
                wrong_merge=not same and decision["accepted"])


def summary(rows):
    """Every missing proposal consumes its stop and its three LIVE frames."""
    count = Counter()
    observed = []
    for limit, errors_pct, proof in rows:
        count["stops"] += 1
        if errors_pct is None:
            continue
        observed.append(errors_pct)
        count["frames_ok"] += sum(proof["frames"])
        count["strict"] += int(proof["strict"])
        count["axes"] += int(max(errors_pct[:3]) < limit)
        count["volume"] += int(errors_pct[3] < limit)
        count["range"] += int(errors_pct[4] < limit)
        count["five"] += int(max(errors_pct) < limit)
        count["five_and_strict"] += int(max(errors_pct) < limit and proof["strict"])
    res = {k:count[k] for k in ("stops", "frames_ok", "strict", "axes", "volume", "range",
                                 "five", "five_and_strict")}
    return dict(**res, frames=3*count["stops"], available=len(observed),
                median_pct=np.median(observed, axis=0).tolist() if observed else None,
                p90_pct=np.percentile(observed, 90, axis=0).tolist() if observed else None)


def aggregate(groups):
    real = [g for g in groups.values() if g["same"]]
    require(len(groups) == 7 and len(real) == 5 and all(len(g["poses"]) == 3 for g in groups.values()),
            "wrong_denominator")
    all_poses = [p for g in groups.values() for p in g["poses"]]
    cases = [(g["limit_pct"], p) for g in real for p in g["poses"]]
    def entry(limit, pose, key):
        return limit, pose["errors_pct"][key], pose["checks"][key]

    base = [entry(limit, p, "A") for limit, p in cases]
    arms = {}
    for arm in source.ARMS:
        attempt = [entry(limit, p, arm) for limit, p in cases]
        used = [p["use_candidate"][arm] for _, p in cases]
        final = [new if ok else old for new, old, ok in zip(attempt, base, used)]
        same_rows = [old for old, new in zip(base, attempt) if new[1] is not None]
        arms[arm] = dict(attempt=summary(attempt), A_on_available=summary(same_rows),
                         after_fallback=summary(final), used=sum(used), fallback=15-sum(used),
                         before_live=Counter(p["static"][arm] for _, p in cases),
                         veto=Counter(q["reason"] for _, _, q in attempt if q and not q["strict"]))
    # Only A and the shared arm impose one body across all three stops.
    # The other four branches are stop-level diagnostics, even at 3/3.
    joint_groups = {}
    for key in ("A", "shared_joint"):
        compatible = [g for g in real if all(
            p["errors_pct"][key] is not None and max(p["errors_pct"][key]) < g["limit_pct"]
            for p in g["poses"])]
        joint_groups[key] = dict(five=len(compatible), groups=len(real),
                                 five_and_strict=sum(all(p["checks"][key]["strict"] for p in g["poses"])
                                                     for g in compatible))
    return dict(A=summary(base), arms=arms, shared_groups=joint_groups, all_object_stops=len(all_poses),
                optical=sum(p["observed"] for p in all_poses), scaled=sum(p["scaled"] for p in all_poses),
                anchor={k:sum(bool(p.get("support", {}).get(k)) for p in all_poses)
                        for k in ("two_faces", "coherent_scale")},
                reason=Counter(p["cause"] for p in all_poses),
                shared_groups_used=sum(all(p["use_candidate"]["shared_joint"] for p in g["poses"])
                                       for g in real),
                same_groups=len(real), swap_groups=7-len(real), empty_groups=7,
                shared_all_strict_on_swap=sum(all(p["use_candidate"]["shared_joint"] for p in g["poses"])
                                              for g in groups.values() if not g["same"]),
                wrong_merge=sum(g["wrong_merge"] for g in groups.values()),
                empty_proposed=sum(g["empty_proposed"] for g in groups.values()),
                empty_strict=sum(g["empty_strict"] for g in groups.values()),
                unchanged_A_accepted=sum(g["parent_accepted"] for g in real))


def score(tag, seal):
    source.room()
    dest = source.directory(tag)
    path = dest/"scores.json"
    require(not path.exists(), "already_scored")
    a.isolated()
    ledger, frozen, bundle = verified(tag, seal)
    checks = replay(ledger, frozen)
    a.isolated()
    require(a.digest(dest/"sides.json") == seal and source.versions() == bundle["versions"]
            and a.digest(source.OLD/"manifest.json") == source.PARENT, "changed_replay")
    # First access to custodial metadata and the old numerical reference.
    import assess
    ref = source.OLD/"diagnostics.json"
    require(a.digest(ref) == REFERENCE, "wrong_A_score")
    prior = io.read(ref)
    require(prior["input"] == source.PARENT and prior["diagnostic_only"], "wrong_A_input")
    groups = {}
    for suite in a.SUITES:
        labels = assess.schedule(suite)
        for name, item in ledger.items():
            if item[0]["suite"] == suite:
                groups[name] = evaluate(item, frozen[name], bundle["records"][name],
                                        checks[name], labels, prior["results"][name])
    total = aggregate(groups)
    source.room()
    require(a.digest(dest/"sides.json") == seal and source.versions() == bundle["versions"],
            "prediction_changed")
    report = dict(**source.SCOPE, input=seal, reference=REFERENCE, groups=groups, total=total,
                  axes=["L","W","H","V","rig_range"], policy="diagnostic_only_original_authority",
                  peak_mib=a.peak())
    a.write(path, io.text(hd._plain(report)))
    print(io.text(hd._plain(total)))
    print("SCORE", tag, a.digest(path), "peak MiB", a.peak())


if __name__ == "__main__":
    score(*sys.argv[1:])
