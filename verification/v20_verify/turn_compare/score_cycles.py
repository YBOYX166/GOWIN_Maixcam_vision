"""Only run once the predictions of all rotations are sealed. No image access."""
from collections import Counter
import json
from pathlib import Path
import sys

from cycles import a, np, need, ARMS, ARCHIVE, dest, inputs, version, fi


def guided_possible(models, graph, camera, rec):
    """Necessary geometry only. No timestamps or same-object claim."""
    from geometry_v11.quality import replicate
    from geometry_v11.v20 import multiview as mv
    calls = Counter()
    for k in rec:
        for u, v in fi.triangles(k, graph):
            if k > u or k > v:
                continue
            poses = []
            corners = [models[i]["corners"] for i in (k, u, v)]
            for vertices in corners:
                p = replicate.Pose.read(vertices, camera)
                axes = [1, 2, 0] if p.side[1] >= p.side[2] else [2, 1, 0]
                ray = p.center - [.5*camera["baseline_mm"], 0., 0.]
                distance = np.linalg.norm(ray)
                toward = abs(p.axes[axes] @ ray / distance)
                poses.append(replicate.Measurement(tuple(p.side[axes]), tuple(toward), distance))
            try:
                for n, pose in enumerate(poses):
                    mv.novelty(poses[:n], pose)
                summary = mv.summarize(poses, corners, camera)
                calls["possible" if summary["show_model"] else "projection"] += 1
            except ValueError as exc:
                calls[str(exc)] += 1
    need(sum(calls.values()) == 14, "missing_combinations")
    return dict(calls)


def read(tag, digest):
    p = dest(tag)
    need(sys.flags.no_user_site and np.__version__ == "1.26.4" and a.ungraded(),
         "grading_environment")
    need(a.sha(p) == p.with_suffix(".sha256").read_text("ascii").strip() == digest, "wrong_seal")
    obj = json.loads(p.read_bytes())
    need(obj["archive"] == ARCHIVE and obj["source"] == version() and obj["scope"] == a.SCOPE
         and obj["arms"] == list(ARMS), "source_changed")
    models, graph, cam, records = inputs()
    cases = obj["group"]
    need(set(cases) == set(records), "missing_observation")
    columns = {}
    for k, rows in cases.items():
        keys = [tuple(r["ids"]) for r in rows]
        need(keys == [(u, v, k) for u, v in fi.triangles(k, graph)], "partial_evaluation")
        for i, r in enumerate(rows):
            for method in ARMS:
                b = r[method]
                need(a.tr.shape(b, cam) == b and
                     b.get("reason") in (None, "raw_review", "projection_or_shape"), "bad_box")
                columns.setdefault(method+str(i), {})[k] = b
    need(sum(map(len, cases.values())) == 42 and a.ungraded() and a.sha(p) == digest, "changed")
    # grade.evaluate always receives the complete 27-exposure manifest. Only
    # score the predeclared orderings below. Never select best by label.
    batch = {k: dict(single=v, **{m: options.get(k, v) for m, options in columns.items()})
             for k, v in models.items()}
    return cases, batch, obj["peak_mib"], guided_possible(models, graph, cam, records)


def run(tag, digest):
    cases, batch, peak, gates = read(tag, digest)
    import grade
    need(Path(grade.__file__).resolve() == a.d.DRIVER/"grade.py", "grader")
    from field_lab_score import LIMITS
    table = grade.evaluate(batch, tuple(next(iter(batch.values()))))
    score = {r["source"]: r for r in table}
    result = {}
    for arm in ("single", *ARMS):
        counters, flags, errors = Counter(), {}, []
        for k, rows in cases.items():
            r = score[k]
            need(r["role"] != "empty", "empty_cycle")
            limit = LIMITS[r["tier"]]
            for i, row in enumerate(rows):
                key = tuple(sorted(row["ids"]))
                why = "accepted" if arm == "single" else row[arm].get("reason", "accepted")
                counters[why] += 1
                old = r["single"]
                new = old if arm == "single" else r[arm+str(i)]
                ok = why == "accepted"
                # Report abstentions as failures, and separately as unchanged
                # original readings to quantify regressions if used as an option.
                chosen = new if ok else old
                edges = bool(chosen["pass_sides"])
                volume = edges and chosen["rel_pct"][3] < limit
                flags.setdefault(key, []).append((ok, ok and edges, ok and volume))
                counters["passed_sides"] += int(ok and edges)
                counters["passed_four"] += int(ok and volume)
                if ok:
                    errors.append(new["rel_pct"][:4])
                for name, hit, before in (
                    ("sides", edges, old["pass_sides"]),
                    ("four", volume, old["pass_sides"] and old["rel_pct"][3] < limit),
                    ("five", chosen.get("pass_all", False), old.get("pass_all", False)),
                ):
                    counters[name+"_with_original"] += int(hit)
                    counters[name+"_gain"] += int(hit and not before)
                    counters[name+"_loss"] += int(before and not hit)
                counters["measured_orders"] += int(r["role"] == "measured")
        need(len(flags) == 14 and all(len(v) == 3 for v in flags.values()), "missing_order")
        for j, metric in enumerate(("numeric", "sides", "four")):
            counters["all_three_"+metric] = sum(all(x[j] for x in f) for f in flags.values())
        if errors:
            counters["median_max_edge_pct"] = round(float(np.median(np.max(
                np.asarray(errors)[:, :3], axis=1))), 4)
            counters["median_volume_pct"] = round(float(np.median(np.asarray(errors)[:, 3])), 4)
        result[arm] = dict(counters)
    print(json.dumps(dict(methods=result, guided=gates, pairs=216, distinct_stops=11, triangles=14,
                          ordered=42, peak=peak, seal=digest, physical_approval=False),
                     sort_keys=True))


if __name__ == "__main__":
    run(*sys.argv[1:])
