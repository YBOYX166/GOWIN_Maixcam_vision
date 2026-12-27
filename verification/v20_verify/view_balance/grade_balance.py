"""Grade sealed E97 dev geometry in a separate interpreter. Aggregates only."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import sys

from predict_balance import (ARMS, PREVIOUS, canonical, checkpoint, d, folder, info, require,
                             room, sha, tr, ungraded, vb, version, write)

np = d.np


def verify(run, seal):
    room()
    base = folder(run)
    source = base/"predictions.json"
    mark = source.with_suffix(".sha256")
    require(sys.flags.no_user_site and np.__version__ == "1.26.4" and ungraded(), "private_grader")
    require(source.resolve() == source and mark.resolve() == mark
            and sha(source) == seal == mark.read_text("ascii").strip(), "bad_prediction")
    pred = json.loads(source.read_bytes())
    versions = version()
    token = sha256(canonical([versions, PREVIOUS, ARMS])).hexdigest()
    require(pred["scope"] == "e97_dev" and pred["checked"] == 216 and pred["arms"] == list(ARMS)
            and pred["prior"] == list(PREVIOUS) and pred["versions"] == versions
            and pred["checkpoint_id"] == token and all(pred[k] is False for k in
                 ("operator_confirmed", "board", "blind", "publishable")), "scope")
    models, graph, camera = info.previous(*PREVIOUS)
    rows = pred["rows"]
    require({k: r["refine"] for k, r in rows.items()} == models, "reference_roll")
    for key, row in rows.items():
        cycles = vb.triad.triangles(key, graph)
        require(checkpoint(base, key, token) == row and len(cycles) == row["cycles"], "tamper")
        for method in ARMS[1:]:
            shape = row[method]
            require(tr.shape(shape, camera) == shape, "invalid_candidate")
            if row["choice"][method] != "used":
                require(shape == models[key] and method not in row["shift_px"], "fallback")
                continue
            require(cycles and "dims" in shape and row["shift_px"][method] <= 4., "unverified")
            if method != "closed":
                members = {k for pair in cycles for k in pair}
                require(len(members) * (len(members)-1) == 2 * len(cycles), "incomplete_clique")
    require(sha(source) == seal and ungraded(), "drift")
    return rows


def score(run, seal):
    predictions = verify(run, seal)
    import grade
    require(Path(grade.__file__).resolve() == d.DRIVER/"grade.py", "unexpected_grader")
    all_rows = grade.evaluate(predictions, ARMS)
    from field_lab_score import LIMITS
    boxes = [s for s in all_rows if s["role"] != "empty"]
    measured = [s for s in boxes if s["role"] == "measured"]
    require((len(all_rows), len(boxes), len(measured)) == (27, 21, 10), "incomplete_set")

    def flags(m):
        sides = [bool(s[m]["pass_sides"]) for s in boxes]
        jointly = [ok and abs(1 - np.prod(np.asarray(s[m]["estimate"][:3]) /
                                                   s[m]["truth"][:3])) * 100 < LIMITS[s["tier"]]
                   for ok, s in zip(sides, boxes, strict=True)]
        return dict(sides=sides, tight=[s[m]["tight"] for s in boxes], four=jointly,
                    five=[s[m]["pass_all"] for s in measured])

    def change(a, b):
        return [int(np.sum(np.logical_not(a) & b)), int(np.sum(np.logical_not(b) & a))]

    aggregate = {}
    for m in ARMS:
        stats = flags(m)
        err = np.array([s[m]["rel_pct"][:4] for s in boxes if "estimate" in s[m]])
        data = dict(models=len(err), empty=sum(bool(s[m]["false"]) for s in all_rows
                    if s["role"] == "empty"), passes={k: int(sum(v)) for k, v in stats.items()},
                    changed=sum(r["choice"].get(m) == "used" for r in predictions.values()),
                    errors_pct=np.percentile(err, [50, 90], axis=0).round(4),
                    worst_pct=np.percentile(err[:, :3].max(axis=1), [50, 90]).round(4))
        for ref in ("refine", "closed"):
            data["gain_loss_"+ref] = {k: change(flags(ref)[k], s) for k, s in stats.items()}
        aggregate[m] = data
        print(m, "used", data["changed"], "models/false", len(err), data["empty"],
              "passes", list(data["passes"].values()), "p50 LWHV", data["errors_pct"][0],
              "worst p50/p90", data["worst_pct"], "vs single", data["gain_loss_refine"])
    require(sha(folder(run)/"predictions.json") == seal, "seal_changed")
    write(folder(run)/"summary.json", dict(input_sha256=seal, methods=aggregate, peak_mib=room(),
          denominators=dict(boxes=21, measured=10, empty=6), scope="e97_dev", blind=False,
          publishable=False, independent_objects=False))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("run")
    p.add_argument("seal")
    score(**vars(p.parse_args()))
