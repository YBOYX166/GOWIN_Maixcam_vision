"""Score a previously sealed development-set prediction locally. No blind input."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import re

import inspect_osv8 as intake
from inspect_osv8 import need, reader, grid, dump

# Same four strict thresholds as verification/v11_verify/field_terminal_score.py.
LIMITS = {500: 1., 1000: 1.5, 2000: 2., 3000: 3.}


def values(row):
    v = [*row["dims_mm"], row["volume_cm3"]]
    need(len(v) == 4 and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in v)
         and v[0] >= v[1] and math.isclose(math.prod(v[:3])*.001, v[3], rel_tol=1e-5),
         "inconsistent_volume")
    return v


def errors(estimate, target, limit):
    dev = [100*abs(x-y)/y for x, y in zip(estimate, target, strict=True)]
    return dict(error_pct=dev, sides=max(dev[:3]) < limit, with_volume=max(dev[:4]) < limit,
                all_five=len(dev) == 5 and max(dev) < limit)


def compare(result, plan):
    limit = LIMITS[plan["tier_mm"]]
    target = [*plan["dims_mm"], math.prod(plan["dims_mm"])*.001, plan["range_mm"]]
    rows, previous = [], []
    need(len(result["poses"]) == 3, "three_stops")
    for view in result["poses"]:
        if not view["ok"]:
            rows.append(dict(reason=view["reason"], sides=False, with_volume=False, all_five=False))
            continue
        r = view["range_mm"]
        need(result["reference_ok"] is True and type(r) in (float, int)
             and math.isfinite(r) and r > 0, "wrong_reference_or_range")
        rows.append(errors([*values(view), r], target, limit))
        previous.append(r)
    proposed = result["candidate_common"]
    shared = None
    if proposed is not None:
        need(len(previous) == 3 and proposed["repeat_only"] is True, "incomplete_views")
        # There is no common optical centre estimate. Retain the three original
        # ranges and score the worst of the three against the same ground mark.
        worst = max(previous, key=lambda r: abs(r-target[-1]))
        shared = errors([*values(proposed), worst], target, limit)
    return dict(units="absolute_percent", order=["L", "W", "H", "volume", "rig_range"],
                common_range="worst_of_three_original_ranges", limit_pct=limit,
                returned=len(previous), total=3, independent=rows, common=shared,
                independent_passes={k:sum(bool(x[k]) for x in rows)
                                    for k in ("sides", "with_volume", "all_five")},
                all_stops_pass=all(x["all_five"] for x in rows),
                joint_pass=bool(shared and shared["all_five"]), diagnostic_only=True)


def verified(shot, seal):
    need(type(seal) is str and re.fullmatch("[0-9a-f]{64}", seal), "invalid_seal")
    path = intake.destination(shot.pixels_sha256)
    need(path.stat().st_size < 200000, "oversize")
    body = reader.payload(path)
    need(sha256(body).hexdigest() == seal, "prediction_changed")
    row = json.loads(body)
    need(dump(row) == body and all(row[k] == v for k, v in intake.SCOPE.items())
         and row["pixels_sha256"] == shot.pixels_sha256
         and row["receipt_sha256"] == shot.receipt_sha256, "wrong_input")
    intake.check_sources(row["sources"])
    ctx = grid.bind()
    need(row["binding_sha256"] == ctx.seal and len(row["traces"]) == 4, "model_mismatch")
    for i, summary in enumerate(row["traces"]):
        need(summary["binding_sha256"] == ctx.seal and summary["frames"] == 8
             and summary["hardware_depth"] is summary["transport_verified"] is False
             and summary["depth_source"] == "E98_STOCK_VERILATOR", "depth_mismatch")
        stream, _ = grid._pack(shot.raw[i], ctx.grid, ctx.maps)
        need(sha256(stream).hexdigest() == summary["input_sha256"], "changed_order")
        del stream, _
    result = row["geometry"]
    need(result["common"] is None and all(result[k] is False for k in (
        "accuracy_verified", "metric_authorized", "accepted", "identity_verified",
        "hardware_depth", "station_verified", "transport_verified")), "misleading_evidence")
    return result


def score(name, seal):
    shot = reader.load(name)
    recovered = verified(shot, seal)
    # Read dimensions for scoring only after the model, all observations and
    # the anonymous numerical prediction have been bound to the same input.
    plan = json.loads(reader.payload(reader.key(name)/"plan.json"))
    shot.verify(name)
    summary = compare(recovered, plan)
    return dict(development=True, simulated_depth=True, accuracy_verified=False,
                metric_authorized=False, accepted=False, input_sha256=seal, scores=summary)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("seal", help="SEALED digest from inspect_osv8.py --predict")
    print(dump(score(**vars(parser.parse_args()))).decode("ascii"))
