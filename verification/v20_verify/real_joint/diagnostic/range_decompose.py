"""Aggregate-only range-reference audit on already sealed E97 predictions.

Do not pass these values into a prediction path. No frame access, parameter
estimation, per-row output or modified success counts. The interval tests
are necessary consistency checks and cannot identify the cause of a failure.
"""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import sys


def optical_compatibility(samples):
    """All rows must pass at once. Never compute or return a correction.

    Freeze the rig-centred angular ray and modelled centre Z per row.
    With equivalent centre d=fB/Z, the range multiplier can be a*d/(d+b).
    a is one positive shared scale and b one shared horizontal offset.
    Each row has one strictly open admissible multiplier band (l,h).
    For d+b>0 the condition is l*(1+b/d) < a < h*(1+b/d).
    Eliminate a by testing all lower/upper pairs for overlap. This is
    one-dimensional half-line intersection, not least-squares fitting.
    """
    # Exact rational arithmetic on the supplied doubles. A shared boundary
    # at b=-d is never feasible, even if a division rounds one ULP inward.
    samples = [tuple(Fraction(float(x)) for x in triple) for triple in samples]
    if not samples or not all(0 < l < h and d > 0. for l, h, d in samples):
        raise ValueError("positive_open_bounds_needed")
    scale = max(l for l, _, _ in samples) < min(h for _, h, _ in samples)
    offset = (max(d*(1/h-1) for _, h, d in samples)
              < min(d*(1/l-1) for l, _, d in samples))
    lo = -min(d for _, _, d in samples)
    hi = math.inf
    possible = True
    for l, _, d in samples:
        for _, h, e in samples:
            # (l/d - h/e) b < h-l.
            coeff = l/d - h/e
            if coeff > 0.:
                hi = min(hi, (h-l)/coeff)
            elif coeff < 0.:
                lo = max(lo, (h-l)/coeff)
            elif h <= l:
                possible = False
    return dict(scale_only=scale, horizontal_shift_only=offset,
                both=possible and lo < hi)


def origin_range(xyz, baseline):
    """Euclidean reference from anywhere along the segment between eyes."""
    x, y, z = xyz
    if z <= 0. or baseline <= 0.:
        raise ValueError("unphysical_range")

    def radius(at):
        return math.hypot(x - at, y, z)
    mid = radius(.5*baseline)
    return dict(mid=mid, left=radius(0.), right=radius(baseline),
                nearest=radius(min(baseline, max(0., x))),
                farthest=max(radius(0.), radius(baseline)))


def tests():
    same = [(0.99, 1.01, 8.), (0.99, 1.01, 24.)]
    assert all(optical_compatibility(same).values())
    # Identical d cannot require two disjoint multipliers.
    conflict = [(.85, .9, 10.), (1.1, 1.15, 10.)]
    assert not any(optical_compatibility(conflict).values())
    touching = [(0.8, 1., 8.), (1., 1.2, 8.)]
    assert not any(optical_compatibility(touching).values())
    near = [(0.8, 1., 8.), (math.nextafter(1., 0.), 1.2, 8.)]
    assert all(optical_compatibility(near).values())
    paired = [(1.1*d/(d+.4)-.001, 1.1*d/(d+.4)+.001, d) for d in (5., 10., 20.)]
    assert optical_compatibility(paired) == dict(
        scale_only=False, horizontal_shift_only=False, both=True)
    span = origin_range([10., 3., 4.], 20.)
    assert span["mid"] == span["nearest"] == 5. and span["farthest"] == span["left"]


def summarize(scored, rows, arm, cam):
    cases = Counter()
    radii = []
    max_change = 0.
    for row in scored:
        if row["role"] != "measured":
            continue
        cases["measured"] += 1
        entry = row[arm]
        if "estimate" not in entry:
            cases["no_model"] += 1
            continue
        pose = rows[row["source"]][arm]
        label = float(entry["truth"][-1])
        opening = entry["limit_pct"] * .01
        band = opening * label
        tier = row["tier"]
        baseline = cam["baseline_mm"]
        bounds = origin_range(pose["xyz"], baseline)
        distance = bounds["mid"]
        z = float(pose["xyz"][2])
        limits = (label - band, label + band)
        if abs(distance-entry["estimate"][-1]) > 1.e-6 or abs(distance-pose["rig_range_mm"]) > 1.e-6:
            raise ValueError("not_midpoint_reference")
        ok = abs(distance-label) < band
        if ok != (entry["rel_pct"][-1] < entry["limit_pct"]):
            raise ValueError("membership_precision")
        cases["not_equal_nominal"] += int(abs(label-tier) > .0005)
        cases["nominal_outside_label_band"] += int(abs(label-tier) >= band)
        cases["nominal_would_change_membership"] += int((abs(distance-tier) < tier*opening) != ok)
        cases["mid_fail"] += int(not ok)
        for name, test in (("left", bounds["left"]), ("right", bounds["right"]), ("Z", z)):
            cases[name+"_would_change_membership"] += int((abs(test-label) < band) != ok)
        max_change = max(max_change, abs(bounds["left"]-distance), abs(bounds["right"]-distance))
        # Even allowing a different horizontal datum in each observation.
        cases["incompatible_intereye_segment"] += int(
            bounds["nearest"] >= limits[1] or bounds["farthest"] <= limits[0])
        # A more permissive, orientation-free bound on a datum error of B/2.
        cases["incompatible_half_baseline_ball"] += int(abs(distance-label) >= band + baseline*.5)
        d = cam["fx"]*baseline/z
        radii.append((limits[0]/distance, limits[1]/distance, d))
    if not len(radii) == cases["measured"] == 10:
        raise ValueError("incomplete_measurements")
    return dict(counts=dict(cases), max_endpoint_delta_mm=max_change,
                common_optics_consistent=optical_compatibility(radii))


def run(name, prediction, summary):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from field_check import d, req, room, directory, verify, sha, write, ARMS, info, PREVIOUS
    req(sys.flags.no_user_site and room() < 160., "isolated_score_memory_limit")
    rows = verify(name, prediction)
    dest = directory(name)
    prior = dest / "summary.json"
    stamp = prior.with_suffix(".sha256")
    req(prior.resolve() == prior and stamp.resolve() == stamp and
        sha(prior) == summary == stamp.read_text("ascii").strip(), "unexpected_score")
    saved = json.loads(prior.read_bytes())
    req(saved["prediction_sha256"] == prediction and saved["development_only"] and
        not saved["blind"] and not saved["publishable"], "wrong_scope")
    _, _, cam = info.previous(*PREVIOUS)
    req(room() < 160., "score_memory_limit")
    import grade
    req(Path(grade.__file__).resolve() == d.DRIVER / "grade.py", "wrong_grader")
    records = grade.evaluate(rows, ARMS)
    results = {arm: summarize(records, rows, arm, cam) for arm in ("refine", "closed")}
    peak = room()
    req(peak < 160., "score_memory_limit")
    print(json.dumps(results, default=d.plain))
    write(dest / "reference.json", dict(aggregate=results, prediction=prediction, summary=summary,
          source=sha(Path(__file__)), peak_mib=peak, blind=False, diagnostic_only=True))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("prediction")
    parser.add_argument("summary")
    tests()
    run(**vars(parser.parse_args()))
