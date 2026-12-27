"""Necessary conditions for a shared mechanical origin, on frozen estimates only.

This module does not solve for an origin, change a label or modify an estimate.
All bounds are open. Failure is conclusive for the given coordinates and bands.
Passing only means that these necessary conditions do not rule the case out.
"""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
import json
import math
from pathlib import Path
import sys


def norm2(p):
    return sum(x*x for x in p)


def bound(samples):
    """Each row contains (x,y,z), lower and upper bounds on Euclidean distance.

    For an arbitrary translation t and a positive scale k the distance is
    ||k*x + t||. Each pair constrains k by triangle inequalities. For each
    quintet, affine dependence removes t from the squared-distance equation.
    Intersect the resulting intervals for k^2; never select a best k.
    """
    if not 1 <= len(samples) <= 10:
        raise ValueError("small_complete_roster_required")
    points, bands = [], []
    for point, lower, upper in samples:
        if len(point) != 3 or not 0 < lower < upper:
            raise ValueError("invalid_observation")
        points.append(tuple(map(Q, point)))
        bands.append((Q(lower), Q(upper)))
    weights = [norm2(p) for p in points]

    @lru_cache(None)
    def determinant(indices):
        if not indices:
            return Q(1)
        # First columns of the augmented rows [1,x,y,z], last column first.
        column = len(indices) - 1
        return sum((-1)**(j+column) * ((1,)+points[i])[column] *
                   determinant(indices[:j]+indices[j+1:]) for j, i in enumerate(indices))

    intervals = []
    for ids in combinations(range(len(points)), 2):
        i, j = ids
        gap2 = norm2([x-y for x, y in zip(points[i], points[j])])
        lo, hi = bands[i]
        low, high = bands[j]
        diff = max(lo-high, low-hi)
        if not gap2:
            if diff >= 0:
                intervals.append((ids, 0, 0))
        else:
            intervals.append((ids, max(0, diff)**2/gap2, (hi+high)**2/gap2))
    for ids in combinations(range(len(points)), 5):
        coeff = [(-1)**i * determinant(ids[:i]+ids[i+1:]) for i in range(5)]
        if not any(coeff):
            continue  # No certificate for a rank-deficient quintet.
        z = sum(c*weights[i] for c, i in zip(coeff, ids))
        lo = sum(c*bands[i][c < 0]**2 for c, i in zip(coeff, ids))
        hi = sum(c*bands[i][c > 0]**2 for c, i in zip(coeff, ids))
        if z == 0:
            if not lo < 0 < hi:
                intervals.append((ids, 0, 0))
        else:
            intervals.append((ids, *sorted((lo/z, hi/z))))
    constraints = [(sum(1 << i for i in ids), lo, hi) for ids, lo, hi in intervals]

    def possible(mask, scale):
        low, high = 0, math.inf
        for subset, lo, hi in constraints:
            if subset & mask == subset:
                if not scale and not lo < 1 < hi:
                    return False
                low, high = max(low, lo), min(high, hi)
                if low >= high:
                    return False
        return True

    def ceiling(scale):
        # Upper bound only. Do not identify which observations to keep.
        best = 0
        for mask in range((1 << len(points))-1, 0, -1):
            if mask.bit_count() > best and possible(mask, scale):
                best = mask.bit_count()
        return best

    return dict(total=len(points),
                pairs_ruling_out_translation=sum(len(ids) == 2 and not lo < 1 < hi
                                                 for ids, lo, hi in intervals),
                at_most_origin=ceiling(False), at_most_origin_and_scale=ceiling(True))


def report():
    # This is intentionally tied to one pre-registered E97 development receipt.
    run = "contact01"
    prediction = "49012e1e7523076a0f8fb23088ab370826d5b5282b572d0c911e717b5926b978"
    summary = "84cf7f49a558d05f9d3bba9a5c211420cf41984c680e21504a057e6c55e2e2ea"
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from field_check import d, req, room, directory, verify, sha, info, PREVIOUS
    req(sys.flags.no_user_site and room() < 160., "isolated_score_memory_limit")
    rows = verify(run, prediction)
    prior = directory(run) / "summary.json"
    stamp = prior.with_suffix(".sha256")
    req(prior.resolve() == prior and stamp.resolve() == stamp and
        sha(prior) == summary == stamp.read_text("ascii").strip(), "unexpected_score")
    saved = json.loads(prior.read_bytes())
    req(saved["prediction_sha256"] == prediction and saved["development_only"] and
        not saved["blind"] and not saved["publishable"], "wrong_scope")
    _, _, cam = info.previous(*PREVIOUS)
    import grade
    req(Path(grade.__file__).resolve() == d.DRIVER / "grade.py", "wrong_grader")
    methods = ("refine", "closed")
    records = [r for r in grade.evaluate(rows, methods) if r["role"] == "measured"]
    req(len(records) == 10, "roster_changed")
    result = {}
    for method in methods:
        samples = []
        for r in records:
            entry = r[method]
            x, y, z = map(float, rows[r["source"]][method]["xyz"])
            v = (x-cam["baseline_mm"]*.5, y, z)
            req(abs(math.hypot(*v)-entry["estimate"][-1]) < 1.e-6, "not_midpoint")
            target = Q(float(entry["truth"][-1]))
            eps = Q(str(entry["limit_pct"]))/100
            samples.append((v, target*(1-eps), target*(1+eps)))
        result[method] = {str(pad): bound([(p, a-pad, b+pad) for p, a, b in samples])
                          for pad in (0, 5)}
    peak = room()
    req(peak < 160, "score_memory_limit")
    print(json.dumps(dict(necessary_only=True, aggregate=result, peak_mib=round(peak, 1))))


if __name__ == "__main__":
    report()
