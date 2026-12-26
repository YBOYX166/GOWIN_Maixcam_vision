"""Post-seal necessary condition for the floor-tape radius at any bearing.

The only old geometry used is the auto projections of the four base vertices
and measured support normal. No dimension, heading, depth, or contact fit.
No measurement or label leaves this independent development audit.
"""
import argparse
from hashlib import sha256
from itertools import product
import math
from pathlib import Path
import re

import dev_roll as d
from refcheck_select import SOURCE, SCORES, identity
from shape_bound import previous

np = d.np
RADIUS = 4.+1.e-6


def strips(uv, radius=RADIUS):
    """The true projected center must lie in both diagonal strips."""
    corners = np.asarray(uv, float)
    endpoints = corners[[0, 2]]
    delta = corners[[6, 4]]-endpoints
    length = np.linalg.norm(delta, axis=1)
    d.require(np.min(length) > 1.e-6, "coincident diagonal endpoints")
    normals = delta[:, [1, 0]]*[1., -1.]/length[:, None]
    d.require(abs(np.linalg.det(normals)) > 1.e-6, "diagonals indistinguishable")
    rhs = np.sum(normals*endpoints, axis=1)
    signs = np.array(list(product((-1., 1.), repeat=2)))
    return np.linalg.solve(normals, (rhs + radius*signs).T).T


def rays(seed, cam, radius=RADIUS):
    """Average normalized rectified rays at common Z to obtain the rig ray."""
    eyes = []
    for i, key in enumerate(("left", "right")):
        xy = strips(seed[key], radius)
        principal = [cam["cx"]-i*cam["d_cx"], cam["cy"]]
        eyes.append((xy-principal)/[cam["fx"], cam["fy"]])
    xy = .5*(eyes[0][:,None,:]+eyes[1][None,:,:]).reshape(-1,2)
    return np.column_stack([xy, np.ones(len(xy))])


def slope_bounds(points, normal):
    """Outer interval for horizontal radius divided by height."""
    n = np.asarray(normal, float)
    d.require(abs(np.linalg.norm(n)-1.) < 1.e-8, "normal not unit")
    down = -(points@n)
    if down.min() <= 0.:
        return None
    horizontal = points+down[:, None]*n
    direction = horizontal.mean(0)
    if np.linalg.norm(direction) < 1.e-8:
        return None
    direction /= np.linalg.norm(direction)
    lower = np.min((horizontal@direction)/down)
    upper = np.max(np.linalg.norm(horizontal, axis=1)/down)
    return np.array([max(lower, 0.), upper])


def gap(a, b):
    return float(max(0., a[0]-b[1], b[0]-a[1]))


def audit(points, normal, h, r, b):
    bounds = slope_bounds(points, normal)
    if bounds is None:
        return None
    elevation = np.rad2deg(np.arctan2(1., bounds[::-1]))
    nominal = math.degrees(math.atan2(h, r))
    # A declared sensitivity variation, not a bound on the actual ruler.
    wide = np.rad2deg(np.arctan2([h-5., h+5.], [r+.5*b, r-.5*b]))
    return dict(radial_mm=bounds*h, min_r_offset_mm=gap(bounds*h,[r,r]),
                ray_elevation_deg=elevation, label_elevation_deg=nominal,
                min_tilt_deg=gap(elevation, [nominal, nominal]),
                relaxed_elevation_deg=wide, relaxed_min_tilt_deg=gap(elevation, wide))


def main(score, measure):
    for name, kind in ((score, "score"), (measure, "measure")):
        d.require(re.fullmatch(r"refcheck_"+kind+r"_\d{8}_\d{6}_\d{6}\.json", name), "unknown input")
    report, evidence = d.read(score), d.read(measure)
    d.require(report["type"] == "post_seal_reference_audit" and
              report["measurement"] == identity(measure) and report["development_only"]
              and report["prediction"] == evidence["prediction"] == identity(SOURCE)
              and report["scores"] == identity(SCORES), "unverified inputs")
    p, s = previous(SOURCE, SCORES)
    cohort = [row for row in s["rows"] if row["role"] == "measured"]
    cam = evidence["camera"]
    rows = []
    for row, item in zip(cohort, report["results"], strict=True):
        seed = p["rows"][row["source"]]["auto"]
        ground = evidence["rows"][row["source"]]
        d.require(row["tier"] == item["tier"] and row["refine"]["signed_pct"] ==
                  item["original_signed_pct"], "score order")
        points = rays(seed, cam)
        args = item["ruler_h_mm"], item["ruler_r_mm"], cam["baseline_mm"]
        old = audit(points, ground["original"]["normal"], *args)
        independent = audit(points, ground["normal"], *args)
        rows.append(dict(original=old, re_fit=independent))
        if row["tier"] == 500:
            for variant in (old, independent):
                print(item["entry_H_mm"],item["pose_note"],
                      "radius, tilt gap and relaxed gap",
                      np.round([*variant["radial_mm"],variant["min_tilt_deg"],
                                variant["relaxed_min_tilt_deg"]], 3))
    d.require(len(rows) == 10, "incomplete cohort")
    d.save("refcheck_cone", dict(type="post_seal_ground_cone", source=sha256(
           Path(__file__).read_bytes()).hexdigest(), score=identity(score), radius=RADIUS,
           rows=rows, development_only=True, hardware=False, blind=False,
           deployable=False, new_labels=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("score")
    cli.add_argument("measure")
    main(**vars(cli.parse_args()))
