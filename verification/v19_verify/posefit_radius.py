"""Post-seal necessary conditions for a legal move inside the original 4 px gate.

The relaxed hull has 12 free scalar coordinates. It does not require a
rectangular model, volume compliance, shading or matching. Only a verified
positive dual margin can exclude a result. No pose or dimensions are exported.
"""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import warnings

import dev_roll as d
from scipy.optimize import OptimizeWarning, linprog
from shape_bound import previous

np = d.np
UNIT = np.eye(3)
W = np.array([[1., *[float(bool(i & b))-.5 for b in (1, 2, 4)]] for i in range(8)])
# Finite tangent directions relax circles and balls outwards.
ANGLE = np.arange(16)*np.pi/8.
DIR = np.column_stack([np.cos(ANGLE), np.sin(ANGLE)])
LATTICE = np.array([s for s in product((-1., 0., 1.), repeat=3) if any(s)])


def calibration(item):
    points = np.asarray(item["corners"])
    x, y, z = points.T
    left, right = [np.asarray(item[k]) for k in ("left", "right")]
    fx, cx = np.polyfit(x/z, left[:, 0], 1)
    fy, cy = np.polyfit(y/z, left[:, 1], 1)
    fb, gap = np.polyfit(1./z, left[:, 0]-right[:, 0], 1)
    d.require(min(fx, fy, fb) > 0., "unknown optical sign")
    for i, original in enumerate((left, right)):
        rec = np.column_stack([cx-i*gap+(fx*x-i*fb)/z, cy+fy*y/z])
        d.require(np.max(abs(original-rec)) < 1.e-6, "optical reconstruction mismatch")
    origin = UNIT[0]*(.5*fb/fx)
    center = points.mean(0)-origin
    d.require(abs(np.linalg.norm(center)-item["rig_range_mm"]) < 1.e-6, "midpoint mismatch")
    return points, np.stack([left, right]), np.array([fx, fy]), np.array([[cx, cy], [cx-gap, cy]]), origin


def superset(item, normal, dims, radius, upright):
    points, uv, f, principal, eye = calibration(item)
    ref = np.vstack([points.mean(0), points[[1, 2, 4]]-points[0]])
    d.require(np.max(abs(W@ref-points)) < 1.e-5, "corner order")
    u = np.vstack([LATTICE, ref[0]-eye, ref[1:], normal])
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    u = np.vstack([u, -u])
    upper = dims[1]
    # The sphere and span lengths are bounded above. The lower bounds
    # on arbitrary lengths are nonconvex and are deliberately omitted.
    matrices, bounds = [], []
    for k, diameter in enumerate(upper):
        a = np.zeros((len(u), 12))
        a[:, 3*k:3*k+3] = u
        matrices.append(a)
        bounds.append(diameter+(u@eye if k == 0 else np.zeros(len(u))))
    if upright:
        tilt = np.deg2rad(3.)
        g = np.zeros((5, 12))
        g[0, 3:6] = -normal
        g[1:3, 6:9] = [normal, -normal]
        g[3:5, 9:12] = [normal, -normal]
        matrices.append(g)
        # ||up - n|| <= tilt hence dot(up,n) >= 1 - tilt^2/2.
        bounds.append(np.r_[-dims[0, 1]*(1.-.5*tilt**2), np.repeat(upper[2:]*tilt, 2)])
    for i in range(2):
        # For every corner, project into each tangent half-space around
        # the original calibrated centre. Z is constrained positive.
        slopes = (principal[i]-uv[i])@DIR.T-radius
        a = np.empty((8, len(DIR), 3))
        a[:, :, :2] = DIR*f
        a[:, :, 2] = slopes
        matrices.append((a[:, :, None]*W[:, None, :, None]).reshape(-1, 12))
        bounds.append((a@(2.*i*eye)).ravel())
    matrices.append(-(W[:, :, None]*UNIT[2]).reshape(-1, 12))
    bounds.append(np.zeros(8))
    A = np.vstack(matrices)
    b = np.concatenate(bounds)
    norm = np.linalg.norm(A, axis=1)
    limit = np.repeat(upper, 3)
    limit[:3] += abs(eye)
    return A/norm[:, None], b/norm, limit


def bound(A, b, limit):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options.*", OptimizeWarning)
        problem = linprog(np.r_[np.zeros(12), 1.], A_ub=np.c_[A, -np.ones(len(b))], b_ub=b,
                          bounds=(None, None), method="highs-ds",
                          options=dict(threads=1, parallel=False))
    d.require(problem.success, "no feasibility certificate")
    multiplier = np.maximum(0., -problem.ineqlin.marginals)
    # For A*x<=b and all y>=0 we must have y'b >= -|A'y|'*limit.
    # Subtract the residual rather than trusting the solver's status.
    return float(-multiplier@b-abs(A.T@multiplier)@limit)


def main(prediction, score):
    p, s = previous(prediction, score)
    records = []
    for row in s["rows"]:
        if row["role"] != "measured":
            continue
        previous_row = p["rows"][row["source"]]
        initial = previous_row["auto"]
        normal = np.asarray(previous_row["trace"]["floor"]["normal"], float)
        d.require(abs(np.linalg.norm(normal)-1.) < 1.e-7, "invalid ground normal")
        info = row["refine"]
        target = np.asarray(info["truth"])
        tolerance = .01*info["limit_pct"]
        # Both assignments L/U and L/V must fail.
        record = {}
        for upright, name in ((False, "free"), (True, "gravity")):
            margins = []
            for order in ([4, 2, 0, 1], [4, 2, 1, 0]):
                dims = np.array([1.-tolerance, 1.+tolerance])[:, None]*target[order]
                margins.append(bound(*superset(initial, normal, dims, 4.+1.e-6, upright)))
            record[name] = min(margins) > 1.e-5
            d.require(not info["pass_all"] or not record[name], "excluded successful control")
        d.require(not record["free"] or record["gravity"], "inconsistent relaxations")
        records.append(record)
    summary = {k:sum(x[k] for x in records) for k in ("free", "gravity")}
    print("measured", len(records), "proven excluded", summary)
    d.save("posefit_radius", dict(type="post_seal_radius_bound", prediction=s["source"],
           score=sha256(d.path(score).read_bytes()).hexdigest(), n=len(records), excluded=summary,
           grader=sha256(Path(__file__).read_bytes()).hexdigest(), development_only=True,
           hardware=False, blind=False, deployable=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("prediction")
    cli.add_argument("score")
    main(**vars(cli.parse_args()))
