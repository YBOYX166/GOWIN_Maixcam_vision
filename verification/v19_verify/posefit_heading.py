"""Refine the post-seal 4 px impossibility test with all heading sectors."""
import argparse
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import dev_roll as d
import posefit_radius as relax
from shape_bound import previous

np = d.np
TILT = 2.*np.arcsin(.5*np.deg2rad(3.))
RADIUS = 4.+1.e-6


def center_lower(item, dims):
    """Bound the possible midpoint direction from opposite image diagonals."""
    pts, uv, f, principal, eye = relax.calibration(item)
    origin = pts.mean(0)
    desired = origin-eye
    q = uv[0]
    delta = q[:4]-q[7:3:-1]
    normals = np.column_stack([delta[:, 1], -delta[:, 0]])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    # Any projected centre is a convex combination of each pair of
    # projected endpoints, so its perpendicular error is <= RADIUS.
    widths = []
    for i, j in combinations(range(4), 2):
        a = normals[[i, j]]
        if abs(np.linalg.det(a)) > 1.e-3:
            widths.append(np.sum(abs(np.linalg.inv(a)), 1)*RADIUS)
    d.require(widths, "degenerate reference diagonals")
    box = np.min(widths, axis=0)/f
    norm_max = np.sqrt(1.+np.sum((abs(origin[:2]/origin[2])+box)**2))
    zmin = (dims[0, 0]-np.linalg.norm(eye))/norm_max
    d.require(zmin > 0., "unbounded centre")
    # x/z is measured relative to the left camera. A change of z moves the
    # midpoint correction by at most half a baseline times max inverse Z.
    box[0] += abs(eye[0])*max(1./origin[2], 1./zmin)
    # Both ray vectors have final coordinate 1. Normalization contracts
    # their distance on this domain.
    direction = desired/np.linalg.norm(desired)
    lower = dims[0, 0]*(1.-.5*(box@box))
    row = np.zeros(12)
    row[:3] = -direction
    return row, -lower-direction@eye


def exclude(item, up, dims):
    A, b, limit = relax.superset(item, up, dims, RADIUS, True)
    row, bound = center_lower(item, dims)
    A = np.vstack([A, row])
    b = np.r_[b, bound]
    x = np.asarray(item["corners"])[2]-item["corners"][0]
    x = x-(x@up)*up
    x /= np.linalg.norm(x)
    y = np.cross(up, x)
    evaluations = 0

    def sector(theta, half, sign, descend):
        nonlocal evaluations
        a = np.cos(theta)*x+np.sin(theta)*y
        c = sign*np.cross(up, a)
        # A minimal rotation aligning the real up to the measured up moves
        # each of the two horizontal directions by at most TILT. Therefore
        # these tangent cuts hold throughout the full closed angular sector.
        lo = dims[0, 2:]*np.cos(TILT+half)
        tangent = dims[1, 2:]*np.sin(TILT+half)
        g = np.zeros((6, 12))
        g[:3, 6:9] = [-a, c, -c]
        g[3:, 9:12] = [-c, a, -a]
        rhs = np.r_[-lo[0], np.repeat(tangent[0], 2), -lo[1], np.repeat(tangent[1], 2)]
        evaluations += 1
        margin = relax.bound(np.vstack([A, g]), np.r_[b, rhs], limit)
        if margin > 1.e-5:
            return True
        if not descend:
            return False
        for j in (-3., -1., 1., 3.):
            if not sector(theta+half*j*.25, half*.25, sign, descend-1):
                return False
        return True

    for handed in (1., -1.):
        for angle in np.arange(8)*np.pi/4.:
            if not sector(angle, np.pi/8., handed, 2):
                return False, evaluations
    return True, evaluations


def main(prediction, score):
    p, s = previous(prediction, score)
    stats = {}
    for row in s["rows"]:
        if row["role"] != "measured":
            continue
        seed = p["rows"][row["source"]]
        item = seed["auto"]
        normal = np.asarray(seed["trace"]["floor"]["normal"], float)
        d.require(abs(np.linalg.norm(normal)-1.) < 1.e-8, "invalid up")
        normal /= np.linalg.norm(normal)
        reference = row["refine"]
        target = np.asarray(reference["truth"])
        eps = .01*reference["limit_pct"]
        count = stats.setdefault(str(row["tier"]), dict(n=0, impossible=0, facets_checked=0))
        count["n"] += 1
        for order in ([4, 2, 0, 1], [4, 2, 1, 0]):
            lohi = np.array([1.-eps, 1.+eps])[:, None]*target[order]
            impossible, trials = exclude(item, normal, lohi)
            count["facets_checked"] += trials
            if not impossible:
                break
        else:
            d.require(not reference["pass_all"], "excluded a valid control")
            count["impossible"] += 1
    print("certified exclusions by range", stats)
    files = [Path(__file__), Path(relax.__file__)]
    d.save("posefit_heading", dict(type="heading_sector_upper", prediction=s["source"],
           score=sha256(d.path(score).read_bytes()).hexdigest(), summary=stats,
           graders={p.name:sha256(p.read_bytes()).hexdigest() for p in files},
           development_only=True, hardware=False, blind=False, deployable=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("prediction")
    cli.add_argument("score")
    main(**vars(cli.parse_args()))
