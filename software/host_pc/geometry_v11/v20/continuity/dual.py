"""Challenge common aspect ratios with held image lines, eye by eye."""
import numpy as np

from .borders import Pose, Unobservable, need, system


def _assemble(poses, cam, observations, fixed):
    """Common L/H and W/H. Orientations are always independent."""
    count = len(poses)
    width = (3+3*count if fixed else 6*count)+2
    rows, residual, change = [], [], []
    for i, (pose, obs) in enumerate(zip(poses, observations, strict=True)):
        r, J, eps = system(pose, cam, obs)
        jac = J/eps[:, None]
        A = np.zeros((len(r), width))
        if fixed:
            A[:, :3] = jac[:, :3]
            A[:, 3+3*i:6+3*i] = jac[:, 3:6]
        else:
            A[:, 6*i:6*i+6] = jac[:, :6]
        A[:, -2:] = jac[:, 6:8]
        D = np.zeros((len(r), 2*count))
        D[:, 2*i:2*i+2] = A[:, -2:]
        residual.append(r/eps)
        rows.append(A)
        change.append(D)
    return np.concatenate(residual), np.vstack(rows), np.vstack(change)


def _bounded(e, A, D, budget):
    """Lower-bound the worst normal error even after any linear update.

    Lawson reweighting only searches for a witness. Every trial must be
    orthogonal to the nuisance columns before it can count. The bound
    remains valid if we stop far short of the minimax optimum.
    """
    e = e/budget
    A, D = A/budget[:, None], D/budget[:, None]
    weight = np.ones(len(e))
    best = (0., 0, 0)
    for _ in range(22):
        w = np.sqrt(weight)
        step = np.linalg.lstsq(A*w[:, None], -e*w, rcond=1.e-8)[0]
        error = e+A@step
        u = weight*error
        size = abs(u).sum()
        if size < 1.e-12:
            break
        u /= size
        if np.max(abs(u@A)) < 1.e-6:
            direction = u@D
            k = int(np.argmax(abs(direction)))
            if abs(u@e) > best[0] and abs(direction[k]) > 1.e-6:
                best = float(abs(u@e)), k, int(np.sign(direction[k]*(u@e)))
        weight *= np.maximum(abs(error), 1.e-4)
        weight = np.maximum(weight/weight.max(), 1.e-5)
    return best


def _test(views, cam, eye, fixed):
    poses, pieces, tolerance = [], [], []
    initial = np.exp(np.mean([v.value[[4, 5]] for v in views], axis=0))
    center = np.median([v.pose.center for v in views], axis=0)
    height = np.median([v.pose.lengths[2] for v in views])
    for v in views:
        pose = v.pose
        # Each eye alone cannot measure absolute scale. With free locations,
        # choose a separate gauge in each pose. Fix one common gauge otherwise.
        obs = tuple(a[v.observations[0] == eye] for a in v.observations)
        ri, _, eps = system(pose, cam, obs)
        tolerance.append(1.+abs(ri)/eps)
        pieces.append(obs)
        origin, h = (center, height) if fixed else (pose.center, pose.lengths[2])
        poses.append(Pose(origin, pose.axes, h*np.r_[initial, 1.]))
    for _ in range(12):
        e, A, D = _assemble(poses, cam, pieces, fixed)
        step, _, rank, _ = np.linalg.lstsq(A, -e, rcond=1.e-8)
        need(rank == A.shape[1], "weak_ratio_geometry")
        if np.max(abs(step)) < 1.e-6:
            break
        need(max(abs(step[-2:])) < .25, "ratio_basin_lost")
        def local(i):
            if fixed:
                return np.r_[step[:3], step[3+3*i:6+3*i]]
            return step[6*i:6*i+6]
        poses = [p.modify(np.r_[local(i), step[-2:], 0.]) for i, p in enumerate(poses)]
    else:
        raise Unobservable("ratio_iteration")
    # D offers one visit a different shape. A removes all pose changes
    # and common dimensions. Any local common fit would have to absorb
    # the remaining discrepancy inside the measured line uncertainties.
    residual = D-A@np.linalg.lstsq(A, D, rcond=1.e-8)[0]
    budget = np.concatenate(tolerance)
    denom = abs(residual.T)@budget
    need(np.min(denom) > 1.e-5, "insensitive_ratio")
    return (residual.T@e/denom).reshape(-1, 2), _bounded(e, A, D, budget)


def challenge(views, cam, *, fixed=False):
    """Return only aggregate witnesses. Neither physical identity nor poses."""
    (a, x), (b, y) = (_test(views, cam, eye, fixed) for eye in (0, 1))
    simultaneous = np.where(a*b > 0., np.minimum(abs(a), abs(b)), 0.)
    result = {key: float(v) for key, v in zip(("L/H", "W/H"), simultaneous.max(0), strict=True)}
    # Both witnesses must implicate the same view, axis and sign.
    result["bounded"] = min(x[0], y[0]) if x[1:] == y[1:] else 0.
    return result
