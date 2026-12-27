"""Consistency diagnostic of already acquired E97 developer inputs.

Corners define *where* to look. No measured length, ruler value, expected
orientation or filename is visible to this prediction process. All depth is
observed Q6, fitted to a plane in a small, interior region of each face.
No pixel values, masks, camera serial numbers or crops are exported.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "triad"))
from triangulate import info, ungraded, PREVIOUS, d, sha, samples
from geometry_v11 import measure, panels
from geometry_v11.joint import lines
from udp_contest_v9 import reliable
from dev_roll import np, cv2


def summary(a):
    return np.percentile(a, [5, 50, 95]).tolist()


def metric(uv, disp, cam):
    xyz = panels.rays(np.asarray(uv).reshape(-1, 2), cam) * (
        cam["fx"] * cam["baseline_mm"] / (disp - cam["d_cx"])
    )
    return xyz[0] - np.array([0.5 * cam["baseline_mm"], 0.0, 0.0])


def fit_plane(q, valid, mask, center):
    """Fit affine native disparity on a physical plane, in pixel units."""
    y, x = np.nonzero(valid & mask)
    panels.need(len(x) >= 48, "too_few_pixels")
    a = np.column_stack([x - center[0], y - center[1], np.ones(len(x))])
    # Require measurement support in both directions, including each half.
    extent = np.ptp(a[:, :2], 0)
    panels.need(
        np.min(extent) > 5
        and (np.min(a, axis=0)[:2] < -2).all()
        and (np.max(a, axis=0)[:2] > 2).all(),
        "insufficient_baseline",
    )
    disparity = q[y, x].astype(float) / 64.0
    b = np.array([0.0, 0.0, np.median(disparity)])
    for _ in range(7):
        e = abs(a @ b - disparity)
        width = max(1.5 * np.median(e), 0.125)
        weights = 1.0 / (1.0 + (e / width) ** 2)
        b = np.linalg.solve((a.T * weights) @ a, (a.T * weights) @ disparity)

    residual = float(np.median(abs(a @ b - disparity)))
    panels.need(b[2] > 1.0 and residual < 0.3, "not_planar")
    return b, residual, len(x)


def test_face(points, axe, high, frames, cam):
    bit = lines.BITS[axe]
    a, b = lines.BITS[lines.BITS != bit]
    verts = points[int(high) * bit + np.array([0, a, a + b, b])]
    center = verts.mean(0)
    uv = panels.project(center, cam)
    win = panels.project(center + 0.54 * (verts - center), cam)
    mask = np.zeros(frames[0].shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(win).astype("i"), 1)
    erode = cv2.erode(mask, np.ones((5, 5), "u1")).astype(bool)
    estimates = []
    for f in frames:
        q = f["disp_q"]
        try:
            x, err, n = fit_plane(q, reliable(q, f["conf"]), erode, uv)
        except measure.NUMERIC:
            continue
        # The displacement-to-distance change for 1/4 pixel is a stress
        # calculation, not an uncertainty bound or a second estimated depth.
        norms = [np.linalg.norm(metric(uv, x[2] + delta, cam)) for delta in (0.0, 0.25)]
        estimates.append([*norms, err, n, x[2]])
    panels.need(len(estimates) >= 6, "intermittent_support")
    values = np.asarray(estimates)
    return dict(
        axis=int(axe),
        pixels=int(values[:, 3].min()),
        samples=len(values),
        distance=summary(values[:, 0]),
        inward=summary(values[:, 1]),
        median_residual_max=float(values[:, 2].max()),
        native_disp=summary(values[:, 4]),
    )


def audit(frames, cam, model):
    if "dims" not in model:
        return dict(reason=model["reason"])
    points = np.array(model["corners"])
    sides = []
    for high, n in np.argwhere(lines.facing(points, cam)):
        try:
            sides.append(test_face(points, n, high, frames, cam))
        except measure.NUMERIC:
            pass
    return dict(planes=sides)


def measure_all():
    version = sha(Path(__file__))
    models, _, cam = info.previous(*PREVIOUS)
    d.require(ungraded() and "range_grade" not in sys.modules, "labels_in_memory")
    results = {}
    for key, frames, actual in samples():
        d.require(key in models and key not in results and actual == cam, "not_dev")
        results[key] = audit(frames, cam, models[key])
    d.require(
        ungraded() and set(results) == set(models) and version == sha(Path(__file__)),
        "inputs_changed",
    )
    print("burst/plane", len(results), sum(len(row.get("planes", [])) for row in results.values()))
    d.save(
        "v20_range_audit",
        dict(
            baseline=PREVIOUS,
            measures=results,
            version=version,
            source=info.version(),
            scope="e97_dev",
            frames=216,
            blind=False,
            board=False,
            publishable=False,
        ),
    )


if __name__ == "__main__":
    measure_all()
