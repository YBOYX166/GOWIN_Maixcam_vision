"""Additional optical estimator for a thin, bright or dark, projected lid.

The two visible transitions are fitted at their geometrically predicted
separation. All ground-plane box parameters are then solved without
copying dimensions from earlier poses. Only local rotational maxima compete.
"""

from __future__ import annotations

import numpy as np

from ... import measure
from ...joint import current, lines
from ...panels import need
from ...quality import repeat_projection
from .. import association, hd_evidence, hd_probe, roof
from ..resection import ends
from . import initial, rank, reference, certify, unrestricted, band


def angular_peaks(c, eyes, center, dims):
    trials = initial(c, center, dims)
    y = rank(c, eyes, trials)
    # With a broad accurate peak, simply excluding the previous bin
    # can nominate both its flanks as spurious alternatives.
    peaks = (y > np.roll(y, 1)) & (y >= np.roll(y, -1))
    selected = []
    for j in np.argsort(-y, kind="stable"):
        if y[j] < 0.70 * y.max() or y[j] <= 0.0:
            break
        if not peaks[j] or any(min(abs(j - v), len(y) - abs(j - v)) < 6 for v in selected):
            continue
        selected.append(j)
        # A peak is a search hint. Only independently verified fits can
        # contradict one another. Never discard all fits for a fourth hint.
        yield trials[j], float(y[j])


def coupled(c, e, p):
    """Independent upper-band observation plus walls, rank checked."""
    v = roof.vertices(c, p)
    old = lines.extract(e.eyes, v, c.cam, radius=2.5)
    # No redundant upper lines: conventional strong separated lid
    # features take the original path.
    need(not np.any((old.edges[:, 0] & 1) & (old.edges[:, 1] & 1)), "already_separate")
    need(len(np.unique(old.edges, axis=0)) >= 5, "missing_edges")
    skin = current.Patches(c, v, *e.observed, "facets")
    x, count = band.measure_lid(c, e, p)
    outer = band.extract(e.eyes, roof.vertices(c, x), c.cam)

    def residual(z):
        verts = roof.vertices(c, z)
        uv = lines.projection(verts, c.cam)
        return np.r_[
            old.distance(uv).ravel(), outer.distance(uv).ravel(), skin.predict(verts) - skin.reference
        ]

    qweight = np.zeros(len(skin.reference))
    for k, ids in zip(skin.supported, skin.by_face, strict=True):
        if k != 0:
            qweight[ids] = min(0.20, 16.0 / len(ids)) / 0.10**2
    f = np.tile(1.0 / old.spread**2, 2)
    # One correlated line is at most twelve independent pixel constraints.
    g = np.full(2 * len(outer.edges), min(1.0, 12.0 / len(outer.edges)) / 0.85**2)
    weights = np.r_[f, g, qweight]
    huber = np.r_[np.full(len(f) + len(g), 0.75), np.full(len(qweight), 0.20)]
    dx = np.diag([0.02] * 4 + [0.00001, 0.02])
    for _ in range(4):
        err = residual(x)
        root = np.sqrt(weights / np.hypot(1.0, err / huber))
        m = root[:, None] * np.stack(
            [(residual(x + d) - residual(x - d)) / (2 * d[i]) for i, d in enumerate(dx)], axis=1
        )
        norms = np.linalg.norm(m, axis=0)
        need((norms > 1.0e-8).all(), "unobserved_axis")
        step, _, dim, s = np.linalg.lstsq(m / norms, -err * root, rcond=None)
        need(dim == 6 and s[-1] / s[0] > 1.0e-5, "unobserved_shape")
        x += step / norms
    # Refit the band at the updated width and confirm both temporal halves.
    v = roof.vertices(c, x)
    for witness in e.items[1:]:
        optical = band.extract((witness["left"], witness["right"]), v, c.cam)
        drift = optical.distance(lines.projection(v, c.cam))
        need(np.max(np.median(abs(drift), axis=1)) <= 0.75, "unstable_band")
    return x, count


def fit(c, e, frames, p, family, detail):
    for radius in (6.0, 3.0):
        p = roof.solve_plane(c, e, p, radius, family)
    try:
        x = unrestricted(c, e, p, family)
    except measure.NUMERIC as exc:
        if family != "facets" or str(exc) not in ("missing_parameter", "weak_jacobian"):
            raise
        x, count = coupled(c, e, p)
        detail["band_support"] = count
    model = certify(c, e, frames, x, family)
    try:
        end = {}
        changed = ends.switch(c.cam, e, frames, model, end)
    except measure.NUMERIC:
        return model
    for i in (0, -1):
        mask = roof.reliable(frames[i]["disp_q"], frames[i]["conf"])
        check = hd_probe.check_q6(frames[i]["disp_q"], mask, c.cam, changed)
        need(check["ok"], "unsupported_extension")
    detail[family + "_extension_px"] = float(end["shift_px"])
    return changed


def recover(frames, cam, previous, *, confirmed, fixed, trace=None):
    need(confirmed is True and fixed is True, "confirm_one_fixed_pivot")
    cam = hd_probe.camera(cam, require_hd=True)
    center, dims = reference(previous, cam)
    hd_evidence.validate(frames)
    e = hd_evidence.evidence(frames, {})
    c, _ = hd_evidence.floor(e, cam)
    views = []
    d = {} if trace is None else trace
    for p, energy in angular_peaks(c, e.eyes, center, dims):
        values = {"strength": energy, "yaw_deg": float(np.rad2deg(p[4]))}
        d.setdefault("search", []).append(values)
        for family in ("top", "facets"):
            try:
                candidate = fit(c, e, frames, p.copy(), family, values)
                check = association.association([*previous, candidate], cam, fixed=True)
                views.append((candidate, check["loss"]))
                values[family] = "ok"
            except measure.NUMERIC as exc:
                values[family] = str(exc)[:90]
    need(views, "no_supported_turn")
    selected = min(views, key=lambda pair: pair[1])[0]
    for alternate, _ in views:
        for eye in ("left", "right"):
            deviation = np.asarray(selected[eye]) - np.asarray(alternate[eye])
            need(
                np.linalg.norm(deviation, axis=1).max() <= repeat_projection.MAX_MOVE_PX,
                "ambiguous_recovery",
            )
    return selected
