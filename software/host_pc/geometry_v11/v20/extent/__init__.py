"""Use repeated, reliable foreground columns as *inner* silhouette limits.

An internal seam can be a better photo match than the outside edge. A seam
cannot erase a strip of coherent above-floor foreground that extends past the
11 x 11 support radius. The foreground never supplies a metric endpoint.
"""

import numpy as np
from ...panels import need
from ... import measure
from .. import upright as u, translation as t
from ..upright import hd, Scene, hd_evidence, verify, turnset, continuity, fp


class Occupancy(u.Upright):
    radius = 5.0

    def limits(self):
        x, y, q = self.data
        band = (y >= self.t + 0.14 * self.height) & (y <= self.t + 0.83 * self.height)
        pitch = self.s.step
        edge = []
        for bound, side in ((self.l, 1), (self.h, -1)):
            # Walk in from the foreground tail. Isolated points and floor
            # streaks have insufficient vertical support. Require a neighbour.
            centers = bound + side * pitch * np.arange(5)
            robust = []
            for z in centers:
                here = band & (abs(x - z) <= pitch * 0.5)
                cover = np.unique(
                    np.minimum(3, np.floor((y[here] - self.t) * 4 / self.height).astype(int))
                )
                robust.append(here.sum() >= 3 and len(cover) >= 3)
            coherent = np.flatnonzero(np.array(robust[:-1]) & np.array(robust[1:]))
            edge.append(
                centers[coherent[0]] + side * self.radius
                if coherent.size
                else bound + side * self.margin
            )
        return np.asarray(edge)

    def ends(self):
        x, _, e, a, r, _ = self.slab()
        z = np.arange(12, len(x) - 12)
        rho = np.maximum(r, -0.2)
        signal = np.mean([rho[z + 4 * j] - rho[z - 4 * j] for j in (1, 2, 3)], axis=0)
        texture = np.minimum(0.25, e[z] / 98) + np.minimum(0.16, a[z] / 130)
        self.bounds = self.limits()
        decisions = []
        self.removed = []
        for d, start, limit in zip((1, -1), (self.l, self.h), self.bounds, strict=True):
            rank = (texture + d * signal) * np.exp(
                -0.5 * ((x[z] - start) / (0.56 * self.margin)) ** 2
            )
            prior = np.where(abs(x[z] - start) < self.margin, rank, -2.0)
            valid = np.where((x[z] - limit) * d <= 0, prior, -2.0)
            best = valid.argmax()
            need(valid[best] > 0.18, "no_supported_transition")
            decisions.append(x[z][best])
            self.removed.append(float(d * (x[z][prior.argmax()] - x[z][best])))
        return np.asarray(decisions)


def acquire(visit, cam):
    try:
        need(len(visit) == 11, "need_8_plus_3")
        hd_evidence.validate(visit[:8])
        p = Occupancy(Scene(visit[:8], cam))
        m = dict(hd.geometry(dict(corners=p.start().points()), cam), method="walls")
        check = verify(m, cam, visit)
        return dict(
            model=m,
            window=check,
            wall_px=p.rib_mad,
            reason="ok",
            excluded_seam_px=p.removed,
            limits=p.bounds.tolist(),
        )
    except measure.NUMERIC as err:
        return dict(model=None, reason=str(err)[:96] or "no_geometry")


def estimate(shots, cam, *, confirmed, same_support):
    need(confirmed is True and same_support is True, "witness_required")
    c = hd.camera(cam, require_hd=True)
    turnset.bind(shots, [{} for _ in shots], c)
    tr = {}
    out = dict(
        accepted=False,
        diagnostic_only=True,
        identity_verified=False,
        accuracy_verified=False,
        repeat_only=True,
        legacy_ok=False,
        detail=tr,
        shared_center=False,
        metric_authorized=False,
    )
    try:
        out["seeds"] = [acquire(v, c) for v in shots]
        models = [v["model"] for v in out["seeds"]]
        need(all(models), "missing_view")
        views = t.joint(shots, c, models, tr)
        ok = all(s["window"]["legacy_ok"] for s in out["seeds"]) and all(
            z["legacy_ok"] for z in tr["windows"]
        )
        out.update(accepted=True, views=views, reason="ok", legacy_ok=ok)
    except measure.NUMERIC as err:
        out["reason"] = str(err)[:96] or "no_geometry"
    out["continuity"] = continuity.inspect(
        out, c, eyes=fp.average([v[4:8] for v in shots]) if out["accepted"] else None
    )
    return out
