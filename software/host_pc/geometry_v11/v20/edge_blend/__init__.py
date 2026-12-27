"""Independent proposal and refinement. Use both projection vetoes."""

from .. import edgephoto as ep, extent
from ..extent import need, hd, turnset, t, continuity, measure, fp


class Bound:
    def __init__(self, grid):
        need(isinstance(grid, ep.Map), "map_required")
        self.grid = grid

    def acquire(self, s, c):
        return ep.refine(s, c, extent.acquire(s, c), grid=self.grid)

    def estimate(self, shots, cam, *, confirmed, same_support):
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
            out["seeds"] = [self.acquire(v, c) for v in shots]
            models = [v["model"] for v in out["seeds"]]
            need(all(models), "missing_view")
            views = t.joint(shots, c, models, tr)
            ok = all(s["legacy_ok"] for s in out["seeds"]) and all(
                z["legacy_ok"] for z in tr["windows"]
            )
            out.update(accepted=True, views=views, reason="ok", legacy_ok=ok)
        except measure.NUMERIC as err:
            out["reason"] = str(err)[:96] or "no_geometry"
        out["continuity"] = continuity.inspect(
            out, c, eyes=fp.average([v[4:8] for v in shots]) if out["accepted"] else None
        )
        return out
