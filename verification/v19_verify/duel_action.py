"""Use the same dispatch function as the studio's measure button."""
from types import SimpleNamespace
from geometry_v11.studio.high_exposure import estimate


def solve(frames, cam, maps, initial, baseline):
    context = SimpleNamespace(auto=SimpleNamespace(refinement="refine", temporal_guard=True))
    box,log = estimate(context, frames, cam, ())
    assert log["solver"] == "v19_refine"
    if box is None:
        return dict(reason=log["combined"]), {"stage":log["floor"]}
    assert log["visibility"] == "checked" and log["adjusted"] == box["adjusted"]
    return box, {"stage":log.get("solution"),"ms":log["elapsed_ms"]}
