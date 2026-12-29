"""E97 offline ablation restricted to the original partial-view acceptances.

The existing reciprocal match, source retirement and unique direction decide
eligibility once. No name, metric label, retired source or score enters fit.
"""
import numpy as np

from ... import measure
from ...joint import lines
from ...panels import need
from ...quality import solid_evidence, visibility
from .. import hd_probe, partial, partial_fit as fit, partial_match as match
from .estimate import METHODS, solve


def _challenge(frames, ev, images, views, selected, edge, method):
    cam = views[0].chart.cam
    points, stats = solve(views, method)
    changed, _ = solve(views, method, perturb=1.04)
    sensitivity = float(max(abs(lines.basis(points[0])[1] / lines.basis(changed[0])[1] - 1.)))
    need(sensitivity <= .002, "initial_depth_dependence")
    checks = [fit.check(v, p) for v, p in zip(views, points, strict=True)]
    answer = checks[0][0]
    hd_probe.geometry(answer, cam)
    visibility.check(frames, cam, answer)
    solid_evidence.outside(answer, cam, ev.observed)
    rim = partial._held_rim(ev.eyes, points[0], cam)
    need(rim["edge"] == edge, "changed_rear_edge")
    uv = lines.projection(points[0][[1, 3, 2, 0]], cam)
    fields = [match._field(image, quad, np.zeros(2, int))[match.INNER]
              for image, quad in zip(images, uv, strict=True)]
    quality = min(match.ncc(field, template[match.INNER]) for _, _, mark, _ in selected
                  for field, template in zip(fields, mark.fields, strict=True))
    need(quality > .55, "unconfirmed_final_print")
    return (dict(answer, method="partial_" + method, publishable=False),
            dict(reason="ok", fit=stats, rim=rim, sensitivity=sensitivity,
                 views=[v for _, v in checks], texture=float(quality), publishable=False))


def reconstruct(frames, camera, gallery):
    """Return the original control and all fixed alternatives, never a selected winner."""
    need(len(frames) == 8 and all(f.shape == (480, 640) for f in frames), "only_vga")
    original, detail = partial.reconstruct(frames, camera, gallery)
    need(detail["publishable"] is detail["identity_confirmed"] is False, "unconfirmed_only")
    if original is None:
        return None, detail, {m: (None, dict(reason="control_refusal", publishable=False))
                              for m in METHODS}
    keys, ev, chart = partial._observe(frames, camera)
    images = match.eyes(frames)
    choices = partial._matches(gallery, keys, chart, ev, images, {})
    selected = [c for c in choices if c[0] in detail["support"]]
    need([c[0] for c in selected] == detail["support"] and len(selected) >= 2, "changed_sources")
    directions = [k for k, status in detail["directions"].items() if status == "ok"]
    need(len(directions) == 1, "ambiguous_wall_direction")
    seed = dict(partial._directions(choices[0][1].points, chart.cam))[directions[0]]
    query = fit.observe(chart, ev, seed, query=True)
    views = [query, *(item[3] for item in selected)]
    trials = {}
    for method in METHODS:
        try:
            trials[method] = _challenge(frames, ev, images, views, selected,
                                        detail["held_rim"]["edge"], method)
        except measure.NUMERIC as exc:
            trials[method] = (None, dict(reason=str(exc)[:80] or "numerical", publishable=False))
    return original, detail, trials
