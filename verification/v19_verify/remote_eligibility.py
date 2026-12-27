"""Test whether a disjoint distant component rejects a local open preview.

No scene editing. Never declares a metric solution. All original hypotheses
and the entire depth map remain visible to every check. A background patch is
not evidence for any box plane. One solver thread, no concurrent patches.
"""
from contextlib import contextmanager
from time import perf_counter
from unittest.mock import patch

import dev_roll as d
import wall_groups as groups
from geometry_v11 import measure
from geometry_v11.panels import need
from geometry_v11.v19 import acquire, discover_planes as walls, flank, wall_fast


REASONS = ("unstable_wall", "unsupported_secondary")
np = d.np


def certify(partition, args, report):
    """Only if partition failed and *no* feasible whole pair can be censored."""
    hypotheses, uv, rays, depth, ev, cam = args
    need(2 <= len(hypotheses) <= 12 and np.isfinite(depth).all() and
         (depth > 0.).all(), "invalid_competition")
    original = tuple(w for _, w in hypotheses)
    need(not any(groups.combinations_with_chart(original, cam)), "original_pair")
    index = max(range(len(original)), key=lambda i: len(original[i].xyz))
    anchor = original[index]
    need(len(anchor.xyz) >= max(70, .12*len(uv)), "no_large_wall")
    fb = cam["fx"]*cam["baseline_mm"]
    model, exclusions = list(original), []
    for part, eligible in groups.components(uv, hypotheses):
        try:
            found = partition([hypotheses[i] for i in part], *args[1:], verify=wall_fast.confirm)
        except measure.NUMERIC as exc:
            if str(exc) not in REASONS:
                raise
            need(index not in part, "failed_main_component")
            # No member of the failing component may be adjacent to the
            # original anchor in disparity, left or right projection.
            remote = rays[eligible]*(fb/depth[eligible, None])
            groups.apart(anchor.xyz, remote, cam)
            exclusions.append(remote)
        else:
            for i, w in zip(part, found, strict=True):
                model[i] = w
    need(exclusions, "no_disjoint_failure")
    need(not any(groups.combinations_with_chart(model, cam)), "refitted_pair")
    need(max(range(len(model)), key=lambda i: len(model[i].xyz)) == index,
         "changed_dominant")
    for remote in exclusions:
        groups.apart(model[index].xyz, remote, cam)
    # Reject if the re-estimated surface leaves the native assignment
    # bandwidth at any original sample, including along the far edge.
    k = hypotheses[index][0]
    change = rays[k]@(model[index].normal/model[index].distance -
                      anchor.normal/anchor.distance)*fb
    need(np.max(abs(change)) < .22, "moved_dominant")
    report.update(remote_groups=len(exclusions), rechecked_cells=sum(map(len, exclusions)))
    return (len(uv), original), tuple(exclusions)


def verify_bounds(points, exclusions, cam):
    points = np.asarray(points)
    need(points.shape == (8, 3) and exclusions, "missing_model_extent")
    for remote in exclusions:
        groups.apart(points, remote, cam)


def nominate(partition, args, geom, rows, rays, trace, slots, checkpoint, report):
    # Kept separate from acquisition to leave its wall rejection unchanged.
    need(not slots and trace.get("floor_observed") is False and
         trace.get("floor_error") in acquire.NO_FLOOR and
         trace.get("walls_error") in REASONS and "zones" not in trace
         and trace.get("motion", 2.) <= 1., "not_static_wall_failure")
    raw, keys = acquire.verified(geom, rows)
    ev, cam = args[-2:]
    need(measure.camera(geom) == cam and len(ev.items) == 3 and
         all(np.shares_memory(item, raw[i]) for item, i in zip(ev.items, (7, 3, 7))),
         "changed_evidence")
    checkpoint("isolated_wall")
    cache, exclusions = certify(partition, args, report)
    preview = flank.seed(ev, cam, raw, None, rays, cache, checkpoint, timing=trace)
    verify_bounds(preview.lock.engine.start, exclusions, cam)
    need(preview.guard is not None, "missing_guard")
    preview.eye_keys = tuple(keys)
    checkpoint("isolated_bounds")
    slots.append(preview)
    report["nominated"] = True


@contextmanager
def study(report):
    init, partition = acquire.initialize, walls.partition

    def initialize(geom, rows, rays=None, **kw):
        started = perf_counter()
        records = []

        def watch(*args, **options):
            records.append(args)
            return partition(*args, **options)

        with patch.object(walls, "partition", watch):
            result = init(geom, rows, rays, **kw)
        t = kw["trace"]
        if (result[0] is not None or t.get("walls_error") not in REASONS or
                not t.get("walls_error") == result[1] and t.get("floor_error") != result[1]):
            return result
        d.require(len(records) == 1, "not one partition")
        report["veto"] = t["walls_error"]
        try:
            nominate(partition, records[0], geom, rows, rays, t, kw["facet_slot"],
                     kw["checkpoint"], report)
        except measure.NUMERIC as exc:
            report["abstain"] = str(exc)[:64]
        return (result[0], result[1], (perf_counter()-started)*1000.)

    with patch.object(acquire, "initialize", initialize):
        yield
    d.require(init is acquire.initialize and partition is walls.partition, "leaked overrides")
