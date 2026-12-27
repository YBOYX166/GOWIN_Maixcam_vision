"""Offline scale-separated reconstruction for fully connected stereo visits.

This experiment does not identify physical objects or authorize publication.
The caller must run the unchanged eight-exposure validation after proposing.
"""
from itertools import combinations
import numpy as np

from ... import measure
from ...panels import need
from .. import registration
from ..registration import solve
from . import angular, metre

ARMS = ("projection", "relative", "metric")


def checked_problem(visits, group):
    ids, order, links = group
    need(len(ids) >= 3 and len(links) == len(ids)*(len(ids)-1)//2, "no_direct_cycle")
    need(all(len(visits[i].exposures) == 16 for i in ids), "missing_exposures")
    need({(edge.i, edge.j) for edge in links} == set(combinations(ids, 2)), "missing_direct")
    model = solve.Problem.build(visits, group)
    # Keep the physical H, L, W assignment fixed by the independently
    # matched print. In particular, never sort a short side into a long one.
    rules = []
    for v, rule in zip(model.visits, order, strict=True):
        sides = v.pose.side[rule]
        need(rule[0] == 0 and max(sides[1:]) > 1.08 * min(sides[1:]), "ambiguous_axis")
        rules.append(sides[1] > sides[2])
    need(len(set(rules)) == 1, "changed_print_axis")
    return model


def failed(reason):
    return registration.Trial(dict(reason=str(reason)[:72] or "refused"), (), {})


def recover(problem, ids, charts, shape, log_heights):
    poses = tuple(metre.pose(c, shape, scale)
                  for c, scale in zip(charts, log_heights, strict=True))
    challenge = solve.held(problem, poses)
    trials = []
    for source, pose, conflict in zip(ids, poses, challenge, strict=True):
        try:
            need(conflict[0] <= 1.05 and conflict[1] <= 1.10, "held_photometry")
            output = measure.geometry(pose.side[[1, 2, 0]], pose.points(), pose.cam)
            trials.append(registration.Trial(output, tuple(k for k in ids if k != source), {}))
        except measure.NUMERIC as e:
            trials.append(failed(e))
    return trials


def propose(visits, group):
    ids = group[0]

    def refusal(exc):
        return [failed(exc) for _ in ids]

    try:
        problem = checked_problem(visits, group)
    except measure.NUMERIC as e:
        return {k: refusal(e) for k in ARMS}
    trials = {}
    for use_edges in (False, True):
        methods = ("relative", "metric") if use_edges else ("projection",)
        try:
            charts, shape, covariance = angular.adjust(problem.visits, use_edges)
            local, common = metre.absolute(problem.visits, charts, shape, covariance)
        except measure.NUMERIC as e:
            trials.update({k: refusal(e) for k in methods})
            continue
        for method in methods:
            try:
                h = local if method == "relative" else [common] * len(ids)
                trials[method] = recover(problem, ids, charts, shape, h)
            except measure.NUMERIC as e:
                trials[method] = refusal(e)
    return trials


def diagnose(visits):
    """One group per view, chosen by appearance before any metric solve."""
    direct, assigned = registration._assignment(visits)
    cache, rows = {}, []
    for i in range(len(visits)):
        if i not in assigned or len(assigned[i][0]) < 3:
            rows.append({k: failed("no_direct_cycle") for k in ARMS})
            continue
        ids = assigned[i][0]
        if ids not in cache:
            cache[ids] = propose(visits, assigned[i])
        rows.append({k: cache[ids][k][ids.index(i)] for k in ARMS})
    return rows, [(link.i, link.j) for link in direct]
