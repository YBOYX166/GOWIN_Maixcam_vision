"""Isolate ruler failures instead of assuming every narrow face measures scale.

This is a controlled development comparison. Failure to get a physical ruler
in this view can never be repaired with somebody else's millimetres.
"""
from collections import Counter

import numpy as np
from .... import measure
from ....panels import need
from ... import registration
from ...registration import solve
from .. import angular, metre, failed, checked_problem, ARMS


def coherent(view, chart, shape, counts):
    evidence = []
    for i, count in enumerate(view.packet.samples.counts):
        if count:
            try:
                evidence.append(metre.ruler(chart, shape, i, view.packet.samples))
                counts["face_ruler"] += 1
            except measure.NUMERIC as exc:
                counts["face_refused_"+str(exc)[:56]] += 1
    need(evidence, "no_measurable_plane")
    # The same per-face statistic and parallax test as metre.calibrate.
    cov = np.diag([r.variance for r in evidence])
    mu, mix = metre.combine(np.array([r.value for r in evidence]), cov)
    f = chart.cam["fx"]
    predicted = f * chart.cam["baseline_mm"] / np.exp(mu) / chart.centre[3]
    optical = f * (chart.centre[0]-chart.centre[1]) / chart.centre[3]
    need(abs(predicted-optical) <= 1.1, "optical_parallax_conflict")
    return metre.Scale(mu, mix @ np.stack([r.gradient for r in evidence]), float(mix @ cov @ mix))


def scales(visits, charts, shape, covariance, counts):
    scales, projected, variance, invalid = {}, [], [], {}
    for i, (v, c) in enumerate(zip(visits, charts, strict=True)):
        try:
            value = coherent(v, c, shape, counts)
        except measure.NUMERIC as exc:
            counts["visit_refused_"+str(exc)[:56]] += 1
            invalid[i] = str(exc)[:56]
            continue
        row = np.zeros(len(covariance))
        row[7*i:7*i+7] = value.gradient[:7]
        row[-2:] = value.gradient[-2:]
        projected.append(row)
        variance.append(value.variance)
        scales[i] = value.value
    need(len(scales) >= 2, "not_two_rulers")
    g = np.stack(projected)
    cov = np.diag(variance) + g @ covariance @ g.T
    h = np.array(list(scales.values()))
    need(np.ptp(h) < np.log(1.18), "incompatible_metric")
    shared, _ = metre.combine(h, cov)
    return scales, shared, invalid


def recover(problem, ids, charts, shape, scale, invalid):
    # A visit without a ruler remains a frozen original as a photometric
    # witness only. It never receives a transferred proposal.
    poses = tuple(v.pose if i in invalid else metre.pose(charts[i], shape, scale[i])
                  for i, v in enumerate(problem.visits))
    challenge = solve.held(problem, poses)
    trials = []
    for i, (source, pose, conflict) in enumerate(zip(ids, poses, challenge, strict=True)):
        if i in invalid:
            trials.append(failed(invalid[i]))
            continue
        try:
            need(conflict[0] <= 1.05 and conflict[1] <= 1.10, "held_photometry")
            model = measure.geometry(pose.side[[1, 2, 0]], pose.points(), pose.cam)
            trials.append(registration.Trial(model, tuple(k for k in ids if k != source), {}))
        except measure.NUMERIC as exc:
            trials.append(failed(exc))
    return trials


def propose(visits, group, counts):
    ids = group[0]
    try:
        problem = checked_problem(visits, group)
    except measure.NUMERIC as exc:
        return {k: [failed(exc)]*len(ids) for k in ARMS}
    output = {}
    for lines in (False, True):
        modes = ("relative", "metric") if lines else ("projection",)
        try:
            charts, shape, cov = angular.adjust(problem.visits, lines)
            local, metric, no = scales(problem.visits, charts, shape, cov, counts[int(lines)])
        except measure.NUMERIC as exc:
            output.update({k: [failed(exc)]*len(ids) for k in modes})
            continue
        for mode in modes:
            scale = local if mode == "relative" else dict.fromkeys(local, metric)
            try:
                output[mode] = recover(problem, ids, charts, shape, scale, no)
            except measure.NUMERIC as exc:
                output[mode] = [failed(exc)]*len(ids)
    return output


def diagnose(visits):
    direct, assigned = registration._assignment(visits)
    cache, rows = {}, []
    counts = (Counter(), Counter())
    for i in range(len(visits)):
        if i not in assigned or len(assigned[i][0]) < 3:
            rows.append({k: failed("no_direct_cycle") for k in ARMS})
            continue
        ids = assigned[i][0]
        if ids not in cache:
            cache[ids] = propose(visits, assigned[i], counts)
        rows.append({k: cache[ids][k][ids.index(i)] for k in ARMS})
    return rows, [(link.i, link.j) for link in direct], [dict(d) for d in counts]
