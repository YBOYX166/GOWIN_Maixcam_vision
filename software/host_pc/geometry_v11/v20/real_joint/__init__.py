"""Experimental E97 contrast for three or more complete, directly linked visits.

Inputs are in-memory, anonymous VGA observations. No angle, nominal size,
tier, object ID or distance is supplied. Print is not a physical identity.
Outputs require a second pass through the original eight-exposure validator.
"""
from collections import Counter

import numpy as np

from ... import measure
from ...panels import need
from .. import registration, metric_views
from ..registration import solve
from ..metric_views import angular, consensus
from .bundle import Model


ARMS = ("contact", "registered", "complementary")
failed = metric_views.failed


def observations(problem, ids, fit, method):
    """Recheck scale and held photometry. Never refit to the challenges."""
    diagnostics = Counter()
    valid = {}
    failures = {}
    for i, (v, p) in enumerate(zip(problem.visits, fit.poses, strict=True)):
        try:
            need((p.side[1] > p.side[2]) == (v.pose.side[1] > v.pose.side[2]), "axis_flip")
            valid[i] = consensus.coherent(v, angular.Chart.build(p), angular.normalized(p),
                                           diagnostics).value
        except measure.NUMERIC as exc:
            failures[i] = failed(exc)
    need(len(valid) >= 2, "not_two_rulers")
    need(np.ptp(list(valid.values())) < np.log(1.18), "incompatible_metric")
    # A view which cannot supply a ruler cannot be a corrected observation.
    check = tuple(p if i in valid else problem.visits[i].pose for i, p in enumerate(fit.poses))
    ratios = solve.held(problem, check)
    out = []
    for i, (k, p) in enumerate(zip(ids, check, strict=True)):
        if i not in valid:
            out.append(failures[i])
            continue
        try:
            if method == "complementary":
                old = problem.visits[i].pose.side
                need(np.linalg.norm(np.log(p.side / old)) > 1.e-10, "no_new_direction")
            need(ratios[i, 0] <= 1.05 and ratios[i, 1] <= 1.10, "held_photometry")
            proposal = measure.geometry(p.side[[1, 2, 0]], p.points(), p.cam)
            support = tuple(j for j in ids if j != k)
            out.append(registration.Trial(proposal, support,
                                          dict(photometric_ratios=ratios[i].tolist(),
                                               rulers=len(valid), shared=method != "complementary")))
        except measure.NUMERIC as exc:
            out.append(failed(exc))
    return out


def propose(visits, group):
    ids = group[0]

    def refused(reason):
        return [failed(reason) for _ in ids]

    try:
        problem = metric_views.checked_problem(visits, group)
        problem.active("joint")
        model = Model.build(problem)
        contact = model.solve(*model.start(), texture=False)
    except measure.NUMERIC as exc:
        return {k: refused(exc) for k in ARMS}

    def check(method, fit):
        try:
            return observations(problem, ids, fit, method)
        except measure.NUMERIC as exc:
            return refused(exc)

    out = dict(contact=check("contact", contact))
    try:
        registered = model.solve(contact.state, contact.spans, texture=True)
    except measure.NUMERIC as exc:
        out.update(registered=refused(exc), complementary=refused(exc))
        return out
    out["registered"] = check("registered", registered)
    try:
        separate = model.complementary(registered)
        out["complementary"] = check("complementary", separate)
    except measure.NUMERIC as exc:
        out["complementary"] = refused(exc)
    return out


def diagnose(visits):
    """Select each clique by print before fitting. Reject unobserved arms."""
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
