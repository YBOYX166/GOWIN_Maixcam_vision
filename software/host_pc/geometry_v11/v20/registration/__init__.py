"""Experimental optical registration for distinct, upright stereo visits.

Registration returns diagnostic candidates only. No matched artwork can
establish physical identity. Keep any registration observations in memory.
"""
from time import perf_counter
from dataclasses import dataclass

from ... import measure
from ...panels import need
from . import faces, scale, solve
from .visit import observe

ARMS = ("scale", *solve.ARMS)


@dataclass(frozen=True, repr=False)
class Trial(faces.Local):
    proposal: dict
    support: tuple
    status: dict


def _failure(reason):
    item = str(reason)[:80] or "refused"
    return Trial(dict(reason=item), (), dict(reason=item))


def _assignment(items):
    # A target with several possible cliques sees one assignment before
    # solving. No choice by physical extents, outcome, sequence, or labels.
    links = faces.links(items)
    pool = list(faces.groups(links))
    assigned = {}
    for i in range(len(items)):
        def strength(group):
            ids, _, edges = group
            evidence = [max(m.quality*m.tiles for m in link.patches) for link in edges]
            return len(ids), min(evidence), sum(evidence)
        options = sorted([g for g in pool if i in g[0]], key=strength, reverse=True)
        if options and (len(options)==1 or strength(options[0]) != strength(options[1])):
            assigned[i] = options[0]
    return links, assigned


def diagnose(items, *, checkpoint=lambda: None):
    """Experimental development comparison. Never authorizes release."""
    need(len(items) >= 2 and len({id(k) for k in items if k is not None}) ==
         sum(k is not None for k in items), "nonindependent_visits")
    t = perf_counter()
    matches, chosen = _assignment(items)
    init = round(1000.*(perf_counter()-t), 2)
    results = []
    solved = {}
    dt = {k: [] for k in ARMS}
    for i, view in enumerate(items):
        if view is None:
            results.append({k:_failure("no_independent_fit") for k in ARMS})
            continue
        checkpoint()
        row = {}
        results.append(row)
        start = perf_counter()
        try:
            out, trace = scale.run(view)
            row["scale"] = Trial(out, (), trace)
        except measure.NUMERIC as reason:
            row["scale"] = _failure(reason)
        dt["scale"].append(1000.*(perf_counter()-start))
        if i not in chosen:
            row.update({k:_failure("no_print_clique") for k in solve.ARMS})
            continue
        group = chosen[i]
        ids, _, links = group
        if ids not in solved:
            data = {}
            solved[ids] = data
            t = perf_counter()
            try:
                problem = solve.Problem.build(items, group)
            except measure.NUMERIC as reason:
                data.update({k:[_failure(reason)]*len(ids) for k in solve.ARMS})
            else:
                init += 1000.*(perf_counter()-t)
                for k in solve.ARMS:
                    checkpoint()
                    start = perf_counter()
                    try:
                        answers, detail = solve.estimate(problem, k)
                        ratios = detail.pop("held_ratio")
                        data[k] = [Trial(p, tuple(j for j in ids if j != idx),
                          dict(detail, held_ratio=ratio, faces=len(problem.links)))
                          for idx,p,ratio in zip(ids,answers,ratios,strict=True)]
                    except measure.NUMERIC as reason:
                        data[k] = [_failure(reason)]*len(ids)
                    dt[k].append(1000.*(perf_counter()-start))
                del problem
        row.update({k:solved[ids][k][ids.index(i)] for k in solve.ARMS})
    return results, dict(pairs=len(matches), assigned=len(chosen), clusters=len(solved),
                         candidate_edges=[(link.i,link.j) for link in matches],
                         linkage_and_setup_ms=round(init,2), elapsed_ms=dt,
                         operator_confirmed=False, publishable=False)
