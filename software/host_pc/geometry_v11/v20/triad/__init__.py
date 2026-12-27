"""Reconcile *directly* matched printed panels without scene or identity hints.

An edge means an upstream photo-consistency test on two metric boxes passed.
A triangle adds a direct check between the two witnesses. It is not proof
of physical identity. No graph traversal, label or broken edge is accepted.
"""

from itertools import combinations

import numpy as np

from ...panels import need
from ..registration import leverage, gram

METHODS = ("closed", "bilateral", "concordance")


def triangles(uid, graph):
    """Immutable ordered witness pairs. Require all six directions."""
    first = graph[uid]
    return [
        (a, b)
        for a, b in combinations(sorted(first), 2)
        if uid in graph[a] and uid in graph[b] and b in graph[a] and a in graph[b]
    ]


def common_change(votes):
    """Transfer per-axis displacement only with two independently signed votes.

    Take the nearer-to-zero end of the central supporting interval. A
    unanimous negative vote cannot result in a positive adjustment. Two
    opposing votes or a missing direction have zero supported overlap.
    """
    votes = np.asarray(votes, float)
    need(
        votes.ndim == 2 and votes.shape[1] == 3 and len(votes) >= 2 and np.isfinite(votes).all(),
        "need_two_views",
    )
    k = len(votes) // 2 + 1
    pos = np.sort(np.maximum(votes, 0.0), axis=0)[-k]
    neg = np.sort(np.minimum(votes, 0.0), axis=0)[k - 1]
    return pos + neg


def estimate(items, method, pairs):
    """Log sides from different metric poses after marginalizing motion."""
    need(len(items) >= 3 and method in METHODS, "no_cycle")
    merged = leverage.solve(items, "novelty")
    if method == "closed":
        return merged
    base = items[0]
    votes = []
    for item in items[1:]:
        add = leverage.excess(base.p, item.p)
        correction = np.linalg.solve(base.p + add, add @ np.log(item.spans / base.spans))
        votes.append(correction)
    votes = np.stack(votes)
    # With more than two observers the majority may be two *unrelated*
    # observers. Require one closed triangle actually supporting that axis.
    joint = common_change(votes)
    agree = np.stack([common_change(votes[[a, b]]) for a, b in pairs])
    consensus = np.sign(joint) * np.minimum(
        np.abs(joint), np.max(np.maximum(np.sign(joint) * agree, 0.0), axis=0)
    )
    if method == "bilateral":
        correction = consensus
    else:
        proposed = np.log(merged / base.spans)
        # Keep all directional contributions only where there is a
        # geometrically compatible, independently supported sign.
        correction = np.where(consensus * proposed > 0.0, proposed, 0.0)
    need(np.max(np.abs(correction)) > 1.0e-10, "no_supported_correction")
    spans = base.spans * np.exp(correction)
    need(spans[0] >= spans[1], "axis_flip")
    return spans


def propose(uid, graph, models, cam, method):
    cycles = triangles(uid, graph)
    need(cycles, "no_direct_cycle")
    others = sorted({u for pair in cycles for u in pair})
    idx = {ref: i for i, ref in enumerate(others)}
    pairs = [(idx[a], idx[b]) for a, b in cycles]
    items = [leverage.Observation.read(models[k], cam) for k in [uid, *others]]
    spans = estimate(items, method, pairs)
    return gram.support(models[uid], spans, cam)
