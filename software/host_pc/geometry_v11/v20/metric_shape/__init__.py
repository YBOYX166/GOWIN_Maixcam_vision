"""Separate log volume and shape in previously reviewed three-view fits.

Only the two stored fits for the current view are mixed. Neighbours supply
directional precision, never a new pose or another fitted length. The result
still requires the complete original-image review before any use.
"""
import numpy as np

from ...panels import need
from .. import face_information as fi
from ..registration import gram, leverage

METHODS = ("uniform", "precision", "reverse")


def _spans(row, arm):
    need(isinstance(row.get(arm), dict) and "dims" in row[arm], "missing_geometry")
    d = np.asarray(row[arm]["dims"], float)
    need(d.shape == (3,) and np.isfinite(d).all() and d[0] >= d[1] > 0. and d[2] > 0.,
         "invalid_spans")
    return d


def _precision(info, uid):
    need(uid in info and "absolute" in info[uid], "missing_face_information")
    p = np.asarray(info[uid]["absolute"], float)
    need(p.shape == (3, 3) and np.isfinite(p).all() and np.allclose(p, p.T),
         "invalid_precision")
    p = (p + p.T) * .5
    need(np.linalg.eigvalsh(p).min() > 0., "invalid_precision")
    return p


def _allocation(uid, witnesses, precision):
    # Match face_information.propose and leverage.solve("novelty"): compare
    # every neighbour to the unchanged current view, not to a running sum.
    base = _precision(precision, uid)
    total = base.copy()
    for key in witnesses:
        total += leverage.excess(base, _precision(precision, key))
    # min delta.T P delta, 1.T delta = 1. A negative coordinate can be
    # necessary when the log-side errors correlate. Do not clip or sort.
    direction = np.linalg.solve(total, np.ones(3))
    normalizer = direction.sum()
    need(np.isfinite(direction).all() and np.isfinite(normalizer) and normalizer > 0.,
         "unobservable_volume")
    return direction / normalizer


def propose(uid, graph, old, precision, cam, mode):
    """Return (current-pose geometry, projection shift), never an accepted box.

    uniform/precision retain slope volume. reverse is a fixed negative
    control exchanging the sources of volume and aspect. No per-case choice.
    """
    need(mode in METHODS, "unknown_metric_shape_mode")
    need(uid in graph and uid not in graph[uid] and all(k in graph for k in graph[uid]),
         "invalid_print_graph")
    pairs = fi.triangles(uid, graph)
    need(pairs, "no_direct_cycle")
    need(uid in old and isinstance(old[uid], dict), "missing_current_view")
    row = old[uid]
    need(row.get("cycles", len(pairs)) == len(pairs), "changed_print_cycles")
    need(isinstance(row.get("choice"), dict) and
         all(row["choice"].get(k) == "used" for k in ("slope", "absolute")),
         "unreviewed_input")
    need(isinstance(row.get("refine"), dict) and "corners" in row["refine"], "missing_anchor")
    shape, volume = _spans(row, "absolute"), _spans(row, "slope")
    if mode == "reverse":
        shape, volume = volume, shape
    weights = np.full(3, 1./3.)
    if mode == "precision":
        witnesses = sorted({k for pair in pairs for k in pair})
        try:
            weights = _allocation(uid, witnesses, precision)
        except np.linalg.LinAlgError as exc:
            raise ValueError("invalid_precision") from exc
    # log volume is the sum of log lengths. Work in consistent millimetres
    # throughout, so neither rounded cm^3 nor ground truth enters the solve.
    change = (np.log(volume) - np.log(shape)).sum()
    with np.errstate(over="ignore", under="ignore"):
        spans = shape * np.exp(change * weights)
    need(np.isfinite(spans).all() and spans[0] >= spans[1] > 0. and spans[2] > 0., "axis_flip")
    return gram.support(row["refine"], spans, cam)
