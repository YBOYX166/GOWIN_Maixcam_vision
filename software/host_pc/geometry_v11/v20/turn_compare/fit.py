"""Cross-check one size against three independently inspected static bursts.

The caller supplies acquisition checks and the directed print graph from
identity.link. Neither operator confirmation nor similar size creates an
edge here. Only the third pose may change. No result authorizes release.
"""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np
from udp_contest_v9 import DTYPE
from ... import measure
from ...joint import current, lines
from ...optics import native
from ...panels import need
from ...quality import solid_evidence, visibility
from ...quality.repeat_projection import MAX_MOVE_PX
from ...v19 import acquire
from .. import face_information as fi
from ..registration import faces
from ..reentry import stationary


_FAILURES = measure.NUMERIC + (ArithmeticError, AttributeError, IndexError, KeyError,
                               TypeError, OSError, BufferError)


def _failure(exc, fallback):
    code = str(exc)
    if (isinstance(exc, ValueError) and len(code) <= 64 and code.isascii()
            and code.isidentifier() and code.islower()):
        return ValueError(code)
    return ValueError(fallback)


@dataclass(frozen=True, slots=True, repr=False)
class _Slope(faces.Local):
    # Immutable numbers and fingerprints only. Do not retain array bases
    # belonging to a frame, crop, model or Jacobian.
    matrix: bytes
    exposures: tuple
    binding: bytes

    @property
    def p(self):
        return np.frombuffer(self.matrix, dtype="<f8").reshape(3, 3)

    @property
    def nbytes(self):
        return len(self.matrix) + len(self.binding) + sum(map(len, self.exposures))


def _exposures(raw):
    need(len(raw) == 8 and all(
        type(f) is np.ndarray and f.shape == (480, 640) and f.dtype == DTYPE
        and f.flags.c_contiguous and not f.flags.writeable for f in raw
    ), "vga_burst")
    marks = tuple(sha256(memoryview(f).cast("B")).digest() for f in raw)
    need(len(set(marks)) == 8, "repeated_exposure")
    return marks


def _shape(model, cam):
    need(isinstance(model, dict) and "reason" not in model and
         model.get("accuracy_verified") is False, "unchecked_model")
    box = measure.geometry(model["dims"], model["corners"], cam, model["xyz"])
    for k, value in box.items():
        need(np.shape(model[k]) == np.shape(value) and np.allclose(model[k], value),
             "inconsistent_geometry")
    return box


def _binding(model, cam, matrix, exposures):
    profile = np.array([cam[k] for k in measure.PARAMS], dtype="<f8")
    need(profile.shape == (6,) and np.isfinite(profile).all() and min(profile[[0, 1, 4]]) > 0.
         and (cam.get("width", 640), cam.get("height", 480)) == (640, 480), "wrong_camera")
    need(model["method"] in ("top", "facets", "walls"), "unsupported_method")
    tag = sha256(profile.tobytes())
    tag.update(model["method"].encode("ascii"))
    for k in ("dims", "corners", "xyz"):
        tag.update(np.asarray(model[k], dtype="<f8").tobytes())
    tag.update(matrix)
    tag.update(b"".join(exposures))
    return tag.digest()


def _precision(matrix):
    p = np.asarray(matrix, dtype="<f8")
    need(p.shape == (3, 3) and np.isfinite(p).all() and np.allclose(p, p.T)
         and np.linalg.eigvalsh(p).min() > 0., "invalid_matrix")
    return p


def observe(raw, model, cam, *, evidence=None):
    """Summarize one checked workstation box using unmodified native Q6."""
    try:
        marks = _exposures(raw)
        _shape(model, cam)
        if evidence is None:
            evidence = native.Evidence(raw)
        slope = fi.observations(model, cam, *evidence.observed)["slope"]
        matrix = _precision(slope.p).tobytes()
        return _Slope(matrix, marks, _binding(model, cam, matrix, marks))
    except _FAILURES as exc:
        raise _failure(exc, "invalid_observation") from None


def _cycle(graph):
    keys = {0, 1, 2}
    need(isinstance(graph, dict) and set(graph) == keys and all(type(k) is int for k in graph),
         "no_direct_cycle")
    for k, adj in graph.items():
        need(isinstance(adj, (set, frozenset, tuple, list)) and len(adj) == 2
             and all(type(i) is int for i in adj) and set(adj) == keys - {k}, "no_direct_cycle")
    need(fi.triangles(2, graph) == [(0, 1)], "no_direct_cycle")


def _records(models, infos, cam):
    need(len(models) == len(infos) == 3, "three_views_required")
    seen, stats = set(), {}
    for i, (model, info) in enumerate(zip(models, infos)):
        need(type(info) is _Slope and len(set(info.exposures)) == 8
             and seen.isdisjoint(info.exposures), "missing_or_shared_exposure")
        seen.update(info.exposures)
        need(info.binding == _binding(model, cam, info.matrix, info.exposures), "observation_changed")
        _shape(model, cam)
        stats[i] = {"slope": fi.leverage.Observation(np.asarray(model["dims"], float),
                                                     _precision(info.p))}
    return stats


def _anchor(raw, model, cam):
    # Re-enter the station's exact static path. In particular the registered
    # E99 worker uses grouped seed probes and packed motion/evidence. Keep
    # the measured-floor restriction of the original slope comparison.
    trace = {}
    initial = stationary._search(raw, dict(cam), trace, compact=True)
    need(trace.get("floor_observed") is True, "unobserved_floor")
    final = acquire.reviewed(initial, raw, "refine")
    need(final.evidence is initial.evidence and final.zones is None, "unbound_evidence")
    return checked_anchor(final, model, cam)


def checked_anchor(final, model, cam):
    need(final.zones is None and final.trace.get("floor_observed") is True,
         "unobserved_floor")
    need(all(final.chart.cam[k] == cam[k] for k in measure.PARAMS), "different_camera")
    p = final.proposal
    # Mirror stationary.reconstruct's normalization of the internal proposal.
    shape = measure.geometry(p["dims"], p["corners"], cam, p["xyz"])
    need(p["method"] == model["method"] and shape == _shape(model, cam), "anchor_changed")
    return final.chart, final.evidence


def _review(raw, chart, ev, base, candidate, shift):
    cam = chart.cam
    a, b = np.asarray(base["corners"], float), np.asarray(candidate["corners"], float)
    movement = np.linalg.norm(lines.projection(a, cam) - lines.projection(b, cam), axis=-1)
    need(0. <= shift <= MAX_MOVE_PX and movement.max() <= MAX_MOVE_PX
         and np.isclose(shift, movement.max(), rtol=1.e-9, atol=1.e-9), "projection_guard")
    need(np.max(abs(np.log(np.asarray(candidate["dims"]) / base["dims"]))) <= np.log(1.08),
         "outside_hull")
    need(np.array_equal(lines.facing(a, cam), lines.facing(b, cam)), "changed_observation")
    need(np.linalg.norm(lines.basis(b)[0][0] - chart.n) < np.deg2rad(3.), "changed_vertical")
    fi.leverage.Observation.read(candidate, cam)
    proposed = dict(candidate, method=base["method"])
    engine = current.Refit(chart, ev.eyes, *ev.observed, proposed)
    visibility.check(raw, cam, proposed)
    solid_evidence.check(proposed, cam, ev.eyes, ev.observed, refit=engine)
    acquire.half_check({}, ev, engine, review=True)
    # Challenge both boxes on exactly the candidate's native interior sites.
    patch = engine.patch
    need(np.size(patch.reference) > 0, "new_depth_conflict")
    before = np.median(abs(patch.predict(a) - patch.reference))
    after = np.median(abs(patch.predict(b) - patch.reference))
    need(np.isfinite(before) and after <= min(.28, before + .045), "new_depth_conflict")


def solve(raw, models, infos, cam, graph, *, anchor=None, method="slope"):
    """Return only the third-pose measure.geometry and worst binocular move in px.

    Incoming models are unrounded station boxes with method. The returned
    geometry cannot be treated as another independently acquired stop.
    """
    try:
        _cycle(graph)
        records = _records(models, infos, cam)
        need(_exposures(raw) == infos[2].exposures, "current_burst_changed")
        if method == "median":
            # Check the very same all-pose spans as multiview.summarize.
            # The last pose supplies current pixels, not a privileged scale.
            from ...quality.replicate import Measurement
            dims = np.median([Measurement.read(box, cam).spans for box in models], axis=0)
            proposal, shift = fi.gram.support(models[2], dims, cam)
        else:
            need(method == "slope", "invalid_comparison")
            proposal, shift = fi.propose(2, graph, models, records, cam, "slope")
        need(0. <= shift <= MAX_MOVE_PX, "projection_guard")
        candidate = _shape(proposal, cam)
        if anchor is None:
            chart, evidence = _anchor(raw, models[2], cam)
        else:
            chart, evidence = checked_anchor(anchor, models[2], cam)
        _review(raw, chart, evidence, models[2], candidate, shift)
        return candidate, float(shift)
    except _FAILURES as exc:
        raise _failure(exc, "invalid_turn_fit") from None
