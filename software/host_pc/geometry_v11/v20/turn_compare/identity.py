"""Short-lived direct print links for three already accepted stationary visits.

Artwork can recur on another carton. The caller owns the operator confirmation,
session, new-view and current-pixel checks. No link authorizes a measurement.
"""
from dataclasses import dataclass
from hashlib import sha256
from types import SimpleNamespace

import cv2
import numpy as np

from udp_contest_v9 import DTYPE
from ... import field_corner, measure
from ...panels import need
from ..registration import faces, visit


_SHAPE = (480, 640)
_KEYS = ("fx", "fy", "cx", "cy", "baseline_mm", "d_cx")
_ERRORS = (AttributeError, TypeError, KeyError, IndexError, ValueError, ArithmeticError,
           np.linalg.LinAlgError, cv2.error)


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class _Print(faces.Local):
    faces: tuple
    exposures: frozenset
    profile: tuple
    geometry: bytes
    order: tuple

    @property
    def nbytes(self):
        return sum(f.left.nbytes+f.right.nbytes for f in self.faces) + 32*(1+len(self.exposures))


def _refuse(exc, default):
    code = str(exc)
    if (isinstance(exc, ValueError) and len(code) <= 64 and code.isascii()
            and code.isidentifier() and code.islower()):
        return ValueError(code)
    return ValueError(default)


def _binding(model, cam):
    profile = tuple(float(cam[k]) for k in _KEYS)
    need(np.isfinite(profile).all() and min(profile[0], profile[1], profile[4]) > 0.
         and (cam.get("height", 480), cam.get("width", 640)) == _SHAPE, "print_camera")
    need(np.asarray(model["xyz"]).shape == (3,), "print_center")
    box = measure.geometry(model["dims"], model["corners"], cam, model["xyz"])
    need(np.array_equal(box["dims"], model["dims"]), "print_axis_order")
    # Neither the original model dictionary nor arrays provided by a caller
    # are kept alive by the fingerprint.
    tag = sha256()
    for name in ("dims", "corners", "xyz"):
        tag.update(np.asarray(model[name], dtype="<f8").tobytes())
    return profile, tag.digest()


def _evidence(raw):
    # Same measured upper median and two-half witness as the native reduction.
    # Bound the scratch sort to 32 rows and require no native library here.
    q = np.empty(_SHAPE, np.uint16)
    valid = np.empty(_SHAPE, bool)
    for y in range(0, len(q), 32):
        rows = slice(y, y+32)
        q[rows], valid[rows] = field_corner.observed([frame[rows] for frame in raw])
    eyes = []
    for key in ("left", "right"):
        total = np.zeros(_SHAPE, np.uint16)
        for frame in raw:
            total += frame[key]
        eyes.append(np.rint(total.astype(np.float32)/8.).astype(np.uint8))
    return SimpleNamespace(observed=(q, valid), eyes=tuple(eyes))


def _band(image):
    need(image.shape == (faces.SIZE, faces.SIZE) and image.dtype == np.float32,
         "invalid_print_band")
    return np.frombuffer(image.tobytes(), np.float32).reshape(image.shape)


def extract(raw, model, cam, *, evidence=None):
    """Return only normalized 80x80 bands, exposure digests and model binding.

    As in E97 registration, visit.observe checks the stereo outline and Q6
    interior, nominates on left frames 0:2 and challenges on right frames 6:8.
    Discard its image crops, packet and pose before returning to the session.
    """
    try:
        need(len(raw) == 8 and all(isinstance(f, np.ndarray) and f.shape == _SHAPE
             and f.dtype == DTYPE and not f.flags.writeable and f.flags.c_contiguous
             for f in raw), "eight_raw_pairs")
        profile, geometry = _binding(model, cam)
        if evidence is None:
            evidence = _evidence(raw)
        state = SimpleNamespace(chart=SimpleNamespace(cam=cam), evidence=evidence,
                                proposal=dict(corners=model["corners"], method=model.get("method")))
        local = visit.observe(raw, state)
        patches = tuple(faces.Face(f.index, f.roof, _band(f.left), _band(f.right))
                        for f in local.faces)
        order = (1, 2, 0) if local.pose.side[1] >= local.pose.side[2] else (2, 1, 0)
        result = _Print(patches, local.exposures, profile, geometry, order)
        need(len(patches) <= 3 and result.nbytes < 1024*1024, "print_storage")
        return result
    except _ERRORS as exc:
        raise _refuse(exc, "invalid_print_input") from None


def link(prints, models, cam):
    """Return symmetric direct neighbours and the number of undirected links.

    Missing edges remain missing. Only n_edges==3 can supply a triangle to
    face_information. Reject inconsistent signed mappings even with three hits.
    """
    try:
        need(len(prints) == len(models) == 3 and all(isinstance(p, _Print) for p in prints),
             "three_prints_required")
        marks = set()
        for p, model in zip(prints, models, strict=True):
            profile, geometry = _binding(model, cam)
            need(p.profile == profile, "different_print_camera")
            need(p.geometry == geometry, "different_print_model")
            need(len(p.exposures) == 16 and marks.isdisjoint(p.exposures),
                 "missing_or_shared_exposure")
            marks.update(p.exposures)
        # These are the actual candidate_edges used upstream of leverage.
        # No geometry-only fallback, nearest neighbour or transitive edge.
        hits = faces.links(prints)
        graph = {i: set() for i in range(3)}
        for edge in hits:
            graph[edge.i].add(edge.j)
            graph[edge.j].add(edge.i)
        if len(hits) == 3:
            groups = tuple(faces.groups(hits))
            need(len(groups) == 1 and groups[0][0] == (0, 1, 2), "print_cycle_conflict")
            # As in registration.guard, artwork must orient the independently
            # measured long and short sides consistently across all views.
            for p, axes in zip(prints, groups[0][1], strict=True):
                need(tuple(axes[list(prints[0].order)]) == p.order, "print_axis_mismatch")
        return graph, len(hits)
    except _ERRORS as exc:
        raise _refuse(exc, "invalid_print_link") from None
