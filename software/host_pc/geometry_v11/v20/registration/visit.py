"""One local observation and disjoint appearance, fitting and challenge samples."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np

from ...joint import bundle, lines
from ...optics import adjust, edgels, projective
from ...panels import need
from .faces import Local, extract


@dataclass(frozen=True, repr=False)
class Visit(Local):
    pose: projective.Pose
    packet: adjust.Packet
    method: str
    origin: np.ndarray
    fit: tuple
    held: tuple
    faces: tuple
    exposures: frozenset = frozenset()


def observe(frames, state):
    """Keep masked, cropped rectified measurements only until a solve completes.

    The baseline uses all 8 exposures for geometry. The split below reserves
    samples from the *new* photometric fit, not from that baseline.
    """
    need(len(frames) == 8 and all(not f.flags.writeable for f in frames), "eight_raw_pairs")
    marks = frozenset(sha256(f[k].tobytes()).digest() for f in frames
                      for k in ("raw_left","raw_right"))
    need(len(marks) == 16, "replayed_raw_eye")
    ev, cam = state.evidence, state.chart.cam
    pose = projective.Pose.read(state.proposal["corners"], cam)
    points = pose.points()
    x = lines.projection(points, cam).reshape(-1, 2)
    h, w = frames[0].shape
    x0, y0 = np.maximum(0, np.floor(x.min(0)).astype(int) - 14)
    x1, y1 = np.minimum([w, h], np.ceil(x.max(0)).astype(int) + 15)
    origin = np.array([x0, y0])
    need(np.all((x > 1.) & (x < [w-2., h-2.])), "native_border")
    packet = adjust.Packet(edgels.extract(ev.eyes, points, cam, 5.),
                           bundle.quantized_observations(cam, points, *ev.observed),
                           state.chart, .004)

    def mean(samples, field, crop=True):
        subset = np.s_[y0:y1, x0:x1] if crop else np.s_[:, :]
        total = sum(f[field][subset].astype("f") for f in samples)
        total /= len(samples)
        total.flags.writeable = False
        return total

    fit = mean(frames[2:6], "left"), mean(frames[2:6], "right")
    held = mean(frames[6:], "left"), mean(frames[:2], "right")
    faces = extract(mean(frames[:2], "left", False), mean(frames[6:], "right", False), points, cam)
    return Visit(pose, packet, state.proposal["method"], origin, fit, held, faces, marks)
