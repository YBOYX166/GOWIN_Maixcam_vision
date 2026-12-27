"""Read-only adaptor for already captured and joined OSH4 FULL frames.

No serial, network, file search, raw enrollment, or channel substitution.
"""
from hashlib import sha256
import json
from zlib import crc32

import numpy as np

from .. import wire
from ..calibration import binding, installation, observations as obs
from .analysis import diagnose


def _native(frames, profile, sensor_mode):
    obs.need(type(profile) is wire.Profile and len(frames) == obs.EXPOSURES,
             "eight_full_stereo_frames")
    stamps, digests = [], set()
    for i, frame in enumerate(frames):
        obs.need(type(frame) is wire.Frame and frame.full and frame.profile == profile
                 and (not i or frame.follows(frames[i-1])), "not_contiguous_full_stereo")
        p = frame.pixels
        obs.need(type(p) is np.ndarray and p.shape == (obs.H, obs.W) and p.dtype == wire.DTYPE
                 and p.flags.c_contiguous and not p.flags.writeable and crc32(p) == frame.crc,
                 "invalid_native_pixels")
        obs.need(min(frame.line_l, frame.line_r) >= 16 and abs(frame.line_l-frame.line_r) <= 4
                 and abs(frame.dt) <= min(frame.line_l, frame.line_r) and frame.commit_ticks > 0,
                 "native_phase")
        q, conf = p["disp_q"], p["conf"]
        good = wire.reliable(q, conf)
        obs.need(np.array_equal(frame.q, q) and np.array_equal(frame.conf, conf)
                 and np.array_equal(frame.trusted, good) and np.all((q < 6144) | (q == 65535))
                 and frame.invalid == q.size-np.count_nonzero((q > 0) & (q < 6144))
                 and frame.excluded == q.size-np.count_nonzero(good), "native_mask_or_code")
        digests.update(sha256(p[k].tobytes()).digest() for k in ("raw_left", "raw_right"))
        if i:
            stamps.append(wire.forward(frames[i-1].tick, frame.tick, wire.MASK64))
    obs.need(len(digests) == 16, "repeated_raw_eye")
    periods = np.asarray(binding.PERIODS)
    target = periods[sensor_mode]
    lines = np.asarray([375*(f.line_l+f.line_r) for f in frames])
    error = abs(np.median(stamps)/periods - 1.)
    obs.need(error[sensor_mode] < np.delete(error, sensor_mode).min()
             and max(abs(np.asarray(stamps)/target-1.)) <= .006
             and max(abs(lines/target-1.)) <= .006, "frame_period_or_mode")


def _detect(pixels):
    poses = []
    for i, p in enumerate(pixels):
        seed = (None, None) if i in (0, 7) else poses[0]
        poses.append([obs._detect(p[k], point) for k, point in
                      zip(("raw_left", "raw_right"), seed, strict=True)])
    return np.asarray(poses)


def check_joined(card, tape, frames, *, profile, receipt, encoded_reply,
                 expected_build_id, review_sha256):
    """Use a previously approved installation and an existing link.Join tuple.

    Only corners and native confidence/disparity are consumed. No camera may
    be registered by this tool. Installation checks precede all sensor reads.
    """
    installation.bind_verified(profile, receipt, encoded_reply,
                               expected_build_id=expected_build_id, review_sha256=review_sha256)
    entry = json.loads(receipt.body)["candidate"]
    _native(frames, profile, entry["sensor_mode"])
    pixels = [f.pixels for f in frames]
    corners = _detect(pixels)
    result = diagnose(card, corners, entry["optics"], receipt.grid, tape,
                      q6=np.stack([p["disp_q"] for p in pixels]),
                      confidence=np.stack([p["conf"] for p in pixels]))
    result.update(source="joined_osh4_full", review_sha256=review_sha256,
                  hardware_build=expected_build_id, cfg_epoch=profile.cfg_epoch, calib_id=profile.calib_id)
    return result
