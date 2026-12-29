"""Intake for a single completed Issue #2 development set. No recursive search.

The outer audit checks tape readings and the order of the stops. Only immutable
grey arrays and fixed calibration may enter the estimator.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import re
import sys

import grid_replay as grid
from grid_replay import cv2, np

KIT = grid.ROOT / "verification/teammate_field_kit"
sys.path.insert(0, str(KIT / "v20"))
import record as collect
from rig_audit import payload, need

INDEX = ("plan.json",) + tuple(
    f"{step}/{name}.json" for step in collect.STEPS for name in ("receipt", "meta"))
SHAPE = (4, 8, 2, 480, 640)


def key(name):
    need(type(name) is str and re.fullmatch(r"set_[0-9a-f]{16}", name), "one_local_set_required")
    root = collect.DATA / name
    need(root.resolve() == root and root.is_dir(), "missing_or_redirected_set")
    return root


def _stamp(root):
    # Bind labels to the audit without passing them to inference.
    h = sha256()
    for path in INDEX:
        h.update(sha256(payload(root/path)).digest())
    return h.hexdigest()


def _inspect(root):
    cfg, _ = collect.field.manifest()
    need(cfg["fit_sha256"] == grid.FIT_SHA, "fit_mismatch")
    # Refuse a mixed set before loading any of its pixels.
    for i, group in enumerate(collect.STEPS):
        m = json.loads(payload(root/group/"meta.json"))
        need(m["split"] == ("empty_ref" if i == 0 else "dev_tune")
             and m["schema"] == collect.MARK and m["slot"] == i, "not_a_development_set")
    stamp = _stamp(root)
    _, _, signatures = collect.audit(root, grid.FIT_SHA)
    need(len(signatures) == 64 and stamp == _stamp(root), "changed_or_partial_set")
    return stamp


def _decode(raw):
    valid = (raw.startswith(b"\x89PNG\r\n\x1a\n") and raw[12:16] == b"IHDR"
             and raw[16:26] == b"\x00\x00\x02\x80\x00\x00\x01\xe0\x08\x00")
    need(valid, "mono_vga_only")
    p = cv2.imdecode(np.frombuffer(raw, "u1"), cv2.IMREAD_UNCHANGED)
    need(p is not None and p.shape == SHAPE[-2:] and p.dtype == np.uint8, "pixel_format")
    return p


@dataclass(frozen=True, repr=False)
class Capture:
    raw: np.ndarray
    pixels_sha256: str
    receipt_sha256: str

    def verify(self, name):
        need(self.raw.shape == SHAPE and self.raw.dtype == np.uint8
             and not self.raw.flags.writeable and sha256(self.raw).hexdigest() == self.pixels_sha256
             and _inspect(key(name)) == self.receipt_sha256, "capture_changed")


def load(name):
    root = key(name)
    stamp = _inspect(root)
    data = np.empty(SHAPE, "u1")
    seen = set()
    for i, group in enumerate(collect.STEPS):
        receipt = json.loads(payload(root/group/"receipt.json"))
        for j in range(8):
            for e, eye in enumerate("LR"):
                leaf = f"{eye}_{j:02d}.png"
                raw = payload(root/group/leaf)
                need(sha256(raw).hexdigest() == receipt[leaf], "capture_changed")
                image = _decode(raw)
                token = sha256(image).digest()
                need(token not in seen, "duplicate_pixels")
                seen.add(token)
                data[i, j, e] = image
    need(len(seen) == 64 and _stamp(root) == stamp, "capture_changed")
    frozen = np.frombuffer(data.tobytes(), "u1").reshape(SHAPE)
    return Capture(frozen, sha256(frozen).hexdigest(), stamp)


def corrected(raw):
    """Stock grid, no executable needed. Use precisely the Q4/Q4 RTL rounding."""
    need(raw.shape == SHAPE and raw.dtype == np.uint8 and not raw.flags.writeable, "readonly_raw")
    table, _ = grid._grid(grid._camera())
    maps = grid._maps(table)
    u, v = maps[:, 0], maps[:, 1]
    valid = (u >= 0) & (u < 639*16) & (v >= 0) & (v < 479*16)
    result = np.empty_like(raw)
    for g in range(4):
        for j in range(8):
            for eye in range(2):
                for row in range(0, 480, 40):
                    sl = slice(row, row+40)
                    result[g, j, eye, sl] = grid._sample(raw[g, j, eye], u[eye, sl], v[eye, sl])
    result.flags.writeable = valid.flags.writeable = False
    return result, valid
