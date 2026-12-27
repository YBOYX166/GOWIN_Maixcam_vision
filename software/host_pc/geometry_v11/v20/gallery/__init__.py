"""Encode read-only 3-pose metrology reviews in memory.

Each projection stays with its historical exposure. This module neither
runs on the live receive thread nor projects old shapes onto new frames.
Public review() consumes a complete decision from the host stream.
"""

from base64 import b64encode
from pathlib import Path
import json
import zlib
import cv2
import numpy as np
from ...joint import lines
from ...panels import need
from .. import hd_probe
from ..cadence.evidence import Evidence, Projection


def binary(data):
    return b64encode(data).decode("ascii")


def image(gray):
    need(
        type(gray) is np.ndarray and gray.dtype == np.uint8 and gray.shape == hd_probe.HD,
        "invalid_rect",
    )
    ok, png = cv2.imencode(".png", gray, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    need(ok, "encode")
    return binary(png)


def depth(q, trusted, cam):
    """Bit 15 marks usable samples. Saturate non-D96 sentinels to 8191."""
    need(
        type(q) is np.ndarray
        and type(trusted) is np.ndarray
        and q.shape == trusted.shape == hd_probe.HD
        and q.dtype == np.uint16
        and trusted.dtype == np.bool_,
        "invalid_depth",
    )
    need(not (trusted & ((q == 0) | (q >= 6144))).any(), "invalid_d96")
    words = np.minimum(q, 8191).astype("<u2")
    valid = trusted & (q > cam["d_cx"] * 64.0)
    words[valid] |= 0x8000
    return binary(zlib.compress(words, 3)), int(valid.sum())


def label(vertices, dims, cam):
    """Project both eyes from the accepted shape."""
    model = hd_probe.geometry(dict(corners=vertices, dims=dims), cam)
    axes, lengths = lines.basis(vertices)
    order = [1, 2, 0] if lengths[1] >= lengths[2] else [2, 1, 0]

    need(np.allclose(lengths[order], dims), "reversed_dimensions")
    return dict(
        dims=list(map(float, dims)),
        xyz=vertices.tolist(),
        uv=[model["left"], model["right"]],
        order=order,
        edges=lines.visible(vertices, cam),
    )


def _pose(proj, dims, cam, left, right, q, trusted):
    cam = hd_probe.camera(cam, require_hd=True)
    need(isinstance(proj, Projection), "no_projection")
    old = label(proj.measured_corners_mm, proj.measured_dims_mm, cam)
    shape = label(proj.corners_mm, dims, cam)
    for check, u, v in (
        (old, proj.measured_uv_left, proj.measured_uv_right),
        (shape, proj.uv_left, proj.uv_right),
    ):
        need(np.allclose(check["uv"], [u, v], atol=1.0e-6, rtol=0.0), "different_camera")
    delta = np.linalg.norm(np.subtract(shape["uv"], old["uv"]), axis=-1)
    need(abs(delta.max() - proj.movement_px) < 1.0e-6, "changed_prediction")
    frame, count = depth(q, trusted, cam)
    return dict(
        stereo=[image(left), image(right)],
        codes=frame,
        valid=count,
        model=[old, shape],
        move=float(delta.max()),
    )


def review(history, cam):
    """In-memory export, must be requested separately from the live panel.

    The caller must pass the matching station calibration; a VGA camera or
    changed rectification profile is rejected. Contains photographs. Never
    persist or transmit a physical review without user consent.
    """
    need(
        type(history) is Evidence
        and len(history.views) == 3
        and history.repeat_only is True
        and history.accuracy_verified is False,
        "not_a_completed_history",
    )
    cam = hd_probe.camera(cam, require_hd=True)
    return dict(
        cam=cam,
        views=[
            _pose(v, history.dims_mm, cam, v.left, v.right, v.q6, v.trusted) for v in history.views
        ],
        kind="history",
    )


def _document(sections, synthetic):
    """Self-contained local page. No remote assets, telemetry or camera APIs."""
    need(
        type(synthetic) is bool
        and sections
        and all(
            x["kind"] == ("rtl" if synthetic else "history") and len(x["views"]) == 3
            for x in sections
        ),
        "incompatible_records",
    )
    here = Path(__file__).parent
    packed = json.dumps(
        dict(rtl=synthetic, sessions=sections),
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
        default=_scalar,
    ).replace("<", r"\u003c")
    html = (here / "review.html").read_text("utf-8")
    return html.replace("/*APP*/", (here / "draw.js").read_text("utf-8")).replace(
        "/*RECORDS*/", packed
    )


def _scalar(v):
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError("Unsupported value")
