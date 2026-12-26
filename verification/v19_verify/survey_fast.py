"""Scalar V19 survey baseline for isolated synthetic tests only.

The station never imports this file. Use the same thresholds, hardware
witnesses and votes. Exercise each former radius-five strip independently
and reconstruct the local plane and stereo evidence again on the rim path.
"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

from geometry_v11 import measure
from geometry_v11.field_lab import panel
from geometry_v11.studio import chart_refresh, chart_sample, chart_span, chart_strips


def scalar(data, cam, chart, lo, hi, *, posts=False):
    pairs = ((0, -1), (0, 1)) if posts else ((0, -1), (0, 1), (1, -1), (1, 1))
    return [panel.scan(data, cam, chart, np.eye(2), lo, hi, k, side, 5.) for k, side in pairs]


@contextmanager
def original_edges():
    """Use only in a single-threaded test process with synthetic input."""
    with patch.object(chart_strips, "scans", scalar):
        yield


def original_location(data, cam, payload, request):
    try:
        return chart_sample.locate(data, cam, payload, request)
    except measure.NUMERIC:
        if "span" not in request:
            raise
        q = chart_sample.fit(data, cam, request)
        return chart_span.observe(data, cam, payload, q, request["span"])


def original_refit(*args):
    with original_edges():
        return chart_refresh.refit(*args)


def original(*args):
    with original_edges():
        return original_location(*args)
