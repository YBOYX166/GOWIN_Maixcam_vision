"""Small preflight reserve for synthetic OHX1. Never copy a live receiver."""
from collections import deque
from copy import deepcopy

import numpy as np

from ..compact import History
from .. import wire


def _permanent(table):
    # A NumPy flag on an owning array can be flipped back by its consumer.
    # Back the new view with immutable bytes. One array at a time at setup.
    if table.flags.writeable or not table.flags.c_contiguous or table.dtype.hasobject:
        raise ValueError("mutable_map")
    return np.frombuffer(table.tobytes(), dtype=table.dtype).reshape(table.shape)


def preflight(reserve, count):
    """Restrict one verified, unused loopback reservation to 0..3 replies.

    Run once before ingress. Codec verification still happens once even
    for an exposure-only input. There is no global cache or external map.
    """
    if (type(reserve) is not deque or reserve.maxlen is not None or len(reserve) != 1
            or type(count) is not int or not 0 <= count <= 3):
        raise ValueError("bad_capacity")
    first = reserve[0]
    if (type(first) is not History or first.simulated is not True or first.phase != "new"
            or type(first.profile) is not wire.Profile
            or first.profile.peer != ("192.0.2.1", 52010) or first.profile.calib_id != 0x06000001
            or first.latest is not None or first.first is not None or first.pool is not None
            or first.queue or first.bound or first.join is not None or first.final is not None
            or first.reason is not None or first.pending != [None] * 8
            or first.stats or first.times_ms):
        raise ValueError("unused_simulation_required")
    if count == 0:
        reserve.popleft().close()
    if count < 2:
        return
    # Keep the original codec/receiver and all of its packet checks intact.
    # Only the four independent map planes have shared storage. In particular
    # each receiver must own its Maps wrapper, pending stripes and stats.
    tables = first.maps.tables
    if len(tables) != 2 or any(len(t) != 2 for t in tables):
        raise ValueError("unexpected_grid_layout")
    first.maps.tables = tuple(tuple(_permanent(a) for a in t) for t in tables)
    del tables
    for _ in range(count - 1):
        shared = {id(a): a for t in first.maps.tables for a in t}
        reserve.append(deepcopy(first, shared))
