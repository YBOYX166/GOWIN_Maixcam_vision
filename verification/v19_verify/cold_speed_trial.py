"""Scoped hooks for one isolated serial verifier. Never install in a station.

Use two separate cold_compare.trial(frames, cam, True, counters) calls. Enter
candidate() only for the second backend and alternate timing order for each
pair. This module does not import dev_roll, open captures or store results.
"""
from contextlib import contextmanager, ExitStack
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import cold_speed_columns as fan
import cold_speed_tiles as medians
from geometry_v11.joint import bundle, uprights
from geometry_v11.optics import support
from geometry_v11.v19 import acquire, burst_fast, cold_extra, support_cold_fast


@contextmanager
def candidate(frames=None, *, columns=True, tiles=True, packed=False):
    """For a private, serial validation process only. No concurrent solver.

    The optional packed preparation compares E97 against the existing local
    E99 kernels without changing epoch, facet policy or wall fallback.
    """
    with ExitStack() as scope:
        def install(owner, name, substitute):
            scope.enter_context(patch.object(owner, name, substitute))

        if columns:
            install(uprights.Columns, "modes", fan.modes)
            install(uprights, "triples", fan.triples)
        if tiles:
            install(bundle, "quantized_observations", medians.quantized_observations)
        if packed:
            if (frames is None or not burst_fast._packed(frames) or
                    burst_fast.connect() is None or cold_extra.connect() is None):
                raise RuntimeError("sealed packed kernels and eight read-only VGA frames required")

            def check(pairs):
                # acquire.cold has already extracted these copies. Bind every
                # byte to the actual eight inputs. Account for the copies and
                # checks in the experiment, even though production would not
                # need this adaptation.
                if len(pairs) != 8 or any(
                        not np.array_equal(pair[j], f[name])
                        for f, pair in zip(frames, pairs, strict=True)
                        for j, name in enumerate(("raw_left", "raw_right"))):
                    raise AssertionError("different burst")
                return cold_extra.motion(frames).score

            install(acquire, "burst", SimpleNamespace(check=check))
            install(acquire, "native", SimpleNamespace(Evidence=burst_fast.evidence))
            fit = partial(support.fit, numeric=support_cold_fast)
            install(acquire, "support", SimpleNamespace(fit=fit))
        yield
