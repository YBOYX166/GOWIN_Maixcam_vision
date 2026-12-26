"""Private chart used only during the two measured-floor nominations."""
import numpy as np

from ..field_lab import silhouette
from ..optics import native
from . import cold_kernel as kernel, cold_lid, cold_sides


def probes(chart, *, grouped=False):
    """Select explicit per-call providers. All other callers use sealed probes."""
    if type(chart) is not Nomination:
        return None, None
    return cold_lid, (cold_sides.Grouped if grouped else cold_sides)


def prepare(chart, eyes):
    """Only opt in for a native VGA chart and two contiguous rectified eyes."""
    if (type(chart) is not native.Chart or native.LIB is None or len(eyes) != 2 or
            any(type(im) is not np.ndarray or im.dtype != np.uint8 or
                im.shape != kernel.SHAPE or not im.flags.c_contiguous for im in eyes)):
        return chart
    try:
        loaded = kernel.library()
    except (OSError, RuntimeError, AttributeError, UnicodeError) as exc:
        # An incomplete or changed local build is an installation fault.
        # Do not silently resume in a less constrained candidate branch.
        raise ValueError("cold_kernel_invalid") from exc
    return Nomination(chart) if loaded is not None else chart


class Nomination(native.Chart):
    """Short-lived computations. Never install this chart on a live anchor."""
    cold_columns = kernel.columns
    cold_delta = kernel.delta
    cold_offsets = kernel.offsets
    cold_stack = staticmethod(kernel.stack)
    cold_strips = staticmethod(kernel.strips)

    def __init__(self, chart):
        vars(self).update(vars(chart))
        self._large = self._rims = None

    def chart(self, pixels, disparity):
        # The lid and walls normally request identical ordered ray lists. Test
        # both inputs, as their eligibility masks are not generally identical.
        if (type(pixels) is not np.ndarray or type(disparity) is not np.ndarray or
                disparity.ndim != 1 or len(disparity) < 100 or pixels.dtype != np.intp or
                disparity.dtype != np.float64 or pixels.shape != (len(disparity), 2)):
            return super().chart(pixels, disparity)
        if self._large is not None:
            previous, codes, result = self._large
            self._large = None
            if np.array_equal(previous, pixels) and np.array_equal(codes, disparity):
                return result
        result = super().chart(pixels, disparity)
        self._large = pixels.copy(), disparity.copy(), result
        return result

    def cold_rims(self, profile, x):
        # Both boundary calls use the same immutable profile. Keep evaluation
        # order, including the rear check on a contact-only probe.
        if (self._rims is None or self._rims[0] is not profile or
                not np.array_equal(self._rims[1], x)):
            back = silhouette.depth(self, profile, x, True)
            front = silhouette.depth(self, profile, x, False)
            self._rims = profile, x.copy(), (back, front)
        return self._rims[2]
