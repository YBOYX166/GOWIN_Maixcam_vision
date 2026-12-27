"""Only E97 dev_roll.samples() may supply exposures. Never load by path."""
from pathlib import Path
import ctypes
import os
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"verification/v19_verify"))
import dev_roll as d
import duel_run as tr
import studio_batch
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.v20.registration import faces, visit


def memory():
    if os.name == "nt":
        data = (ctypes.c_ulonglong * 8)()
        data[0] = ctypes.sizeof(data)
        d.require(ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(data), "ram_check")
        return data[2] / (1024**3)
    return os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_AVPHYS_PAGES") / (1024**3)


def ungraded():
    return tr.ungraded() and not any(k in sys.modules for k in
        ("grade_repeat", "grade_mv", "score", "grade_views", "grade_views_registration"))


class _Serial:
    """An ordered, lazy map in the current thread. No worker pool or read-ahead."""
    def __init__(self, *, max_workers, thread_name_prefix):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        return False

    map = staticmethod(map)


def samples():
    # dev_roll delegates to studio_batch. Its default executor prefetches
    # an entire roll, retaining ~450 MiB while the estimator is busy.
    # Replace only the scheduler of this process, never a data accessor or
    # a verification function. The existing checks and order remain intact.
    with patch.object(studio_batch, "ThreadPoolExecutor", _Serial):
        yield from d.samples()


def read():
    d.require(ungraded() and native.connect(), "independent_fit_required")
    keys, old, views, camera, reasons = [], [], [], None, []
    d.require(memory() > 2.5, "postpone_low_ram")
    for key, frames, cam in samples():
        d.require(memory() > 2.5, "postpone_low_ram")
        if camera is None:
            camera = dict(cam)
        d.require(camera == cam and key not in keys, "mixed_calibration")
        initial, state, anchor = tr.anchors(frames, dict(cam))
        view, reason = None, anchor.get("reason", "ok")
        if state is not None:
            try:
                view = visit.observe(frames, state)
            except measure.NUMERIC as exc:
                reason = str(exc)[:72]
        keys.append(key)
        old.append(anchor)
        views.append(view)
        reasons.append(reason)
        del initial, state, frames
    d.require(ungraded() and len(keys) == 27, "missing_roll")
    return keys, old, views, camera, reasons


def inspect():
    from collections import Counter
    keys, old, views, _, why = read()
    print("coverage", Counter(why), "faces", Counter(len(v.faces) for v in views if v))
    matches = faces.links(views)
    print("found", len(matches), "pairs")
    for ids, order, links in faces.groups(matches):
        print("group", ids, "planes", [len(k.patches) for k in links])
        print("registered response", [d.np.round([p.quality for p in k.patches], 2).tolist()
                                       for k in links])
        print("relative span", d.np.round(d.np.ptp(d.np.log([
            views[i].pose.side[o] for i, o in zip(ids, order)]), axis=0), 4))
    print("candidates", sum("dims" in v for v in old), "current RAM", round(memory(), 2))


if __name__ == "__main__":
    inspect()
