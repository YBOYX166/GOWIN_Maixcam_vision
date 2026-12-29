"""Advisory on the exact last native VGA exposure of an aimed visit.

The series decision is already final before this code runs. Reading a new
exposure, re-running measurement or retaining the packet would break that
contract. Return a copy only when an authenticated warning is available.
"""
from zlib import crc32
import numpy as np
from ... import measure
from ...studio.repeated import Visit
from .. import wire
from . import inspect


def attach(receipt, desk, request):
    if (receipt.get("phase")!="recorded" or receipt.get("feedback") is not True or
            receipt.get("guided") is not True or receipt.get("repeat_only") is not True or
            receipt.get("accuracy_verified") is not False):
        return receipt
    try:
        report,raw = desk.read(request)
        index = receipt["total"]
        if (type(index) is not int or not 1<=index<=3 or
                not isinstance(request,str) or not request or request!=report.get("request") or
                type(raw) is not bytes or len(raw)!=480*640*wire.DTYPE.itemsize or
                len(receipt["frames"])!=index):
            return receipt
        visit = Visit.from_report(report,report["rx_generation"])
        stamp = visit.last
        if (not visit.corners or stamp["id"]!=receipt["frames"][-1] or
                type(stamp["crc"]) is not int or stamp["crc"]!=crc32(raw)):
            return receipt
        pixels = np.frombuffer(raw,wire.DTYPE).reshape(480,640)
        cam = {"width":640,"height":480,**report["cam"]}
        current = inspect(report["box"],cam,[(pixels["disp_q"],pixels["conf"])])
        top = current["faces"].get(0)
        if current["native_roof"]:
            issue = "roof_conflict"
        elif not top or not top["support"] or not top["agrees"]:
            issue = "roof_weak"
        else:
            return receipt
        cue = dict(index=index, frame=stamp["id"], crc=stamp["crc"], kind=issue,
                   exposures=1, diagnostic_only=True, metric_authorized=False, accuracy_verified=False)
        return dict(receipt,surface_notice=cue)
    except measure.NUMERIC + (KeyError, TypeError, IndexError, AttributeError, OverflowError, BufferError):
        # Losing a diagnostic must not reject or re-submit a committed visit.
        return receipt
