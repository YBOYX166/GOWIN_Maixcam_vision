"""No hardware or external data access. Only the E97 development whitelist.

Hold the sealed production results fixed. Test the same competing HD
boundary solver at natural 640x480 resolution. No upsampling, rescaled
intrinsics, status overrides, assumed parcel identity or output pictures.
"""
from pathlib import Path
import sys
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"multiview"))
import predict as baseline
from predict import d, np, require, sha
from geometry_v11 import burst, measure
from geometry_v11.optics import native, support
from geometry_v11.v20 import envelope as env, hd


def sources():
    files = [Path(__file__), Path(baseline.__file__),Path(d.__file__),native.SO,
             d.ROOT/"software/host_pc/udp_contest_v9.py"]
    for sub in ("","field_lab","joint","optics","quality","v19"):
        files.extend((d.CORE/sub).glob("*.py"))
    files.extend((d.CORE/"v20").glob("hd*.py"))
    files.extend(d.CORE/"v20"/name for name in ("continuous.py","envelope.py"))
    files.extend(d.ROOT/"verification/v11_verify"/name for name in
                 ("studio_archive.py","studio_batch.py","hallway_replay.py","dev_pixels.py"))
    return {f.relative_to(d.ROOT).as_posix():sha(f) for f in files}


def candidate(frames,calibration):
    cam = hd.camera(dict(calibration,width=640,height=480))
    raw = [(f["raw_left"].copy(),f["raw_right"].copy()) for f in frames]
    for eye in (0,1):
        require(len({zlib.crc32(pair[eye]) for pair in raw})==8,"repeated_eye")
    motion = burst.check(raw)
    require(0<=motion<=1.,"moved_surface")
    ev = native.Evidence(frames)
    chart,_ = support.fit(ev,cam,motion)
    log = {}
    box = env.find(chart,ev,frames,log)
    result = env.reviewed(chart,ev,frames,box,log)
    return measure.geometry(result["dims"],result["corners"],calibration,result["xyz"])


def run():
    frozen = sources()
    anchors, camera = baseline.control()
    rows = {}
    for key, frames, calibration in d.samples():
        require(key in anchors and calibration==camera,"different_setup")
        try:
            other = candidate(frames,calibration)
        except measure.NUMERIC as exc:
            other = dict(reason=str(exc)[:72])
        ref = anchors[key]
        rows[key] = dict(primary=ref, extent=other, extent_first=other if "dims" in other else ref,
                         supplement=ref if "dims" in ref else other)
    require(len(rows)==27 and frozen==sources(), "incomplete_coverage_or_drift")
    d.save("v20_extent",dict(scope="e97_dev",sources=frozen,base=baseline.SOURCE,
                             rows=rows,blind=False,board=False,accuracy_verified=False))


if __name__=="__main__":
    run()
