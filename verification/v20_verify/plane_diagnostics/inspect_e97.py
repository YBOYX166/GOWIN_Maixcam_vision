"""One serial E97 exposure pass, no labels or model changes.

Only the frozen geometry supplies the common region of interest. The four
late images are held out for the *residual* test, not for the earlier box fit.
Never use these diagnostics to assert an independent accuracy certificate.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import psutil

HERE = Path(__file__).resolve().parent
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(HERE.parent/"edge_switch"), str(HERE.parent/"registration")]
import directed
import observations as stream
from directed import need, cov, np
from geometry_v11.v20 import axial_evidence, print_slant
from geometry_v11.quality import row_error
from geometry_v11 import support_profile

OUT = cov.ROOT/".sim_out/v20/plane_diagnostics"
SCOPE = dict(development_only=True, blind=False, board=False, physical_identity=False,
             publishable=False, metric_authorized=False, accuracy_verified=False)
MODULES = (directed, cov, stream, row_error, support_profile, axial_evidence, print_slant)


def stamps():
    paths = [Path(module.__file__) for module in MODULES] + [Path(__file__)]
    out = {}
    for p in paths:
        need(p.is_file() and p.resolve() == p and p.is_relative_to(cov.ROOT), "source_location")
        out[p.relative_to(cov.ROOT).as_posix()] = sha256(p.read_bytes()).hexdigest()
    return out


def compact(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=True,
                      allow_nan=False, separators=(",", ":")).encode("ascii")


def room():
    m = psutil.Process().memory_info()
    peak = getattr(m, "peak_wset", m.rss)/(1 << 20)
    need(peak < 290. and stream.memory() > 2.5, "postpone_low_ram")
    return round(peak, 2)


def check(report):
    need(type(report) is dict and report["diagnostic_only"] is True
         and report["metric_authorized"] is report["accuracy_verified"] is False
         and isinstance(report["status"], str) and "reason" in report
         and len(compact(report)) < 65536, "not_a_diagnostic")


def snapshot(frames):
    token = sha256()
    for f in frames:
        need(f.flags.c_contiguous and not f.flags.writeable, "not_readonly")
        token.update(f)
    return token.digest()


def observe(frames, model, cam):
    tag = snapshot(frames)
    a = axial_evidence.diagnose(frames, model, dict(cam), native=False)
    check(a)
    need(snapshot(frames) == tag and a["support_source"] == "e97_reconstructed", "support_scope")
    b = print_slant.diagnose(frames, model, dict(cam))
    check(b)
    need(snapshot(frames) == tag, "changed_samples")
    return dict(has_model=model is not None, axial=a, slant=b)


def replay():
    room()
    views, _ = cov.read()
    first = cov._sealed(*cov.FIRST)
    directed._guard(stream, first)
    base = stamps()
    plan, maps, cam = stream.tr.setup()
    need(cam == first["camera"] and plan.digest == cov._sealed(*cov.VGA)["grid_digest"],
         "wrong_e97_grid")
    seen, rows = set(), []
    for key, frames, camera in stream.samples():
        room()
        need(stream.ungraded() and key in first["rows"] and key not in seen and camera == cam
             and not maps.flags.writeable and np.array_equal(plan.plan, maps.ravel())
             and len(frames) == 8 and all(plan.check(f.tobytes()) == 0 for f in frames),
             "unverified_inputs")
        # Do not hand any table keys, dimensions or decisions to the methods.
        frozen = first["rows"][key]["refine"]
        model = {"corners": frozen["corners"]} if key in views else None
        row = observe(tuple(frames), model, cam)
        seen.add(key)
        rows.append(row)
        del frames
    need(len(rows) == 27 and sum(r["has_model"] for r in rows) == 19
         and seen == first["rows"].keys(), "changed_roll")
    directed._guard(stream, first)
    need(stamps() == base, "changed_sources")
    return dict(**SCOPE, sources=base, regions=cov.FIRST[1], roster=cov.VGA[1],
                exposures=216, reports=rows, peak_mib=room())


def main(tag):
    need(len(tag) == 2 and tag.isascii() and tag.isdecimal(), "number_expected")
    directory = OUT/tag
    need(directory.resolve() == directory and not directory.exists(), "fresh_output_required")
    result = replay()
    payload = compact(result)
    directory.mkdir(parents=True)
    with (directory/"observations.json").open("xb") as dest:
        dest.write(payload)
    for side in ("axial", "slant"):
        print(side, dict(Counter(row[side]["status"] for row in result["reports"])))
    print("PEAK", result["peak_mib"], "SEALED", sha256(payload).hexdigest())


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("tag")
    main(**vars(p.parse_args()))
