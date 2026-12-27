"""Prediction phase. The geometric solver sees only two eyes, Q6 and calibration."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import hd_scene as scene
from hd_scene import ROOT, cv2, np
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.v19 import burst_fast, precision_action
from geometry_v11.v20 import hd
from udp_contest_v9 import reliable

OUT = ROOT / ".sim_out" / "v20" / "geometry"
HERE = Path(__file__).resolve().parent
HOST = ROOT / "software" / "host_pc"
CORE = HOST / "geometry_v11"


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source():
    paths = [*HERE.glob("hd_*.py"), HOST / "udp_contest_v9.py", native.SOURCE]
    # Include the fit and numerical backends, excluding independent live
    # transport, multi-view and UI work in the same checkout.
    paths.extend(CORE.glob("*.py"))
    for folder in ("field_lab", "optics", "joint", "quality", "v19"):
        paths.extend((CORE / folder).glob("*.py"))
    paths.extend((CORE / "v20").glob("hd*.py"))
    for lib in (native.SO, burst_fast.MODULE):
        if lib.is_file():
            paths.append(lib)
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(paths))}


def fingerprint(frames):
    h = sha256()
    for f in frames:
        h.update(f)
    return h.hexdigest()


def write(path, data):
    # Refuse accidental replacement of a completed comparison.
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(data, output, allow_nan=False, ensure_ascii=False, sort_keys=True,
                  separators=(",", ":"))
        output.write("\n")
    return digest(path)


def predict(frames, cam):
    # The VGA reference receives the six intrinsics used by its original ABI.
    if frames[0].shape == (480, 640):
        model, trace = precision_action.reconstruct(frames, {k: cam[k] for k in measure.PARAMS})
    else:
        model, trace = hd.reconstruct(frames, cam)
    required = ("combined", "adjusted", "top", "facets", "source", "elapsed_ms", "solution",
                "timing_ms", "evidence_backend", "compact")
    result = dict(audit={k: trace[k] for k in required if k in trace}, box=model, camera=cam)
    if model is not None and frames[0].shape == (720, 1280):
        proof = hd.prepare_q6(cam, model)
        times, hits = [], 0
        for frame in frames:
            q = frame["disp_q"]
            valid = reliable(q, frame["conf"])
            start = perf_counter()
            ok = proof(q, valid)["ok"]
            times.append((perf_counter() - start) * 1000.)
            hits += int(ok)
        result["same_burst_probe"] = dict(times_ms=times, supported=hits)
    return result


def main(name):
    require(name.isascii() and name.replace("_", "").isalnum(), "run_name")
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=False)
    require(folder.resolve() == folder and not folder.is_symlink(), "redirected_run")
    cv2.setNumThreads(1)
    require(native.connect(), "build_native_rays_first")
    sealed = source()
    rows = []
    started = perf_counter()
    with (folder / "progress.jsonl").open("x", encoding="utf-8", newline="\n") as progress:
        for frames, cam in scene.sensors():
            key = fingerprint(frames)
            row = dict(pixel_sha256=key, **predict(frames, cam))
            require(key == fingerprint(frames), "input_mutation")
            rows.append(row)
            progress.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            progress.flush()
            if len(rows) % 6 == 0:
                print("sensor predictions", len(rows), "elapsed_s", round(perf_counter() - started, 1), flush=True)
            del frames
    require(len(rows) == len({item["pixel_sha256"] for item in rows}), "duplicate_input")
    require(sealed == source(), "mixed_solver_sources")
    sha = write(folder / "predictions.json", dict(type="analytic_hd", board=False, blind=False,
                simulated_q6=True, source=sealed, rows=rows, opencv=cv2.__version__,
                numpy=np.__version__, blas_threads=os.environ.get("OPENBLAS_NUM_THREADS")))
    print(folder.name, "prediction_sha256", sha, flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    main(parser.parse_args().run)
