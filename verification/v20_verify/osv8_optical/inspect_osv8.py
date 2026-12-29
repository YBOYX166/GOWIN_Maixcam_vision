"""Single-set, CPU-only OSV8 development workflow. No adapter or device access."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import sys

import read_pixels as reader
from read_pixels import grid, need, np, cv2
from prints import inspect_prints

HERE = Path(__file__).resolve().parent
OUTPUT = grid.ROOT/".sim_out/v20/osv8_optical"
SCOPE = dict(schema="osv8_local_prediction_v1", development=True, blind=False,
             hardware_depth=False, station_verified=False, transport_verified=False,
             metric_authorized=False, identity_verified=False, accuracy_verified=False,
             offline=True, accepted=False)
READERS = (reader.KIT/"v20/record.py", reader.KIT/"same_rig/field.py",
           Path(reader.collect.rig_audit.__file__), HERE.parent/"intake/osc9_geometry.py",
           HERE.parent/"intake/osc9_outline.py")


def dump(row):
    return json.dumps(row, separators=(",", ":"), sort_keys=True, ensure_ascii=True,
                      allow_nan=False).encode("ascii")


def inventory():
    # Do not bind unrelated UI edits or other in-flight experiments.
    from optical_solver import geometry
    base = grid.HOST/"geometry_v11"
    files = set(READERS)
    files.update(HERE/p for p in ("inspect_osv8.py", "read_pixels.py", "prints.py",
                                   "grid_replay.py", "optical_solver.py", "score_dev.py"))
    for mod in tuple(sys.modules.values()):
        if not getattr(mod, "__name__", "").startswith("geometry_v11.") or not getattr(mod, "__file__", ""):
            continue
        p = Path(mod.__file__).absolute()
        if p.suffix == ".py" and p.is_relative_to(base):
            files.add(p)
    need(Path(geometry.__file__).resolve() in files, "geometry_import_path")
    return {p.relative_to(grid.ROOT).as_posix(): grid._file(p) for p in sorted(files)}


def check_sources(snapshot):
    current = inventory()
    # A lazy import may have been triggered by the contents of the images.
    # Check every recorded source and reject a missing direct dependency.
    need(current.keys() <= snapshot.keys(), "missing_source")
    for key, digest in snapshot.items():
        p = grid.ROOT/key
        need(p.is_relative_to(grid.ROOT) and p == p.resolve() and p.suffix == ".py"
             and (key in current or p.is_relative_to(grid.HOST/"geometry_v11"))
             and grid._file(p) == digest, "changed_source")


def check_resources():
    """Leave headroom for foreground applications. Never run two CPU models."""
    import psutil
    need(psutil.virtual_memory().available > (3 << 30), "postpone_low_memory")
    need(not any(p.info["name"] and p.info["name"].lower() in (
        "trial.exe", "grid.exe", "pds.exe", "pds_shell.exe", "pds_cmd.exe")
        for p in psutil.process_iter(["name"])), "wait_for_other_job")


def run_prints(raw):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    rectified, valid = reader.corrected(raw)
    return inspect_prints(rectified, valid), rectified


def execute(raw, ctx):
    """No labels, paths or operator statements enter either solver."""
    from optical_solver import solve_optical
    print_report, rect = run_prints(raw)
    layers, trace = [], []
    for i, group in enumerate(raw):
        check_resources()
        out, stats = ctx.run(group)
        need(stats["frames"] == 8 and len(out) == 8 and stats["binding_sha256"] == ctx.seal
             and stats["depth_source"] == "E98_STOCK_VERILATOR"
             and stats["hardware_depth"] is stats["transport_verified"] is stats["accuracy_verified"] is False,
             "bad_depth_receipt")
        for j, frame in enumerate(out):
            for eye, key in enumerate(("left", "right")):
                need(np.array_equal(frame["raw_"+key], group[j, eye])
                     and np.array_equal(frame[key], rect[i, j, eye]), "misaligned_replay")
        layers.append(out)
        trace.append(stats)
        print("E98", i+1, "/ 4", flush=True)
    del rect
    check_resources()
    report = solve_optical(tuple(layers), ctx.cam, print_report)
    need(report["common"] is None and not any(report[k] for k in (
        "accepted", "accuracy_verified", "metric_authorized", "identity_verified",
        "hardware_depth", "station_verified", "transport_verified")), "check_offline_scope")
    return dict(geometry=report, traces=trace, binding_sha256=ctx.seal)


def destination(pixels):
    need(OUTPUT.resolve() == OUTPUT and len(pixels) == 64
         and all(x in "0123456789abcdef" for x in pixels), "destination")
    return OUTPUT / (pixels + ".json")


def predict(name):
    check_resources()
    before = inventory()
    ctx = grid.bind()
    shot = reader.load(name)
    target = destination(shot.pixels_sha256)
    need(not target.exists(), "already_predicted")
    record = execute(shot.raw, ctx)
    shot.verify(name)
    need(grid.bind().seal == ctx.seal, "binding_changed")
    after = inventory()
    need(before.items() <= after.items(), "source_changed")
    body = dump(dict(**SCOPE, **record, pixels_sha256=shot.pixels_sha256,
                     receipt_sha256=shot.receipt_sha256, sources=after))
    need(len(body) < 200000, "oversize_prediction")
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with destination(shot.pixels_sha256).open("xb") as dest:
        dest.write(body)
    return sha256(body).hexdigest()


def inspect(name):
    shot = reader.load(name)
    report, _ = run_prints(shot.raw)
    shot.verify(name)
    return dict(schema="osv8_print_review_v1", development=True, offline=True,
                source="32_osv8_pairs", grid_sha256=grid.GRID_SHA, report=report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name", help="One local set_ followed by its 16 lower-case hex digits")
    parser.add_argument("--predict", action="store_true", help="Use the prebuilt local E98 CPU model")
    args = parser.parse_args()
    if args.predict:
        print("SEALED", predict(args.name))
    else:
        print(dump(inspect(args.name)).decode("ascii"))
