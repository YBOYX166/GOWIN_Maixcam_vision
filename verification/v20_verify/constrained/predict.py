"""All predictions before any scoring. Exactly the three public development suites."""
from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter
import os
import sys
import psutil

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "material_set"), str(HERE.parent / "shift_set")]
import shift_reader as mobile
import material_reader
from shift_reader import io, require, ROOT, np, digest, write, wire
from geometry_v11.v20 import constrained as work, hd

SUITES = dict(
    shift_walk="73ab71443440643fe181b8a982e03205b951cb5247ac7fce28cd087685a10025",
    material_mid="2dcd4dabc9f78191a848255eb506a2115505d587f59158707428a37219545194",
    material_ready="6495c31d150ed7c5f7d73fc1dac3a9038d131adcdfd67eb5e8069f0ddb819472",
)


def peak():
    mb = psutil.Process().memory_info().peak_wset / (1024**2)
    require(mb < 400, "working_set_budget")
    return round(mb, 2)


def sources():
    files = {Path(m.__file__).resolve() for m in (io, material_reader, mobile)}
    files.update(HERE.glob("*.py"))
    files.update({HERE.parent / "shift_set" / "shift_grade.py",
                  HERE.parent / "material_set" / "material_grade.py"})
    for m in list(sys.modules.values()):
        location = getattr(m, "__file__", None)
        if location:
            f = Path(location)
            if f.suffix == ".py" and f.is_relative_to(ROOT / "software/host_pc"):
                files.add(f)
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(files)}


def isolated():
    blocked = {"shift_motion", "shift_grade", "shift_stage", "recipe", "radiance", "stage",
               "grade", "material_grade", "print_grade"}
    require(not any(n.rsplit(".", 1)[-1] in blocked for n in sys.modules), "prediction_only")


def inputs(suite):
    require(suite in SUITES, "non_development_source")
    reader = mobile if suite == "shift_walk" else material_reader
    for i, original, c, key in reader.load(suite, SUITES[suite]):
        frames = tuple(np.asarray(f) for f in original)
        require(len(frames) == 11 and all(not a.flags.writeable and np.shares_memory(a, b)
                for a, b in zip(frames, original, strict=True)), "native_read_only")
        yield i, frames, c, key
        del frames, original


def prepare(suite):
    visits, draft, tags, elapsed = [], [], [], 0.
    cam = None
    for i, f, c, tag in inputs(suite):
        if cam is None:
            cam = c
        require(i == len(tags) and tag not in tags and c == cam, "slot_integrity")
        tags.append(tag)
        start = perf_counter()
        raw = work.prepare(f[:8], c)
        if i % 4 == 3:
            draft[-1]["control"] = raw.describe()
            elapsed = 0.
        else:
            visits.append(raw)
            if len(visits) == 3:
                trial = work.freeze(visits, confirmed=True, same_support=True, ablate=True)
                t = elapsed + perf_counter()-start
                draft.append(dict(frozen=trial.payload.decode("utf-8"), digest=trial.digest,
                                  fit_ms=round(t*1000., 2)))
                visits.clear()
                print(suite, len(draft), "frozen", trial.digest[:12], round(t, 2),
                      "s peak MiB", peak(), flush=True)
            elapsed += perf_counter()-start
        del f, raw
    require(len(tags) == (4 if suite == "shift_walk" else 12)
            and not visits and len(draft)*4 == len(tags), "incomplete")
    return dict(suite=suite, source=SUITES[suite], slots=tags, cam=cam, groups=draft)


def evaluate(row):
    # A separate, integrity-checked pass. Only OSH4 LIVE fields are copied.
    live = []
    cam = row["cam"]
    for i, f, c, tag in inputs(row["suite"]):
        require(row["slots"][i] == tag and c == cam, "slot_changed")
        pairs = [(k["disp_q"].copy(), k["conf"] & wire.CONF_LIVE) for k in f[8:]]
        item = row["groups"][i//4]
        del f
        if i % 4 != 3:
            live.append(pairs)
            if len(live) == 3:
                plan = work.Plan(item["frozen"].encode("utf-8"), item["digest"])
                result = work.review(plan, live, independent=True)
                live.clear()
                item["decision"] = result
                print(row["suite"], i//4, "decision", result["detail"]["vetoes"],
                      "peak MiB", peak(), flush=True)
        else:
            proof = work._one(item["control"]["proposal"], c, work._fields(pairs, 3))
            item["empty_check"] = proof
    require(not live and all("empty_check" in g and "decision" in g for g in row["groups"]),
            "incomplete_checks")


def predict(output):
    dest = mobile.dest(output)
    require(not dest.exists(), "fresh_prediction_required")
    isolated()
    versions = sources()
    rows = [prepare(key) for key in SUITES]
    for record in rows:
        evaluate(record)
    isolated()
    require(versions == sources(), "source_changed")
    index = dict(synthetic=True, physical=False, blind=False, suites=SUITES, versions=versions,
                 trials=[], peak_mib=peak())
    dest.mkdir()
    for row in rows:
        for i, item in enumerate(row["groups"]):
            name = row["suite"] + "_" + str(i) + ".json"
            path = dest / name
            record = {k:v for k,v in row.items() if k != "groups"}
            data = json.dumps(hd._plain(dict(index=i, **record, **item)),
                              allow_nan=False, sort_keys=True, separators=(",", ":"))
            require(len(data) < 260000, "metadata_limit")
            write(path, data)
            index["trials"].append([name, digest(path)])
    manifest = dest / "manifest.json"
    write(manifest, io.text(index))
    print("SEALED", output, digest(manifest), index["peak_mib"], "MiB", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("output")
    predict(**vars(parser.parse_args()))
