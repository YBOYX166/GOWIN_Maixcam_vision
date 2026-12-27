"""Local synthetic 720p work products. Never follow indirect output paths."""

from pathlib import Path
import re, sys, json
from hashlib import sha256
from os import fsync

HERE = Path(__file__).resolve().parent
VERIFY = HERE.parent
ROOT = VERIFY.parents[1]
OUT = ROOT / ".sim_out" / "v20" / "in_motion"
sys.path[:0] = [str(VERIFY / "movie"), str(VERIFY)]
import movie_reader as mr
from movie_reader import require, path, digest, read, text, np


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def output(name, *, create=False):
    ensure(type(name) is str and re.fullmatch(r"[a-z][a-z0-9_]{1,30}", name), "output_label")
    d = path(OUT, name)
    if create:
        d.mkdir(exist_ok=False, parents=True)
    ensure(d.is_dir() and d.resolve() == d and d.parent == OUT, "no_new_output")
    return d


def frozen(file, stamp):
    ensure(
        type(stamp) is str
        and re.fullmatch(r"[a-f0-9]{64}", stamp)
        and file.resolve() == file
        and file.is_file()
        and file.is_relative_to(OUT),
        "no_receipt",
    )
    body = file.read_bytes()
    ensure(sha256(body).hexdigest() == stamp, "wrong_binding")
    return json.loads(body)


def save(where, name, obj):
    d = path(where, name)
    ensure(where.parent == OUT and where.resolve() == where, "bad_area")
    body = json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False).encode(
        "utf-8"
    )
    with d.open("xb") as f:
        f.write(body)
        f.flush()
        fsync(f.fileno())
    h = sha256(body).hexdigest()
    ensure(digest(d) == h, "changed_during_write")
    return h


def versions(*paths):
    paths = set(paths)
    paths.update([Path(__file__), Path(mr.__file__)])
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if not f:
            continue
        p = Path(f)
        if p.suffix == ".py" and p.is_relative_to(ROOT / "software/host_pc"):
            paths.add(p)
    ensure(
        all(p.is_file() and p == p.resolve() and p.is_relative_to(ROOT) for p in paths),
        "file_binding",
    )
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(paths)}


def unchanged(book):
    ensure(type(book) is dict and len(book) > 3, "empty_sources")
    for key, h in book.items():
        f = ROOT / key
        ensure(
            f.is_relative_to(ROOT / "software/host_pc") or f.is_relative_to(VERIFY),
            "wrong_code_scope",
        )
        ensure(
            f.is_file()
            and f.resolve() == f
            and f.suffix in (".py", ".js", ".cpp")
            and digest(f) == h,
            "changed_code_" + f.name,
        )


def basis(meta):
    # Do not persist camera frames or the optical owner's plan.
    return {
        k: meta[k]
        for k in (
            "source",
            "fps",
            "grid_sha",
            "first_index",
            "frame_count",
            "synthetic",
            "physical",
            "blind",
            "rtl_continuous",
            "cam",
        )
    }


def signals(frame):
    return ((frame["left"] >> 4) * 17, frame["disp_q"].copy(), frame["conf"] & 0x92)


def pulses(file, stamp, *, full=True):
    """Reconstruct each pulse from a sealed trace. Every refusal is retained."""
    doc = frozen(file, stamp)
    ensure(not full or doc["shard"] is None, "partial_data")
    meta = mr.info(doc["suite"], doc["source"], shard=doc["shard"])
    ensure(doc["basis"] == basis(meta) and doc["metric_authorized"] is False, "input_mismatch")
    unchanged(doc["versions"])
    from geometry_v11.v20.auto_pose.timeline import Timeline, Decision

    log = Timeline(meta["cam"])
    ensure(len(doc["timeline"]) == meta["frame_count"], "incomplete_trace")
    for seq, (i, s, v) in enumerate(doc["timeline"], meta["first_index"] + 1):
        ensure(type(i) is int and seq == i and type(v) is int and type(s) is str, "timeline_order")
        triple = log._observe(Decision(seq, s, 0, s == "request", s in ("request", "held")))
        ensure(triple == (seq, s, v), "timeline_transition")
    ensure(log.snapshot() == doc["session"] and log.failure is None, "events_changed")
    return doc, meta
