"""Try independent optical bands only when ordinary line recovery declined."""

from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
import angles as a
import withhold as hide
from angles import rot, compare, hd, measure, require, recover
from geometry_v11.v20.recover import band, rim
from geometry_v11.v20.resection import ends


def version():
    extras = (Path(__file__), Path(band.__file__), Path(rim.__file__), Path(ends.__file__))
    return dict(
        hide.version(), **{p.relative_to(rot.d.core.ROOT).as_posix(): a.digest(p) for p in extras}
    )


def previous(name, seal):
    original = a.sealed(name, a.LOCKS[name])
    local = name == "native"
    key = "reserved_view.json" if local else "recovery.json"
    run, stamp = seal
    prior = a.capture(run, key, stamp)
    if local:
        require(
            prior["source"] == a.LOCKS[name]
            and prior["version"] == hide.version()
            and len(prior["records"]) == 12
            and all(v != "ok" for v in prior["controls"].values()),
            "untrusted_ablation",
        )
    else:
        require(
            prior["source"] == name
            and prior["parent"] == a.LOCKS[name]
            and len(prior["tracks"]) == 22
            and prior["version"] == a.code(),
            "untrusted_trial",
        )
    return original, prior


def propose(frames, cam, past, log):
    t = perf_counter()
    try:
        box = rim.recover(frames, cam, past, confirmed=True, fixed=True, trace=log)
        log["reason"] = "ok"
        return box
    except measure.NUMERIC as exc:
        log["reason"] = str(exc)[:80]
    finally:
        log["seconds"] = round(perf_counter() - t, 3)


def select(group, index, query, frames, cam, log):
    pair = [s["branches"]["resection"] for j, s in enumerate(group) if j != index]
    require(rot.fingerprint(frames) == query["token"], "wrong_exposure")
    new = propose(frames, cam, pair, log)
    require(rot.fingerprint(frames) == query["token"], "mutated_source")
    if new is None:
        return None, None
    trial = [s["final"] if i != index else {"rim": new} for i, s in enumerate(group)]
    joint = a.result(trial, cam, True)
    if not joint["compatible"]:
        log["reason"] = joint["reason"]
        return None, None
    return new, joint


def controls(rows):
    tests = {}
    for query in (12, 0, 3, 6, 2):
        cam = rows[query]["cam"]
        f = a.get_frames("native", query, cam, rows[query]["token"])
        if query != 2:
            for start in (0, 3, 6):
                past = [r["branches"]["resection"] for r in rows[start : start + 2]]
                key = (
                    "empty" if query == 12 else "repeat" if start == query else "other_position"
                ) + f"_{query}_{start}"
                log = {}
                propose(f, cam, past, log)
                tests[key] = log["reason"]
        else:
            past = [r["branches"]["resection"] for r in rows[:2]]
            altered = list(f)
            for key, idx in (("missing_endpoint", [-1]), ("missing_depth", range(8))):
                for i in idx:
                    p = altered[i].copy()
                    p["disp_q"] = 0
                    p["conf"] = 0
                    p.flags.writeable = False
                    altered[i] = p
                log = {}
                propose(altered, cam, past, log)
                tests[key] = log["reason"]
        del f
    return tests


def run(name, run_id, sha, target):
    rot.cv2.setNumThreads(1)
    frozen = version()
    root = compare.folder_name(target)
    require(not root.exists(), "existing_directory")
    old, base = previous(name, (run_id, sha))
    source = old["pixels"]
    numerical = name != "native"
    comparisons = base["tracks"] if numerical else base["records"]
    results = []
    for i, record in enumerate(comparisons):
        master = record["assisted"] if numerical else record["joint"]
        entry = dict(joint=master, audit=None)
        results.append(entry)
        if master["compatible"]:
            continue
        start = 3 * i if numerical else i - i % 3
        group = source[start : start + 3]
        if numerical:
            absent = [j for j, row in enumerate(group) if not row["final"]]
            if len(absent) != 1:
                continue
            j = absent[0]
        else:
            j = i % 3
            require(record["ordinal"] == i, "hidden_pose_order")
        q = group[j]
        frames = a.get_frames(name, start + j, q["cam"], q["token"])
        trace = {}
        box, joint = select(group, j, q, frames, q["cam"], trace)
        del frames
        entry.update(ordinal=start + j, audit=trace)
        if joint:
            entry.update(proposal=box, joint=joint)
        print(
            i,
            trace["reason"],
            [(t.get("top"), t.get("facets"), t.get("band_support")) for t in trace.get("search", [])],
            flush=True,
        )
    bad = {} if numerical else controls(source)
    if not numerical:
        require(set(bad) == set(base["controls"]), "incomplete_challenges")
        print("accepted_controls", sum(v == "ok" for v in bad.values()))
    require(version() == frozen, "source_changed")
    root.mkdir()
    print(
        "RIM",
        target,
        rot.write(
            root / "rim.json",
            hd._plain(
                dict(
                    source=name,
                    parent=[run_id, sha],
                    code=frozen,
                    rows=results,
                    rejections=bad,
                    synthetic=True,
                    physical=False,
                    blind=False,
                )
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = ArgumentParser()
    for key in ("name", "run_id", "sha", "target"):
        p.add_argument(key)
    run(**vars(p.parse_args()))
