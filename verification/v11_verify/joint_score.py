"""Score the completed prediction seal against the development gauge only."""
import argparse
import re
from dev_pixels import get, sha, store, require, stamp, np, Path
from field_receipts import local, session
import field_lab_score as lab
import studio_history as history
from joint_predict import SESSION, METHODS, versions
from geometry_v11 import measure


def sealed(name, *, archived_e97=False):
    require(re.fullmatch(r"joint_fit_\d{8}_\d{6}_\d{6}\.json", name), "prediction ID")
    root = session(SESSION)
    path = local(root/"diagnostics"/name)
    digest = sha(path)
    data = get(path)
    current = versions()
    sources_ok = data["source"] == current
    if archived_e97:
        # Read only the established development roster. The migrated runner's
        # single edit is the new project path to the six geometry modules.
        from e97_archive import same_lab, same_inputs, same_engine
        saved = data["source"]
        sources_ok = (name == history.JOINT_PRED and digest == history.JOINT_SHA
                      and set(saved) == set(current) == {"previous", "runner", "archive", "engine"}
                      and (saved["runner"], current["runner"]) == (
                          "75cca758975df628f2378313527336aeeab3b4e6974eadaa77a86e128d240f1d",
                          "1f63a5d63432bd20647b9804911c00b60507d0455547c328626bbb301916f18e")
                      and saved["archive"] == current["archive"] and same_engine(saved, current)
                      and same_lab(saved["previous"], current["previous"]))
    require(get(local(path.with_suffix(".seal.json"))) == dict(sha256=digest, methods=list(METHODS))
            and sources_ok and data["development_only"] and
            not data["blind_opened"] and not data["accuracy_verified"] and
            data["methods"] == list(METHODS), "unverified prediction")
    base, old, early, table, dims, empty, origin = lab.verify(
        history.SESSION, history.PREDICTIONS, history.AUDIT, history.PRIOR, history.TRANSFER,
        archived_e97=archived_e97)
    if archived_e97:
        report = local(root/"diagnostics"/history.REPORT)
        require(sha(report) == history.SCORE_SHA and same_inputs(get(report)["inputs"], origin),
                "changed development reference")
    require(base == root and set(data["rows"]) == set(old), "mismatched roster")
    raw = get(local(base/"diagnostics"/history.PREDICTIONS))
    camera = raw["camera"]["bound"]
    for key, v in data["rows"].items():
        require(v["sensor_sha256"] == old[key]["sensor_sha256"], "input mismatch")
        for method in METHODS:
            box = v[method]
            if "dims" in box:
                check = measure.geometry(box["dims"], box["corners"], camera, box["xyz"])
                require(all(np.allclose(box[q], check[q]) for q in
                            ("volume_cm3", "rig_range_mm", "dims", "left", "right"))
                        and box["accuracy_verified"] is False and "reason" not in box, "invalid geometry")
            else:
                require(bool(box["reason"]), "missing result")
        before, now = old[key]["combined"], v["previous"]
        require(before.get("reason") == now.get("reason") and
                (("dims" not in before and "dims" not in now) or
                 np.allclose(before["corners"], now["corners"], atol=.001)),
                "previous path did not reproduce")
    origin.update(joint_prediction=name, joint_sha=digest, joint_score=sha(Path(__file__)))
    return data["rows"], early, table, dims, empty, origin


def score(name):
    records, early, table, sizes, empty, origin = sealed(name)
    rows = []
    for key, values in records.items():
        if key in empty:
            continue
        if key in early:
            tier, obj, _ = early[key]["key"]
            scores = {tag: lab.dimensional(tier, sizes[obj], values[tag]) for tag in METHODS}
            role = "earlier"
        else:
            tier = int(table[key]["dist_tier_mm"])
            scores = {tag: lab.score_item(table[key], values[tag]) for tag in METHODS}
            role = "measured"
        rows.append(dict(id=key, tier_mm=tier, partition=role, ms=values["ms"], **scores))
    summary = {}
    for role in ["measured", "earlier"]:
        subset = [row for row in rows if row["partition"] == role]
        summary[role] = {}
        for tag in METHODS:
            s = lab.summarized(subset, [records[k] for k in sorted(empty)], tag)
            summary[role][tag] = s
            print(role, tag, s["candidates"], s["pass_sides"], s.get("pass_all"), s["false"],
                  lab.fmt(s.get("median_pct", [])))
    output = local(session(SESSION)/"diagnostics"/("joint_compare_"+stamp()+".json"))
    digest = store(output, dict(summary=summary, rows=rows, sources=origin, development_only=True,
                                accuracy_verified=False, blind_opened=False))
    print(output.name, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prediction")
    score(parser.parse_args().prediction)
