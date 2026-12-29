"""Compare frozen observations against unchanged parent predictions and gates."""
from collections import Counter
import json
import sys


def counts(checks):
    return {key:dict(Counter(str(r.get(key,"absent")) for r in checks))
            for key in ("lines","repeat","physical")}


def vga(tag, seal):
    # Bootstrap the scoring interpreter's existing OpenCV path before
    # importing the optics module. Keep the scoring NumPy isolated.
    import grade_sides as g
    import line_run as job
    from predict_sides import np, sha, require, room, d, write, BRANCHES, METHODS, CONTROL
    p = g.p
    require(sys.flags.no_user_site and np.__version__ == "1.26.4" and p.parent.isolated(), "grading_env")
    room()
    folder = job.directory(d.ROOT,"vga",tag)
    src = folder/"predictions.json"
    sig = src.with_suffix(".sha256")
    require(src.resolve() == src and sig.resolve() == sig and sha(src) == seal ==
            sig.read_text(encoding="ascii").strip(), "not_frozen")
    data = json.loads(src.read_bytes())
    old, _, cam = p.parent.controls()
    sources = job.versions(p)
    salt = p.token(sources)
    require(data["salt"] == salt and data["source"] == sources and data["pairs"] == 216
            and data['scope'] == 'e97_development' and data['tag'] == tag and not data['synthetic']
            and data["parent"] == list(p.PARENT) and data["methods"] == list(METHODS)
            and all(data[k] == v for k,v in job.SCOPE.items()), "source_changed")
    rows = data["rows"]
    require(rows.keys() == old.keys(), "denominator_changed")
    for uid, row in rows.items():
        require(row == p.partition(folder, uid, salt, "pose"), "replaced_row")
        require(all(row[k] == old[uid][k] for k in CONTROL), "changed_control")
        for k in BRANCHES:
            require(p.tr.shape(row[k], cam) == row[k], "nonphysical")
            if row["choice"][k] != "used":
                require(row[k] == row["refine"], "fallback")
                continue
            require("dims" in row[k] and "dims" in row["refine"] and row["optical"] is True,
                    "no_original")
            if k == "fixed_volume":
                require(np.isclose(np.prod(row[k]["dims"]), np.prod(row["refine"]["dims"]),
                        rtol=1.e-10, atol=0.), "changed_volume")
            else:
                a = row["checks"]
                require(a["physical"] and a["two_faces"] and a["coherent_scale"] and
                        max(a["right_drift_px"], a["repeat_px"]) <= p.opt.MAX_DRIFT and
                        len(a["blocks"]) == 3 and sum(i >= 4 for i in a["blocks"]) >= 2,
                        "missing_support")
    require(sha(src) == seal and job.versions(p) == sources and p.parent.isolated(), "changed_input")
    result = g.report(rows)
    result["distribution"] = counts([r["checks"] for r in rows.values()])
    write(folder/"summary.json", dict(**job.SCOPE, tag=tag, input=seal, peak_mib=room(), **result))


def hd_score(tag, seal):
    import line_run as job
    from score_hd_sides import (source, a, hd, io, require, replay, evaluate, aggregate, REFERENCE)
    source.room()
    a.isolated()
    dest = job.directory(a.ROOT,"hd",tag)
    path = dest/"summary.json"
    src = dest/"predictions.json"
    require(not path.exists() and a.digest(src)==seal and src.resolve()==src, "prediction_digest")
    bundle = io.read(src)
    records = bundle["records"]
    require(bundle == dict(**job.SCOPE, scope="hd_A", synthetic=True, tag=tag, parent=source.PARENT,
                           arms=list(source.ARMS), records=records, source=job.versions(source))
            and set(records)==set(source.NAMES), "wrong_predictions")
    ledger = source.controls()
    frozen = {}
    for name, (row, bases, control) in ledger.items():
        r = records[name]
        require(r["source"] == control and len(r["observations"]) == 3, "wrong_source")
        models, reasons = source.proposals(bases, r["observations"], row["cam"])
        require(source.token((models, reasons)) == r["commitment"], "changed_candidate")
        frozen[name] = models, reasons
    checks = replay(ledger, frozen)
    a.isolated()
    require(a.digest(dest/"predictions.json") == seal and job.versions(source) == bundle["source"]
            and a.digest(source.OLD/"manifest.json") == source.PARENT, "changed_replay")
    # First access to custodial metadata and the old numerical reference.
    import assess
    ref = source.OLD/"diagnostics.json"
    require(a.digest(ref) == REFERENCE, "wrong_A_score")
    prior = io.read(ref)
    require(prior["input"] == source.PARENT and prior["diagnostic_only"], "wrong_A_input")
    groups = {}
    for suite in a.SUITES:
        labels = assess.schedule(suite)
        for name, item in ledger.items():
            if item[0]["suite"] == suite:
                groups[name] = evaluate(item, frozen[name], bundle["records"][name],
                                        checks[name], labels, prior["results"][name])
    total = aggregate(groups)
    distribution = counts([obs["support"] for r in bundle["records"].values() for obs in r["observations"]])
    source.room()
    require(a.digest(dest/"predictions.json") == seal and job.versions(source) == bundle["source"],
            "prediction_changed")
    report = dict(**job.SCOPE, synthetic=True, parent=source.PARENT, input=seal, reference=REFERENCE, groups=groups, total=total,
                  axes=["L","W","H","V","rig_range"], policy="diagnostic_only_original_authority",
                  peak_mib=a.peak(), distribution=distribution)
    a.write(path, io.text(hd._plain(report)))
    print(io.text(hd._plain(total)))
    print("SCORE", tag, a.digest(path), "peak MiB", a.peak())


if __name__ == "__main__":
    mode, tag, seal = sys.argv[1:]
    {"vga":vga, "hd":hd_score}[mode](tag,seal)
