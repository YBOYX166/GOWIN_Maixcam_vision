"""Independent E97 scoring after the centre prediction is sealed."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from center_fit import (req, bindings, ARMS, np, d, directory, room, sha, info, PREVIOUS,
                        ungraded, write, relocate)


def verify(run, digest):
    room()
    src = directory(run)/"predictions.json"
    receipt = src.with_suffix(".sha256")
    req(sys.flags.no_user_site and ungraded() and np.__version__ == "1.26.4", "isolated")
    req(src.resolve() == src and receipt.resolve() == receipt and
        sha(src) == digest == receipt.read_text("ascii").strip(), "unbound")
    doc = json.loads(src.read_bytes())
    req(doc["scope"] == "e97_dev" and doc["experiment"] == "internal_crossing" and
        doc["sources"] == bindings() and doc["arms"] == list(ARMS) and
        doc["prior"] == list(PREVIOUS) and doc["checked"] == 216 and
        not doc["publishable"] and not doc["blind"], "different_sources")
    prior, _, cam = info.previous(*PREVIOUS)
    rows = doc["rows"]
    req(len(rows) == len(prior) == 27 and set(rows) == set(prior), "roster")
    for key, row in rows.items():
        a, b, c = [row[k] for k in ARMS]
        req(a == prior[key] and ("dims" in a or "dims" not in b), "changed_reference")
        for arm in ARMS:
            info.tr.shape(row[arm], cam)
        compare = relocate(a, b, cam)
        req(set(compare) == set(c) and compare.get("reason") == c.get("reason"), "changed_state")
        if "dims" in c:
            req(np.allclose(compare["corners"], c["corners"], atol=1.e-6, rtol=0) and
                np.allclose(b["xyz"], c["xyz"], atol=1.e-6, rtol=0), "not_translation")
    req(ungraded() and sha(src) == digest, "changed_predictions")
    return rows


def main(run, digest):
    rows = verify(run, digest)
    import grade
    req(Path(grade.__file__).resolve() == d.DRIVER/"grade.py", "wrong_grader")
    records = grade.evaluate(rows, ARMS)
    from field_lab_score import LIMITS
    score = {}
    for arm in ARMS:
        boxes = [r for r in records if r["role"] != "empty"]
        measured = [r for r in records if r["role"] == "measured"]
        supported = [r for r in measured if "estimate" in r[arm]]
        pair = {}
        for cmp in ("refine",arm):
            if supported:
                pct = [r[cmp]["rel_pct"][-1] for r in supported]
                pair[cmp] = dict(median_p90_pct=np.percentile(pct,[50,90]).tolist(),
                                 passed=sum(int(e<r[cmp]["limit_pct"]) for e,r in
                                            zip(pct,supported,strict=True)))
        score[arm] = dict(models=sum("estimate" in r[arm] for r in boxes),
                          sides=sum(int(r[arm]["pass_sides"]) for r in boxes),
                          four=sum(int(r[arm]["pass_sides"] and
                                       r[arm]["rel_pct"][3]<LIMITS[r["tier"]]) for r in boxes),
                          empty=sum(int(r[arm]["false"]) for r in records if r["role"]=="empty"),
                          five=sum(int(r[arm]["pass_all"]) for r in measured),
                          measured_coverage=len(supported), same_coverage=pair)
    print(json.dumps(score, allow_nan=False))
    write(directory(run)/"summary.json",
          dict(aggregate=score, prediction=digest, blind=False, publishable=False,
               denominators=dict(boxes=21, measured=10, empty=6), peak_mib=room()))


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("digest")
    main(**vars(ap.parse_args()))
