"""Score sealed pose measurements and their repetition estimates.

Always count a declined measurement in the denominator. A summary reports
three spans and volume only. Repeated distance is deliberately undefined.
"""
import argparse
import json
from pathlib import Path
from collections import Counter

import rotation as rot
from rotation import measure, pivot, multiview as mv, np, digest, require, write, sim
from geometry_v11.quality import replicate
from hd_score import score, LIMIT

ARMS = ["median", "aspect"] + [mode+suffix for mode in ("shape", "upright", "pivot")
                               for suffix in ("", "_update")]


def estimate(rows):
    cam = rows[0]["cam"]
    require(len(rows) == 3 and all(t["cam"] == cam for t in rows), "profile")
    choices = {}
    try:
        require(all(x["model"] for x in rows), "missing_observation")
        items = []
        for row in rows:
            item = replicate.Measurement.read(row["model"], cam)
            mv.novelty(items, item)
            items.append(item)
        summary = mv.summarize(items, [x["model"]["corners"] for x in rows], cam)
        choices["median"] = dict(dims=summary["median_mm"], compatible=summary["show_model"],
                                 proof=summary["projection"])
        a = summary["aspect_check"]
        choices["aspect"] = dict(dims=a["spans_mm"], compatible=a["projection"]["compatible"],
                                 proof=a["projection"])
        require(all("factors" in r for r in rows), "no_numeric_observation")
        visits = [pivot.Factors.restore(r["factors"], cam) for r in rows]
    except measure.NUMERIC as exc:
        return {k:choices.get(k,dict(reason=str(exc))) for k in ARMS}
    for name in ARMS[2:]:
        try:
            s = pivot.solve(visits, cam, mode=name.split("_")[0], correct=name.endswith("_update"))
            choices[name] = dict(dims=s["dims"], compatible=s["compatible"], proof=s["projection"])
        except measure.NUMERIC as exc:
            choices[name] = dict(reason=str(exc))
    return choices


def metric(item, result):
    if item.form == "empty":
        return dict(false_positive=result.get("compatible", False))
    out = dict(returned=bool(result.get("compatible")), sides=False, four=False)
    if "dims" in result:
        scale = np.asarray(result["dims"])/sim.DIMS[item.form]
        err = 100.*abs(np.r_[scale, np.prod(scale)]-1.)
        require(np.isfinite(err).all(), "invalid_dimensions")
        if out["returned"]:
            out.update(sides=bool(max(err[:3])<LIMIT[item.distance]),
                       four=bool(max(err)<LIMIT[item.distance]), errors_pct=err.tolist())
        else:
            out["diagnostic_pct"] = err.tolist()
    return out


def tally(items):
    counts = {}
    for key in ARMS:
        rows = [r["scores"][key] for r in items if r["form"]!="empty"]
        err = [r["errors_pct"] for r in rows if r["returned"]]
        counts[key] = dict(n=len(rows), reported=len(err), sides=sum(r["sides"] for r in rows),
                           four=sum(r["four"] for r in rows),
                           volume_p50=float(np.median(err, axis=0)[3]) if err else None,
                           false=sum(r["scores"][key].get("false_positive", False) for r in items))
    return counts


def grade(data, roster):
    trials = []
    require(len(roster)*3==len(data), "incomplete groups")
    for i, (group,mode,_) in enumerate(roster):
        rows=data[i*3:i*3+3]
        predictions=estimate(rows)
        require(all(row["cam"]==sim.camera(mode) for row in rows), "wrong_camera")
        items=[dict(score(obj, row["model"]), reason=row["reason"])
               for obj,row in zip(group,rows,strict=True)]
        ratings={k:metric(group[0],p) for k,p in predictions.items()}
        trials.append(dict(form=group[0].form, d=group[0].distance, mode=mode, singles=items,
                           scores=ratings, results=predictions))
    counts = tally(trials)
    singles = [item for r in trials if r["form"]!="empty" for item in r["singles"]]
    single = dict(n=len(singles), reported=sum("errors_pct" in t for t in singles),
                  sides=sum(t["pass_sides"] for t in singles), five=sum(t["pass_all"] for t in singles),
                  reasons=dict(Counter(t["reason"] for t in singles)),
                  false=sum(t["false_positive"] for r in trials if r["form"]=="empty"
                            for t in r["singles"]))
    print("independent", single)
    for k in ARMS:
        print(k, counts[k])
    return dict(groups=trials, total=counts, single=single)


def run(name, seal):
    folder=rot.compare.folder_name(name)
    source=folder/"predictions.json"
    require(digest(source)==seal, "unsealed observations")
    data=json.loads(source.read_bytes())
    require(data["sources"]==rot.sources() and not data["physical"] and not data["blind"],
            "changed_scope")
    out=grade(data["rows"],list(rot.plan(data["batch"])))
    out.update(seal=seal, scorer=digest(Path(__file__)))
    print("SCORE",write(folder/"score.json",out))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("trial")
    p.add_argument("seal")
    a = p.parse_args()
    run(a.trial, a.seal)
