"""Score a numerical development prediction after provenance and graph validation."""
from argparse import ArgumentParser
import json

from predict_gram import d, directory, previous, sha, code, tr, gram, METHODS, write


def verify(run, seal):
    path = directory(run)/"predictions.json"
    marker = path.with_suffix(".sha256")
    d.require(path.resolve()==path and marker.resolve()==marker and
              sha(path)==marker.read_text("ascii").strip()==seal,"invalid_digest")
    frozen = json.loads(path.read_bytes())
    d.require(frozen["source"]==code() and frozen["kind"]=="v20_numeric_gram"
              and frozen["methods"]==list(METHODS) and frozen["checked_exposures"]==216
              and frozen["development_only"] and not any(frozen[k] for k in
              ("operator_confirmed","current_pixels_rechecked","publishable","blind","board")),
              "not_offline_registration")
    baseline, graph, cam = previous(frozen["prior"],frozen["prior_sha256"])
    rows = frozen["rows"]
    d.require(set(rows)==set(baseline) and len(rows)==27, "incomplete_roster")
    for uid,row in rows.items():
        d.require(baseline[uid]==row["refine"] and sorted(graph[uid])==row["support"],
                  "graph_or_control_changed")
        for method in gram.ARMS:
            answer = row[method]
            if row["decision"][method]=="used":
                d.require("dims" in answer and row["support"] and
                          tr.shape(answer,cam)==answer, "unregistered_result")
                model, shift = gram.support(baseline[uid],answer["dims"],cam)
                d.require(shift<=gram.MAX_MOVE_PX and d.np.isclose(shift,row["shift_px"][method])
                          and d.np.allclose(model["corners"],answer["corners"]), "invalid_motion")
            else:
                d.require(answer==row["refine"],"different_fallback")
    return rows


def envelope(rows, evaluated, limits):
    """Necessary axis-wise feasibility of any within-observation estimator.

    Pure post-hoc upper bound. No candidate, method, or grouping is returned.
    """
    np = d.np
    counts = dict(targets=0, outputs=0, possible_sides=0, possible_four=0,
                  impossible_axis=[0,0,0], low=[0,0,0], high=[0,0,0])
    for item in evaluated:
        if item["role"]=="empty":
            continue
        counts["targets"] += 1
        uid = item["source"]
        model = rows[uid]["refine"]
        if "dims" not in model:
            continue
        counts["outputs"]+=1
        goal = np.array(item["refine"]["truth"][:3])
        reach = [uid,*rows[uid]["support"]]
        spans = np.stack([rows[k]["refine"]["dims"] for k in reach])
        cap = limits[item["tier"]]*.01
        low, high = spans.min(0)/goal, spans.max(0)/goal
        for i in range(3):
            counts["low"][i] += int(high[i] <= 1.-cap)
            counts["high"][i] += int(low[i] >= 1.+cap)
            counts["impossible_axis"][i] += int(high[i]<=1.-cap or low[i]>=1.+cap)
        compatible = (high>1.-cap).all() and (low<1.+cap).all()
        counts["possible_sides"] += int(compatible)
        if compatible:
            out_min = np.maximum(low,1.-cap).prod()
            out_max = np.minimum(high,1.+cap).prod()
            counts["possible_four"] += int(out_min < 1.+cap and out_max > 1.-cap)
    return counts


def main(run, seal):
    rows = verify(run,seal)
    import grade
    from field_lab_score import LIMITS
    graded = grade.evaluate(rows,METHODS)
    bounds = envelope(rows,graded,LIMITS)
    print("axis-wise envelope upper bound",bounds)
    summary = dict(envelope=bounds)
    labels = [r for r in graded if r["role"]!="empty"]
    for method in METHODS:
        def passed(row):
            return row[method]["pass_sides"]
        ok = [r for r in labels if "estimate" in r[method]]
        values = [r[method]["rel_pct"][:4] for r in ok]
        successes = [r for r in labels if passed(r)]
        group = dict(outputs=len(ok), targets=len(labels), sides=len(successes),
                     four=sum(max(r[method]["rel_pct"][:4])<LIMITS[r["tier"]] for r in ok),
                     gains=sum(not r["refine"]["pass_sides"] for r in successes),
                     losses=sum(r["refine"]["pass_sides"] and not passed(r) for r in labels),
                     false=sum(r[method]["false"] for r in graded if r["role"]=="empty"),
                     quartiles=d.np.percentile(values,[50,90],axis=0),
                     by_tier={str(k):sum(r["tier"]==k for r in successes) for k in LIMITS})
        print(method,group)
        summary[method]=group
    write(directory(run)/"score.json", dict(prediction_sha256=seal, aggregate=summary,
          development_only=True, independent_objects=False, publishable=False, real_time=False))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("seal")
    main(**vars(parser.parse_args()))
