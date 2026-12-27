"""Post-seal grading of numerically reconstructed directional information."""
from argparse import ArgumentParser
import json

from predict_directions import previous, d, sha, directory, write, tr, opt, METHODS, version


def verify(run,seal):
    path = directory(run)/"predictions.json"
    marker = path.with_suffix(".sha256")
    d.require(path.resolve()==path and marker.resolve()==marker and sha(path)==seal==
              marker.read_text("ascii").strip(), "invalid_digest")
    packet = json.loads(path.read_bytes())
    d.require(packet["kind"]=="v20_leverage" and packet["source"]==version()
              and packet["methods"]==list(METHODS) and packet["development_only"] and
              not any(packet[k] for k in ("read_exposures","current_pixels_rechecked",
                                           "blind","board","publishable")), "invalid_source")
    baseline, graph, cam = previous(packet["prior"],packet["prior_sha256"])
    rows = packet["rows"]
    d.require(len(rows)==27 and set(rows)==set(baseline), "bad_roster")
    for uid, row in rows.items():
        d.require(row["refine"]==baseline[uid] and row["support"]==sorted(graph[uid]),
                  "changed_direct_graph")
        for k in opt.ARMS:
            if row["reasons"][k]!="used":
                d.require(row[k]==baseline[uid], "unverified_fallback")
                continue
            checked, shift = opt.gram.support(baseline[uid],row[k]["dims"],cam)
            d.require(row["support"] and tr.shape(row[k],cam)==row[k] and
                      d.np.allclose(checked["corners"],row[k]["corners"]) and
                      d.np.isclose(shift,row["shifts"][k]), "support_failed")
    return rows


def main(run,seal):
    rows = verify(run,seal)
    import grade
    from field_lab_score import LIMITS
    evaluated = grade.evaluate(rows,METHODS)
    targets = [r for r in evaluated if r["role"]!="empty"]
    out = {}
    for k in METHODS:
        errors = [r[k]["rel_pct"][:4] for r in targets if "rel_pct" in r[k]]
        passes = [r for r in targets if r[k]["pass_sides"]]
        out[k] = dict(total=len(targets), outputs=len(errors), sides=len(passes),
                      four=sum(r[k]["rel_pct"][3]<LIMITS[r["tier"]] for r in passes),
                      tight=sum(r[k]["tight"] for r in targets),
                      all5=sum(r[k]["pass_all"] for r in targets if r["role"]=="measured"),
                      gains=sum(not r["refine"]["pass_sides"] for r in passes),
                      losses=sum(not r[k]["pass_sides"] and r["refine"]["pass_sides"] for r in targets),
                      median_p90=d.np.percentile(errors,[50,90],axis=0),
                      false=sum(r[k]["false"] for r in evaluated if r["role"]=="empty"),
                      by_tier={str(t):sum(r["tier"]==t for r in passes) for t in LIMITS})
        print(k, out[k])
    write(directory(run)/"score.json", dict(prediction_sha256=seal, aggregate=out, publishable=False,
          independent_objects=False, development_only=True, board=False))


if __name__=="__main__":
    p = ArgumentParser()
    p.add_argument("run")
    p.add_argument("seal")
    main(**vars(p.parse_args()))
