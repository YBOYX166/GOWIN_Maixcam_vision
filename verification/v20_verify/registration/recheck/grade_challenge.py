"""Independent assessment after geometric and image rechecks are sealed."""
from argparse import ArgumentParser
from collections import Counter

from validate_pixels import read, proposals, METHODS, version, d, write, directory


def verify(run,seal):
    packet = read(run,seal)
    d.require(packet["source"]==version() and packet["methods"]==list(METHODS)
              and packet["kind"]=="v20_registration_challenge" and packet["checked_exposures"]==216
              and packet["development_only"] and packet["current_pixels_rechecked"]
              and not any(packet[k] for k in ("blind","board","publishable","operator_confirmed")),
              "unverified_challenge")
    plan, _ = proposals(**packet["inputs"])
    rows = packet["rows"]
    d.require(len(rows)==27 and set(rows)==set(plan),"incomplete_roster")
    for uid,row in rows.items():
        intended = plan[uid]
        d.require(row["refine"]==intended["refine"],"modified_control")
        for name in METHODS[1:]:
            why = row["reasons"][name]
            previous = intended["reasons"][name]
            if why=="used":
                d.require(previous=="used" and row[name]==intended[name],"changed_candidate")
            else:
                d.require((why==previous or previous=="used" and why.startswith("pixel:"))
                          and row[name]==row["refine"], "changed_fallback")
    return rows


def main(run,seal):
    rows = verify(run,seal)
    import grade
    from field_lab_score import LIMITS
    graded = grade.evaluate(rows,METHODS)
    targets = [row for row in graded if row["role"]!="empty"]
    results = {}
    for k in METHODS:
        errors = [r[k]["rel_pct"][:4] for r in targets if "rel_pct" in r[k]]
        good = [r for r in targets if r[k]["pass_sides"]]
        measured = [r for r in targets if r["role"]=="measured"]
        decisions = Counter(r["reasons"][k] for r in rows.values()) if k!="refine" else {}
        sums = dict(n=len(targets),outputs=len(errors),sides=len(good),
                    four=sum(r[k]["rel_pct"][3]<LIMITS[r["tier"]] for r in good),
                    tighter=sum(r[k]["tight"] for r in targets),
                    all5=sum(r[k]["pass_all"] for r in measured),
                    false=sum(r[k]["false"] for r in graded if r["role"]=="empty"),
                    gains=sum(not r["refine"]["pass_sides"] for r in good),
                    losses=sum(r["refine"]["pass_sides"] and not r[k]["pass_sides"] for r in targets),
                    median_p90=d.np.percentile(errors,[50,90],axis=0),
                    by_tier={str(t):sum(r["tier"]==t for r in good) for t in LIMITS},
                    decisions=dict(decisions))
        results[k]=sums
        print(k,sums)
    write(directory(run)/"score.json",dict(prediction_sha256=seal,aggregate=results,
          development_only=True, publishable=False, independent_objects=False, board=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("run")
    p.add_argument("seal")
    main(**vars(p.parse_args()))
