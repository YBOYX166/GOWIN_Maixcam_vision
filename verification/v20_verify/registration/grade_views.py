"""Grade a frozen E97 session. No image, descriptor or measurement-label export."""
from argparse import ArgumentParser
from itertools import combinations
import json

from predict import directory, sha, sources, tr, d, reg, METHODS, write


def verify(run, seal):
    path = directory(run)/"predictions.json"
    stamp = path.with_suffix(".sha256")
    d.require(path.resolve()==path and stamp.resolve()==stamp and sha(path)==seal==
              stamp.read_text("ascii").strip(), "prediction_digest")
    packet = json.loads(path.read_bytes())
    d.require(packet["kind"]=="v20_photometric_registration" and packet["source"]==sources()
              and packet["methods"]==list(METHODS) and packet["checked_exposures"]==216
              and packet["development_only"] and not any(packet[k] for k in
                      ("accuracy_verified","operator_confirmed","blind","board"))
              and not packet["fit"]["publishable"] and not packet["fit"]["operator_confirmed"],
              "prediction_provenance")
    rows = packet["rows"]
    d.require(len(rows)==27, "roster")
    for uid,row in rows.items():
        for method in METHODS:
            result = row[method]
            d.require(tr.shape(result, packet["camera"])==result, "altered_result")
            if method=="refine":
                continue
            base = row["refine"]
            if row["decision"][method]!="used":
                d.require(result==base, "silent_alternate")
                continue
            refs = row["reports"][method]["sources"]
            d.require("dims" in result and "dims" in base and uid not in refs and
                     len(refs)==len(set(refs)) and all("dims" in rows[k]["refine"] for k in refs)
                     and (bool(refs)==(method!="scale")), "invalid_target_or_reference")
    edges = packet["fit"]["candidate_edges"]
    d.require(len(edges)==packet["fit"]["pairs"]==len({frozenset(p) for p in edges})
              and all(len(set(p))==len(p)==2 and all("dims" in rows[k]["refine"]
              for k in p) for p in edges), "invalid_print_pairs")
    return rows, edges


def main(run, seal):
    rows, edges = verify(run,seal)
    # Ground truth is accessible only after checking the complete roster,
    # every publication decision, runtime source digests and external seal.
    import grade
    from field_lab_score import LIMITS
    evaluated = grade.evaluate(rows, METHODS)
    measured = [r for r in evaluated if r["role"]!="empty"]
    sizes = {r["source"]:r["refine"]["truth"][:3] for r in measured if "truth" in r["refine"]}
    matches = {frozenset(pair) for pair in edges}
    possible = {frozenset((a,b)) for a,b in combinations(sizes,2) if d.np.allclose(sizes[a],sizes[b])}
    checks = dict(empty=len(evaluated)-len(measured), candidate_edges=len(edges),
                  equal_size_edges=len(matches & possible), equal_size_pairs=len(possible),
                  equal_size_is_identity=False)
    print("after freeze, size-compatible pairs only",checks)
    for method in METHODS:
        def passed(r,tag):
            return bool(r[tag]["pass_sides"])
        def four(r):
            item = r[method]
            if "estimate" not in item:
                return False
            volume = d.np.prod(d.np.array(item["estimate"][:3])/item["truth"][:3])
            return passed(r,method) and abs(volume-1.)*100.<LIMITS[r["tier"]]
        def stats(pool):
            errors = [r[method]["rel_pct"][:4] for r in pool if "estimate" in r[method]]
            ranges = [r[method]["rel_pct"][-1] for r in pool if "estimate" in r[method]
                      and r["role"]=="measured"]
            return dict(total=len(pool), models=len(errors), sides=sum(passed(r,method) for r in pool),
                        four=sum(map(four,pool)), tighter=sum(r[method]["tight"] for r in pool),
                        all5=sum(bool(r[method].get("pass_all")) for r in pool if r["role"]=="measured"),
                        sides_volume_median_p90=d.np.percentile(errors,[50,90],axis=0).tolist() if errors else [],
                        distance_median_p90=d.np.percentile(ranges,[50,90]).tolist() if ranges else [])
        changed = [] if method=="refine" else [r for r in measured if
                   rows[r["source"]]["decision"][method]=="used"]
        linked = []
        for r in changed:
            for key in rows[r["source"]]["reports"][method]["sources"]:
                target = next(other for other in measured if other["source"] == key)
                linked.append(d.np.allclose(target["refine"]["truth"][:3],r["refine"]["truth"][:3]))
        gains = sum(passed(r,method) and not passed(r,"refine") for r in changed)
        losses = sum(not passed(r,method) and passed(r,"refine") for r in changed)
        false = sum(r[method]["false"] for r in evaluated if r["role"]=="empty")
        report = dict(total=stats(measured), applied=stats(changed), gains=gains, losses=losses,
                      applied_baseline_sides=sum(passed(r,"refine") for r in changed),
                      false=false, references=len(linked), unequal_label=sum(not v for v in linked),
                      roles={k:stats([r for r in measured if r["role"]==k])
                             for k in ("earlier","measured")},
                      by_interval={str(k):stats([r for r in measured if r["tier"]==k]) for k in LIMITS})
        print(method, report["total"], "applied",len(changed),"gain/loss",gains,losses,
              "foreign-sized",report["unequal_label"], "empty false",false)
        checks[method] = report
    write(directory(run)/"score.json",dict(prediction_sha256=seal, aggregate=checks,
          development_only=True, independent_objects=False, accuracy_verified=False,operator_confirmed=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("run")
    p.add_argument("seal")
    main(**vars(p.parse_args()))
