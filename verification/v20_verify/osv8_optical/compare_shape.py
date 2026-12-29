"""VGA synthetic controls: the same art may be printed on a different box.

Direct print correspondence, closed support, and proportion conflict are
separate events. Even a consistent pair or cycle never identifies a carton.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import sys

if __package__:
    from . import compare_prints as base, panel_links, rim_extract, shape_witness, blind_rim
else:
    import compare_prints as base
    import panel_links
    import rim_extract
    import shape_witness
    import blind_rim


cv, np, need, walk = base.cv, base.np, base.need, base.walk
PAIRS = base.prints.PAIRS
PATHS = dict(mask=panel_links._mask_rim, edges=rim_extract.corners, strip=blind_rim.corners)


def predict(rect, valid, cal, rim):
    """No configuration of the box, tier, identity or scene type enters."""
    cv.setRNGSeed(0)
    report, matches, outlines = panel_links.inspect_outline(rect, valid, rim=rim)
    proof = base._summarize(report)
    witnesses = {i: shape_witness.estimate(a, b, cal) for i, (a, b) in outlines.items()}
    return assess(proof, matches, witnesses)


def assess(proof, matches, witnesses):
    pairs = []
    for i, j in PAIRS:
        row = matches.get((i, j))
        if row is None:
            pairs.append(dict(status="unmatched"))
            continue
        check = shape_witness.compare(witnesses.get(i), witnesses.get(j), row["faces"])
        need(not check["identity_verified"] and not check["metric_authorized"] and
             not check["accuracy_verified"] and check["advisory_only"] and
             check["veto"] == (check["status"] == "conflict"), "authority")
        pairs.append(dict(status=check["status"], faces=list(row["faces"]),
                          separation=check["mahalanobis2"]))
    counts = Counter(p["status"] for p in pairs)
    need(counts["unmatched"]+proof["supported_pairs"] == 3, "lost_attempt")
    # A matching pair with a conflict cannot seed a cycle. Never reselect
    # the face or run the other method as a fallback after this decision.
    usable = proof["cycle"] == "consistent" and counts["no_conflict"] == 3
    return dict(panel=proof, checks=pairs, uncontradicted_cycle=usable,
                shapes=[witnesses.get(i) for i in (1, 2, 3)],
                identity_verified=False, metric_authorized=False, accuracy_verified=False)


def run(cal, eyes, tier, case):
    raw = base._render(cal, eyes, tier, case)
    rect, valid = walk.intake.reader.corrected(raw)
    del raw

    def stamp():
        need(not rect.flags.writeable and not valid.flags.writeable, "writable_view")
        return sha256(rect).digest(), sha256(valid).digest()

    pin = stamp()
    frozen = {}
    for key, rim in PATHS.items():
        frozen[key] = predict(rect, valid, cal, rim)
        need(stamp() == pin, "changed_pixels")
    frozen["split"] = split(frozen["mask"], frozen["strip"])
    return json.dumps(frozen, sort_keys=True, allow_nan=False, separators=(",", ":"))


def split(prints, geometry):
    """The mask always selects the paper face, the strip always measures it."""
    matches = {key:r for key,r in zip(PAIRS, prints["checks"], strict=True)
               if r["status"] != "unmatched"}
    return assess(prints["panel"], matches, dict(enumerate(geometry["shapes"], 1)))


def grade(row, bodies):
    """Only after both estimators have finished. Ratio error is not size error."""
    def error(shape, body):
        if shape is None or shape["status"] != "observed":
            return None
        l, w, h = body["dims"]
        pred = np.asarray(sorted(shape["ratios"], reverse=True))
        target = np.asarray(sorted([l, w], reverse=True))/h
        return np.round(abs(pred/target-1.)*100, 4).tolist()

    return dict(matches=row["panel"]["supported_pairs"], cycle=row["panel"]["cycle"],
                print_reasons=row["panel"]["reasons"], checks=[p["status"] for p in row["checks"]],
                faces=[p.get("faces") for p in row["checks"]],
                uncontradicted_cycle=row["uncontradicted_cycle"],
                shape_status=[s["reason"] if s else "no_outline" for s in row["shapes"]],
                ratio_error_pct=[error(s, b) for s, b in zip(row["shapes"], bodies[1:], strict=True)])


def totals(grades):
    counts = Counter(k for row in grades for k in row["checks"])
    ratios = [max(e) for row in grades for e in row["ratio_error_pct"] if e is not None]
    n = 3*len(grades)
    need(sum(counts.values()) == n, "missing_pair")
    return dict(pairs=n, matches=n-counts["unmatched"], veto=counts["conflict"],
                inconclusive=counts["inconclusive"], no_conflict=counts["no_conflict"],
                cycles=sum(r["cycle"] == "consistent" for r in grades),
                uncontradicted_cycles=sum(r["uncontradicted_cycle"] for r in grades),
                attempted_shapes=n, observed_shapes=len(ratios),
                worst_ratio_p50_p90=(np.round(np.percentile(ratios, [50, 90]), 4).tolist()
                                     if ratios else []))


def main(argv=None):
    ArgumentParser(description=__doc__, allow_abbrev=False).parse_args(argv)
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    cal = walk.grid._camera()
    walk.grid.cp.validated_camera(cal)
    eyes = tuple(walk.Eye(cal, i) for i in (0, 1))
    frozen = {}
    for tier in base.TIERS:
        for case in base.CASES:
            frozen[tier,case] = run(cal, eyes, tier, case)
            print(tier, case, "sealed", file=sys.stderr, flush=True)
    seal = sha256("\n".join(frozen.values()).encode()).hexdigest()
    rows = []
    for (tier,case), raw in frozen.items():
        _, bodies = base._layout(eyes, tier, case)
        grades = {k: grade(item, bodies) for k, item in json.loads(raw).items()}
        rows.append(dict(tier=tier, case=case, **grades))

    def summary(cases):
        return {key: totals([r[key] for r in rows if r["case"] in cases])
                for key in (*PATHS, "split")}
    return dict(walk.FLAGS, schema="osv8_synthetic_proportion_v1", advisory_only=True,
                prediction_sha=seal, pair_order=list(map(list, PAIRS)), results=rows,
                normal=summary([base.CASES[0]]), identity_counterexamples=summary([base.CASES[1]]),
                no_common_print=summary(base.NEGATIVES))


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False, separators=(",", ":")))
