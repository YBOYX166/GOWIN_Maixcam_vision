"""Independent ray-box audit on immutable synthetic predictions only.

One address, one vote per exposure. The complete sparse stream and the
review seal are verified before any scenario metadata becomes available.
"""
from collections import Counter
from pathlib import Path
import json
import sys
if __package__:
    from . import predict_votes as p
else:
    import predict_votes as p

np, require = p.np, p.require
sys.path.insert(0, str(p.HERE.parent/"slant_bank"))
from ray_score import first_surface


def differences(truth, native, alternate):
    """Pair transitions at both the LIVE conflict and gross-error thresholds."""
    require(native.shape == alternate.shape == truth.shape and np.isfinite(truth).all(),
            "truth_shape")
    before = np.abs(native/64.-truth)
    after = np.abs(alternate/64.-truth)
    rows = Counter(n=len(after), absolute=float(after.sum()),
                   changed=int(np.count_nonzero(native != alternate)))
    for label, threshold in (("conflict", .75), ("gross", 3.)):
        a, b = before > threshold, after > threshold
        rows[label] = int(b.sum())
        rows[label+"_fixed"] = int((a & ~b).sum())
        rows[label+"_added"] = int((~a & b).sum())
    return rows


def totals(result):
    for stats in result.values():
        base = stats["native"]
        for r in stats.values():
            require(r["n"] == base["n"] > 0, "coverage")
            for key in ("conflict", "gross"):
                require(r[key] == base[key]-r[key+"_fixed"]+r[key+"_added"], "transition")
            r["mae"] = round(r.pop("absolute")/r["n"], 6)
    return result


def score(tag, seal, check):
    p.budget()
    folder = p.directory(tag)
    dst, proof = folder/"rays.json", folder/"audit.json"
    require(not dst.exists() and proof.resolve() == proof and p.digest(proof) == check, "audit_digest")
    report = json.loads(proof.read_bytes())
    require(report["input"] == seal and report["parent"] == p.SCOPE["parent"]
            and report["methods"] == list(p.METHODS) and report["synthetic"]
            and report["diagnostic_only"] and not report["authority"], "unbound_audit")
    manifest = p.verified(tag, seal)
    # These arrays are short, stand-alone copies. Never retain a frame view.
    fixed = []
    for index, name, tick, frame, cam, model, codes, x, y in p.data_rows(tag, manifest):
        require(len(fixed) == index and index % 3 == tick, "order")
        fixed.append((name, cam, x, y, codes))
        del frame
    require(len(fixed) == 63 and p.verified(tag, seal) == manifest, "changed_snapshot")
    p.budget()
    import assess
    labels = {k:assess.schedule(k) for k in p.a.SUITES}
    points, frames = {}, Counter()
    for name, cam, x, y, codes in fixed:
        suite, group, stop = name.split("/")
        ordinal = int(group)
        table = labels[suite]
        same = suite == "shift_walk" or table["groups"][ordinal]["same_object"]
        scope = "same" if same else "swap"
        require(report["groups"][suite+"/"+group]["scope"] == scope, "scope")
        frames[scope] += 1
        if not same:
            continue
        target = table["slots"][4*ordinal+int(stop)]["object"]
        axis, expected = first_surface(np.asarray(target["corners"]), cam, x, y)
        require(np.all(axis >= 0), "not_common")
        for part, choose in (("roof", axis == 0), ("walls", axis > 0)):
            stats = points.setdefault(part, {key:Counter() for key in p.METHODS})
            for key, alt in codes.items():
                stats[key].update(differences(expected[choose], codes["native"][choose], alt[choose]))
        p.budget()
    totals(points)
    require(frames == {"same":45, "swap":18}, "missing_groups")
    for part, expected in (("roof", (19931,2979,3.131914)), ("walls", (116766,495,.224782))):
        base = points[part]["native"]
        require((base["n"], base["gross"], base["mae"]) == expected, "native_control_changed")
    require(p.digest(proof) == check and p.verified(tag, seal) == manifest, "changed_review")
    out = dict(**p.SCOPE, input=seal, audit=check, calibrated_ray_proxy=True,
               sources=dict(intersection=p.digest(Path(first_surface.__code__.co_filename))),
               frames=frames, results=points, peak_mib=p.budget())
    for part, stats in points.items():
        for k, row in stats.items():
            print(part, k, *(row[key] for key in ("n", "changed", "mae", "gross",
                  "conflict", "conflict_fixed", "conflict_added")))
    print("RAYS", tag, p.export(dst, out), out["peak_mib"])


if __name__ == "__main__":
    score(*sys.argv[1:])
