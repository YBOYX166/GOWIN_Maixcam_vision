"""After-scoring performance limits, never imported by inference or capture.

A truth-selected scale, edge, interpolation or solution is an oracle. These
counts are optimistic diagnostic bounds only. Different components may be
mutually incompatible as projections of the same solid.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from pathlib import Path
import dev_roll as d
from dev_roll import np, require
import duel_table as table

LIMITS = {500:.01, 1000:.015, 2000:.02, 3000:.03}


def gap(ratios):
    # min_{k>0} max_j |k*r_j - 1|, attained at k=2/(min+max).
    lo, hi = np.min(ratios,axis=-1), np.max(ratios,axis=-1)
    return (hi-lo)/(hi+lo)


def estimates(summary):
    groups = {}
    control = None
    for method, info in summary["receipts"].items():
        pack, sheet = table.read_pair(info["score"])
        require(table.digest(info["score"])==info["score_sha"] and
                sheet["prediction"]==info["pred_sha"] and sheet["route"]==method, "unbound score")
        x = [pack["grid_digest"], pack["camera"],
             {r["source"]:(r["tier"],r["role"],r["refine"]) for r in sheet["rows"]}]
        if control is None:
            control = x
        require(x == control, "mixed anchors")
        for row in sheet["rows"]:
            if row["role"]=="empty":
                continue
            item = groups.setdefault(row["source"],dict(tier=row["tier"], estimates=set()))
            for name in ("refine","solo"):
                model = row[name]
                if "estimate" not in model:
                    continue
                target = tuple(model["truth"][:3])
                require(item.setdefault("truth",target)==target, "mismatched truth")
                dims = tuple(model["estimate"][:3])
                item["estimates"].add(dims)
                if name=="refine":
                    item["control"] = dims
    require(len(groups)==21, "wrong denominator")
    return list(groups.values())


def limits(items):
    stats, blockers = Counter(), Counter()
    for item in items:
        cap = LIMITS[item["tier"]]
        stats["real"] += 1
        if not item["estimates"]:
            blockers["no_model"] += 1
            continue
        stats["any"] += 1
        r = np.asarray(sorted(item["estimates"]))/item["truth"]
        accept = np.abs(r-1.) < cap
        stats["select_whole"] += int(accept.all(1).any())
        stats["select_components"] += int(accept.any(0).all())
        stats["independent_intervals"] += int(((r.min(0)<1.+cap)&(r.max(0)>1.-cap)).all())
        stats["median"] += int(np.max(abs(np.median(r,axis=0)-1.))<cap)
        stats["select_whole_and_scale"] += int(np.min(gap(r))<cap)
        absent = "".join(ch for ch, ok in zip("LWH",accept.any(0)) if not ok)
        if absent:
            blockers[absent] += 1
        if "control" not in item:
            continue
        stats["control_outputs"] += 1
        base = np.asarray(item["control"])/item["truth"]
        stats["control_pass"] += int(np.max(np.abs(base-1.))<cap)
        stats["scale_only"] += int(gap(base)<cap)
        stats["width_height_conflict"] += int(gap(base[1:])>=cap)
    return stats, blockers


def run(name):
    data = d.read(name)
    require(data["type"]=="historical_e97_comparison" and data["board"] is data["blind"] is False
            and data["development_only"] and data["source"]==
            sha256(Path(table.__file__).read_bytes()).hexdigest(), "wrong table")
    stats, blockers = limits(estimates(data))
    print(stats,blockers)
    d.save("component_limit",dict(type="posthoc_upper_bound",uses_truth=True,deployable=False,
           counts=stats, blockers=blockers, name=name, table=table.digest(name), development_only=True,
           source=sha256(Path(__file__).read_bytes()).hexdigest(), blind=False, board=False))


if __name__=="__main__":
    parser = ArgumentParser()
    parser.add_argument("name")
    run(**vars(parser.parse_args()))
