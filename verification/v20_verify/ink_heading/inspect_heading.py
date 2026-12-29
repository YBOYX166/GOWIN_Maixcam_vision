"""E97 development only. Aggregate angular observability, no scoring or saved pixels."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"axis_refit"))
import predict_axis as gate
from predict_axis import require, room, np, native, samples, isolated
import correspondence as corr


def frozen():
    src = [Path(corr.__file__), Path(corr.ink.__file__), Path(__file__)]
    return sha256(gate.canonical([gate.PARENT, gate.versions(), [gate.sha(f) for f in src]])).hexdigest()


def summarize(links, nodes):
    # Every wall counts, including competing estimates from a single pair.
    results = [r for matches in links.values() for r in matches]
    cycles = [t for t in combinations(sorted(nodes),3)
              if all(links.get(k) for k in combinations(t,2))]

    def stats(values):
        return np.round(np.percentile(values, [0, 50, 90, 100]), 5).tolist() if values else []

    def angles(key):
        return [x for r in results for x in r["heading"][key]]

    poses = defaultdict(list)
    for pair, ok in links.items():
        for r in ok:
            h = r["heading"]
            for i, uid in enumerate(pair):
                poses[uid].append((pair[1-i], float(h["delta_deg"][i]), float(h["sigma_deg"][i])))
    distinct = [uid for uid, data in poses.items() if len({r[0] for r in data}) > 1]
    conflict = [uid for uid in distinct if any(
        a != b and abs(x-y) > 3.*(sx+sy)
        for (a,x,sx),(b,y,sy) in combinations(poses[uid],2))]
    return dict(available_pairs=len(links), supported_pairs=sum(bool(v) for v in links.values()),
                surfaces=len(results), supported_views=len(poses), repeated_views=len(distinct),
                conflicting_views=len(conflict), triangles=len(cycles),
                participating_views=len({k for c in cycles for k in c}),
                abs_correction_deg=stats(list(map(abs,angles("delta_deg")))),
                sigma_deg=stats(angles("sigma_deg")), projected_pct=stats(angles("foreshortening_pct")),
                later_p90_px=stats([m["checks"]["verified_cycle_p90_px"] for m in results]),
                pairs_below_both={str(t):sum(any(max(r["heading"]["foreshortening_pct"]) < t
                     for r in group) for group in links.values()) for t in (.8, 1., 1.5, 2., 3.)})


def run():
    require(np.__version__ == "2.0.2" and isolated() and native.connect(), "prediction_env")
    corr.cv2.setNumThreads(1)
    corr.cv2.ocl.setUseOpenCL(False)
    pin = frozen()
    old, graph, cam = gate.controls()
    roster = {}
    for uid, frames, calibration in samples():
        room()
        require(uid in old and cam == calibration and uid not in roster and isolated(), "roster")
        model = old[uid]["refine"]
        roster[uid] = corr.prepare(frames, model, cam) if "dims" in model else None
        del frames
    visits = {k:v for k,v in roster.items() if v is not None}
    require(old.keys() == roster.keys() and len(visits) == 19, "incomplete")
    links = {}
    refused, count, walls = Counter(), Counter(), Counter()
    for a,b in combinations(sorted(visits),2):
        room()
        # Prior edges only stratify the result. The matcher cannot see them.
        corr.cv2.setRNGSeed(0)
        report = corr.compare(visits[a], visits[b])
        require(report["advisory_only"] and not any(report[k] for k in
                ("accuracy_verified", "metric_authorized", "identity_verified")), "unlicensed")
        key = "direct" if b in graph[a] and a in graph[b] else "no_direct"
        count[key] += 1
        n = int(np.prod(report["faces"]))
        require(len(report["results"])+len(report["rejected"]) == n, "wall_denominator")
        walls[key] += n
        for r in report["rejected"]:
            refused[(key,r["reason"])] += 1
        links[a,b] = [{k:r[k] for k in ("heading","checks")} for r in report["results"]]
    require(len(links) == 171 and isolated() and pin == frozen(), "changed")
    prior = {(a,b):v for (a,b),v in links.items() if b in graph[a] and a in graph[b]}
    outside = {k:v for k,v in links.items() if k not in prior}
    return dict(schema="e97_ink_heading_v1", scope="development", authority=False, blind=False,
                calibrated_precision=False, predicted_sizes=False, source=pin, poses=len(old),
                eligible=len(visits), walls=dict(Counter(len(q.walls) for q in visits.values())),
                pairs=dict(count), wall_pairs=dict(walls), peak_mib=room(),
                refusal={key:{r:n for (k,r),n in refused.items() if k == key} for key in count},
                all_pairs=summarize(links, visits), prior=summarize(prior, visits),
                outside=summarize(outside, visits))


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, allow_nan=False))
