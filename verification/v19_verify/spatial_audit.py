"""Independent 3-D overlay counters. No fallback from 2-D marks to 3-D ink."""
from dev_roll import require, np
from geometry_v11.v19.throughput import distinct

# The collector compares key, raw/XYZ CRC and metadata before this stage.
# The offline check independently joins each row to the server's exposure.
KINDS = {"facets": "facets", "pose": "poses", "cuboid": "models"}
LAUNCH = "?pipeline=1&lead=1&view=depth-xyz"


def uint(x):
    return type(x) is int and 0 <= x < (1 << 32)


def measure(v, trace, rows, metric):
    entry = v.get("entry")
    require("entry" not in v or (entry == LAUNCH and v.get("pipeline") is True
            and v.get("lead") is True and v.get("thread") is False
            and "spatial" in v), "inconsistent station entry")
    if "spatial" not in v:
        return None  # Older clients did not observe the overlay.
    cloud = v.get("cloud")
    require(v["view"]=="depth-xyz" and cloud and cloud["scene"]=="xyz"
            and cloud["standalone"] is False and all(k in v for k in KINDS.values())
            and isinstance(v["spatial"],list) and isinstance(trace.get("xyz_identity"),list),
            "missing spatial binding")
    ids = trace["xyz_identity"]
    require(len(ids)==len(trace["analysed"]) and all(
        isinstance(r,(tuple,list)) and len(r)==7 and all(map(uint,r)) and r[0]==i
        and r[3]==99 and r[6]<=12792
        for r,(_,i) in zip(ids,trace["analysed"],strict=True)), "invalid sensor point identity")
    expected = {r[0]:r for r in ids}
    crc = {r[1]:r[3] for r in trace["rx"]}
    labels = {i:kind for kind,key in KINDS.items() for i in v[key]}
    counts = {kind:[] for kind in KINDS}
    support = []
    k = 0
    for (t,i),(frame,n,usable) in zip(rows,cloud["draws"],strict=True):
        require(i in expected and i==frame and type(n) is int and type(usable) is int
                and 0<=n<=usable<=expected[i][6], "wrong spatial support")
        if k >= len(v["spatial"]):
            continue
        ink = v["spatial"][k]
        require(type(ink) is list and len(ink)==11 and uint(ink[0]), "invalid spatial stroke")
        if ink[0]!=i:
            continue
        k += 1
        _,kind,raw,xyz,cal,gen,rx,corners,edges,points,on_object = ink
        require(type(kind) is str and kind in KINDS and kind==labels.get(i)
                and all(map(uint,ink[2:])) and raw==crc[i]
                and (gen,rx,99,cal,xyz)==tuple(expected[i][1:6])
                and (corners,edges)==((6,7) if kind=="facets" else (8,12))
                and n==points and 1<=on_object<=points, "unverified spatial overlay")
        counts[kind].append((t,i))
        support.append(on_object)
    require(k==len(v["spatial"]), "unknown, stale or repeated overlay")
    for kind,observations in counts.items():
        metric["xyz_"+kind] = distinct(observations,0.,v["duration"]/1000.)
    return dict(painted=len(support), candidates=len(labels), withheld=len(labels)-len(support),
                on_object_p0_p50_p95_max=np.percentile(support,[0,50,95,100]).tolist()
                if support else None)
