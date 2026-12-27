"""Bind analytic range limits to sealed E97 development poses only."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"view_balance"))
from predict_balance import PREVIOUS, sha, write, d, info, ungraded, room, require
from geometry_v11.v20 import triad
import bounds as b
from bounds import np


def folder(run):
    require(re.fullmatch(r"[a-z0-9_]{1,30}",run), "unsafe_name")
    result=d.ROOT/".sim_out"/"v20"/"attainable"/run
    require(result.resolve()==result, "unsafe_path")
    return result


def sources():
    files=[Path(__file__), HERE/"score_band.py", Path(b.__file__), Path(triad.__file__),
           Path(b.original.__file__), Path(info.__file__), Path(b.measure.__file__),
           Path(b.lines.__file__), d.DRIVER/"grade.py"]
    return {p.relative_to(d.ROOT).as_posix():sha(p) for p in files}


def envelope(uid,models,graph,cam):
    model = models[uid]
    if "dims" not in model:
        return dict(refine=model)
    cycles=triad.triangles(uid,graph)
    keys={uid,*(k for pair in cycles for k in pair)}
    sizes=np.array([models[k]["dims"] for k in sorted(keys)])
    p = b.Binding.read(model,cam)
    lo = np.minimum(p.spans,sizes.min(0))
    hi = np.maximum(p.spans,sizes.max(0))
    nominal = model["rig_range_mm"]
    band = b.range_band(p,lo,hi,b.constraints([p]))
    require(band is not None and band[0]<=nominal<=band[1],"displaced_identity")
    return dict(refine=model, cycles=len(cycles), support=len(keys),
                limits_mm=[lo.tolist(),hi.tolist()], band_mm=band,
                headroom_mm=max(nominal-band[0],band[1]-nominal))


def predict(run):
    room()
    require(ungraded() and "grade" not in sys.modules, "bad_process")
    versions=sources()
    models, graph, cam=info.previous(*PREVIOUS)
    require(len(models)==27 and set(models)==set(graph), "invalid_source")
    rows={k:envelope(k,models,graph,cam) for k in models}
    triangles={tuple(sorted((key,a,c))) for key in models
               for a,c in triad.triangles(key,graph)}
    shared=Counter(b.simultaneous([models[k] for k in cycle],cam) for cycle in sorted(triangles))
    require(ungraded() and versions==sources() and "grade" not in sys.modules, "drift")
    available=[r for r in rows.values() if "band_mm" in r]
    linked=[r["headroom_mm"] for r in available if r["cycles"]]
    require(len(available)==19 and linked, "unexpected_population")
    stats = dict(with_pose=len(available), with_cycle=len(linked),
                 center_change_upper_mm=np.round(np.percentile(linked,[0,50,90,100]),4).tolist(),
                 group_test=dict(shared), max_mib=room())
    print(json.dumps(stats))
    dest=folder(run)
    dest.mkdir(exist_ok=False,parents=True)
    write(dest/"projection.json",dict(prior=PREVIOUS,versions=versions,rows=rows,stats=stats,
            scope="e97_dev",blind=False,board=False,images_read=False,metric_authorized=False))


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("run")
    predict(p.parse_args().run)
