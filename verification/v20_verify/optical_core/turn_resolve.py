"""Resolve candidate tracks without accessing reference dimensions or scene angles."""
import argparse
from pathlib import Path

import turn_predict as run
from turn_predict import compare, digest, require, measure
from geometry_v11.v20 import association

CHANGES = ("primary", "independent", "turn", "extent_first", "guarded")
PATHS = ("primary", "independent", "extent_first", "guarded", "joint", "fixed", "with_prior")


def sources():
    return {str(f.name):digest(f) for f in (Path(__file__),Path(association.__file__))}


def alternatives(old,new):
    primary = old["model"]
    extent = new["extent"]["model"]
    turn = new["turn"]["model"]
    # A global comparison of two independent *front-ends*. Prefer the
    # existing lid solver on top-dominated views. Don't overwrite state.
    top = primary is not None and primary["method"]=="top"
    proposed = primary if top else extent or primary
    # Report a second, conservative policy with all existing structural
    # vetoes, conflicting models and single-plane controls intact.
    allow = (old["source"]=="measured_floor" and old["reason"] in ("ok","missing_views")
             and old["facets"]!="single_plane_explains_corner")
    if not allow:
        guarded = primary
    else:
        guarded = proposed
    return dict(primary=primary,independent=extent,turn=turn,extent_first=proposed,guarded=guarded)


def tracks(choices,cam):
    out={}
    for branch in PATHS:
        together=branch in ("joint","fixed","with_prior")
        keys=(("primary","independent","turn") if branch=="with_prior" else
              ("primary","independent") if together else (branch,))
        groups=[{k:r[k] for k in keys if r[k] is not None} for r in choices]
        try:
            out[branch]=association.resolve(groups,cam,confirmed=True,
                                            fixed=branch in ("fixed","with_prior"))
        except measure.NUMERIC as exc:
            out[branch]=dict(compatible=False,reason=str(exc)[:96])
    return out


def evaluate(previous,experimental):
    require(len(previous)==len(experimental) and len(previous)%3==0,"incomplete_poses")
    groups=[]
    for j in range(0,len(previous),3):
        cam = previous[j]["cam"]
        rows=[]
        for i in range(j,j+3):
            a,b=previous[i],experimental[i]
            require(a["cam"]==cam==b["cam"] and a["pixel_sha256"]==b["pixel_sha256"],
                    "pair_changed")
            rows.append(alternatives(a,b))
        groups.append(dict(models=rows,tracks=tracks(rows,cam)))
    return groups


def resolve(name, base, seal):
    enhanced = run.read(name,seal,run.sources())
    refs={r["source_seal"] for r in enhanced["rows"]}
    require(len(refs)==1,"multiple_bases")
    code=sources()
    anchor=refs.pop()
    standard=run.read(base,anchor)
    require(standard["batch"]==enhanced["batch"],"different_batch")
    table=evaluate(standard["rows"],enhanced["rows"])
    require(sources()==code,"changed_source")
    proof=run.rot.write(compare.folder_name(name)/"selection.json",
                        dict(groups=table, batch=standard["batch"], base=anchor, sensors=seal,
                             sources=code, physical=False, blind=False))
    print("SELECT", proof)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("base")
    ap.add_argument("seal")
    a=ap.parse_args()
    resolve(a.name,a.base,a.seal)
