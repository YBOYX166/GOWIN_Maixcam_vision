"""After seal only: intersect error tolerance sets. No returned dimensions.

The tape is used exclusively as the pass/fail predicate. Never estimate a
correction or rescore the closest size. This program produces aggregate
*exclusions*, not new candidate measurements or approvals.
"""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import sys
from freeze import (b,np,PREVIOUS,sha,write,d,info,ungraded,room,require,
                    envelope,folder,sources)


def verify(run,seal):
    room()
    p=folder(run)/"projection.json"
    require(sys.flags.no_user_site and np.__version__=="1.26.4" and ungraded(),
            "isolated_grader_required")
    require(p.resolve()==p and p.with_suffix(".sha256").resolve()==p.with_suffix(".sha256")
            and sha(p)==seal==p.with_suffix(".sha256").read_text("ascii").strip(),"wrong_seal")
    src=json.loads(p.read_bytes())
    require(src["scope"]=="e97_dev" and not any(src[k] for k in
            ("blind","board","images_read","metric_authorized")) and
            src["versions"]==sources() and src["prior"]==list(PREVIOUS),"wrong_source")
    models,graph,cam=info.previous(*PREVIOUS)
    rows=src["rows"]
    require(len(rows)==27 and rows.keys()==models.keys(),"wrong_roll")
    for key,row in rows.items():
        computed=envelope(key,models,graph,cam)
        require(row.keys()==computed.keys() and row["refine"]==models[key],"source_changed")
        for k in computed.keys()-{"refine"}:
            require(np.allclose(row[k],computed[k],rtol=1.e-9,atol=1.e-6),"different_limits")
    require(ungraded() and sha(p)==seal,"changed_source")
    return rows,cam


def audit(record, family, cam):
    ref=record["refine"]
    # Strict limits relaxed to inclusive. This can only reduce exclusions.
    scale=ref["limit_pct"]/100.
    t=np.array(ref["truth"])
    require(t.shape==(5,) and min(t)>0., "missing_ground_range")
    lo=t[:3]*(1.-scale)
    hi=t[:3]*(1.+scale)
    vol=t[3]*1000.*np.array([1.-scale,1.+scale])
    near,far=t[4]*np.array([1.-scale,1.+scale])
    model=family["refine"]
    bound=b.Binding.read(model,cam)
    cuts=b.constraints([bound])

    def gap(interval):
        if interval is None:
            return True
        return bool(interval[0]>far+b.MARGIN or interval[1]<near-b.MARGIN)

    independent=bound.outer(lo,hi)
    separation=max(0.,near-independent[1],independent[0]-far)
    sides_vol=b.range_band(bound,lo,hi,b.constraints(()),vol)
    move=b.range_band(bound,lo,hi,cuts,vol)
    lower,upper=family["limits_mm"]
    local=b.range_band(bound,np.maximum(lo,lower),np.minimum(hi,upper),cuts,vol)
    # A certified exclusion remains valid when adding more restrictions.
    loose=gap(independent)
    strict=loose or gap(sides_vol)
    projected=strict or gap(move)
    available=projected or gap(local)
    range_only=gap(family["band_mm"])
    counts=dict(original_five=bool(ref["pass_all"]),
                original_range=ref["rel_pct"][4]<ref["limit_pct"],
                observed_range_excluded=range_only,
                sides_range_excluded=loose, volume_range_excluded=strict,
                projection_excluded=projected, observed_family_excluded=available)
    require(not ref["pass_all"] or not any((range_only,loose,strict,projected,available)),
            "excluded_valid_identity")
    require(not counts["original_range"] or not range_only, "excluded_original_range")
    return counts,separation


def grade_sealed(run,seal):
    rows,cam=verify(run,seal)
    import grade
    require(Path(grade.__file__).resolve()==d.DRIVER/"grade.py","unrecognized_grader")
    labels=grade.evaluate(rows,("refine",))
    parts=[s for s in labels if s["role"]=="measured"]
    require(len(parts)==10 and all("estimate" in s["refine"] for s in parts),"missing_center")
    counts=Counter()
    separations=[]
    for record in parts:
        status,sep=audit(record,rows[record["source"]],cam)
        counts.update(status)
        if status["sides_range_excluded"]:
            separations.append(sep)
    result=dict(measured=len(parts),counts={k:int(v) for k,v in counts.items()},
            forced_gap_mm=np.round(np.percentile(separations,[0,50,100]),3).tolist()
                          if separations else [], max_mib=room(), scope="e97_dev",
            blind=False, metric_authorized=False, source=seal)
    require(sha(folder(run)/"projection.json")==seal,"changed_seal")
    print(json.dumps(result))
    write(folder(run)/"summary.json",result)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("run")
    p.add_argument("seal")
    grade_sealed(**vars(p.parse_args()))
