"""Cross-check existing immutable viewer traces without altering any timestamps."""
from argparse import ArgumentParser
from hashlib import sha256
import gzip
import json
from pathlib import Path
import numpy as np


def stats(ms):
    return np.round(np.percentile(np.asarray(ms),[50,95,99,100]),4).tolist()


def diagnose(result,trace):
    obs=[r for r in trace["browser"] if r["status"]=="draw"]
    attempts=trace["textures"]
    spans=trace["spans"]
    live={f["seq"]:f for f in attempts}
    marked={r["seq"]:r for r in obs}
    target=[r["seq"] for r in attempts if r["selected"]]
    def column(field,rows=obs):
        return np.asarray([r[field] for r in rows])
    def arrival(rows,field):
        t=column(field,rows)
        return t if field.startswith("browser_") else t*1000
    def windows(rows,field):
        # Interior [right-1s,right) windows, with the first EXCLUDED
        # sequence as witness. The original terminal also checks boundaries.
        a=arrival(rows,field)
        i=np.flatnonzero(a>=a[0]+1000)
        counts=np.searchsorted(a,a[i])-np.searchsorted(a,a[i]-1000)
        examples=[rows[k].get("seq",int(k)+1) for k in i[counts<40]]
        return dict(gaps_ms=stats(np.diff(a)),
            min_interior_1s=int(np.min(counts)) if len(counts) else None,
            violations_before=examples)
    stages={}
    for rows,fields in ((spans,("first","last")),
                        (attempts,("complete","decoded","accepted","delivered")),
                        (obs,("opened","sent","browser_read","browser_call","browser_done","ack"))):
        for name in fields:
            stages[name]=windows(rows,name)
    # Network + event scheduling outside the JS callback, including real
    # ACK transport. Elapsed durations only; browser and host have distinct
    # origins. No hypothetical clock shift enters the window gate.
    inbound=column("browser_read")
    displayed=column("browser_done")
    finish=column("ack")*1000
    sent=column("sent")*1000
    residual=finish-sent-(displayed-inbound)
    ticks=[]
    for turn in result["turn_latency"]:
        via=turn["via"]
        if via not in marked or via not in live:
            continue
        trigger=spans[turn["first"]-1]["first"]
        r=marked[via]
        ticks.append(dict(via=via,used_history_end=live[via]["end"],
            accepted_ms=turn["source_to_ack_ms"],
            first_to_drawing_ack_ms=(r["ack"]-trigger)*1000,
            drawing_ack_minus_handoff_ms=(r["ack"]-live[via]["delivered"])*1000))
    def transition(k):
        if k not in marked:return None
        r=marked[k]
        return dict(seq=k,valid=live[k]["valid"],selected=live[k]["selected"],
                    receive_to_ack_ms=(r["ack"]-r["complete"])*1000,
                    first_to_ack_ms=(r["ack"]-spans[k-1]["first"])*1000)
    return dict(percentiles=[50,95,99,100], transport_residual_ms=stats(residual),
        ACKs=len(obs), stages=stages, observed=ticks,
        first_joint=transition(target[0]) if target else None,
        first_empty=transition(len(spans)-9),exposures_unique=False,
        different_templates=result["source_templates"],
        match_handoff=all(r["seq"] in live and r["complete"]==live[r["seq"]]["complete"]
                           and r["tick"]==live[r["seq"]]["tick"] for r in obs))


def load(folder):
    result=json.loads((folder/"summary.json").read_bytes())
    path=folder/"trace.json"
    data=path.read_bytes() if path.exists() else gzip.decompress(path.with_suffix(".json.gz").read_bytes())
    if sha256(data).hexdigest()!=result["trace_hash"]:
        raise ValueError("trace_changed")
    return result,json.loads(data)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    print(json.dumps(diagnose(*load(args.folder)),ensure_ascii=False,allow_nan=False,indent=2))
