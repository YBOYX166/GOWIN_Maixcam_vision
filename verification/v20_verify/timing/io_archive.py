"""Cross-check a single uninterrupted chain of stage DBs and private jobs."""
from argparse import ArgumentParser
import csv
import io
import json
from pathlib import Path
import re

from io_parts import STEPS,DIRS,RUN,ADFS,require_path,verify,inspect,tcl_for,check,put
from report import hashfile


def exact(path,content):
    check(path.resolve()==path,"redirected evidence")
    if not path.exists():
        put(path,content)
    check(path.read_bytes()==content,"evidence drift "+path.name)


def checkpoint(name,step):
    d,m=inspect(name)
    i=STEPS.index(step)
    target=d/"steps"/DIRS[i]
    verify(d,m,i+1)
    current=d/"combo.pds"
    copy=target/"sealed.pds"
    exact(copy,current.read_bytes())
    print("PASS",step,"checkpoint and DB",require_path(d/ADFS[i])[:12])


def merge(name):
    d,m=inspect(name)
    verify(d,m,len(STEPS))
    records={}
    chunks=[]
    counter=io.StringIO(newline="")
    writer=csv.writer(counter)
    columns=["elapsed","phys_mib","commit_mib","cap_mib","members"]
    writer.writerow(columns+["stage"])
    offset=0
    for i,key in enumerate(STEPS):
        step=d/"steps"/DIRS[i]
        raw=(step/"console.log").read_bytes()
        body=raw.decode("utf8",errors="replace")
        actions=re.findall(r"^Action (\w+): Real time elapsed",body,re.M)
        proof=json.loads((step/"verified.json").read_bytes())
        result=json.loads((step/"memory.json").read_bytes())
        check(proof["project"]==require_path(step/"sealed.pds"),"stage project overwritten")
        check(result["status"]==0 and result["aborted"] is False
              and not re.search(r"^E:",body,re.M) and actions==list(RUN[i])
              and body.count("IO_STAGE_OK_"+key)==1,"action trace "+key)
        check((step/"run.tcl").read_bytes()==tcl_for(d,i),"changed stage script")
        chunks.append(raw)
        with (step/"private.csv").open(encoding="ascii") as f:
            samples=list(csv.DictReader(f))
        check(samples and all(int(a["elapsed"])<=int(b["elapsed"])
              for a,b in zip(samples,samples[1:])),"invalid memory trace")
        check(max(int(x["job_peak_mib"]) for x in samples)<=result["peak_private_mib"]
              and min(int(x["commit_mib"]) for x in samples)>=result["min_commit_mib"],
              "private peak or global free-memory summary mismatch")
        for sample in samples:
            writer.writerow([offset+int(sample["elapsed"]),*(sample[c] for c in columns[1:]),key])
        records[key]=dict(proof=proof,performance=result,actions=actions,
            artifacts={x:require_path(step/x) for x in
            ("memory.json","private.csv","console.log","run.tcl","impl.tcl","verified.json","sealed.pds")})
        offset+=int(result["seconds"])+1
    # Retain each real log byte-for-byte. A single newline delimits adjacent
    # processes. The compact CSV adds only the stage label and elapsed active
    # build time; waiting between CLI sessions is excluded.
    exact(d/"route.log",b"\n".join(chunks))
    exact(d/"pressure.csv",counter.getvalue().encode("ascii"))
    index=dict(records=records,raw_assembly=hashfile(d/"assembly.json"),
               joined={key:hashfile(d/key) for key in ("route.log","pressure.csv")},
               synthetic=True,physical=False,bitstream=False,
               elapsed_seconds=sum(v["performance"]["seconds"] for v in records.values()))
    exact(d/"sequence.json",(json.dumps(index,indent=2,sort_keys=True)+"\n").encode("ascii"))
    print("PASS all stage outputs and launch scripts.",round(index["elapsed_seconds"],1),"active seconds")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("step",choices=(*STEPS,"merge"))
    args=p.parse_args()
    if args.step=="merge":
        merge(args.name)
    else:
        checkpoint(args.name,args.step)
