"""Only attach dimensions after the optical groups and all arms are sealed."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import dev_roll as d
from dev_roll import np,require
import rigidity_run as trial
import grade


def score(name):
    p=d.read(name)
    require(p["type"]=="optical_ties" and p["sources"]==trial.version() and p["development_only"] and
            p["methods"]==list(trial.METHODS) and p["board"] is p["blind"] is
            p["operator_confirmed"] is p["accuracy_verified"] is False, "wrong experiment")
    anchors=d.read(p["anchors"])
    require(p["sha"]==sha256(d.path(p["anchors"]).read_bytes()).hexdigest(),"baseline changed")
    out={}
    for arm,count in (("pair",2),("triple",3)):
        q=p["studies"][arm]
        groups=q["selected"]
        seen=set()
        for ids in groups:
            require(len(ids)==len(set(ids))==count and seen.isdisjoint(ids),"shared observation")
            seen.update(ids)
            for key in trial.ARMS:
                block=[q["rows"][i] for i in ids]
                require(len({r["decision"][key] for r in block})==1,"partial acceptance")
                if block[0]["decision"][key]=="used":
                    require(np.allclose([r[key]["dims"] for r in block],block[0][key]["dims"],
                                        rtol=0,atol=1.e-6),"unequal sizes")
        for k,r in q["rows"].items():
            require(r["refine"]==anchors["rows"][k]["refine"],"modified single")
            for key in trial.ARMS:
                if r["decision"][key]=="used":
                    require(k in seen, "unlinked update")
                else:
                    require(r[key]==r["refine"],"failed to fall back")
        records=grade.evaluate(q["rows"],trial.METHODS)
        lookup={x["source"]:x for x in records}
        equivalent=[len({tuple(lookup[i]["refine"]["truth"][:3]) for i in group})==1
                    for group in groups]
        print(arm,len(groups),"equal dimensions after scoring",equivalent)
        summary=grade.report(records,trial.METHODS)
        out[arm]=dict(rows=records,summary=summary,aligned=equivalent)
    d.save("marking_grade",dict(type="marking_grade",name=name,
           prediction=sha256(d.path(name).read_bytes()).hexdigest(),studies=out,
           source={Path(f).name:sha256(Path(f).read_bytes()).hexdigest() for f in
                   (__file__,grade.__file__)},operator_confirmed=False,board=False,
           blind=False,accuracy_verified=False,development_only=True))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("name")
    score(**vars(parser.parse_args()))
