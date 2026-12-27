"""Grade already sealed poses. Does not import the transfer estimator."""
import argparse
from hashlib import sha256
import sys
import dev_roll as d
import partial_transfer_manifest as seal


def score(name):
    d.require("partial_transfer" not in sys.modules,"use a separate scoring process")
    data=d.read(name)
    digest=sha256(d.path(name).read_bytes()).hexdigest()
    base=seal.baseline()
    d.require(data["type"]==seal.KIND and data["source"]==seal.source() and
              data["methods"]==list(seal.METHODS) and data["baseline"]==seal.DIGEST and
              data["checked"]==216 and data["development_only"] is data["offline_gallery"] is True
              and data["blind"] is data["board"] is data["accuracy_verified"] is False,
              "invalid or different source")
    seal.validate(base,data["rows"])
    import grade
    records=grade.evaluate(data["rows"],seal.METHODS)
    summary=grade.report(records,seal.METHODS)
    changes={}
    for role in ("measured","earlier","empty"):
        queries=[r for r in records if r["role"]==role and data["rows"][r["source"]]["attempted"]]
        posed=[r for r in queries if "dims" in data["rows"][r["source"]]["pose_only"]]
        trace=[data["rows"][r["source"]]["diagnostic"] for r in queries]
        changes[role]=dict(count=len(queries),planes=sum(t["walls"]>0 for t in trace),
                           printed=sum(t["prints"]>0 for t in trace),
                           plane_q6=sum(t["primary_q6"]>0 for t in trace),poses=len(posed),
                           sides=sum(r["pose_only"].get("pass_sides",False) for r in posed))
    print("query outcomes",changes)
    d.require(sha256(d.path(name).read_bytes()).hexdigest()==digest and
              "partial_transfer" not in sys.modules,"prediction changed")
    d.save("partial_transfer_score",dict(type="partial_transfer_score_v1",
           prediction=digest,baseline=seal.DIGEST,
           scorer=sha256(d.DRIVER.joinpath("partial_transfer_score.py").read_bytes()).hexdigest(),
           grade=sha256(d.DRIVER.joinpath("grade.py").read_bytes()).hexdigest(),
           rows=records,summary=summary,outcomes=changes,development_only=True,
           blind=False,board=False,accuracy_verified=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("prediction")
    score(p.parse_args().prediction)
