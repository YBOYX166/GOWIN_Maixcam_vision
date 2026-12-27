"""Grade symmetric postural proposals, checking disjoint optical triangles."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import dev_roll as d
import duel_tri as experiment
import grade


def score(name):
    p = d.read(name)
    d.require(p["type"]=="triplet_diagnostic" and p["source"]==experiment.version() and
              p["board"] is p["accuracy_verified"] is p["operator_confirmed"] is p["blind"] is False and
              p["methods"]==list(experiment.METHODS) and p["development_only"] is True,
              "wrong postural experiment")
    common = set()
    for group in p["selected"]:
        d.require(len(group)==len(set(group))==3 and common.isdisjoint(group),"reused view")
        common.update(group)
        for m in experiment.ARMS:
            rows = [p["rows"][i] for i in group]
            d.require(len({x["decision"][m] for x in rows})==1,"partial admission")
            if rows[0]["decision"][m]=="used":
                d.require(d.np.allclose([r[m]["dims"] for r in rows],rows[0][m]["dims"],
                                         atol=1e-6,rtol=0.),"multiple sizes")
    for i,row in p["rows"].items():
        for m in experiment.ARMS:
            if row["decision"][m]!="used":
                d.require(row[m]==row["refine"],"wrong fallback")
            else:
                d.require(i in common,"no observation")
    records = grade.evaluate(p["rows"],p["methods"])
    lookup = {r["source"]:r for r in records}
    matches = [len({tuple(lookup[i]["refine"]["truth"][:3]) for i in g})==1 for g in p["selected"]]
    print("Equivalent label dimensions after sealing",matches)
    report = grade.report(records,p["methods"])
    d.save("triplet_grade",dict(type="triplet_grade",name=name,
           prediction=sha256(d.path(name).read_bytes()).hexdigest(),rows=records,
           scorer=sha256(Path(__file__).read_bytes()).hexdigest(),
           grader=sha256(Path(grade.__file__).read_bytes()).hexdigest(),summary=report,
           label_dimensions_match=matches,operator_confirmed=False,board=False,
           blind=False,accuracy_verified=False,development_only=True))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("name")
    score(**vars(parser.parse_args()))
