"""Grade development multi-pose proposals, never pass grades back into pairing."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import dev_roll as d
import duel_pair as mv
import grade


def main(name):
    pack=d.read(name)
    d.require(pack["type"]=="pair_view" and pack["source"]==mv.source()
              and not pack["blind"] and not pack["board"]
              and pack["development_only"] is True and pack["operator_confirmed"] is False
              and pack["methods"]==list(mv.METHODS),"stale prediction")
    for row in pack["rows"].values():
        for method in mv.ARMS:
            if row["decision"][method]=="used":
                d.require(row["views"]>1 and "dims" in row[method],"invalid source")
            else:
                d.require(row["refine"]==row[method],"invalid fallback")
    scores=grade.evaluate(pack["rows"],pack["methods"])
    summary=grade.report(scores,pack["methods"])
    d.save("pairview_score",dict(type="pairview_diagnostic",summary=summary,rows=scores,
           scorer=sha256(Path(__file__).read_bytes()).hexdigest(),
           grader=sha256(Path(grade.__file__).read_bytes()).hexdigest(),
           prediction=sha256(d.path(name).read_bytes()).hexdigest(),name=name,
           blind=False,operator_confirmed=False,development_only=True))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("name")
    main(**vars(parser.parse_args()))
