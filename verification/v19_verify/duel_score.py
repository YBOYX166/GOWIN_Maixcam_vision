"""Score frozen E97 developer predictions separately. No candidate import."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import dev_roll as d
import duel_run as runner
import grade


def checked(name):
    pack = d.read(name)
    d.require(pack["type"] == "duel_e97_v1" and pack["development_only"] is True and
              pack["board"] is pack["blind"] is pack["accuracy_verified"] is False and
              pack["methods"] == list(runner.METHODS) and len(pack["rows"]) == 27,
              "wrong evaluation")
    plan, _, cam = runner.setup()
    d.require(pack["source"] == runner.identity(pack["route"]) and plan.digest == pack["grid_digest"]
              and pack["camera"] == cam, "mixed code or camera")
    for row in pack["rows"].values():
        for k in runner.METHODS:
            d.require(runner.shape(row[k], cam) == row[k], "malformed model")
        d.require(row["cascade"] == (row["solo"] if "dims" in row["solo"] else row["refine"]),
                  "wrong fallback")
    return pack


def pairs(records, method, role, field):
    rows = [r for r in records if r["role"] == role]
    old = [r["refine"][field] for r in rows]
    new = [r[method][field] for r in rows]
    return dict(gained=sum(b and not a for a,b in zip(old,new)),
                lost=sum(a and not b for a,b in zip(old,new)))


def main(name, details=False):
    pack = checked(name)
    uid = sha256(d.path(name).read_bytes()).hexdigest()
    records = grade.evaluate(pack["rows"], runner.METHODS)
    summary = grade.report(records, runner.METHODS, details=details)
    delta = {role+"_"+field:pairs(records, "cascade", role, field)
             for role in ("measured","earlier") for field in ("pass_sides","pass_all")
             if field == "pass_sides" or role == "measured"}
    print("cascade vs refine", delta)
    d.require(sha256(d.path(name).read_bytes()).hexdigest() == uid and
              runner.identity(pack["route"]) == pack["source"], "mixed score")
    d.save("duel_"+pack["route"]+"_score",
           dict(type="duel_grade_v1", route=pack["route"], name=name, prediction=uid,
                scorer=sha256(Path(__file__).read_bytes()).hexdigest(),
                grader=sha256(Path(grade.__file__).read_bytes()).hexdigest(),
                summary=summary, delta=delta, rows=records, development_only=True, board=False,
                blind=False, accuracy_verified=False))
    if any(x["false"] for x in summary.values()):
        print("INELIGIBLE: false positive on empty background")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("name")
    p.add_argument("--details", action="store_true")
    main(**vars(p.parse_args()))
