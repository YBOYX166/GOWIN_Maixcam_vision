"""Grade a precommitted development comparison in a second, -s -B process."""
from argparse import ArgumentParser
from hashlib import sha256
import sys

from dev_fit import budget, d, KIND, METHODS, ungraded, version


def table(recs):
    for tier in (500, 1000, 2000, 3000):
        rows = [s for s in recs if s["tier"] == tier]
        print("tier", tier, "n", len(rows), flush=True)
        for name in METHODS:
            valid = [v[name]["rel_pct"][:3] for v in rows if "rel_pct" in v[name]]
            print(name, "found", len(valid), "pass", sum(bool(v[name]["pass_sides"]) for v in rows),
                  "median", d.np.round(d.np.median(valid, axis=0), 3).tolist() if valid else [])


def grade_one(name, digest):
    budget.restrict()
    d.require(sys.flags.no_user_site and sys.dont_write_bytecode and ungraded()
              and d.np.__version__ == "1.26.4" and name.startswith("e97_pair_fit_"),
              "isolated_development_score")
    path = d.path(name)
    d.require(sha256(path.read_bytes()).hexdigest() == digest, "prediction_hash")
    p = d.read(name)
    d.require(p["kind"] == KIND and p["methods"] == list(METHODS)
              and p["files"] == version() and p["development_only"] is True
              and p["held_out"] is False and p["accuracy_verified"] is False
              and p["prediction_numpy"] == "2.0.2" and len(p["rows"]) == 27,
              "prediction_binding")
    import grade
    rows = grade.evaluate(p["rows"], METHODS)
    report = grade.report(rows, METHODS)
    table(rows)
    d.require(sha256(path.read_bytes()).hexdigest() == digest and version() == p["files"],
              "changed_after_prediction")
    d.save("e97_pair_score", dict(kind=KIND, development_only=True, held_out=False,
                                accuracy_verified=False, prediction=digest, aggregate=report))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("digest")
    grade_one(**vars(parser.parse_args()))
