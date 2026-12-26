"""Grade a complete, sealed finite-window development run in a separate process."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import dev_roll as d
import grade
import window_compare_boxes as experiment


def main(name):
    pack = d.read(name)
    d.require(pack["type"] == "window_dev" and pack["development_only"] is True
              and pack["blind"] is False and pack["board"] is False and pack["accuracy_verified"] is False,
              "unexpected origin")
    d.require(pack["source"] == experiment.sources() and pack["methods"] == list(experiment.METHODS)
              and len(pack["rows"]) == 27, "mixed versions")
    for output in pack["rows"].values():
        experiment.validate(output)
    d.require(pack["temporal_guard"] is True, "missing temporal challenge")
    rows = grade.evaluate(pack["rows"], pack["methods"])
    totals = grade.report(rows, pack["methods"])
    d.save("window_scores", dict(type="window_dev_score", development_only=True, blind=False,
           board=False, accuracy_verified=False, source=sha256(d.path(name).read_bytes()).hexdigest(),
           runner=sha256(Path(__file__).read_bytes()).hexdigest(),
           grader=sha256(Path(grade.__file__).read_bytes()).hexdigest(), summary=totals, rows=rows))
    d.require(not any(v["false"] for v in totals.values()), "empty reference hallucination")


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("name")
    main(**vars(p.parse_args()))
