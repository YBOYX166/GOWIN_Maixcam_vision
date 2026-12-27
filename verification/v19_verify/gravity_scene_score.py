"""Score only sealed exterior-gravity predictions in an independent process."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import dev_roll as d
import gravity_scene_run as run
import grade


def main(name):
    data = d.read(name)
    uid = sha256(d.path(name).read_bytes()).hexdigest()
    prior = run.prior()
    d.require(data["type"] == "external_gravity" and data["anchor"] == run.SEAL and
              data["board"] is data["blind"] is data["accuracy_verified"] is False and
              data["development_only"] and data["frame_checks"] == 216 and
              data["source"] == run.source() and data["methods"] == list(run.METHODS) and
              data["grid_digest"] == prior["grid_digest"] and len(data["rows"]) == 27,
              "not a sealed exterior-gravity prediction")
    for key, row in data["rows"].items():
        d.require(row["action"] == prior["rows"][key]["solo"], "different anchor")
        d.require(row["cascade"] == (row["candidate"] if "dims" in row["candidate"] else row["action"]),
                  "invalid fallback")
    records = grade.evaluate(data["rows"], run.METHODS)
    summary = grade.report(records, run.METHODS)
    delta = {}
    for role in ("measured", "earlier"):
        items = [r for r in records if r["role"] == role]
        for key in ("pass_sides", "pass_all") if role == "measured" else ("pass_sides",):
            gain = sum(n["cascade"][key] and not n["action"][key] for n in items)
            loss = sum(n["action"][key] and not n["cascade"][key] for n in items)
            delta[role+"_"+key] = dict(gained=gain, lost=loss)
    print("cascade vs action", delta)
    d.require(data["source"] == run.source() and uid == sha256(d.path(name).read_bytes()).hexdigest(),
              "version changed")
    d.save("gravity_scene_score", dict(type="external_gravity_grade", prediction=uid, name=name,
           scorer=sha256(Path(__file__).read_bytes()).hexdigest(),
           grader=sha256(Path(grade.__file__).read_bytes()).hexdigest(),
           summary=summary, rows=records, delta=delta,
           development_only=True, blind=False, board=False, accuracy_verified=False))
    d.require(not any(arm["false"] for arm in summary.values()), "empty_scene_false_positive")


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("seal")
    main(p.parse_args().seal)
