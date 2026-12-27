"""No labels until every arm, veto and fallback is frozen."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from observations import d, HERE, ROOT, memory, read, samples, measure, tr, native, ungraded
from geometry_v11.v20 import registration as reg
import duel_mv

OUT = ROOT / ".sim_out/v20/registration"
METHODS = ("refine", *reg.ARMS)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def sources():
    stack = [*HERE.glob("*.py"), Path(d.__file__), Path(tr.__file__), Path(duel_mv.__file__),
             Path(tr.control.__file__), Path(tr.archive.__file__), native.SO, native.TAG,
             d.ROOT/"software/host_pc/udp_contest_v9.py",
             d.ROOT/"verification/v19_verify/grade.py"]
    stack += [d.ROOT/"verification/v11_verify"/(s+".py") for s in
              ("studio_batch", "dev_pixels", "hallway_replay", "joint_score", "field_lab_score")]
    stack += list(d.CORE.glob("*.py"))
    for name in ("optics","joint","quality","v19","v20/registration"):
        stack += list((d.CORE/name).glob("*.py"))
    return {k.relative_to(ROOT).as_posix():sha(k) for k in sorted(set(stack))}


def directory(name):
    d.require(name.isascii() and name.replace("_","").isalnum() and len(name)<=48,"invalid_run")
    f = OUT / name
    d.require(f.resolve() == f, "directory_alias")
    return f


def write(path, record):
    body = json.dumps(record, sort_keys=True, default=d.plain, allow_nan=False,
                      separators=(",",":")).encode("ascii")
    seal = sha256(body).hexdigest()
    with path.open("xb") as stream:
        stream.write(body)
    with path.with_suffix(".sha256").open("x",encoding="ascii") as stream:
        stream.write(seal+"\n")
    print(path.name, seal, flush=True)


def checkpoint():
    d.require(memory()>2.5, "postpone_low_ram")


def validate(keys, originals, visits, cam, trials):
    """Replay through the same current-exposure guards as the v19 baseline."""
    rows = {}
    for i, (key, frames, camera) in enumerate(samples()):
        checkpoint()
        d.require(key == keys[i] and camera == cam, "changed_development_roll")
        view = visits[i]
        base = originals[i]
        row = dict(refine=base, decision={}, reports={})
        seen = native.Evidence(frames) if view is not None else None
        for method, trial in trials[i].items():
            model = trial.proposal
            record = dict(sources=[keys[j] for j in trial.support],
                          residual=tr.clean(trial.status))
            if "dims" in model:
                d.require(view is not None and "dims" in base and
                          (bool(trial.support) == (method != "scale")) and
                          key not in record["sources"], "missing_self_or_independent_views")
                try:
                    model = duel_mv.validate(frames, view.packet.chart, base, model,
                                             seen, view.method)
                except measure.NUMERIC as exc:
                    record["veto"] = str(exc)[:80]
                    model = dict(reason=record["veto"] or "current_validation")
            row[method] = model if "dims" in model else base
            row["decision"][method] = model.get("reason", "used")
            row["reports"][method] = record
        rows[key] = row
    return rows


def main(run):
    root = directory(run)
    d.require(not root.exists() and ungraded(), "existing_output_or_mixed_process")
    fixed = sources()
    start = perf_counter()
    keys, originals, views, cam, reasons = read()
    baseline = perf_counter()
    print("coverage",Counter(reasons), "free_ram",round(memory(),2),flush=True)
    checkpoint()
    trials, audit = reg.diagnose(views, checkpoint=checkpoint)
    mid = perf_counter()
    print({k:v for k,v in audit.items() if k not in ("elapsed_ms","candidate_edges")},flush=True)
    audit["candidate_edges"] = [(keys[i],keys[j]) for i,j in audit["candidate_edges"]]
    checkpoint()
    rows = validate(keys, originals, views, cam, trials)
    elapsed = dict(baseline_s=baseline-start, registration_s=mid-baseline,
                   validation_s=perf_counter()-mid)
    d.require(len(rows)==27 and ungraded() and sources()==fixed, "incomplete_or_changed_solver")
    for method in reg.ARMS:
        decisions = Counter(r["decision"][method] for r in rows.values())
        print(method, decisions, d.summary(audit["elapsed_ms"][method]))
    print(elapsed)
    root.mkdir(parents=True, exist_ok=False)
    write(root/"predictions.json",dict(kind="v20_photometric_registration", methods=METHODS,
          checked_exposures=27*8, camera=cam, source=fixed, implementation=d.np.__version__,
          opencv=d.cv2.__version__, elapsed=elapsed, fit=audit, rows=rows, development_only=True,
          accuracy_verified=False, operator_confirmed=False, blind=False, board=False))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("run")
    main(p.parse_args().run)
