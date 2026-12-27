"""A single sealed E97 replay. No other folders or exposure lists are accepted."""
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"registration"/"leverage"))
import predict_directions as info
from observations import samples, native, memory, ungraded, tr, measure
from predict import d, sha, duel_mv
from geometry_v11.v20 import rim_scale

PREVIOUS = ("first01", "32edc8ec8cd0386f795af6096f7471ecf3adb0039b61836c448b430a5dae808f")
ARMS = ("refine", *rim_scale.ARMS)


def version():
    files = (Path(__file__), HERE/"score_rim.py", *Path(rim_scale.__file__).parent.glob("*.py"))
    return dict(info.version(), **{p.relative_to(d.ROOT).as_posix():sha(p) for p in files})


def replay_delta(current, sealed):
    """Keep per-unit reproducibility diagnostics separate from geometry."""
    if current == sealed:
        return "identical", {}
    numeric = ("dims", "corners", "xyz", "range_mm", "rig_range_mm", "volume_cm3", "left", "right")
    if ("dims" in current) != ("dims" in sealed):
        return "availability", {}
    if current.get("reason") != sealed.get("reason"):
        return "refusal", {}
    d.require(current.keys() == sealed.keys() and "dims" in sealed and
              all(current[k] == sealed[k] for k in sealed if k not in numeric), "anchor_state_changed")
    errors = {}
    for key in numeric:
        a, b = d.np.asarray(current[key]), d.np.asarray(sealed[key])
        d.require(a.shape == b.shape and d.np.isfinite(a).all() and d.np.isfinite(b).all(), "anchor_type")
        errors[key] = float(d.np.max(d.np.abs(a-b)))
    return "coordinates", errors


def evaluate(frames, camera, base, current):
    # The solver receives no UID, graph edges, role, nominal distance or labels.
    row = dict.fromkeys(ARMS, base)
    row.update(decisions={}, diagnostic={}, elapsed_ms=0.)
    if "dims" not in base:
        row["decisions"] = dict.fromkeys(ARMS[1:], "no_anchor")
        return row
    start = perf_counter()
    try:
        evidence = rim_scale.inspect(frames, dict(camera), base)
    except measure.NUMERIC:
        row["decisions"] = dict.fromkeys(ARMS[1:], "unobserved")
        return row
    row["elapsed_ms"] = 1000.*(perf_counter()-start)
    candidates = evidence.pop("proposals")
    row["diagnostic"] = tr.clean(evidence)
    if current is None:
        # A replay mismatch disables that exposure's optional update. The
        # frozen local measurement still has its own unchanged input.
        row["decisions"] = dict.fromkeys(ARMS[1:], "replay_changed")
        return row
    # Reuse the established independent visibility, movement, and Q6 gates.
    ev = native.Evidence(frames) if candidates else None
    for arm in ARMS[1:]:
        if arm not in candidates:
            row["decisions"][arm] = evidence["veto"][arm]
            continue
        try:
            proposal = tr.shape(candidates[arm], camera)
            verified = duel_mv.validate(frames, current.chart, base, proposal, ev, current.proposal["method"])
            d.require(verified == proposal, "unverified_geometry")
            row[arm] = proposal
            row["decisions"][arm] = "used"
        except measure.NUMERIC:
            # Never serialize arbitrary exceptions containing data references.
            row["decisions"][arm] = "current_guard"
    return row


def run():
    d.require(ungraded() and "score_rim" not in sys.modules and native.connect(), "prediction_only")
    frozen = version()
    models, _, camera = info.previous(*PREVIOUS)
    d.require(memory() > 2., "defer_low_memory")
    rows, replay, maximum = {}, Counter(), Counter()
    for uid, frames, cam in samples():
        d.require(uid not in rows and uid in models and cam == camera and len(frames) == 8, "input")
        first, state, base = tr.anchors(frames, dict(cam))
        status, delta = replay_delta(base, models[uid])
        replay[status] += 1
        for key, error in delta.items():
            maximum[key] = max(maximum[key], error)
        rows[uid] = evaluate(frames, dict(cam), models[uid], state if status == "identical" else None)
        del first, state, frames
    d.require(len(rows) == 27 and set(rows) == set(models) and ungraded()
              and "score_rim" not in sys.modules and frozen == version(), "changed")
    for key in ARMS[1:]:
        print(key, Counter(row["decisions"][key] for row in rows.values()))
    observed = [r["diagnostic"] for r in rows.values() if r["diagnostic"]]
    print("anchor and diagnostic", sum("dims" in m for m in models.values()), len(observed))
    print("counts", {k:sum(bool(row[k]) for row in observed) for k in
          ("upright_pairs", "wall_votes", "contact_votes", "overlap", "full_axes_supported")})
    print("plane refusals", Counter(label for row in observed for label in row["failures"]))
    print("new audit time only", d.summary([r["elapsed_ms"] for r in rows.values() if r["elapsed_ms"]]))
    print("independent replay", dict(replay), "max delta by unit", dict(maximum))
    d.save("v20_rim_scale", dict(scope="e97_dev", checked=216, sources=frozen, prior=PREVIOUS,
           replay=dict(replay), replay_max=dict(maximum), numpy=d.np.__version__, cv2=d.cv2.__version__,
           arms=ARMS, rows=rows, blind=False, board=False, publishable=False, operator_confirmed=False))


if __name__ == "__main__":
    run()
