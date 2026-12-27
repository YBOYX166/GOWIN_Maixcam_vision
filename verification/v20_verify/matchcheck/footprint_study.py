"""Q6-only ablation and post-freeze consistency with the projected right face."""
from study import SOURCE, SEAL, code, projections, veto, np, shift_reader, require, wire
from study import measure, upright, Counter, perf_counter, Path, sha256
from geometry_v11.joint import lines
from geometry_v11.v20.matchcheck import footprint


def right_quad(box, cam, face):
    bit = lines.BITS[face.axis]
    visible = lines.facing(np.asarray(box["corners"]), cam)
    start = bit if visible[1, face.axis] else 0
    a, b = lines.BITS[lines.BITS != bit]
    return np.asarray(box["right"])[start + np.array([0, a, a + b, b])]


def diagnostic(name, summary, scope, model, cam, fields):
    checks = Counter()
    for face in scope.faces:
        part = "walls" if face.axis else "roof"
        quad = right_quad(model, cam, face)
        metrics = summary.setdefault((name, part), Counter())
        offsets = []
        for q, masks in fields:
            mask = masks[name]
            r = face.inspect(q, mask, scope.delta)
            y, x = face.y, face.x
            val = q[y, x]/64.
            valid = mask[y, x] & (val > scope.delta) & (x-val >= 5.)
            require(int(valid.sum()) == r["valid"], "trusted_scope")
            bad = valid & (np.abs(val-face.expected) > .75)
            xr = x-np.rint(val)
            # This is an offline geometric diagnostic only, never a new match.
            # Even allowing a one-bin unknown refinement centre, is the complete
            # support compatible with the *same* right projected wall?
            right = np.logical_or.reduce([upright.window.within(quad, xr+k, y, 6., 5.)
                                          for k in (-1, 0, 1)])
            center = upright.window.within(quad, xr, y, 0., 0.)
            metrics.update(rays=r["valid"], inliers=r["inliers"], supported=int(r["ok"]),
                           conflicts=int(r["conflict"]), outside_center=int((bad & ~center).sum()),
                           bad_outside=int((bad & ~right).sum()),
                           ok_outside=int((valid & ~bad & ~right).sum()))
            offsets.append(None if r["median_px"] is None else round(r["median_px"], 3))
            if face.axis == 0:
                checks.update(rays=r["valid"], inliers=r["inliers"], bad_outside=int((bad & ~right).sum()),
                              supported=int(r["ok"]), conflicts=int(r["conflict"]))
        if face.axis == 0:
            print(name, offsets, dict(checks))


def versions():
    return dict(code(), **{p.name:sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__), Path(footprint.__file__))})


def run():
    source = versions()
    print("methods", source)
    known = set()
    timings = []
    summary = {}
    totals = Counter()
    for i, frames, cam, tag in shift_reader.load(SOURCE, SEAL):
        require(i==len(known) and tag not in known and len(frames)==11, "input_change")
        known.add(tag)
        start = perf_counter()
        frozen = footprint.freeze(frames[:8])
        stamp = frozen.fingerprint()
        print("slot", i, "initial_ms", round(1000*(perf_counter()-start),2), "mask", stamp)
        try:
            model, _, full = projections(frames[:8], cam)
        except measure.NUMERIC as ex:
            print("unavailable", str(ex)[:96])
            model = None
        live = [dict(disp_q=f["disp_q"], conf=f["conf"] & wire.CONF_LIVE) for f in frames[8:]]
        fields = []
        for obs in live:
            q, c = obs["disp_q"], obs["conf"]
            start = perf_counter()
            q6 = frozen.inspect(q,c)
            timings.append(1000.*(perf_counter()-start))
            old = wire.reliable(q,c)
            refined = (c & 128) != 0
            masks = {"old":old, "bit7":old & refined, "footprint":q6, "both":q6 & refined}
            for mask, use in masks.items():
                totals[mask] += int(use.sum())
            fields.append((q,masks))
        require(stamp == frozen.fingerprint(), "mask_changed")
        if model is not None:
            print("unchanged veto", veto(model, cam, live))
            for key in totals:
                diagnostic(key, summary, full, model, cam, fields)
        del obs, q, c, frames, fields, live, frozen, old, q6, refined, masks, use
    require(len(known) == 4 and versions() == source, "changed_source")
    print("inspect_ms", np.round(timings, 2))
    print("all", dict(totals))
    for key, counts in summary.items():
        print(*key, dict(counts))


if __name__ == "__main__":
    run()
