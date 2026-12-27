"""Identity-blind E97 partial-view predictions. No grade imports in this process."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "verification" / "v19_verify"))
import dev_roll as d
import duel_run as checks
import partial_transfer_manifest as reference
from geometry_v11 import grid_cache, measure
from geometry_v11.optics import native
from geometry_v11.v19 import burst_fast
from geometry_v11.v20 import partial

OUT = ROOT / ".sim_out" / "v20" / "geometry"
METHODS = ("single", "front_bundle", "rim_bundle")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def source():
    files = [*HERE.glob("partial_*.py"), Path(d.__file__), Path(reference.__file__),
             Path(checks.__file__), Path(checks.archive.__file__), grid_cache.MODULE,
             grid_cache.STAMP, native.SO, native.TAG, ROOT / "software/host_pc/udp_contest_v9.py",
             ROOT / "verification/v19_verify/grade_repeat.py"]
    files.extend(ROOT / "verification" / "v11_verify" / (s + ".py")
                 for s in ("studio_archive", "studio_batch", "hallway_replay", "dev_pixels"))
    files.extend(d.CORE.glob("*.py"))
    for folder in ("field_lab", "joint", "quality", "optics", "v19"):
        files.extend((d.CORE / folder).glob("*.py"))
    for pattern in ("hd*.py", "partial*.py"):
        files.extend((d.CORE / "v20").glob(pattern))
    if burst_fast.MODULE.is_file():
        files += [burst_fast.MODULE, burst_fast.STAMP]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in sorted(set(files))}


def folder(run):
    d.require(run.isascii() and run.replace("_", "").isalnum(), "invalid_run")
    path = OUT / run
    d.require(path.resolve() == path, "redirected_output")
    return path


def save(path, payload):
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      default=d.plain, allow_nan=False).encode("ascii")
    with path.open("xb") as stream:
        stream.write(body)
    seal = sha256(body).hexdigest()
    with path.with_suffix(".sha256").open("x", encoding="ascii") as stamp:
        stamp.write(seal + "\n")
    print(path.name, seal, flush=True)


def ungraded():
    return checks.ungraded() and not any(k in sys.modules for k in
                    ("partial_score", "grade_repeat", "partial_transfer_score", "grade_repeat_paired"))


def main(run):
    d.require(ungraded() and native.connect(), "separate_ungraded_process_required")
    output = folder(run)
    output.mkdir(parents=True, exist_ok=False)
    baseline = reference.baseline()
    plan, maps, camera = checks.setup()
    d.require(plan.digest == baseline["grid_digest"] and camera == baseline["camera"], "grid_binding")
    frozen = source()
    index, gallery, queries, rows = [], [], [], {}
    for key, raw, cam in d.samples():
        d.require(cam == camera and key in baseline["rows"] and key not in rows and
                  not maps.flags.writeable and d.np.array_equal(plan.plan, maps.ravel()) and
                  all(plan.check(f.tobytes()) == 0 for f in raw), "unverified_inputs")
        base = baseline["rows"][key]["refine"]
        rows[key] = dict(single=base, attempted="dims" not in base)
        if "dims" in base:
            rows[key].update(front_bundle=base, rim_bundle=base)
            try:
                anchor = partial.enroll(raw, dict(cam), base)
                rows[key]["eligible_faces"] = len(anchor.views)
                if anchor.views:
                    index.append(key)
                    gallery.append(anchor)
            except measure.NUMERIC as exc:
                rows[key]["enrollment_refusal"] = str(exc)[:72]
        else:
            queries.append((key, raw))
    d.require(set(rows) == set(baseline["rows"]) and len(queries) == 8, "missing_development_inputs")
    for key, raw in queries:
        # The solver sees opaque in-memory observations, never these keys.
        model, audit = partial.reconstruct(raw, dict(camera), gallery, ablation=True)
        d.require(audit["publishable"] is audit["identity_confirmed"] is False, "unguarded_result")
        slots = audit.pop("support", [])
        evidence = [index[s] for s in slots]
        if "retired" in audit:
            audit["retired"]["source"] = index[audit["retired"].pop("slot")]
        alt = audit.pop("rim_trial", {})
        first = checks.shape(model if model else dict(reason=audit["reason"]), camera)
        second = checks.shape(alt.pop("box"), camera) if "box" in alt else dict(
            reason=alt.get("reason", audit["reason"]))
        if model:
            d.require(len(set(evidence)) >= 2 and key not in evidence
                      and all(not d.np.allclose(first["dims"], rows[k]["single"]["dims"],
                              rtol=1.e-9, atol=1.e-8) for k in evidence), "copied_model")
            # The same data must not be laundered as multiple captures.
            a = gallery[slots[0]]
            _, guard = partial.reconstruct(raw, camera, [a, a])
            d.require(guard["reason"] == "duplicated_witness", "duplicate_visit_not_rejected")
            unrelated = [g for uid, g in zip(index, gallery, strict=True) if uid not in evidence
                         and uid != audit.get("retired", {}).get("source")]
            false, refused = partial.reconstruct(raw, camera, unrelated)
            d.require(false is None, "unrelated_gallery_returned_model")
            audit["negative_controls"] = [guard["reason"], refused["reason"]]
        rows[key].update(front_bundle=first, rim_bundle=second, witnesses=evidence, audit=audit,
                         secondary=alt)
        d.require(d.digest(raw) == key, "mutated_burst")
        print("candidate", audit["reason"], "auxiliary_views", len(evidence),
              "rim", second.get("reason", "ok"), flush=True)
    d.require(ungraded() and frozen == source() and baseline == reference.baseline(),
              "mixed_sources_or_truth")
    save(output / "predictions.json", dict(origin="E97_development_partial_v20", source=frozen,
         approved_dev=True, blind=False, board=False, accuracy_verified=False,
         operator_confirmed=False, baseline=reference.DIGEST, rows=rows, methods=METHODS,
         checked_exposures=27 * 8, active_gallery_size=len(gallery)))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("run")
    main(parser.parse_args().run)
