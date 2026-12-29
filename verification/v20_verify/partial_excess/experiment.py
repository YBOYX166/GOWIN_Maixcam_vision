"""Shared seals and structural checks for the two E97 processes. No labels."""
from hashlib import sha256
import gc
import json
import time
from pathlib import Path
import re
import sys

import psutil

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "geometry"), str(HERE.parent / "registration")]
import partial_predict as original
import observations as stream
from partial_predict import checks, d, digest, native, partial, reference, save
from geometry_v11.v20 import partial_excess as experiment

require, np = d.require, d.np
HOME = d.ROOT / ".sim_out" / "v20"
SEALS = {
    "single": reference.DIGEST,
    "registration/first01": "32edc8ec8cd0386f795af6096f7471ecf3adb0039b61836c448b430a5dae808f",
    "geometry/partial01": "74667f8e1117c7d546cf0d1d90ac33705ffbb4a545087e20cdbeb6eb640080d3",
    "face_information/02": "fff7e7c24dcb267410e3e6bb5656bafe92294a1a52ee9b6bad945299e626e6bb",
}
METHODS = experiment.METHODS
ARMS = ("refine", "front_bundle", *METHODS, "registered_refine", "absolute", "absolute_front_bundle",
        *("absolute_" + name for name in METHODS))
SCOPE = dict(origin="e97_partial_excess_v1", blind=False, board=False, operator_confirmed=False,
             publishable=False, accuracy_verified=False, exposures=216, passes=2,
             methods=list(METHODS), arms=list(ARMS), controls=SEALS)


def room():
    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", mem.rss) / 1048576
    available = stream.memory()
    if 2.35 < available <= 2.5 and peak < 215.:
        gc.collect()
        end = time.monotonic() + 4.
        while 2.35 < available <= 2.5 and time.monotonic() < end:
            time.sleep(.25)
            available = stream.memory()
    require(available > 2.5 and peak < 215.,
            f"postpone_low_ram available_GiB={available:.2f} peak_MiB={peak:.1f}")
    return round(peak, 2)


def ungraded():
    return (original.ungraded() and stream.ungraded() and not any(
        name in sys.modules for name in ("score_excess", "score_information", "field_lab_score")))


def folder(run):
    require(re.fullmatch("[0-9]{2}", run), "two_digit_run")
    result = HOME / "partial_excess" / run
    require(result.resolve() == result, "redirected_output")
    return result


def source():
    verify = d.ROOT / "verification" / "v11_verify"
    paths = [*HERE.glob("*.py"), Path(stream.__file__), d.DRIVER / "grade.py",
             verify / "joint_score.py", verify / "field_lab_score.py",
             *Path(experiment.__file__).parent.glob("*.py")]
    return {**original.source(), **{p.relative_to(d.ROOT).as_posix(): digest(p) for p in paths}}


def sealed(path, expected):
    tag = path.with_suffix(".sha256")
    require(path.resolve() == path and tag.resolve() == tag, "redirected_seal")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected == tag.read_text("ascii").strip(), "bad_seal")
    return json.loads(raw)


def controls():
    base = reference.baseline()
    def load(key):
        return sealed(HOME / key / "predictions.json", SEALS[key])
    a, b = load("geometry/partial01"), load("face_information/02")
    # The two archived runs used distinct reconstructions. Bind each arm to
    # its own exact baseline, never a user-defined tolerance on their spans.
    reg = load("registration/first01")
    require(reg["kind"]=="v20_photometric_registration" and reg["development_only"] is True
            and reg["camera"]==base["camera"] and reg["checked_exposures"]==216
            and not any(reg[k] for k in ("blind","board","operator_confirmed","accuracy_verified"))
            and not reg["fit"]["publishable"] and set(reg["rows"])==set(base["rows"]),
            "untrusted_registration")
    require(a["origin"] == "E97_development_partial_v20" and a["approved_dev"] is True
            and a["baseline"] == reference.DIGEST and b["scope"] == "e97_dev"
            and all(a[key] is False for key in ("blind", "board", "operator_confirmed"))
            and all(b[key] is False for key in ("blind", "device", "authority", "operator_confirmed"))
            and a["checked_exposures"] == b["pairs"] == 216, "untrusted_history")
    require(set(base["rows"]) == set(a["rows"]) == set(b["rows"]), "different_inputs")
    prior = {}
    for uid, row in base["rows"].items():
        single = row["refine"]
        front, multi = a["rows"][uid], b["rows"][uid]
        registered = reg["rows"][uid]["refine"]
        require(front["single"] == single and multi["refine"] == registered
                and ("dims" in single)==("dims" in registered),"different_refine")
        attempted = "dims" not in single
        require(front["attempted"] == attempted and
                (multi["absolute"] == single if attempted else front["front_bundle"] == single),
                "changed_coverage")
        for model in (registered, multi["absolute"], front["front_bundle"]):
            require(checks.shape(model, base["camera"]) == model, "nonphysical_control")
        prior[uid] = dict(refine=single, registered_refine=registered,
                          absolute=multi["absolute"], front_bundle=front["front_bundle"],
                          attempted=attempted, witnesses=front.get("witnesses", []),
                          eligible=front.get("eligible_faces", 0), audit=front.get("audit", {}))
    require(sum(r["eligible"] > 0 for r in prior.values()) == a["active_gallery_size"]
            and sum(r["attempted"] for r in prior.values()) == 8, "changed_gallery")
    return base["camera"], base["grid_digest"], prior


def _check_trial(model, audit, count, previous, camera):
    require(audit["publishable"] is False and (audit["reason"] == "ok") == ("dims" in model)
            and checks.shape(model, camera) == model, "invalid_model")
    if "dims" not in model:
        require(audit["reason"] == model["reason"], "changed_refusal")
        return
    require(count >= 2 and audit["rim"]["edge"] == previous["held_rim"]["edge"]
            and 0. <= audit["rim"]["error_px"] < 1.5 and audit["rim"]["samples"] >= 8
            and audit["texture"] > .55 and 0. <= audit["sensitivity"] <= .002
            and len(audit["views"]) == count + 1, "unsupported_reconstruction")
    for view in audit["views"]:
        require(view["shift_px"] <= 8. and view["edge_px"] < .92
                and max(view["median_q6_px"]) < .32, "invalid_view")
    stats = audit["fit"]
    for key in ("hidden_information_fraction", "final_depth_fraction"):
        w = np.asarray(stats[key], float)
        require(w.shape == (count + 1,) and np.isfinite(w).all() and w[0] == 0.
                and min(w) >= 0. and abs(sum(w) - 1.) < 1.e-8 and sum(w > .02) >= 2,
                "missing_depth_witness")
    ordered = np.asarray(stats["canonical_sides_mm"])
    require(ordered.shape == (3,) and np.allclose(sorted(ordered[1:]), sorted(model["dims"][:2]))
            and abs(ordered[0] - model["dims"][2]) < .01, "wrong_axis_order")
    for rel in (np.array(stats["relative_sigma"]), np.array(stats["final_sigma_mm"]) / ordered):
        require(rel.shape == (3,) and 0. < min(rel) <= max(rel) < .08, "weak_leverage")


def verify(data, camera, prior):
    """Reconstruct all arms only after a complete, sealed eight-query roster."""
    require(data["scope"] == SCOPE and data["source"] == source(), "changed_experiment")
    trials = data["queries"]
    require(set(trials) == {key for key, r in prior.items() if r["attempted"]}, "missing_query")
    result = {}
    for key, fixed in prior.items():
        row = {m: fixed[m] for m in ("refine", "registered_refine", "absolute", "front_bundle")}
        if fixed["attempted"]:
            saved, refs = trials[key], fixed["witnesses"]
            require(saved["witnesses"] == refs and key not in refs and len(set(refs)) == len(refs)
                    and all(prior[k]["eligible"] > 0 for k in refs)
                    and saved["control_reason"] == fixed["audit"]["reason"]
                    and set(saved["trials"]) == set(METHODS), "changed_support")
            if "dims" in fixed["front_bundle"]:
                require(len(refs) >= 2 and saved["negative_controls"] ==
                        ["duplicated_witness", "insufficient_reciprocal_views"], "missing_controls")
            else:
                require(not refs and not saved["negative_controls"], "unexpected_sources")
            for method in METHODS:
                trial = saved["trials"][method]
                model = trial["model"]
                _check_trial(model, trial["audit"], len(refs), fixed["audit"], camera)
                if "dims" in model:
                    require(all(not np.allclose(model["dims"], prior[r]["refine"]["dims"],
                                                atol=1.e-8, rtol=1.e-9) for r in refs), "copied_size")
                else:
                    model = fixed["refine"]
                row[method] = model
        else:
            for method in METHODS:
                row[method] = fixed["refine"]
        for method in ("front_bundle", *METHODS):
            row["absolute_" + method] = row[method] if fixed["attempted"] else row["absolute"]
        result[key] = row
    return result
