"""Independent read-only scoring of a complete, already sealed experiment.

The synthetic custodial metadata is opened only after the file, estimator,
camera, exposure receipts, candidate hashes and all decisions have checked.
"""
from predict import (ArgumentParser, SUITES, sources, inputs, mobile, work, hd, io,
                     require, np, write, digest, peak, wire, json)


def read_bundle(dest, seal):
    manifest = dest/"manifest.json"
    require(digest(manifest) == seal, "wrong_seal")
    metadata = io.read(manifest)
    require(metadata["versions"] == sources() and metadata["synthetic"] is True
            and metadata["physical"] is False and metadata["blind"] is False
            and metadata["suites"] == SUITES, "provenance")
    names = [(key,i) for key in SUITES for i in range(1 if key == "shift_walk" else 3)]
    trials = {}
    for (name, i), (file, sha) in zip(names, metadata["trials"], strict=True):
        require(file == f"{name}_{i}.json" and digest(dest/file) == sha, "changed_record")
        row = io.read(dest/file)
        require(row["source"] == SUITES[name] and row["suite"] == name and row["index"] == i,
                "wrong_trial")
        plan = work.Plan(row["frozen"].encode("utf-8"), row["digest"])
        require(plan.unpack()["cam"] == row["cam"] and plan.digest == row["decision"]["detail"]["frozen"],
                "wrong_plan")
        trials[name,i] = row, plan
    for name in SUITES:
        live = []
        for i, frames, cam, receipt in inputs(name):
            row, plan = trials[name, i//4]
            require(row["cam"] == cam and row["slots"][i] == receipt, "changed_source")
            data = [(f["disp_q"].copy(), f["conf"] & wire.CONF_LIVE) for f in frames[8:]]
            del frames
            if i % 4 != 3:
                live.append(data)
                if len(live) == 3:
                    got = work.review(plan, live, independent=True)
                    require(hd._plain(got) == row["decision"], "changed_live_gate")
                    live.clear()
            else:
                result = work._one(row["control"]["proposal"], cam, work._fields(data,3))
                require(hd._plain(result) == row["empty_check"], "changed_control")
        peak()
    require(digest(manifest)==seal, "changed_seal")
    return trials


def schedule(name):
    # The same synthetic schedules and thresholds as the existing graders.
    # Only errors and aggregate decisions leave this process.
    if name == "shift_walk":
        from shift_stage import private_plan
        folder, _, ref, header = mobile.validate(name)
        plan = private_plan(folder, ref, header)
        require(plan["tier"] == 2000, "tier")
    else:
        folder = io.root(name)
        _, _, header = io.validate(folder)
        key = folder / "custody" / "plan.json"
        require(digest(key) == header["schedule_commit"], "changed_schedule")
        plan = io.read(key)
    return plan


def evaluate(row, plan, labels):
    import shift_grade
    import material_grade

    index = row["index"]
    target = [f["object"] for f in labels["slots"][4*index:4*index+4]]
    require(target[3] is None and all(k is not None for k in target[:3]), "sequence")
    mobile_case = row["suite"] == "shift_walk"
    same = mobile_case or len({o["identity"] for o in target[:3]}) == 1
    if not mobile_case:
        require(same == labels["groups"][index]["same_object"], "identity_binding")
    threshold = {2000:2., 3000:3.}[labels["tier"]]
    training = plan.unpack()
    gate = row["decision"]
    output = {"same":same, "accepted":gate["accepted"], "legacy":gate["legacy_ok"],
              "wrong_merge":not same and gate["accepted"],
              "identity":gate["continuity"]["reason"], "vetoes":gate["detail"]["vetoes"],
              "false_empty":row["control"]["proposal"] is not None, "fit_ms":row["fit_ms"],
              "empty_confirmed":row["empty_check"]["strict"], "limit_pct":threshold}

    def compare(i, model):
        value = shift_grade.geometry(model, row["cam"])
        if mobile_case:
            entry = shift_grade.compare(target[i], value)
            return entry.get("errors_pct")
        return material_grade.compare(target[i], value, threshold).get("errors")

    def errors(key, models, ids, proof):
        values = [compare(i, model) for i,model in zip(ids, models, strict=True)]
        peak_errors = (np.max(values,axis=0).tolist() if all(k is not None for k in values)
                       else None)
        output[key] = dict(axes=bool(peak_errors and max(peak_errors[:3]) < threshold),
                           five=bool(peak_errors and max(peak_errors) < threshold),
                           live=bool(len(proof)==len(ids) and all(r["strict"] for r in proof)),
                           errors=values, worst=peak_errors)

    errors("initial", [q["proposal"] for q in training["independent"]], range(3),
           gate["detail"]["independent"])
    errors("previous", [q["model"] for q in gate["seeds"]], range(3),
           gate["detail"]["independent"])
    for key, fit in training["fits"].items():
        ids = [int(c) for c in key[-2:]] if key.startswith("pair") else [0,1,2]
        models = fit["candidates"]
        if models:
            size = np.asarray([k["dims"] for k in models])
            require(len(models)==len(ids) and np.allclose(size, size[0]), "different_shapes")
        if same:
            errors(key, models or [None]*len(ids), ids, gate["detail"]["checks"][key])
        else:
            output[key] = dict(numeric_score="withheld_on_swap", proposed=bool(models))
        output[key].update(reason=fit["reason"], stability=fit.get("stability"),
                           transfer=fit.get("transfer"))
    if gate["accepted"]:
        require(gate["legacy_ok"] and not gate["continuity"]["additional_veto"]
                and gate["views"] == training["fits"]["linked"]["candidates"]
                and not gate["detail"]["vetoes"], "unqualified_candidate")
    else:
        require("views" not in gate, "leaked_rejection")
    return output


def grade(output, seal):
    dest = mobile.dest(output)
    path = dest / "diagnostics.json"
    require(not path.exists(), "already_assessed")
    trials = read_bundle(dest,seal)
    report = {}
    for name in SUITES:
        labels = schedule(name)
        for i in range(1 if name == "shift_walk" else 3):
            result = evaluate(*trials[name,i], labels)
            report[f"{name}_{i}"] = result
            print(name, i, "same", result["same"], "empty", result["false_empty"],
                  "wrong", result["wrong_merge"], "veto", result["vetoes"])
            if result["same"]:
                for key in ("initial","previous","pair01","pair02","pair12","shape","linked"):
                    e = result[key]
                    print(key, "worst", np.round(e["worst"],3) if e["worst"] else None,
                          "live",e["live"],e.get("stability"),e.get("transfer"),e.get("reason"))
    require(digest(dest/"manifest.json")==seal, "changed_trial")
    record = dict(input=seal, diagnostic_only=True, results=report, peak_mib=peak())
    write(path,io.text(hd._plain(record)))
    print("SCORE",digest(path),record["peak_mib"],"MiB")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("seal")
    grade(**vars(parser.parse_args()))
