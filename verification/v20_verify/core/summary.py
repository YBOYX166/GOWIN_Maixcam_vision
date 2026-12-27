"""Distil the HD20 receipts from local logs and recompute the measured gates.

Nothing in this file runs PDS or RTL. It can only inspect completed digital
runs. No live board, images, calibrated depth or contest-pass claims.
"""
import argparse
from json import dumps, loads
import re

import cdc
import chain
import evidence
import flow
import sensor
import sensor_y8
import timing
import run
import numpy as np
from run import HERE, OUT, HD, sha, write, require


def digest(path):
    return sha(path.read_bytes())


def same(body, path):
    require(loads(path.read_bytes()) == body, "changed evidence "+str(path))


def model(target, inputs, params=None):
    path = OUT / target
    manifest = loads((path / "sources.json").read_bytes())
    expected = {name: sha(blob) for name, blob in inputs.items()}
    require(expected == manifest["sources"] and manifest.get("parameters") == params,
            "model mismatch "+target)
    require(expected == {p.name: digest(p) for p in (path/"src").glob("*.v")}, "source mismatch "+target)
    return digest(path / "sources.json")


def firmware(y8=False):
    path = OUT/("sensor_y8" if y8 else "sensor_final")
    raw = loads((path/"receipt.json").read_bytes())
    require(raw["synthetic"] and not raw["board"], "test provenance")
    camera = sensor_y8 if y8 else sensor
    sources = camera.sensor_sources()
    require({n: sha(blob) for n, blob in sources.items()} == raw["sources"], "generated sensor sources")
    results = {}
    for m in ((3,) if y8 else sensor.MODES):
        t = path/str(m)
        for n, content in sources.items():
            require((t/n).read_bytes() == content, "controller hash "+n)
        log = {}
        for key in ("tb_camera_sccb_v10", "tb_hd_phase_v20"):
            f = t/(key+".txt")
            require(digest(f) == raw["modes"][str(m)][key], "sensor receipt hash")
            log[key] = f.read_text()
        boot, phase = log.values()
        reads = len(camera.READS)
        require(boot.count("REJECT startup") == 2 and
                f"PASS hd{m} SCCB boot={reads}/{reads} VTS=751,750,782,750 fault=1" in boot
                and f"PASS phase mode={m}" in phase, "controller negative tests")
        expected = camera.profile(m)
        require(all(raw["modes"][str(m)][k] == v for k, v in expected.items()), "profile drift")
        results[m] = dict(hts=expected["hts"], vts=expected["vts"], pclk=expected["expected_dvp_hz"],
                          expected_fps=expected["nominal_fps"], reads_per_eye=reads,
                          startup_rejects=2, sensor_qualified=False)
    sources["tb_hd_sensor_pins_v20.v"] = (HERE/"tb_hd_sensor_pins_v20.v").read_bytes()
    # MODE=2 predates the addition of the 420-row test on MODE=0.
    original = {2: "29d833b390289570a117ec5bb6a6c62eecee791971ac9de569e1b362a453ac34",
                0: "077c7a1d162df7f74242eff034ef19f407b934f76b7c474a1983e819acd4a7dd"}
    for m, updates in (((3,4),) if y8 else ((0, 11), (2, 4))):
        snapshot = model(f"pins_model_{m}", sources, {"MODE": m})
        d = OUT/f"pins_{m}"
        drv = digest(d/"driver.cpp")
        require(drv in (digest(HERE/"pins.cpp"), original.get(m)), "sensor driver")
        log = (d/"simulation.log").read_text()
        points = dict(re.findall(r"^(\w+) tick=(\d+)", log, re.M))
        edges = [int(points[k]) for k in ("WAKE", "INIT", "LOCK", "REJECT", "RELOCK", "END")]
        require(len(points) == 6 and 0 < edges[0]+27_000_000 < edges[1] < edges[2]
                < edges[3] < edges[4] < edges[5] and f"corrections={updates}" in log and
                "VTS=750/750" in log and f"PASS HD {camera.profile(m)['format']} mode={m}" in log, "pin timing")
        results[m]["verilator"] = dict(ticks27=dict(zip(points, edges)), model=snapshot, driver=drv,
                                        initial_skew_rows=(420 if m == 0 else 110)+1/3,
                                        corrections=updates, log=digest(d/"simulation.log"))
    return dict(profiles=results, receipt=digest(path/"receipt.json"), sources=raw["sources"])


def capture():
    files = {n+".v": (HD/"fpga_sys"/(n+".v")).read_bytes()
             for n in ("hd_dvp_rows_v20", "hd_ingress_v20", "pair_timestamp_v6")}
    rows = []
    for fmt in range(3):
        model(f"mode_model_{fmt}", files, {"FMT": fmt, "SWAP": int(fmt == 1)})
        path = OUT/f"modes_fix_{fmt}"
        require(digest(path/"driver.cpp") == digest(HERE/"modes.cpp"), "capture driver")
        log = (path/"simulation.log").read_text()
        require(log.strip().endswith("PASS ingress"), "ingress simulation")
        for line in log.splitlines()[:-1]:
            data = {k: float(v) if "." in v else int(v) for k, v in re.findall(r"(\w+)=([\d.]+)", line)}
            require([data[k] for k in ("FMT", "good", "refused", "broken", "issued", "overflow")]
                    == [fmt, 3, 1, 1, 3, 3], "poison and recovery")
            rows.append(data)
    require(len(rows) == 4, "capture roster")
    guard = OUT/"guard"
    log = (guard/"simulation.log").read_text()
    require(log.count("case=") == 5 and "PASS bounds" in log and
            digest(guard/"tb_hd_grid_guard_v20.sv") == digest(HERE/"tb_hd_grid_guard_v20.sv"),
            "bounds monitor")
    for key in ("hd_grid_guard_v20.v", "grid_commit_v9.v"):
        require(digest(OUT/"warp32/src"/key) == digest(OUT/"rgb32/src"/key), "grid loader drift")
    return dict(cases=rows, guard_log=digest(guard/"simulation.log"))


def datapath():
    manifest = model("model", run.select_sources())
    core = evidence.audit_core(OUT/"hd54")
    results = {}
    for top, name, build in (("hd_pnr", "joint", "joint_model"),
                             ("warp32", "warp_test", "warp_model"),
                             ("rgb32", "rgb_test", "rgb_model"),
                             ("rgb32", "cal30_test", "rgb_model"),
                             ("fast32", "tail_test", "fast_model")):
        stage = OUT/top
        profile = chain.verify_stage(stage)
        model(build, chain.files(profile))
        joint = evidence.audit_joint(OUT/name, OUT/build, stage, name == "cal30_test", name == "tail_test")
        receipt = OUT/name/"receipt.json"
        same(dict(core=core, joint=joint, physical_fps=None, calibrated=False, synthetic=True), receipt)
        cycles = joint["cycles"]
        packets = joint["wire"]
        results[name] = dict(stage=top, profile=profile, fps=joint["measured_gmii_fps"],
                             budget=flow.first_last(name, joint),
                             recovery_gap_ms=joint["recovery_gap_ms"], total_packets=joint["total_packets"],
                             raw_peak=max(c["raw_peak"] for c in cycles) if "raw_peak" in cycles[0] else None,
                             ifg_min=joint["minimum_ifg"],
                             slot_peak=max(c["slot_peak"] for c in cycles),
                             packets=[p["packets"] for p in packets],
                             ingress=[c["ingress"] for c in cycles], emitted=[c["emitted"] for c in cycles],
                             timestamps_27=[c.get("timestamp") for c in cycles],
                             latency_27=[c["latency"] for c in cycles if c["commit"]],
                             mae_px_interior=[p["interior_mae"] for p in packets if p["terminal"]],
                             receipt=digest(receipt), source_manifest=joint["snapshot"])
    # Reference and revised watchdog receive the same lit, static grid,
    # but different blanking and clock phases. Only complete frames count.
    ref = np.memmap(OUT/"rgb_test/pixels.bin", dtype="u1", mode="r").reshape(-1, 8)
    for name in ("tail_test", "cal30_test"):
        other = np.memmap(OUT/name/"pixels.bin", dtype="u1", mode="r").reshape(-1, 8)
        for f in (1, 2, 3, 5):
            require(np.array_equal(ref[ref[:, 0] == f], other[other[:, 0] == f]),
                    f"raw, rect, Q6 or confidence differs at frame {f} of {name}")
    failed = OUT/"late_probe"
    log = (failed/"simulation.log").read_text()
    require(digest(failed/"driver.cpp") in (digest(HERE/"joint.cpp"), evidence.TAIL_DRIVER) and
            "ingress=920320" in log and "commit=0 reject=1" in log and
            "DVP FULL mask=1 accepted=0 emitted=0" in log and
            "grid or DVP FIFO overflow" in log, "late-fault counterexample")
    return dict(core=core, model=manifest, joint=results, identical_complete_frames=[1,2,3,5],
                late_fault_108k=dict(fifo_overflow=True, log=digest(failed/"simulation.log")))


def layout(name):
    stage = OUT / name
    net = cdc.audit(stage)
    same(net, stage/"cdc.json")
    pds = timing.audit(stage)
    same(pds, stage/"timing.json")
    require(net["net_sha256"] == pds["evidence"][f"prj_tasks/syn_1/synthesize/{chain.DUT}_syn.vm"],
            "wrong CDC input")
    resources = pds["resources"]
    clocks = {}
    for k, v in pds["clocks"].items():
        checks = v["checks"]
        require(len(checks) == 6, "missing timing corner")
        clocks[k] = dict(period_ns=v["period_ns"], fmax_mhz=v["fmax_mhz"],
                         slow_wns_ns=v["slow_wns_ns"], fast_whs_ns=checks["Fast Hold"]["slack_ns"],
                         violations=sum(m["violations"] for m in checks.values()))
    return dict(profile=pds["profile"], seed=pds["seed"], digital_only_pass=pds["digital_only_pass"],
                resource_budget=pds["legacy_resource_budget"], resources=resources,
                bitstream=pds["bitstream"], clocks=clocks, cdc=net,
                physical_constraints=dict(fixed=len(pds["fixed_pins"]), auto=pds["automatic_port_count"],
                                          external_io_pass=pds["external_io_pass"]),
                memory_warnings={k: pds["warnings"].get(k, 0) for k in ("Adm-4096", "Adm-4097")},
                missing_io_delays={k: len(v) for k, v in pds["external_ports"].items()},
                evidence=pds["evidence"])


def panel_pair():
    # The C++ stimulus evaluates one continuous world texture at each
    # camera's projected location. Prove both converters saw the same scene.
    results = {}
    for stage, name, build in (("fast32", "planes_rgb", "fast_model"), ("y8", "y8_test", "y8_model")):
        model(build, chain.files(stage))
        joint = evidence.audit_joint(OUT/name, OUT/build, OUT/stage, panel=True)
        receipt = OUT/name/"receipt.json"
        same(dict(core=evidence.audit_core(OUT/"hd54"), joint=joint,
                  physical_fps=None, calibrated=False, synthetic=True), receipt)
        rows = [r["planes"] for r in joint["wire"] if r["terminal"]]
        require(rows[0]["ranges"] == rows[3]["ranges"], "post-fault result")
        # Preserve raw per-ROI statistics in local receipts. The repository
        # keeps a small readable table and the receipt hashes.
        columns = ("coverage", "mae_px", "p95_px", "z_mape_pct", "integer_mae_px")
        metrics = {}
        for row in rows[:3]:
            metrics[row["case"]] = {
                z: {label: [round(m[col], 6) if col in m else None for col in columns]
                    for label, m in part.items()}
                for z, part in row["ranges"].items()}
        results[name] = dict(profile=stage, metric_columns=columns, metrics=metrics,
                             fps=joint["measured_gmii_fps"],
                             budget=flow.first_last(name, joint), recovery_gap_ms=joint["recovery_gap_ms"],
                             full_repeat=True, packets=[w["packets"] for w in joint["wire"]],
                             slot_peak=max(r["slot_peak"] for r in joint["cycles"]),
                             raw_peak=max(r["raw_peak"] for r in joint["cycles"]),
                             receipt=digest(receipt), source_manifest=joint["snapshot"])
    rgb, y8 = [np.memmap(OUT/name/"pixels.bin", dtype="u1", mode="r").reshape(-1, 8)
               for name in ("planes_rgb", "y8_test")]
    for frame in (1, 2, 3, 5):
        planes = rgb[rgb[:, 0] == frame, 1:3]
        light = y8[y8[:, 0] == frame, 1:3].astype(np.int32)
        r, g, b = (light+15)//8, light//4, (light-19)//8
        converted = ((r*8+r//4)+2*(g*4+g//16)+(b*8+b//4))//4
        require(np.array_equal(planes, converted), "different synthetic scene")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--save", action="store_true")
    cli.add_argument("--simulation", action="store_true", help="omit PDS and netlist checks")
    cli.add_argument("--panels", action="store_true", help="require fractional RGB and Y8 plus Y8 sensor checks")
    args = cli.parse_args()
    result = dict(synthetic=True, physical_fps=None, external_io_pass=None,
                  metric_accuracy=None, physical_sensor_verified=False, layout={},
                  dvp=capture(), control=firmware(), rtl=datapath())
    if args.panels:
        result.update(y8_control=firmware(True), planes=panel_pair())
    if not args.simulation:
        for stage in ("hd_pnr", "rgb32"):
            result["layout"][stage] = layout(stage)
    report = dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)+"\n"
    suffix = "receipt.json" if args.panels else "base_receipt.json"
    path = OUT/(("sim_" if args.simulation else "")+suffix)
    if args.save:
        write(path, report)
    if path.exists():
        require(report == path.read_text(), "local receipt differs")
    print(report)
