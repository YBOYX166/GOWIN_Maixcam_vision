"""Real Windows localhost UDP/OHX1/IOCP + job workers + Edge canvas ACKs.
The Windows simulation explicitly sends no camera commands or off-host data.
"""

from argparse import ArgumentParser
from functools import partial
from hashlib import sha256
from pathlib import Path
import json
from payload import Sequence
from latch import b, w, ex, require, output, path, digest, save, np, HERE, frozen
import check_chain as bench
from geometry_v11.v20.requested import Session
from geometry_v11.v20.requested.reserve import preflight
from geometry_v11.v20 import hd
from geometry_v11.v20.viewer import palette
from ledger import unchanged
from receipts import StatusScreen, audit


class LimitedDuplex(bench.driver.ExpressDuplex):
    """Budget exactly the protocol responses committed in the sealed input.

    ExpressDuplex normally reserves one or three full histories. A short
    exposure-only recording can require zero, and an incomplete observation
    series can contain two. Reduce spare capacity before reading *any* data.
    Unused promised histories, partial packets and cuts must still fail close().
    """
    def __init__(self, peer, grid, grid_sha, maximum, *, count):
        require(maximum == 3 and type(count) is int and 0 <= count <= maximum, "bad_capacity")
        super().__init__(peer, grid, grid_sha, 1)
        preflight(self.reserve, count)


def authorized(s, trace, source):
    command = s.evidence()
    issued = command["received"]
    starts = s.starts
    # Check provenance and causality across numeric clocks in the same process.
    history = source["express"]
    frames = {f["seq"]: f for f in trace["textures"]}
    same = command["latches"] == len(issued) == len(starts) == len(history)
    joined = []
    for i, (got, want, control) in enumerate(zip(issued, starts, history), 1):
        capture = frames.get(got["issued"])
        handoff = trace["spans"][want - 2]
        if capture is None:
            return False, command, []
        confirm = control.get("arm_s", -1.0)
        ok = (
            got["generation"] == i == control["generation"]
            and got["first"] == control.get("first") == want
            and control["fence"] == got["fence"] == want - 1
            and capture["complete"]
            <= capture["decoded"]
            <= got["call"]
            <= got["posted"]
            <= got["transmit_check"]
            <= confirm
            and handoff["first"] <= got["transmit_check"] <= handoff["last"]
        )
        same = bool(same and ok)
        joined.append(
            dict(
                ok=bool(ok),
                first=want,
                trigger=got["issued"],
                deadline_margin_ms=1000 * (got["transmit_check"] - got["posted"]),
                request_latency_ms=1000 * (got["posted"] - capture["complete"]),
            )
        )
    return same, command, joined


def compare(fit, s, report, trace):
    """Fit is an independently sealed file estimate. It never feeds the receiver."""
    acc = report["hands_free"]
    geometry = report.get("report") or {}
    if not fit:
        return None
    doc = frozen(path(output(fit[0]), "geometry.json"), fit[1])
    require(doc["source"] == s.origin and doc["scan_sha"] == s.seal
            and doc["scan"] == s.label and doc["synthetic"] is True
            and not any(doc[k] for k in ("blind","physical","metric_authorized","identity_verified")),
            "unrelated_pred")
    unchanged(doc["versions"])
    witness = doc["temporal"]
    a = acc["tracking"]
    b = witness["result"]
    control = doc["constrained"]
    same = trace["track"]
    keep = [list(v[1:-1]) for v in same]
    timing_match = witness["trace"] == keep
    evidence = bool(
        a is not None
        and b is not None
        and a["compatible"] == b["compatible"]
        and a["reason"] == b["reason"]
        and a.get("bridges") == b.get("bridges")
    )
    frozen_match = False
    if control.get("skipped")=="incomplete_stops" and geometry:
        frozen_match=bool(geometry.get("reason")=="moving_stop" and not geometry["accepted"]
                          and any(not e["stationary"] for e in acc["session"]["events"]))
    elif "review" in control and geometry and "frozen" in geometry["detail"]:
        expect = control["review"]
        frozen_match = (
            expect["detail"]["frozen"] == geometry["detail"]["frozen"]
            and all(
                geometry[k] == expect[k]
                for k in ("accepted", "legacy_ok", "detail", "reason", "seeds", "continuity")
            )
            and geometry.get("views") == expect.get("views")
        )
    return dict(
        fit=fit,
        track_match=timing_match,
        evidence_match=evidence,
        geometry_match=frozen_match,
        validated=frozen_match and timing_match and evidence,
    )


def assess(s, report, trace, last, screen, sample, fit, versions):
    begin = report["source"]["start"]
    stop = report["source"]["stop"]
    trace["browser"] = list(screen.records)
    js = [r for r in trace["browser"] if r["status"] == "draw"]
    require(len(js) > 1, "no_presentation")
    ids = [r["seq"] for r in js]
    n = s.periods
    seq = list(range(1, n + 1))
    live = trace["textures"]
    sent = np.array([q["first"] for q in trace["spans"]])
    seen = [q["delivered"] for q in live]
    drawn = [q["browser_done"] * 0.001 for q in js]
    ack = np.array([q["ack"] for q in js])
    end = max(stop, ack[-1] + 1.0e-8)
    ages = ack - [q["complete"] for q in js]
    first_age = ack - sent[np.asarray(ids) - 1]
    receipt = audit(live, js, trace["labels"], trace, report)
    proof = all(digest(b.ROOT / k) == h for k, h in versions.items())
    fps = len(ids) / (end - begin)
    complete = n == mr_count() and s.scan["shard"] is None

    def timing(t, *bounds):
        if len(t) < 2:
            return dict(ok=False)
        if not complete:
            return dict(ok=False, subset=True)
        return bench.timing(t, *bounds)

    rates = dict(
        source=timing(sent, begin, stop),
        host=timing(seen, begin, max(stop, seen[-1] + 1.0e-8)),
        browser=timing(drawn),
        ack=timing(ack, begin, end),
    )
    rgba = sha256(
        np.frombuffer(palette(), "u1").reshape(-1, 4)[np.where(last.trusted, last.q, 0)]
    ).hexdigest()
    approved, controls, margin = authorized(s, trace, report)
    roll = report["hands_free"]
    visits = report["express"]
    expected = s.scan["timeline"]
    observer = trace["observer"]
    exact = [list(z[:3]) for z in observer] == expected
    current = {k: v for k, _, v, *_ in observer}
    stale = []
    for v in live:
        if not v["valid"] and not v["selected"]:
            continue
        k = current.get(v["seq"], 0)
        if (
            not k
            or not v["original"]
            or not v["geometry"]
            or not v["valid"]
            or v["end"] != s.starts[k - 1] + 7
            or v["selected"] != (k == 3)
            or v["selected"]
            and not v["combined"]
        ):
            stale.append(v["seq"])
    checks = dict(
        packet_counts=report["source"]["count"]
        == report["native"]["packets"]
        == n * w.LIVE + len(s.starts) * (ex.BATCH + 2),
        new_exposures=len(set(s.crcs)) == n,
        sequence=[v["seq"] for v in live] == seq == ids,
        chronological=all(
            r["tick"] == b.tick(r["seq"])
            and r["browser_done"] >= r["browser_call"] >= r["browser_read"]
            and r["ack"] >= r["sent"] >= r["opened"] >= r["complete"]
            for r in js
        ),
        sensor_pacing=bool(
            stop - begin + 1.0e-6 >= n * b.PERIOD and min(np.diff(sent)) >= b.PERIOD - 1.0e-6
        ),
        rendered=sample[0] == "#" + str(n) and sample[1] == rgba and sample[2:4] == [1280, 720],
        fresh=bool(min(ages) >= 0 and max(ages) < 0.12),
        first_to_ack=bool(min(first_age) >= 0 and max(first_age) < 0.12),
        renderer_labels=receipt["label_records"],
        times_bound=receipt["causal"],
        current_witness=receipt["current_witness"],
        sources=proof,
        latches=approved,
        same_triggers=exact and roll["session"] == s.scan["session"],
        same_history=(
            [item["seq"] for item in trace["still"]] == [a + i for a in s.starts for i in range(8)]
            and len(visits) == len(s.starts)
            and all(
                r.get("join", {}).get("complete") == 1
                and r["join"]["matched"] == 8
                and "released_s" in r
                for r in visits
            )
        ),
        no_error=(
            report["transport_error"] is None
            and report["model_error"] is None
            and roll["tracking_error"] is None
        ),
        observed=[e[0] for e in trace["track"]] == seq,
        withdrawn=not stale and not live[-1]["valid"] and not live[-1]["selected"],
        processed=len(report["decisions"]) == len(s.starts),
    )
    if fit is not None:
        match = compare(fit, s, report, trace)
        report["compare"] = match
        checks["frozen_fit"] = match["validated"]
    timing_ok = bool(fps >= 40.0 and all(m["ok"] for m in rates.values()))
    measurement = report.get("report") or {}
    concurrent = bool(complete and timing_ok and all(checks.values()) and len(s.starts)==3
                      and fit is not None and receipt["decisions_in_window"]
                      and receipt["tracking_by_ack"])
    report.update(
        unchanged=proof,
        receipt=receipt,
        fps=fps,
        accepted_frames=len(live),
        draws=len(ids),
        duration=end - begin,
        checks=checks,
        no_stale=not stale and receipt["label_records"] and receipt["current_witness"],
        controls=controls,
        admission=margin,
        sample=sample,
        screen_events=dict(screen.events),
        rates=rates,
        host_permitted=sum(v["valid"] for v in live),
        host_selected=sum(v["selected"] for v in live),
        active_claim=False,
        metric_authorized=False,
        synthetic=True,
        blind=False,
        physical=False,
        trace_order="one_based",
        input_sha=s.origin,
        selection_sha=s.seal,
        first_to_ack_ms=b.stats(first_age),
        receive_to_ack_ms=b.stats(ages),
        online_check_ms=b.stats([r["accepted"] - r["decoded"] for r in live]),
        trigger_ms=b.stats([r[-1] * 0.001 for r in observer]) if observer else [],
        tracking_ms=b.stats([r[-1] * 0.001 for r in trace["track"]]) if trace["track"] else [],
        strict_rate=timing_ok,
        full_movie=complete,
        signal_only_ok=bool(all(checks.values())),
        same_encoding=len(s.starts) == 3 and fit is not None and checks["frozen_fit"],
        candidate_accepted=bool(measurement.get("accepted")),
        transport_and_solver_on_time=concurrent,
        simultaneous=bool(concurrent and measurement.get("accepted")
                          and receipt["compatible"] and receipt["canvas_joint"]>0),
    )


def mr_count():
    from ledger import mr

    return mr.COUNT


def test(data, receipt, output_name, fit=None, packed=False):
    b.cv2.setNumThreads(1)
    free = b.memory()
    screen_type = StatusScreen
    if packed:
        from geometry_v11.v20.compact_view import CompactView
        from importlib.metadata import version
        import lz4.block

        class PackedScreen(CompactView, StatusScreen):
            pass

        screen_type = PackedScreen
    s = Sequence(data, receipt)
    require(not (s.scan["shard"] is None and fit is None), "provide_sealed_fit")
    target = output(output_name, create=True)
    before = bench.sources()
    for f in (HERE / "latch.hpp", HERE.parent/"viewer"/"trial.cjs",
              b.BASE / "viewer"/"scan.html"):
        before[f.relative_to(b.ROOT).as_posix()] = digest(f)
    if packed:
        decoder = b.BASE / "compact_view/unpack.js"
        before[decoder.relative_to(b.ROOT).as_posix()] = digest(decoder)
    with screen_type(synthetic=True, audit=True) as screen, bench.browser(screen) as read:
        result, trace, f = bench.run(
            s, screen, "extent", session_factory=partial(Session, authorize=s.authorize),
            decoder_factory=partial(LimitedDuplex, count=len(s.starts))
        )
        page = json.loads(read("sample"))
        trace["labels"] = json.loads(read("draw_labels"))
    assess(s, result, trace, f, screen, page, fit, before)
    if packed:
        counts = dict(screen.payload_stats)
        require(counts["frames"] == screen.events["sent"] and
                counts["wire_bytes"] <= counts["raw_bytes"], "payload_accounting")
        result["compact_view"] = dict(counts, lz4_version=version("lz4"))
    result.update(
        versions=before,
        transport_library=digest(s.library),
        trace_sha=save(target, "trace.json", hd._plain(trace)),
        data=data,
        data_sha=receipt,
        free_mib=round(free/1024., 1),
    )
    sig = save(target, "run.json", hd._plain(result))
    print("CHECKS", result["checks"])
    print("FPS", result["fps"], result["draws"], [x.get("minimum") for x in result["rates"].values()])
    print(
        "decision",
        result["candidate_accepted"],
        result["hands_free"]["tracking_error"],
        result["transport_error"],
        result["model_error"],
    )
    hint = (result.get("report") or {}).get("retake")
    if hint:
        print("复拍提示", hint["text"])
    print("localhost simulation", result["simultaneous"])
    print("RUN", output_name, sig)
    require(result["unchanged"] and result["signal_only_ok"], "replay_failed")
    require(not result["full_movie"] or result["simultaneous"], "partial_rate_or_schedule")


if __name__ == "__main__":
    p = ArgumentParser()
    for k in ("data", "receipt", "output_name"):
        p.add_argument(k)
    p.add_argument("--fit", nargs=2, metavar=("NAME", "SHA"))
    p.add_argument("--packed", action="store_true", help="opt-in lossless loopback display only")
    test(**vars(p.parse_args()))
