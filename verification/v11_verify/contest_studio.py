"""PG200 live station with an explicitly selected, sealed local development review."""
import argparse
from contextlib import ExitStack
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import sys
import time
import webbrowser

sys.path.insert(0, str(Path(__file__).resolve().parent))
for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"


def existing(port):
    con = HTTPConnection("127.0.0.1", port, timeout=.5)
    try:
        con.request("GET", "/about", headers={"X-OmniStereo": "studio-v11"})
        response = con.getresponse()
        data = json.loads(response.read(1024))
        if response.status == 200 and data.get("name") == "OmniStereo-Studio" and data["version"] == 1:
            return data
    except (OSError, ValueError, KeyError, AttributeError):
        return None
    finally:
        con.close()


def serve(port=18615, seconds=0, review=False, history=True, reader="direct", show=False, chart=False, prefer_reader=False,
          registered=False, trial19=None, refinement=None, split_surface=False, lead=False):
    from dev_pixels import ROOT, RESULTS, cv2, sha, stamp, store, require
    from geometry_v11.studio import exposure_trigger, server, stream, motion_trial
    from studio_live import sources
    cv2.setNumThreads(1)
    profiler = None
    if trial19:
        require(not review and not history, "A trial requires --live-only")
        sys.path.insert(0, str(ROOT/"verification/v19_verify"))
        from geometry_v11.v19.throughput import Profile
        profiler = Profile()
        registered = True
    refinement = refinement or ("refine" if trial19 else "seed")
    if split_surface:
        require(trial19 and chart and refinement=="refine","split surface needs a live registered E99 trial")
    if lead:
        require(split_surface and reader == "iocp" and not prefer_reader,
                "--lead requires --split-surface --chart --trial19 --live-only --reader iocp")
    if refinement != "seed" and (not registered or review):
        raise ValueError("Select a registered live solver for refinement")
    if not 1024 <= port <= 65535 or seconds < 0:
        raise ValueError("Invalid port or duration")
    # Use the same bounded single-frame lookahead as the V19 live bench.
    # Archive and legacy URLs retain their original behaviour.
    suffix = "?review=1" if review else ("?pipeline=1" if trial19 else "")
    prior = existing(port)
    if prior:
        require(not trial19, "Port in use. Cannot attach a trial to another session")
        require((review and prior["catalog"]) or (not review and prior["physical"] and
                (not history or prior["catalog"])), "Close the other station or select a different port")
        if show:
            webbrowser.open("http://127.0.0.1:"+str(port)+"/"+suffix)
            return
        raise RuntimeError("Station already running")
    ledger = None
    if history or review:
        # A sealed comparison belongs exclusively to the development viewer.
        # Missing immutable inputs fail closed inside the selected catalogue.
        if review and (ROOT/".sim_out/v19/active_review.json").exists():
            sys.path.insert(0, str(ROOT/"verification/v19_verify"))
            from review_catalog import Catalog
        else:
            from guide_history import Catalog
        ledger = Catalog()
    pipe = desk = destination = receiver = trial = None
    with ExitStack() as stack:
        if not review:
            from live_binding import current
            from geometry_v11 import isolated_input
            if trial19:
                from prove_live import session
                binding, geom, grid = session(trial19)
                mixed = binding["run"].startswith("mix42_")
                if lead or mixed:
                    # Even a direct CLI launch must use the currently selected
                    # and revalidated hardware receiver, never an older trial.
                    from selection import selected, profile_for, current_trial
                    entry = selected()
                    require(entry["proof"] == trial19 and entry["summary"] == binding["receive_proof"]
                            and geom.wire.epoch == 99 and geom.capture_class == 42,
                            "enhanced client needs the selected E99/42 proof")
                    if mixed:
                        require(reader == "iocp" and not prefer_reader,
                                "MIX42 requires its selected, unchanged native receiver")
                        current_trial(entry)
                    suffix = profile_for(entry, bool(lead)).suffix
            else:
                binding, geom, grid = current()
            if geom.wire.epoch == 99:
                from geometry_v11.quality import cloud_input as isolated_input
                if trial19 and binding["transport"] == "OSR3":
                    from geometry_v11.v19 import osr3_live as isolated_input
                    isolated_input.versions(reader, "OSR3")
                else:
                    isolated_input.versions(reader)
            destination = RESULTS/("contest_"+stamp())
            destination.mkdir()
            extra = [Path(__file__), Path(__file__).with_name("studio_history.py"),
                     Path(__file__).with_name("studio_archive.py"),
                     Path(__file__).with_name("studio_batch.py"),
                     Path(__file__).with_name("review_history.py"),
                     Path(__file__).with_name("contact_history.py"),
                     Path(__file__).with_name("guide_history.py"),
                     Path(__file__).with_name("ground_history.py"),
                     server.HERE/"ground_link.py"]
            if trial19 and mixed:
                extra.extend(ROOT/"verification/v19_verify"/k for k in
                             ("camera_policy.py", "qualification_mix42.py", "prove_live.py", "dim_receiver.py"))
            if prefer_reader:extra.append(Path(__file__).with_name("reader_budget.py"))
            extra.extend((ROOT/"software/host_pc/geometry_v11/joint").glob("*.py"))
            extra.extend((ROOT/"software/host_pc/geometry_v11/quality").glob("*.py"))
            if registered:
                from geometry_v11.optics import native
                require(native.connect(), "registered mode requires verified native optics")
                extra.extend((ROOT/"software/host_pc/geometry_v11/v19").glob("*.py"))
                from geometry_v11.v19 import cold_kernel
                extra.append(cold_kernel.SOURCE)
                if cold_kernel.library() is not None:
                    extra.extend(cold_kernel.paths())
                if refinement == "refine":
                    from geometry_v11.v19 import fast_track
                    extra.append(fast_track.SOURCE)
                    if fast_track.connect() is not None:
                        extra.extend((fast_track.MODULE, fast_track.STAMP))
                    if split_surface and geom.wire.epoch == 99 and geom.capture_class == 42:
                        from geometry_v11.v19 import change_kernel, cold_extra, pose_kernel, tracked_kernel
                        extra.append(tracked_kernel.SOURCE)
                        if tracked_kernel.library() is not None:
                            extra.extend((tracked_kernel.MODULE, tracked_kernel.STAMP))
                        for backend in (pose_kernel, change_kernel, cold_extra):
                            if backend.SOURCE.is_file():
                                extra.append(backend.SOURCE)
                            if backend.connect() is not None:
                                extra.extend((backend.MODULE, backend.STAMP))
                        extra.extend(ROOT/"verification/v19_verify"/name for name in
                                     ("station_profile.py", "station_cores.py", "selection.py", "station.ps1"))
            if geom.wire.epoch == 99:
                extra.append(ROOT/"software/host_pc/geometry_v11/quality/cloud_verify.cpp")
                from geometry_v11.studio import cargo_points
                extra.append(cargo_points.SOURCE)
                if cargo_points.connect():
                    extra.extend([cargo_points.SO, cargo_points.TAG])
            trigger = exposure_trigger.Trigger
            if registered and refinement == "refine" and geom.wire.epoch == 99 and geom.capture_class == 42:
                from geometry_v11.v20.turn_compare.station import CompareTrigger
                trigger = CompareTrigger
                for component in ("turn_compare", "face_information", "triad", "registration", "reentry"):
                    extra.extend((server.HERE.parent/"v20"/component).glob("*.py"))
            extra += [server.HERE/name for name, _ in server.ASSETS.values()]
            version = sources()
            version.update({p.relative_to(ROOT).as_posix(): sha(p) for p in extra})
            store(destination/"start.json", dict(binding=binding, files=version, reader=reader,
                                                 seconds=seconds, history=history, chart=chart, split_surface=split_surface,
                                                 registered=registered, prefer_reader=prefer_reader,
                                                 trial19=trial19, refinement=refinement,
                                                 temporal_guard=bool(registered and refinement == "refine")))
            print(destination.name, flush=True)
            # Bind the live admission rule before starting the worker. Manual
            # inspection and compact/turn requests never seed this tracker.
            paired_floor = bool(trial19 and split_surface and binding["transport"] == "OSR3"
                                and (mixed or (lead and binding["run"].startswith("osr3_guard42_"))))
            discovery = None
            if paired_floor:
                # Create before joining the receiver. On exit the live worker
                # drains before its anonymous slot is torn down.
                from geometry_v11.v20.reentry.cold_slot import Slot
                discovery = stack.enter_context(Slot(grid))
            kw = dict(transport=binding["transport"]) if trial19 else {}
            opened = isolated_input.live(geom, grid, reader=reader, **kw)
            if prefer_reader:
                from reader_budget import preferred
                opened=preferred(opened)
            receiver = stack.enter_context(opened)
            if profiler:
                profiler.begin = time.perf_counter()
            trial = motion_trial.MotionTrial()
            pipe = stream.Stream(receiver, geom, observer=trial.observe,
                                 automatic=True, diagnostics=True, chart=chart,
                                 registration_grid=grid if registered else None,
                                 refinement=refinement, profiler=profiler, split_surface=split_surface)
            if paired_floor:
                pipe.auto.paired_floor = True
                pipe.auto.auto_scope = True
                pipe.auto.discovery = discovery
            stack.enter_context(pipe)
            desk = trigger(pipe)
            if paired_floor:
                desk.recover_loss = True
            stack.callback(desk.close)
        srv = stack.enter_context(server.Server(pipe, desk, ledger, port, trial=trial))
        # Begin once in the explicit offline process. Never compete with
        # an active camera receiver during hardware startup.
        if review:
            ledger.index()
        print(srv.origin+"/"+suffix, flush=True)
        if show:
            webbrowser.open(srv.origin+"/"+suffix)
        start = previous = time.perf_counter()
        try:
            while not receiver or (not receiver.closed and not pipe.fault):
                srv.handle_request()
                now = time.perf_counter()
                if seconds and now-start >= seconds:
                    break
                if destination and (destination/"stop").exists():
                    break
                if receiver and now-previous >= 45:
                    previous = now
                    print("frames", receiver.dec.validated, "solved", dict(pipe.rates.totals),
                          "reports", dict(desk.counts), flush=True)
        except KeyboardInterrupt:
            pass
        if profiler:
            profiler.end = time.perf_counter()
    if receiver:
        pipe.ingest()
        data = pipe.rates.report()
        digest = store(destination/"trace.json", profiler.scalar_trace()) if profiler else None
        store(destination/"summary.json", dict(data, wire=dict(receiver.dec.counts),
            receiver=receiver.details(), complete=receiver.dec.validated, replies=pipe.sent,
            solids=pipe.auto.report(), optical=dict(pipe.optical.stats), motion=trial.reports(),
            surface=pipe.marker.report() if pipe.marker else None,
            surface_lane=pipe.side.report() if pipe.side else None,
            handoff=dict(pipe.handoff.counts) if pipe.handoff else None,
            failure=receiver.failure or pipe.fault, observations=dict(desk.counts),
            stored_images=False, accuracy_verified=False, chart=pipe.chart, prefer_reader=prefer_reader,
            profile=profiler.report() if profiler else None, trace=digest))
        require(not receiver.failure and not pipe.fault, "verification stopped")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=18615)
    p.add_argument("--seconds", type=int, default=0)
    p.add_argument("--open", action="store_true", dest="show")
    p.add_argument("--review", action="store_true", help="Development review only. Does not open UDP.")
    p.add_argument("--live-only", action="store_false", dest="history", help="Disable the replay endpoints.")
    p.add_argument("--reader", choices=("direct", "wide", "iocp"), default="direct")
    p.add_argument("--chart", action="store_true", help="E99 asynchronous surface discovery")
    p.add_argument("--split-surface", action="store_true", help="Separate E99 auxiliary surface work from automatic boxes")
    p.add_argument("--lead", action="store_true", help="Open the verified E99/42 depth and FPGA XYZ view with one header-led GET")
    p.add_argument("--prefer-reader", action="store_true", help="above normal for this Windows UDP child only")
    p.add_argument("--registered", action="store_true", help="two-eye registration and current Q6 remeasurement")
    p.add_argument("--trial19", help="Proof19 session bound to this receiver and loaded SRAM. Requires --live-only.")
    p.add_argument("--refinement", choices=("seed", "six", "refine"), help="Initial fit in registered mode")
    opts = p.parse_args()
    if opts.review and opts.registered:
        p.error("Registered measurements require live exposures")
    if opts.review and not opts.history:
        p.error("Choose review or live-only")
    serve(**vars(opts))
