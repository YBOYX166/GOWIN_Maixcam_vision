"""A/B/C on every permitted development exposure, one isolated Python worker.

A is the unmodified production nomination on E97. B reorders identical search
operations. C additionally packs immutable inputs using the existing E99
kernels. --station compares the two local dispatch paths with the same packed
input preparation and with the tile scorer untouched. No sensor, dimensions, scoring, frame identifiers or image output.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import wraps
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import os

import metric_runtime
if __name__ == "__main__":
    metric_runtime.single_worker()

# Import before dev_roll prepends v11_verify, which has another cold_compare.
import cold_compare as ab
import dev_roll as d
import precision_benchmark as control
import cold_speed_trial as candidate
from geometry_v11.optics import rim as optical, anchor
from geometry_v11.joint import lines


def source():
    extra = [Path(obj.__file__) for obj in (ab, candidate, candidate.fan,
                                              candidate.medians, metric_runtime)]
    for module in (candidate.burst_fast, candidate.cold_extra):
        extra.extend((module.SOURCE, module.MODULE, module.STAMP))
    return control.source() | d.version(Path(__file__), *extra)


def watch(owner, name, totals):
    api = getattr(owner, name)
    label = (owner.__module__+"."+owner.__name__ if isinstance(owner, type)
             else owner.__name__).removeprefix("geometry_v11.")+"."+name

    @wraps(api)
    def call(*args, **kwargs):
        start, cycles = perf_counter_ns(), ab.active()
        try:
            return api(*args, **kwargs)
        finally:
            used = ab.active()-cycles
            ms = (perf_counter_ns()-start)*1e-6
            totals[label].update(calls=1, cycles=used, ms=ms)

    return patch.object(owner, name, call)


def run(frames, cam, arm, counters, totals):
    with ExitStack() as scope:
        if arm in ("base", "batch"):
            scope.enter_context(candidate.candidate(frames, packed=True, columns=False, tiles=False))
            choose = ab.cold_seed.probes
            def policy(chart):
                lid, side = choose(chart, grouped=(arm == "batch"))
                expected = ab.cold_sides.Grouped if arm == "batch" else ab.cold_sides
                d.require(side is expected, "missing per-call provider")
                counters["local_provider"] += 1
                return lid, side
            scope.enter_context(patch.object(ab.cold_seed, "probes", policy))
            if arm == "batch":
                for method in ("modes", "triples"):
                    scope.enter_context(watch(ab.cold_sides.cold_groups, method, totals))
        elif arm != "a":
            scope.enter_context(candidate.candidate(frames, packed=(arm == "c")))
        for owner, names in (
                (ab.bootstrap, "planes modes evaluate"), (anchor, "adjust"),
                (ab.rim, "rear_candidates"), (optical, "fit"), (ab.top, "extent"),
                (ab.field_lid, "support overrun"), (ab.cold_lid, "observations"),
                (lines, "extract"), (ab.uprights.Columns, "modes"), (ab.uprights, "triples"),
                (candidate.bundle, "quantized_observations"), (ab.refine, "propose"),
                (ab.track_seed, "adjudicate")):
            for name in names.split():
                scope.enter_context(watch(owner, name, totals))
        return ab.trial(frames, dict(cam), True, counters)


def inspect(reference, other):
    try:
        ab.compare(reference, other, "nomination")
        return "identical"
    except (ValueError, AssertionError) as exc:
        # Structural paths only. Never forward a numeric dump or source label.
        prefix, separator, path = str(exc).partition(" at nomination")
        if (separator and prefix in ("value mismatch", "numeric mismatch", "type mismatch")
                and all(c.isalpha() or c in "._0123456789" for c in path)):
            return prefix+" at nomination"+path[:120]
        return type(exc).__name__


def summarize(t):
    return {key: d.summary(values) for key, values in t.items()}


def main(station=False):
    d.require(Path(ab.__file__).resolve() == Path(__file__).with_name("cold_compare.py").resolve(),
              "wrong comparison driver")
    d.require(ab.native.connect() and ab.cold_kernel.library() is not None and
              candidate.burst_fast.connect() is not None and candidate.cold_extra.connect()
              is not None, "build all four local kernels first")
    pinned = source()
    reasons, calls = defaultdict(Counter), defaultdict(Counter)
    totals = defaultdict(lambda: defaultdict(Counter))
    elapsed = defaultdict(lambda: defaultdict(list))
    comparisons, ratios = defaultdict(Counter), defaultdict(lambda: defaultdict(list))
    options = ("base", "batch") if station else ("a","b","c")
    baseline = options[0]
    orders = tuple(options[i:]+options[:i] for i in range(len(options)))
    records = []
    for i, (_, frames, cam) in enumerate(control.samples()):
        order = orders[i % len(orders)]
        arms = {s: run(frames, cam, s, calls[s], totals[s]) for s in order}
        row = dict(order=list(order) if station else "".join(order))
        for s in options:
            result, times = arms[s]
            reason = result["decision"]
            reasons[s][reason] += 1
            eq = "reference" if s == baseline else inspect(arms[baseline][0], result)
            comparisons[s][eq] += 1
            group = "ok" if arms[baseline][0]["decision"] == "ok" else "reject"
            for key, value in times.items():
                elapsed[s][key].append(value)
                if key in ("total_ms", "cycles"):
                    elapsed[s][group+"_"+key].append(value)
                    if s != baseline:
                        ratio = arms[baseline][1][key]/value
                        ratios[s][key].append(ratio)
                        ratios[s][group+"_"+key].append(ratio)
            row[s] = dict(ms=times["total_ms"], cycles=times["cycles"],
                          decision=reason, equality=eq)
        records.append(row)
        del arms
        if (i+1) % 9 == 0:
            print("completed", i+1, flush=True)
    d.require(len(records) == 27 and all(v["nominations"] == 27 and not v["fallback"]
                                        for v in calls.values()), "incomplete trial")
    d.require(pinned == source(), "changed trial inputs")
    summary = {s: summarize(t) for s, t in elapsed.items()}
    print(dict(comparisons))
    print({s: (summary[s]["total_ms"], summary[s]["cycles"]) for s in options})
    if station:
        d.require(all(calls[s]["local_provider"]==27 for s in options)
                  and totals["batch"]["v19.cold_groups.triples"]["calls"]>0,
                  "dispatch not exercised")
    d.save("cold_local" if station else "cold_speed",
           dict(version=2 if station else 1, files=pinned, rows=records, calls=calls,
                              platform=os.name, active="cycles" if os.name == "nt" else "ns",
                              phases_inclusive=totals, decisions=reasons,
                              percentiles=[50, 90, 95, 100], summary=summary,
                **{"speed_vs_base" if station else "speed_vs_a":
                   {s: summarize(t) for s,t in ratios.items()}},
                comparisons=comparisons))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--station",action="store_true")
    main(**vars(parser.parse_args()))
