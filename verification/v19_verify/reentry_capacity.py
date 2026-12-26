"""What re-entry could the accepted exposure sequence sustain?

Apply AFTER verify_chain.score has validated the clocks and frame identities.
Crop to the first and last browser draws, including both, just as flow_account.
We optimistically enter the first partial run already live. Each subsequent
run starts cold. Nothing after the last draw is extrapolated.

The zero-cost row is a continuity ceiling. The other rows simulate fixed
cold work on the *sensor* clock, not actual host completion or display times.
Assume a stationary observable object, immediate access to the latest eight
accepted exposures, no retries, no older worker blocking the slot, and no
additional generation cuts, optical failures or motion vetoes. Raw frames,
dimensions and measured model publish counts are neither used nor returned.
"""
from math import ceil, isfinite

from flow_account import account


CLOCK = 27_000_000
MASK32, MASK64 = (1 << 32)-1, (1 << 64)-1
COLD_MS = (0, 400, 800, 1200)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def number(x):
    return type(x) in (int, float) and isfinite(x)


def uint(x, limit):
    return type(x) is int and 0 <= x <= limit


def rows(data, width):
    """Check uniqueness, forward order and a single unambiguous counter span."""
    check(isinstance(data, (list, tuple)) and data, "missing stage rows")
    last = None
    offset = 0
    for row in data:
        check(isinstance(row, (list, tuple)) and len(row) == width, "stage row")
        t, i = row[:2]
        check(number(t) and uint(i, MASK32), "stage time or identity")
        if last is not None:
            delta = (i-last[1]) & MASK32
            offset += delta
            check(t >= last[0] and 0 < delta and offset < 1 << 31, "stage reset or duplicate")
        last = row
        yield row


def records(trace, view, expected):
    """Return cropped RX events, with unwrapped ticks and stage membership."""
    check(type(trace["frequency_hz"]) is int and trace["frequency_hz"] == CLOCK, "clock")
    received = {}
    previous = None
    ticks = 0
    for t, i, tick, crc, commit, alert in rows(trace["rx"], 6):
        check(uint(tick, MASK64) and uint(crc, MASK32) and number(commit) and number(alert),
              "hardware record")
        if previous is not None:
            delta = (tick-previous) & MASK64
            ticks += delta
            check(delta and ticks < 1 << 63, "clock reset or duplicate")
        previous = tick
        received[i] = (t, ticks, crc, tick)

    pc = set()
    for t, i in rows(trace["analysed"], 2):
        check(i in received and received[i][0] <= t, "unknown or premature analysis")
        pc.add(i)

    check(not view.get("errors") and not view.get("mismatched"), "invalid browser run")
    times, ids, keys = view["times"], view["ids"], view["keys"]
    check(all(isinstance(values, (list, tuple)) for values in (times, ids, keys)) and
          len(ids) == len(times) == len(keys) and number(view["duration"]), "draw shape")
    for t, i, key in rows(list(zip(times, ids, keys)), 3):
        check(i in pc and 0 <= t < view["duration"], "unknown or misplaced draw")
        _, _, crc, tick = received[i]
        check(key == "%08x-%016x-%08x" % (i, tick, crc), "draw stamp")

    flow = account(received, pc, ids)
    # No UART trace is supplied to this function. Check exactly the independently
    # reconstructible columns; C1 and D1 are cross-checked by the parent audit.
    check(isinstance(expected, dict) and all(k in expected and type(expected[k]) is type(v)
          and expected[k] == v for k, v in flow.items() if not k.startswith("uart_")),
          "different exposure accounting")
    drawn = set(ids)
    events = [(i, r[1], i in pc, i in drawn) for i, r in received.items()
              if ((i-flow["first"]) & MASK32) < flow["span"]]
    check(events[0][0] == ids[0] and events[-1][0] == ids[-1] and len(events) == flow["accepted"],
          "draw outside receiver interval")
    return events, flow


def scenario(events, cold_ms):
    """RX assumes an analyst per exposure; analysis uses actual launch/vote IDs."""
    budget = cold_ms * (CLOCK // 1000)
    rx = analysed = drawn = recovered = runs_rx = runs_pc = 0
    first_draw_ticks = []
    first = True
    last = launch = last_analysis = prev_tick = None
    for i, tick, worked, painted in events:
        if last is None or (i-last) & MASK32 != 1:
            first = last is None
            run_start = tick
            length = votes = 0
            counted_rx = counted_pc = counted_draw = False
            warm = first
            launch = last_analysis = None
        last = i
        length += 1
        if length == 8:
            eighth = tick
        # First genuinely new observation after the anchor, then another
        # consecutive observation. Never confirm the same tick that launched.
        eligible = first or (length >= 10 and prev_tick-eighth >= budget)
        prev_tick = tick
        if eligible:
            rx += 1
            if not first and not counted_rx:
                runs_rx += 1
                counted_rx = True
        if not worked:
            continue
        if last_analysis is not None:
            delta = (i-last_analysis) & MASK32
            if delta != 1:
                votes = 0
            if delta > 4:
                # session.Automatic._check resets the live candidate, but the
                # receiver may still hold a contiguous ring in this RX run.
                warm, launch = False, None
        last_analysis = i
        if not warm:
            if launch is None:
                if first or length >= 8:
                    launch = tick
                continue
            if tick-launch < budget:
                continue
        votes += 1
        if votes < 2 and not (first and length == 1):
            continue
        check(eligible, "impossible confirmation")
        analysed += 1
        if not first and not counted_pc:
            runs_pc += 1
            counted_pc = True
        if painted:
            drawn += 1
            if not first:
                recovered += 1
                if not counted_draw:
                    first_draw_ticks.append(tick-run_start)
                    counted_draw = True

    first_draw_ticks.sort()
    def percentile(p):
        if first_draw_ticks:
            k = ceil(p*len(first_draw_ticks)/100)-1
            return round(first_draw_ticks[k]*1000/CLOCK, 3)
        return None

    return dict(cold_ms=cold_ms, rx=rx, analysed=analysed, drawn=drawn,
                after_gap_drawn=recovered, runs_with_rx=runs_rx, runs_with_analysis=runs_pc,
                runs_with_draw=len(first_draw_ticks),
                first_draw_sensor_ms_p50=percentile(50), first_draw_sensor_ms_p95=percentile(95))


def evaluate(trace, view, expected):
    """Count distinct opportunities. Run-level outcome counts exclude the first run.

    First-draw quantiles measure capture-to-capture time from the start of each
    post-gap run with a draw opportunity. Unrecovered runs remain in after_gap.
    Quiescent tails are never completed with hypothetical future exposures.
    """
    try:
        events, flow = records(trace, view, expected)
    except (KeyError, TypeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed capacity input") from exc
    lengths = []
    previous = None
    for i, *_ in events:
        if previous is None or (i-previous) & MASK32 != 1:
            lengths.append(0)
        lengths[-1] += 1
        previous = i
    later = lengths[1:]
    tail = events[lengths[0]:]
    after = dict(runs=len(later), accepted=len(tail), analysed=sum(r[2] for r in tail),
                 drawn=sum(r[3] for r in tail), under_8=sum(n < 8 for n in later),
                 under_10=sum(n < 10 for n in later), longest=max(later, default=0))
    estimates = [scenario(events, ms) for ms in COLD_MS]
    return dict(diagnostic_only=True, measured_model_rate=False, first_run_warm=True,
                span=flow["span"], accepted=flow["accepted"], analysed=flow["analysed"],
                drawn=flow["drawn"], runs=len(lengths), first_run=lengths[0],
                last_run=lengths[-1], longest=max(lengths), after_gap=after, estimates=estimates)
