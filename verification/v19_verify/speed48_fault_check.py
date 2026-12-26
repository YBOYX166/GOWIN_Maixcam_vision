"""Independent fault accounting for the 89.6 MHz synthetic pin fixture."""
import zlib

import speed48_trace as tr
from speed48_trace_check import N, COUNT, BYTES, SLOTS, screen
from speed48_fault_driver import CASES, RESET_AT, RESTART

check = tr.check


def schedule(case, done):
    """Pair IDs are not physical scene addresses after a missing VS."""
    canceled, row = CASES[case]
    target = 5 + (canceled - 5 if canceled else 0)
    check(target <= done <= target+2, "not five good post-fault frames or unexplained drain")
    first = {"gap": 11, "reset": 5}.get(case, 8)
    ids = list(range(5, canceled)) + list(range(first, first+done-(target-5)))
    return canceled, row, target, first, ids


def physical(case, seq):
    return seq+int(case == "gap" and seq >= 7)


def incident(case, e, pairs):
    canceled, row = CASES[case]
    if not canceled:
        start, restart, launches, accepted = e["RESET"][0]
        check(e["RESET"] == [[RESET_AT, RESTART, 1, accepted]] and
              0 < accepted < N and start < restart, "missing reset while active")
        return dict(reset_ticks=restart-start+40, pre_reset_accepted=accepted), 0, 0
    gap = case == "gap"
    tick, rate, permit, owned, prefix = e["CANCEL"][0]
    abort, = e["ABORT"]
    clear, = e["CLEAR"]
    stop = N if gap else row*640
    origin = pairs[canceled-1][3]
    check(len(e["CANCEL"]) == 1 and abort[0:2] == [canceled, stop] and
          0 <= abort[2] <= stop and abort[3] == 0 and owned in (0, 1) and
          0 <= prefix < COUNT and 0 <= abort[2] - prefix*288 <= 4*640+16+288 and
          rate == permit == int(not gap) and origin < tick < pairs[canceled][3],
          "wrong cancellation, prefix capacity, owner or timing")
    check(1 <= clear[1] <= 3 and clear == [row, clear[1], owned, 4*owned],
          "not an isolated, immediate source discard")
    if gap:
        # The age comparator sees the earlier right timestamp first.
        check(tick-pairs[canceled-1][4] == 565038, "missing exact stale cut")
    else:
        check(owned == int(row > 0) and
              abs(tick-origin-((6+row)*3792+2064)*185625/616000) < 16,
              "not a single shortened line at requested position")
    return dict(canceled_id=canceled, accepted_raw=stop, seen_depth=abort[2], prefix=prefix,
                core_cancel=owned, cancel_tick=tick, clear_ticks=clear[1]), owned, prefix


def timing(case, e, burst):
    shape = dict(PAIR=9, LOCK=4, FRAME=8, BANK=8, SCREEN=3, TAIL=3, MAC=1, SLOT=4,
                 POST=5, TOTAL=15, WAIT=3)
    if case == "reset":
        shape.update(RESET=4)
    else:
        shape.update(ABORT=4, CANCEL=5, CLEAR=4)
    check(e.keys() == shape.keys() and all(rows and all(len(row) == shape[k] for row in rows)
          for k, rows in e.items()), "missing, extra or malformed events")
    total, = e["TOTAL"]
    wait, = e["WAIT"]
    slots, = e["SLOT"]
    done, packets, size, fifo, left, right, raw, held = total[:8]
    canceled, row, target, first, ids = schedule(case, done)
    gap, canceled_count = int(case == "gap"), int(canceled != 0)
    lost = 4 + canceled_count + 4*gap
    faults = 5 if gap else 9 if canceled else 1
    pairs, locks, frames, tails = (e[k] for k in ("PAIR", "LOCK", "FRAME", "TAIL"))
    check(len(pairs) == len(locks) == ids[-1]+1 and len(frames) == len(tails) == done,
          "missing or extra pair or commit")
    for i, (pair, lock) in enumerate(zip(pairs, locks, strict=True), 1):
        phys = physical(case, i)
        l, r, dt, hl, hr, servo = pair[3:]
        eligible = int(i >= 5 and not (gap and 7 <= i < 11))
        check(pair[:3] == [i, phys, i] and l-r == dt and abs(dt-104) <= 1 and
              hl in (1142, 1143) and hr in (1142, 1143) and servo == int(i >= 4) and
              lock == [i, eligible, eligible, 0], "wrong camera phase or premature admission")
        for j in (3, 4):
            check(abs(pair[j]-pairs[0][j] - tr.src.FRAME*(phys-1)) < 1, "incorrect physical cadence")
    info, dropped, prefix = incident(case, e, pairs)
    partial = packets - done*COUNT - prefix
    check(0 <= partial < COUNT and size == packets*BYTES and
          0 < fifo < 26 and 0 < left < 16 and 0 < right < 16 and 0 < raw < 32768 and
          total[8:12] == [done, lost, done, 0] and total[13:] == [canceled_count, dropped] and
          e["POST"] == [[canceled_count, dropped, 4*dropped, faults, 2*canceled_count+gap]] and
          wait[0] == held and 0 < wait[1] < 6800 and wait[2] >= done,
          "unexpected loss, stale count, drop, watermark or wait")
    times = [r[0] for r in e["MAC"]]
    gaps = [b-a for a, b in zip(times, times[1:])]
    peaks = [burst(times, ns) for ns in (100000, 1000000, 4000000)]
    check(len(times) == packets and min(gaps) == 2304 and
          slots == [min(gaps), max(gaps), 0, len(gaps)] and
          all(v <= bound for v, bound in zip(peaks, (6, 55, 218))), "MAC pacing")
    for i, (seq, frame, tail) in enumerate(zip(ids, frames, tails, strict=True)):
        past = seq >= first
        pos = (i+1)*COUNT + prefix*int(past) - 1
        check(frame[0] == seq and frame[5:] == [i+1, lost if past else 4, faults if past else 1] and
              tail[0] == i+1 and pairs[seq-1][3] < frame[1] < tail[2] and
              0 < frame[1]-pairs[seq][3] < wait[1]+128 and
              tail[1] == times[pos]+BYTES and tail[2] == (tail[1]*133056+7*71)//616000-42,
              "wrong exposure, terminal alignment or publication")
    j = target-5
    info.update(first_recovered_pair=first, first_recovered_physical=physical(case, first),
                warmup_denied=4, retrain_denied=4*gap, unmatched_vsync=gap,
                five_post_tail_fps=4*125000000/(tails[j+4][1]-tails[j][1]))
    check(47.9 < info["five_post_tail_fps"] < 48.15, "post-fault rate")
    if canceled:
        info.update(cancel_to_launch_pair_ms=(pairs[first-1][3]-info["cancel_tick"])/27000,
                    cancel_to_commit_ms=(frames[j][1]-info["cancel_tick"])/27000,
                    cancel_to_tail_ms=(tails[j][2]-info["cancel_tick"])/27000)
    return dict(case=case, fault=info, verified_full_ids=ids, verified_packets=packets,
                post_pixels=5*N, post_xyz_slots=5*SLOTS, drain_prefix=partial, max_wait=wait[1],
                high_water=[fifo, left, right, raw], peaks_100us_1ms_4ms=peaks)


def chunks(result):
    """Walk the exact expected wire sequence, canceled and drain prefixes included."""
    ids = result["verified_full_ids"]
    fault = result["fault"]
    for seq in ids:
        if seq == fault["first_recovered_pair"] and fault.get("prefix"):
            yield fault["canceled_id"], fault["prefix"]
        yield seq, COUNT
    if result["drain_prefix"]:
        yield ids[-1]+1, result["drain_prefix"]


def inspect(path, case, record):
    import board19_osr3_packets as golden
    import board19_steady as steady
    from board19_pacing import burst
    np, wire = golden.np, golden.wire
    trace = golden.old.parse(tr.raw(path / "trace.txt"))
    result = timing(case, trace, burst)
    ids = result["verified_full_ids"]
    # The unmodified checker maps exposure times by publication ordinal. Supply
    # the same physical ticks in committed order, keeping the raw trace intact.
    corresponding = trace["PAIR"][:4]+[trace["PAIR"][i-1] for i in ids]
    required, video = screen(dict(trace, PAIR=corresponding), 5, steady.bcd)
    start = ids.index(result["fault"]["first_recovered_pair"])
    check(all(k in required for k in range(start+5)), "missed HDMI publication")
    video.update(post_new=5, last_displayed_pair=ids[max(required)])
    if start:
        t = next(b[-1] for b in trace["BANK"] if b[1] == start+1)
        result["fault"]["cancel_to_bank_ms"] = (t-result["fault"]["cancel_tick"])/27000
    original = tr.pinned(tr.PINS/"0/trace.txt", record["golden_trace"])
    expected = golden.old.parse(original)["FRAME"]
    fixture = tr.pinned(tr.PINS/"0/packets.bin", record["parent_golden"])
    parent = np.frombuffer(fixture, "u1").reshape(5, COUNT, BYTES)
    maps, coeff = golden.old.optical(golden.design.PARENT)
    with (path / "packets.bin").open("rb") as raw:
        for seq, count in chunks(result):
            scene = (physical(case, seq)-5) % 5
            full = count == COUNT
            rows = np.frombuffer(raw.read(count*BYTES), "u1").reshape(count, BYTES)
            base = parent[scene]
            compact, xyz = golden.decode(rows, seq, fixture[:50], base[0, 62:74], full)
            regular = count-int(full)
            check(np.array_equal(rows[:, 74:82], base[:count, 74:82]) and
                  np.array_equal(rows[:regular, 82:-4], base[:regular, 82:-4]),
                  "changed header, raw eyes, Q6, confidence, XYZ or CRC")
            if not full:
                continue
            check(np.array_equal(rows[-1, 106:142], base[-1, 106:142]) and
                  np.array_equal(rows[-1, 146:-4], base[-1, 146:-4]),
                  "changed terminal CCL, alert or padding")
            pixels = golden.restore(compact, maps)
            header = wire.HEAD.unpack_from(rows[-1, 50:])
            check(header[7] == 99 and header[9] == zlib.crc32(pixels.tobytes()) and
                  xyz == golden.reference(pixels["disp_q"], pixels["conf"], coeff).tobytes(),
                  "wrong epoch, raw seven-byte CRC or XYZ projection")
            cert = wire.certificate(rows[-1, 82:146], pixels, header[6], header[8])
            i = ids.index(seq)
            pair, frame = trace["PAIR"][seq-1], trace["FRAME"][i]
            check(cert["tick"] == pair[3] and cert["dt_cyc"] == pair[5] and
                  [cert["line_l"], cert["line_r"]] == pair[6:8] and cert["alert_ms"] <= 50 and
                  abs(cert["commit_ticks"] + pair[3] - frame[1]) < 4 and
                  frame[2:5] == expected[scene][2:5], "certificate, CCL, alarm or camera tick")
            if i in required:
                check(all(rate == 0 for rate, _ in required[i]), "unexpected rate after short scan")
                expected_rgb = steady.rgb_crc(pixels, cert, None)
                check(all(crc == expected_rgb for _, crc in required[i]), "mixed or stale HDMI field")
            del pixels, compact, xyz
        check(not raw.read(1), "unaccounted wire suffix")
    result.update(hdmi=video)
    return result
