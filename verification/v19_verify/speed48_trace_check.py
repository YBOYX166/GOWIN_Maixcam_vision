"""Independent checks for the speed48_trace runs. Never author a Guard42 receipt."""
from fractions import Fraction
import hashlib
import zlib

import speed48_source as src

check = src._check
N = 640 * 480
COUNT, BYTES, SLOTS = 1067, 1478, 12792


def timing(e, n, record, burst):
    """Return checked event accounting. Reject unclassified output and latent losses."""
    warm = record["warmup"]
    check(warm == 4 and n in (5, 50) and record["extra_stimuli"] == 3 and
          record["periods"] == [616000, 133056, 224000, 185625], "wrong speed48 recipe")
    shape = dict(PAIR=9, LOCK=4, FRAME=8, BANK=8, SCREEN=3, TAIL=3, MAC=1, SLOT=4, POST=5,
                 TOTAL=15, WAIT=3)
    check(e.keys() == shape.keys() and all(all(len(row) == shape[tag] for row in rows)
          for tag, rows in e.items()), "unexpected event or trace field")
    total, = e["TOTAL"]
    wait, = e["WAIT"]
    slots, = e["SLOT"]
    done, packets, size, fifo, left, right, raw, held = total[:8]
    partial = packets - done*COUNT
    check(n <= done < n+3 and 0 <= partial < COUNT and size == packets*BYTES and
          0 < fifo < 26 and 0 < left < 16 and 0 < right < 16 and 0 < raw < 32768 and
          total[8:12] == [done, warm, done, 0] and total[13:] == [0, 0] and
          e["POST"] == [[0, 0, 0, 1, 0]] and wait[0] == held and
          0 < wait[1] < record["max_wait_exclusive"] == 6800 and wait[2] >= done,
          "unexpected loss, fault, ticket expiration or buffer limit")
    pairs, locks, frames, tails = (e[k] for k in ("PAIR", "LOCK", "FRAME", "TAIL"))
    check(len(pairs) == len(locks) == warm+done+1 and len(frames) == len(tails) == done,
          "missing camera or terminal observation")
    for i, (pair, lock) in enumerate(zip(pairs, locks, strict=True), 1):
        l, r, dt, hl, hr, servo = pair[3:]
        check(pair[:3] == [i]*3 and l-r == dt and abs(dt-104) <= 1 and
              hl in (1142, 1143) and hr in (1142, 1143) and servo == int(i >= 4) and
              lock == [i, int(i > warm), int(i > warm), 0], "wrong phase or rate admission")
        # Independent clock check over all preceding intervals, both eyes.
        for j in (3, 4):
            check(abs(pair[j]-pairs[0][j] - src.FRAME*(i-1)) < 1, "incorrect camera timebase")
    times = [row[0] for row in e["MAC"]]
    gaps = [b-a for a, b in zip(times, times[1:])]
    peaks = [burst(times, ns) for ns in (100000, 1000000, 4000000)]
    check(len(times) == packets and min(gaps) == src.PERIOD and
          slots == [min(gaps), max(gaps), 0, len(gaps)] and
          all(v <= bound for v, bound in zip(peaks, (6, 55, 218))), "MAC spacing or burst")
    for i, (fr, tail) in enumerate(zip(frames, tails, strict=True)):
        seq = warm+1+i
        check(fr[0] == seq and fr[5:] == [i+1, warm, 1] and tail[0] == i+1 and
              pairs[warm+i][3] < fr[1] < tail[2] and
              0 < fr[1]-pairs[warm+i+1][3] < wait[1]+128 and
              tail[1] == times[(i+1)*COUNT-1]+BYTES and
              tail[2] == (tail[1]*133056 + 7*71)//616000-42,
              "wrong exposure, frame, publication or terminal time")
    seqs = [p[3] for p in pairs[warm:warm+n]]
    commits = [f[1] for f in frames[:n]]
    sent = [t[1] for t in tails[:n]]
    def fps(seq, hz):
        check(all(b>a for a, b in zip(seq, seq[1:])), "nonmonotone event")
        return float(Fraction((n-1)*hz, seq[-1]-seq[0]))
    rates = dict(exposure=fps(seqs, src.SYS), commit=fps(commits, src.SYS), tx_tail=fps(sent, src.TX))
    check(all(47.9 < rate < 48.15 for rate in rates.values()), "wrong speed48 output rate")
    return dict(target=n, measured_fps=rates, warmup_rejected=warm, verified_full_frames=done,
                measured_packets=n*COUNT, drain_complete=done-n, drain_prefix_packets=partial,
                verified_packets=packets, wire_bytes=size, measured_pixels=n*N, measured_xyz_slots=n*SLOTS,
                queue_max=fifo, camera_max=[left, right], raw_max=raw, max_wait=wait[1],
                min_slot=slots[0], peaks_100us_1ms_4ms=peaks,
                max_tail_ms=max(t[2]-s for t,s in zip(tails[:n], seqs, strict=True))/27000)


def screen(e, n, bcd):
    """Use acknowledged banks at raster start, never the publisher at raster end."""
    scans, banks = e["SCREEN"], e["BANK"]
    check(len(scans) == e["TOTAL"][0][12] and n <= len(scans) <= len(banks) <= len(scans)+1,
          "incomplete raster")
    committed = [r[1] for r in e["FRAME"]]
    displayed, first, required = [], [], {}
    rate = count = 0
    for i, bank in enumerate(banks):
        ack, shown, live_count, bcd_count, valid, value, live, t = bank
        check(live == 1 and t == banks[0][7]+450000*i and 1 <= shown <= len(committed) and
              shown == sum(u < t for u in committed) and ack == shown % 2, "invalid bank switch")
        if not i or banks[i-1][1] != shown:
            count += int(i != 0)
        if i and i % 60 == 0:
            rate, count = count, 0
        check(live_count == i % 60 and bcd_count == bcd(count) and valid == int(i >= 60)
              and value == bcd(rate) and rate in (0, 48), "HUD rate counts repeated scans")
        if i < len(scans):
            index, crc, published = scans[i]
            check(index == scans[0][0]+i and shown <= published <= min(len(committed), shown+1),
                  "skipped or mismatched scan")
            if not displayed or displayed[-1] != shown:
                displayed.append(shown)
                first.append(t)
            required.setdefault(shown-1, []).append((rate, crc))
    check(len(displayed) >= n and displayed == list(range(1, len(displayed)+1))
          and (n == 5 or rate == 48),
          "lost measured frame or absent one-second rate")
    return required, dict(scan_hz=60, complete_scans=len(scans), verified_new_frames=n,
                          extra_displayed=len(displayed)-n, repeated_scans=len(scans)-len(displayed),
                          first_second_new=rate or None,
                          max_first_scan_ms=max(t-e["PAIR"][4+i][3] for i,t in enumerate(first[:n]))/27000)


def inspect(path, n, record, pins):
    # Delay NumPy and raster imports until an explicitly scheduled replay.
    import board19_osr3_packets as golden
    import board19_steady as steady
    from board19_pacing import burst
    np, wire = golden.np, golden.wire
    check(record["synthetic"] and not record["physical"] and not record["board_top"],
          "invalid measurement identity")
    trace = golden.old.parse((path / "trace.txt").read_bytes())
    result = timing(trace, n, record, burst)
    required, video = screen(trace, n, steady.bcd)
    fixture = (pins / "0" / "packets.bin").read_bytes()
    original = (pins / "0" / "trace.txt").read_bytes()
    check(src.sha(fixture) == record["parent_golden"] and src.sha(original) == record["golden_trace"],
          "golden fixture changed")
    parent = np.frombuffer(fixture, "u1").reshape(5, COUNT, BYTES)
    expected = golden.old.parse(original)["FRAME"]
    maps, coeff = golden.old.optical(golden.design.PARENT)
    prefix = fixture[:50]
    full_count, partial = result["verified_full_frames"], result["drain_prefix_packets"]
    max_alert = max_commit = 0
    colors, measured = {}, hashlib.sha256()
    first_five = None
    # Stream a single frame at a time even in the fifty-frame run.
    with (path / "packets.bin").open("rb") as raw:
        for i in range(full_count + int(partial != 0)):
            full = i < full_count
            num = COUNT if full else partial
            seq = i+record["warmup"]+1
            base = parent[i % 5]
            blob = raw.read(num*BYTES)
            check(len(blob) == num*BYTES, "short packet file")
            if i < n:
                measured.update(blob)
            if i == 4:
                first_five = measured.hexdigest()
            rows = np.frombuffer(blob, "u1").reshape(num, BYTES)
            compact, xyz = golden.decode(rows, seq, prefix, base[0, 62:74], full)
            regular = num-int(full)
            check(np.array_equal(rows[:, 74:82], base[:num, 74:82]) and
                  np.array_equal(rows[:regular, 82:-4], base[:regular, 82:-4]),
                  "changed packet codes, frame CRC, raw eyes, Q6, confidence or XYZ")
            if not full:
                continue
            check(np.array_equal(rows[-1, 106:142], base[-1, 106:142]) and
                  np.array_equal(rows[-1, 146:-4], base[-1, 146:-4]),
                  "changed alerts, nearest sample, CCL result, box or tail")
            pixels = golden.restore(compact, maps)
            header = wire.HEAD.unpack_from(rows[-1, 50:])
            check(header[7] == 99 and header[9] == zlib.crc32(pixels.tobytes()) and
                  xyz == golden.reference(pixels["disp_q"], pixels["conf"], coeff).tobytes(),
                  "epoch, reconstructed seven-byte CRC or XYZ reprojection failed")
            cert = wire.certificate(rows[-1, 82:146], pixels, header[6], header[8])
            pair, frame = trace["PAIR"][seq-1], trace["FRAME"][i]
            check(cert["tick"] == pair[3] and cert["dt_cyc"] == pair[5] and
                  [cert["line_l"], cert["line_r"]] == pair[6:8] and
                  abs(cert["commit_ticks"] + pair[3] - frame[1]) < 4 and cert["alert_ms"] <= 50 and
                  frame[2:5] == expected[i % 5][2:5], "wrong certificate, camera, LED, CCL hash or clock")
            if i < n:
                max_alert = max(max_alert, cert["alert_ticks"])
                max_commit = max(max_commit, cert["commit_ticks"])
            for rate, crc in required.get(i, ()):
                key = (i % 5, rate)
                if key not in colors:
                    colors[key] = steady.rgb_crc(pixels, cert, rate or None)
                check(crc == colors[key], "RGB raster mismatch at exposure " + str(seq))
        check(not raw.read(1), "unaccounted wire suffix")
    result.update(measured_wire_sha256=measured.hexdigest(), initial_five_wire_sha256=first_five,
                  max_alert_ms=max_alert/27000,
                  max_commit_ms=max_commit/27000, hdmi=video)
    return result
