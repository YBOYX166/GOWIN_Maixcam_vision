"""Verify OSR3 wire bytes against the sealed synthetic OSR2 / E99 baseline."""
import argparse
import json
import zlib

import board19_osr3_pins as model
import board19_osr3_pacing as pacing
import board19_osr3_stage as design
import board19_packets as old
from board19_pacing import burst
from board19_pins import acquire, check, create, pins, raw, sha
from test_mac import np, reference, wire

N = 640 * 480
POINT_BYTES = 12792 * 8


def unpack_pairs(body):
    """Decode both nibble alignments independently of the scalar OSR3 codec."""
    data = np.frombuffer(body, dtype="u1").reshape(-1, 9)
    out = np.empty((len(data), 2, 5), "u1")
    out[:, 0, :2] = data[:, :2]
    out[:, 1, 0] = (data[:, 4] >> 4) | (data[:, 5] << 4)
    out[:, 1, 1] = (data[:, 5] >> 4) | (data[:, 6] << 4)
    u = data.astype("u4")
    even = u[:, 2] | (u[:, 3] << 8) | ((u[:, 4] & 15) << 16)
    odd = (u[:, 6] >> 4) | (u[:, 7] << 4) | (u[:, 8] << 12)
    for index, code in enumerate((even, odd)):
        plain = code <= 0xc007f
        axis = (code >= 0xe0010) & (code <= 0xf7fff)
        check(np.all(plain | axis), "reserved 20-bit symbol")
        q = np.where(plain, code >> 7, (code >> 4) & 8191)
        q = np.where(q == 6144, 65535, q)
        c = np.where(plain, (code & 127) << 1,
                     0x43 | ((code & 8) << 4) | ((code & 4) << 3) | ((code & 3) << 2))
        out[:, index, 2] = q & 255
        out[:, index, 3] = q >> 8
        out[:, index, 4] = c
    return out.reshape(-1, 5)


def restore(compact, maps):
    frame = np.frombuffer(compact.tobytes(), old.FORMAT).reshape(480, 640)
    pixels = np.empty((480, 640), wire.DTYPE)
    for name in old.FORMAT.names:
        pixels[name] = frame[name]
    for name, (ok, coords) in zip(("left", "right"), maps, strict=True):
        pixels[name] = np.where(ok, old.linear(frame["raw_" + name], *coords), 0)
    return pixels


def decode(rows, seq, endpoint, expected_header, full):
    count = len(rows)
    check(0 < count <= design.COUNT and full == (count == design.COUNT), "wrong frame length")
    check(np.all(rows[:, :50] == np.frombuffer(endpoint, "u1"))
          and np.all(rows[:, 50:54] == np.frombuffer(b"OSR3", "u1"))
          and np.all(rows[:, 54:58] == np.frombuffer(seq.to_bytes(4, "big"), "u1"))
          and rows[:, 58:60].tobytes() == np.arange(count, dtype=">u2").tobytes()
          and np.all(rows[:, 60:62] == (4, 43)) and np.all(rows[:, 62:74] == expected_header)
          and np.all(rows[:, 79:82] == (6, 9, 5)), "changed binding, ordinal, profile or version")
    flags = int(rows[0, 78])
    regular = rows[:-1] if full else rows
    check(flags in (14, 30) and np.all(regular[:, 74:78] == 0) and np.all(regular[:, 78] == flags),
          "false terminal, premature frame CRC or inconsistent flags")
    check(all(zlib.crc32(row[8:-4]) == int.from_bytes(row[-4:], "little") for row in rows),
          "Ethernet FCS")
    body = regular[:, 178:-4].tobytes()
    xyz = regular[:, 82:178].tobytes()
    if full:
        last = rows[-1]
        check(last[78] == flags + 1 and not np.any(last[146:178]) and not np.any(last[1042:-4])
              and len(xyz) == POINT_BYTES, "incorrect terminal flag, XYZ count or nonzero tail padding")
        body += last[178:1042].tobytes()
    compact = unpack_pairs(body)
    check(len(compact) == (N if full else design.PIXELS * count), "incomplete raster")
    return compact, xyz


def frame(rows, seq, endpoint, prior, control, full, tick, maps, coeff):
    compact, xyz = decode(rows, seq, endpoint, prior[0, 62:74], full)
    check(rows[0, 78] == prior[0, 78] and compact.tobytes() ==
          control[:, 162:-4].reshape(-1, 5)[:len(compact)].tobytes(),
          "changed raw eyes, disparity or confidence")
    original = control[:-1, 82:162].tobytes() + control[-1, 146:162].tobytes()
    check(xyz == original[:len(xyz)], "wrong canonical point, slot or byte order")
    if not full:
        return None
    check(rows[-1, 74:80].tobytes() == prior[-1, 74:80].tobytes()
          and rows[-1, 82:146].tobytes() == prior[-1, 82:146].tobytes(),
          "changed certificate or final image CRC")
    pixels = restore(compact, maps)
    header = wire.HEAD.unpack_from(rows[-1, 50:])
    check(zlib.crc32(pixels.tobytes()) == header[9] and header[7] == 99
          and xyz == reference(pixels["disp_q"], pixels["conf"], coeff).tobytes(),
          "seven-byte CRC or independent XYZ reprojection")
    cert = wire.certificate(rows[-1, 82:146], pixels, header[6], header[8])
    check(cert["tick"] == tick and cert["alert_ms"] <= 50 and cert["commit_ticks"] <= pins.INTERVAL + 7830,
          "exposure, alert or depth deadline")
    return dict(crc=header[9], alert=cert["alert_ticks"], commit=cert["commit_ticks"])


def timings(current, prior, n, continuous):
    a, b = old.parse(prior), old.parse(current)
    exceptions = {"MAC", "SLOT", "TOTAL", "TAIL"}
    check(set(a) == set(b) and all(a[key] == b[key] for key in a.keys() - exceptions),
          "camera, faults, commit, VTS, HUD or HDMI scan differs from Guard42")
    total, = b["TOTAL"]
    baseline, = a["TOTAL"]
    slots, = b["SLOT"]
    times = [t for t, in b["MAC"]]
    gaps = [v - u for u, v in zip(times, times[1:])]
    peak100, peak1m = burst(times, 100000), burst(times, 1000000)
    check(total[0] == baseline[0] == n and total[4:] == baseline[4:] and 0 < total[3] < design.HIGH
          and total[1] == len(times) and total[2] == len(times) * design.BYTES and b["WAIT"][0][1] < 7830
          and slots == [min(gaps), max(gaps), 0, len(gaps)] and min(gaps) >= design.PERIOD
          and peak100 <= 5 and peak1m <= 49 and len(b["SCREEN"]) == total[12],
          "wrong accounting, early send, FIFO high-water or excessive burst")
    partial = total[1] - design.COUNT * n
    old_partial = baseline[1] - 1280 * n
    check(0 <= partial < design.COUNT and abs(partial * 288 - old_partial * 240) < 288
          and (not partial or n == 4), "unexplained prefix on damaged exposure")
    accepted = [r[0] for r in b["FRAME"]]
    check(len(accepted) == n and len(b.get("ABORT", [])) == int(n == 4), "unexpected rejection")
    summary = dict(accepted=accepted, interrupted=partial, packets=total[1], fifo=total[3],
                   slots=slots, peak_100us=peak100, peak_1ms=peak1m, scans=len(b["SCREEN"]))
    if continuous:
        tails = b["TAIL"]
        check([r[0] for r in tails] == list(range(1, 51))
              and all(end[1] - start == design.BYTES
                      for end, start in zip(tails, times[design.TAIL::design.COUNT], strict=True)),
              "incorrect last packet timing")
        summary["generated_fps"] = 125000000 * 49 / (tails[-1][1] - tails[0][1])
        check(41.99 < summary["generated_fps"] < 42.06, "unexpected simulated output rate")
    return b, summary


def evidence(project, identity, case, spec, source):
    tag = str(case)
    root = design.folder(project, "stream") if tag == "stream" else model.home(project) / tag
    check(root.resolve() == root, "indirect scenario")
    if tag == "stream":
        program, args, sample = "stream", spec["long_args"], source * 10
    else:
        i = acquire.CASE if tag == "refusal" else case
        skew, phase, fault, line = spec["vectors"][i]
        adjusted = case == acquire.CASE
        program, sample = ("servo" if adjusted else "classic"), source
        args = (skew, 5, phase, fault + (acquire.OFFSET if adjusted else 0), line)
    trace, blob = raw(root / "trace.txt"), raw(root / "packets.bin")
    proof = raw(root / "execution.json")
    code = json.loads(proof)["exit"]
    check((code != 0) == (tag == "refusal") and proof == design.dump(dict(
        run=project.name, model=identity, case=tag, program=program, args=list(map(str, args)),
        stimulus=sha(sample), exit=code, trace=sha(trace), wire=sha(blob))), "wrong execution receipt")
    if tag == "refusal":
        check(not blob and b"ERROR 8192 1 1 1" in trace and b"FRAME " not in trace
              and b"transport or camera state" in trace, "out-of-lock negative control")
    return trace, blob, sha(proof)


def verify(project, seal=False):
    identity = model.audited(project)
    _, spec, sample = model.fixture(project)
    earlier, _, long, _ = model.prior()
    maps, coeff = old.optical(design.PARENT)
    bound, _ = design.binding(raw(design.PARENT / "src" / design.CORE))
    normal = design.pinned(design.PINS / "0/packets.bin", earlier["tests"][0]["frames"])
    control = np.frombuffer(normal, "u1").reshape(5, 1280, 1366)
    check(design.prefix(normal[:50]) == bound, "wrong source prefix")
    expected, budget = pacing.expected()
    results = []
    for case in (*range(8), "stream"):
        is_long = case == "stream"
        original = long if is_long else earlier["tests"][case]
        root = design.STREAM if is_long else design.PINS / str(case)
        prev = design.pinned(root / "trace.txt", original["trace"])
        before = design.pinned(root / "packets.bin", original["wire" if is_long else "frames"])
        trace, blob, token = evidence(project, identity, case, spec, sample)
        n = 50 if is_long else len(original["accepted"])
        events, row = timings(trace, prev, n, is_long)
        if case == 0:
            check([tick for tick, in events["MAC"]] == expected,
                  "actual grant trace diverges from strict 288-pixel replay")
        row.update(case=case, execution=token, wire=sha(blob), trace=sha(trace))
        if not is_long:
            check(row["accepted"] == original["accepted"], "different exposures")
        if case == acquire.CASE:
            row["refusal"] = evidence(project, identity, "refusal", spec, sample)[2]
        a = np.frombuffer(before, "u1").reshape(-1, 1366)
        b = np.frombuffer(blob, "u1").reshape(row["packets"], design.BYTES)
        pairs = {entry[0]: entry[3] for entry in events["PAIR"]}
        m = k = 0
        checks = []
        for i in range(50 if is_long else 5):
            seq = row["accepted"][0] + i
            full = seq in row["accepted"]
            old_count = 1280 if full else original["interrupted"]
            count = design.COUNT if full else row["interrupted"]
            prior, rows = a[m:m + old_count], b[k:k + count]
            m += old_count
            k += count
            if not count:
                continue
            result = frame(rows, seq, bound, prior, prior if full else control[i], full, pairs[seq], maps, coeff)
            if full:
                checks.append(result)
        check(m == len(a) and k == len(b) and len(checks) == n, "incomplete wire accounting")
        if not is_long:
            check([c["crc"] for c in checks] == original["camera_crc"]
                  and [c["alert"] for c in checks] == original["alert_cycles"]
                  and [c["commit"] for c in checks] == original["commit_cycles"], "E99 reference drift")
        row["checks"] = checks
        results.append(row)
    short = results[:-1]
    check(sum(len(t["checks"]) for t in short) == 34 and sum(t["scans"] for t in short) == 55
          and results[-1]["scans"] == long["scans"] == 71 and results[-1]["packets"] == 53350
          and model.audited(project) == identity, "incomplete or unstable full-path evidence")
    record = dict(run=project.name, assembly=spec["assembly"], tools=spec["tools"], model=identity,
                  trial=sha(raw(model.home(project) / "trial.json")), reference=design.RECEIPT,
                  stream_reference=design.STEADY, tests=results, pacing=budget,
                  complete=34, rejected=6, continuous=50,
                  displays=long["displayed"], first_second=long["first_second"],
                  all_pixels=84 * N, all_xyz_slots=84 * 12792, synthetic=True, physical=False)
    target = model.home(project) / "packets.json"
    if seal:
        create(target, design.dump(record))
    check(raw(target) == design.dump(record), "changed full-path evidence")
    return record, sha(raw(target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--seal", action="store_true")
    a = p.parse_args()
    result, digest = verify(design.run_path(a.run), a.seal)
    print(json.dumps(dict(run=a.run, accepted=result["complete"], continuous=result["continuous"],
                          rejected=result["rejected"], sha=digest, hardware=False)))
