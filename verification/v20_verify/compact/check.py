"""Offline OHX1. No board, network, real images, held-out data or measurements.

Logical timestamps emulate a carrier at 94.4 MHz, 3024 byte clocks x 750 rows.
Only codec CPU work is timed. This is not a LIVE FPS test.
"""
import argparse
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import math
from pathlib import Path
from struct import pack
from zlib import crc32

import cv2
import numpy as np
from reference import ROOT, OUT, w, generate, live
import fixture
from geometry_v11.v20 import wire_native
from geometry_v11.v20.calibration import warp
from geometry_v11.v20.compact import History
from geometry_v11.v20.compact.codec import Maps, BODY, K, N, TOTAL, PREFIX

PERIOD = 3024*750 / 94_400_000
FIRST, ORIGIN = w.MASK32-3, w.MASK64 - 1750000
AGE = 647333
BURST = 101
BYTES = w.COUNT*w.DTYPE.itemsize
GRIDS = {"identity":"b3586e42eab28b2ea0c678d3bc694964cf1c0073bdc69c695495b211289b7efd",
         "optics":"60dd49d818ddfdf10eae17a9a96d5b7bb77a9e6aa269fed5ede361ead89d847c"}
BIN = {"identity":"ce158de2f068adbf4f48874e3876ffde27e35f7cdea4fa2ae178119c33356a3b",
       "optics":"fdd5b1692eb8ce22a4f5e10b895776740981b00e9e9361465300a82ec7068a32"}


def ok(cond, what):
    if not cond:
        raise AssertionError(what)


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for data in iter(lambda:f.read(1024*1024), b""):
            h.update(data)
    return h.hexdigest()


def source(name):
    # All accessible sources are hardcoded synthetic RTL streams or local math.
    if name == "optics":
        d = ROOT/".sim_out/v20/optical_warp/optics"
        path = d/"stream.bin"
        b = (d/"packets.bin").read_bytes()
        grid = b"".join(b[k:k+1034][8:-2] for k in range(0, len(b), 1034))
        ok(b"".join(warp.datagrams(grid, 1)) == b, "diagnostic_grid_packets")
        meta = json.loads((d/"receipt.json").read_bytes())["calibration"]
        ok(meta["physical"] is False and meta["synthetic"] is True, "synthetic_only")
    else:
        d = ROOT/".sim_out/v20/optical/center_near/view01"
        path = d/"q6.bin"
        grid = np.repeat(np.stack([warp.X*16,warp.Y*16],axis=-1)[:,:,None],
                         2,axis=2).astype("<i2").tobytes()
        if name == "identity":
            meta = json.loads((d/"receipt.json").read_bytes())
            ok(meta["physical"] is False and meta["synthetic_images"] and
               meta["rtl"] and meta["virtual_grid"], "synthetic_only")
    seal = GRIDS[name if name != "generated" else "identity"]
    ok(sha256(grid).hexdigest() == seal, "grid_sha")
    if name != "generated":
        ok(digest(path) == BIN[name], "synthetic_rtl_digest")
    profile = w.Profile(0x06000001,1,0x2520abba,name != "identity",("192.0.2.1",52010))

    def get(index):
        if name == "generated":
            frame = fixture.pattern(index*11).copy()
            frame["disp_q"][:,1::509] = 65535
            for ch in ("left", "right"):
                frame[ch] = frame["raw_"+ch]
                frame[ch][-1,:] = frame[ch][:,-1] = 0
            return frame
        with path.open("rb") as fp:
            fp.seek(index*BYTES)
            return np.frombuffer(fp.read(BYTES),w.DTYPE).reshape(w.HEIGHT,w.WIDTH)
    return profile,grid,seal,get


def control(profile, done=False, *, delta=0, fault=0):
    flags = (int(profile.swap)<<7) | (0x77 if done else 0x3e)
    body = pack(">4sBBBBIIIIHHBBBBII", b"OHA4", 0 if done else 3, 0, 2, flags,
                profile.session_id, profile.cfg_epoch, profile.calib_id, 0xc0000201, 52010, 0,
                0, 8 if done else 0, 8 if done else 0, fault, (FIRST+94 if done else FIRST)&w.MASK32,
                BURST-1+int(done)+delta)
    return fixture.crc(body)


def seq(n):
    return (FIRST + n) & w.MASK32


def tick(n):
    return (ORIGIN + round(n*27_000_000*PERIOD)) & w.MASK64


def stamp(n):
    return 1.0 + n*PERIOD


def feed_live(dec, profile, n, batch):
    datagrams = fixture.packets(batch, seq(n), tick=tick(n), profile=profile, dt=-31)
    t = stamp(n)-.021
    out = [f for i,u in enumerate(datagrams) if
           (f:=dec.push(u,profile.peer, t + .021*i/1799)) is not None]
    ok(len(out)==1 and not out[0].full, "live_decode")
    return out[0]


def datagrams(profile, grid, frame, n):
    return generate(frame, profile=profile, seq=seq(n), tick=tick(n), dt=-31, ll=864, lr=864,
                    grid=crc32(grid), burst=BURST, slot=n, age=AGE)


def change(packet, at, mask=1):
    data = bytearray(packet[:-4])
    data[at] ^= mask
    return fixture.crc(data)


def estimate_delta(frame, prev):
    """Tile of 32 samples. 4-bit width. Raw escape at >= 8 bits."""
    current = np.ascontiguousarray(frame.view("u1").reshape(-1,7)[:,:2].T,dtype="i2")
    if prev is None:
        return current, w.COUNT*21
    diff = current - prev
    folded = np.where(diff<0, -2*diff-1, 2*diff)
    peak = folded.reshape(-1,32).max(axis=1).astype("u2")
    width = np.minimum(8, np.ceil(np.log2(peak.astype(float)+1))).astype("i4")
    bits = w.COUNT*5 + int((width*32+4).sum())
    return current, bits


def compare(name, losses):
    profile,grid,seal,get = source(name)
    decoder = w.Decoder(profile)
    # Reuse one *synthetic* carrier payload before/after the eight real
    # simulated slots. They cannot be substituted for any referenced slot.
    carrier = fixture.pack(get(0), False)
    first = feed_live(decoder,profile,-1,carrier)
    prev, temporal, totalq, cert = None, [], Counter(), []
    flags = np.zeros(256,dtype=np.int64)
    with History.synthetic(profile,grid,seal) as rx:
        ok(rx.begin(first,control(profile),stamp(-1)+.001),rx.reason)
        for i in range(8):
            raw = get(i)
            a = fixture.pack(raw,False)
            ok(a[0] == live(raw), "independent_live_pack")
            f = feed_live(decoder,profile,i,a)
            ok(rx.observe(f),rx.reason)
            prev,bits = estimate_delta(raw,prev)
            temporal.append(math.ceil(bits/(BODY*8)))
            flags += np.bincount(raw["conf"].ravel(),minlength=256)
            for val in (0,65535):
                totalq[str(val)] += int(np.count_nonzero(raw["disp_q"] == val))
            cert.append((f.crc,crc32(raw.tobytes())))
        del raw, a, prev
        # 192 history datagrams in each carrier. Record latency only for
        # the actual decoder, never the time stamps of simulated packets.
        n,offset = 7,0
        rng = np.random.default_rng(510217)
        checker = sha256()
        delivered = 0
        order = (0,2,1,4,3,6,5,7) if losses else range(8)
        for i in order:
            group = list(datagrams(profile,grid,get(i),i))
            if losses:
                # One erasure per stripe. Lose final DATA on even slots
                # and final parity on odd ones. Include CRC-bad packets.
                for j in range(60):
                    skip = (31+i%2 if j==59 else (j*7+i*3)%33)
                    k = j*33+skip
                    group[k] = group[k][:-1]+bytes([group[k][-1]^1]) if j%5==0 else None
                rng.shuffle(group)
                group.append(next(p for p in group if p is not None))
            for packet in group:
                if offset == 192:
                    n += 1
                    ok(rx.observe(feed_live(decoder,profile,n,carrier)),rx.reason)
                    offset = 0
                offset += 1
                now = stamp(n)+offset*(PERIOD/193)
                if packet is not None:
                    delivered += 1
                    rx.push(packet,profile.peer,now)
                    ok(rx.phase == "receiving",rx.reason)
            del group
        ok(rx.poll(now) is None and rx.phase=="receiving","no_early_release")
        ok(rx.seal(control(profile,True),now+.001),rx.reason)
        # Drain simulated worker deterministically. poll itself never waits.
        rx.final.result(timeout=3)
        output = rx.poll(now+.002)
        ok(output and rx.poll(now+.003) is None and rx.phase=="completed",rx.reason)
        for i,frame in enumerate(output):
            pixels = frame.pixels
            orig = get(i)
            ok((frame.seq,frame.tick,frame.profile,frame.crc)==(seq(i),tick(i),profile,cert[i][1]),
               "exposure_identity")
            ok(pixels.tobytes()==orig.tobytes() and not pixels.flags.writeable and
               wire_native.compact_crc(frame)==cert[i][0],"exact_native_replay")
            checker.update(pixels.tobytes())
        ok(rx.join.counts["matched"]==8 and rx.join.counts["complete"]==1,"join")
        if losses:
            ok(0<rx.stats["recovered"]<=480 and rx.stats["erasure"]==96,"losses")
        return dict(name=name,source_sha256=BIN.get(name),grid_sha256=seal,losses=losses,
                    verified_bytes=8*BYTES,full_sha256=checker.hexdigest(),delivered=delivered,
                    counts=dict(rx.stats),slots=rx.join.counts["matched"],timings_ms=rx.times_ms,
                    final_join_ms=rx.join_ms,
                    sentinel_counts=dict(totalq),distinct_flags=int(np.count_nonzero(flags)),
                    xorless_temporal_estimate=temporal)


def negatives():
    profile,grid,seal,get = source("generated")
    p = profile.peer
    raw = get(0)
    test = list(datagrams(profile,grid,raw,0))
    wire = w.Decoder(profile)
    batch = fixture.pack(raw,False)
    fence,src,nxt = [feed_live(wire,profile,n,batch) for n in (-1,0,1)]
    grant = control(profile)
    cases = {}

    def scenario(label, reason, act):
        with History.synthetic(profile,grid,seal) as receiver:
            ok(receiver.begin(fence,grant,stamp(-1)+.001),"arm")
            ok(receiver.observe(src),"first")
            act(receiver)
            ok(receiver.poll(1.01) is None and receiver.phase=="rejected" and
               receiver.reason==reason,(label,reason,receiver.reason,receiver.phase))
            cases[label] = reason

    def post(r,u):
        return r.push(u,p,1.001)

    for field,at,reason in [
            ("bad_session",35,"header"), ("bad_metadata",38,"exposure"),
            ("bad_grid_crc",67,"header"), ("bad_src_seq",7,"header"),
            ("bad_exposure",29,"exposure"), ("wrong_epoch",23,"header"),
            ("direction",44,"header"), ("reservation",79,"header"),
            ("premature",63,"certificate")]:
        scenario(field,reason,lambda h:post(h,change(test[0],at)))
    scenario("bad_live_crc","live_tail",lambda h:post(h,change(test[-1],83)))
    scenario("bad_age","live_tail",lambda h:post(h,change(test[-1],63)))
    scenario("bad_live_counter","live_tail",lambda h:post(h,change(test[-1],55)))
    scenario("descriptor_restart","live_gap",lambda h:h.observe(replace(nxt,segment=nxt.segment+1)))
    scenario("live_reorder","live_gap",lambda h:h.observe(src))
    scenario("live_skip","live_gap",lambda h:h.observe(replace(nxt,seq=seq(2))))
    scenario("frame_swap","verified_live_required",lambda h:
             h.observe(replace(nxt,profile=replace(profile,swap=not profile.swap))))
    scenario("clock","host_clock",lambda h:h.poll(.999))
    scenario("timeout","expired",lambda h:h.poll(1.121))
    scenario("restart_arm","duplicate_arm",lambda h:h.begin(src,grant,1.001))
    scenario("bad_control_crc","length or CRC",lambda h:h.seal(control(profile,True)[:-1],1.01))
    scenario("memory_error","control",lambda h:h.seal(control(profile,True,fault=1),1.01))
    scenario("prior_receipt","generation_or_partial",lambda h:h.seal(control(profile,True,delta=-1),1.01))
    scenario("no_live","missing_first_live",lambda h:
             post(h,fixture.crc(change_id(test[0],(FIRST-1)&w.MASK32))))
    scenario("disagree","conflicting_data",lambda h:
             (post(h,test[0]),post(h,change(test[0],PREFIX))))
    scenario("terminal_conflict","conflicting_terminal",lambda h:
             (post(h,test[-1]),post(h,change(test[-2],51))))

    def missing(h):
        ok(not post(h,change(test[0],71)) and h.stats["other_generation"]==1,"old_burst")
        ok(not h.push(test[0],("192.0.2.4",52010),1.001) and h.stats["foreign"]==1,"foreign")
        for u in test[2:]:
            ok(post(h,u),h.reason)
        ok(h.pending[0].job is None and h.pending[0].left==1,"two_lost")
        h.seal(control(profile,True),1.01)
    scenario("lost_pair_same_stripe","incomplete",missing)

    def corrupt(h,at):
        for i,u in enumerate(test):
            if not post(h,change(u,PREFIX+at) if i==0 else u):
                break
    scenario("bad_xor","inconsistent_parity",lambda h:corrupt(h,3))
    scenario("late_poison","conflicting_data",lambda h:
             (all(post(h,u) for u in test[:-1]),post(h,change(test[-1],PREFIX+1))))

    def hidden_change(h):
        # HIGH nibble + all LIVE data untouched. Wrong low-grayscale
        # photometry in DDR still has to fail the seven-byte certificate.
        v = raw.copy()
        v["right"][7,5] ^= 1
        for u in datagrams(profile,grid,v,0):
            ok(post(h,u),h.reason)
        try:
            h.pending[0].job.result(timeout=1)
        except ValueError:
            pass
        h.poll(1.01)
    scenario("right_rect_low_bit","full_frame_crc",hidden_change)

    for label,f in (
        ("unsupported_raw",lambda:History.synthetic(w.RawProfile(0,1,5,False,p),grid,seal)),
        ("unsafe_peer",lambda:History.synthetic(replace(profile,peer=("192.0.2.33",52010)),grid,seal)),
        ("grid_sha",lambda:History.synthetic(profile,grid[:-1]+b"\x00",seal)),
        ("invalid_id",lambda:History.synthetic(replace(profile,calib_id=42),grid,seal))):
        try:
            f()
        except ValueError as e:
            cases[label] = str(e)
        else:
            raise AssertionError(label)
    return cases


def change_id(packet, first):
    buf = bytearray(packet[:-4])
    buf[4:8] = buf[72:76] = first.to_bytes(4,"big")
    return buf



def schedule(packet_counts):
    n = sum(packet_counts)
    return dict(packets=n,periods=math.ceil(n/192),
                quota_seconds=math.ceil(n/192)*PERIOD,
                raw_service_seconds=n/192*PERIOD,
                udp_bytes=n*w.LENGTH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",choices=("generated","optics","identity","reject"))
    parser.add_argument("--loss",action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    wire_native.connect()  # existing project binary; never builds implicitly
    OUT.mkdir(exist_ok=True,parents=True)
    info = dict(physical=False, synthetic=True, wire="OHX1", period_s=PERIOD)
    if args.case == "reject":
        info["faults"] = negatives()
    else:
        info.update(compare(args.case,args.loss))
        info["budget"] = dict(full=schedule([5040]*8),
                              extra_33=schedule([math.ceil(33*w.COUNT/(BODY*8))]*8),
                              temporal=schedule(info["xorless_temporal_estimate"]),
                              extra_21=schedule([1920]*8),extra_21_xor=schedule([1980]*8))
    try:
        import psutil
        process = psutil.Process().memory_info()
        info["peak_mb"] = getattr(process,"peak_wset",process.rss)/(1024**2)
    except ImportError:
        pass
    info["source"] = {file.relative_to(ROOT).as_posix():digest(file) for file in
        [*sorted(Path(__file__).parent.glob("*.py")),
         *sorted((ROOT/"software/host_pc/geometry_v11/v20/compact").glob("*.py")),
         *sorted((ROOT/"hardware/pds_board_vga64/contest_v20/compact").glob("*.v"))]}
    name = args.case+("_loss" if args.loss else "")
    out = OUT/f"{name}.json"
    out.write_text(json.dumps(info,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    compact = {k:v for k,v in info.items() if k not in ("source","budget","faults")}
    print(name, json.dumps(compact))
    if "faults" in info:
        print("PASS rejected",len(info["faults"]),"fault cases")
    else:
        print("PASS budgets",json.dumps(info["budget"]))


if __name__ == "__main__":
    main()
