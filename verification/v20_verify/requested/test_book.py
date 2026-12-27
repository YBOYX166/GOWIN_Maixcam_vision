"""Admission test from sealed synthetic RTL pixels; virtual receipts only."""

from hashlib import sha256
from dataclasses import replace
from zlib import crc32
import json
import cv2
from unittest.mock import patch
from latch import DIAG, old, w, require, np
from optical_source import streams, pack_live, io
from geometry_v11.v20.requested.book import CaptureBook
from geometry_v11.v20.auto_pose.timeline import Request
from geometry_v11.v20 import trackproof as tp
from fixture import pack

SOURCE = "2dcd4dabc9f78191a848255eb506a2115505d587f59158707428a37219545194"
CLIENT = replace(DIAG, peer=("127.0.0.1", 6160))


def released(pictures, generation):
    burst, live, held = [], [], []
    first = 11 + (generation - 1) * 190
    for j, p in enumerate(pictures):

        def frame(full):
            seq = first + j
            t = seq * old.PERIOD
            start = (first * old.PERIOD + 0.210 + j * 0.25) if full else t
            end = (first * old.PERIOD + 2.25 + j * 0.005) if full else start + 0.020
            body, m = pack(p, full)
            return w.Frame(
                CLIENT, seq, old.tick(seq), -104, 865, 865, *m, start, end, 1, *w.unpack(body, full)
            )

        if j < 8:
            live.append(tp.mark(frame(False)))
            burst.append(frame(True))
        else:
            held.append(frame(False))
    ends = [f.first_s + 0.20 for f in burst]
    record = dict(
        join=dict(live=8, matched=8, complete=1),
        generation=generation,
        fence=first - 1,
        first=first,
        last=first + 7,
        crc=[f.crc for f in burst],
        arm_s=first * old.PERIOD - 0.005,
        first_packet_s=burst[0].first_s,
        wire_end_s=max(ends),
        seal_s=first * old.PERIOD + 2.20,
        decoded_s=first * old.PERIOD + 2.24,
        released_s=burst[-1].complete_s,
        observed_end_s=ends,
    )
    return (burst, live, held), dict(
        record=record,
        native_crc=[crc32(f) for f in pictures[:8]],
        live_crc=[crc32(pack_live(f)) for f in pictures],
    )


def test():
    cv2.setNumThreads(1)
    _, ref, _ = io.fixture()
    grid = sha256(ref.grid).hexdigest()
    source = streams("material_mid", SOURCE, 0)
    for k, f, c, _ in source:
        if k == 3:
            continue
        if k == 0:
            book = CaptureBook(CLIENT, c, source=SOURCE, grid_sha=grid, fast=True)
        args, kw = released(f, k + 1)
        first = kw["record"]["first"]
        book.lock_window(Request(k+1, first-4, first), first+10)
        if k == 0:
            moved = CaptureBook(CLIENT, c, source=SOURCE, grid_sha=grid, fast=True)
            moved.lock_window(Request(1,first-4,first,retired=first+10),first+10)
            with patch("geometry_v11.v20.constrained.prepare",
                       side_effect=AssertionError("moving images touched the reference solver")), \
                 patch("geometry_v11.v20.still_fast.prepare",
                       side_effect=AssertionError("moving images touched the solver")):
                info = moved.add(*args, **kw)
            require(info["reason"]=="moving_stop" and not info["eligible"]
                    and moved.visits[0][1] is None and not moved.visits[0][2], "invalidated_stop")
            moved.cut("discarded")
            bad = CaptureBook(CLIENT, c, source=SOURCE, grid_sha=grid, fast=True)
            bad.lock_window(Request(1, first-4, first), first+10)
            badcrc = list(kw["native_crc"])
            badcrc[-1] ^= 2
            try:
                bad.add(*args, **dict(kw, native_crc=badcrc))
            except ValueError as e:
                require(
                    "wrong_sender_native_crc" in str(e) and bad.abort and not bad.visits, "untrusted"
                )
            else:
                raise AssertionError("corrupt accepted")
        a = book.add(*args, **kw)
        require(
            a["evidence"]["source_crc_verified"]
            and a["stop"] == k + 1
            and not book.visits[-1][0].images
            and a["eligible"],
            "missing_visit",
        )
        print(k, a["reason"], round(a["admission_ms"], 1), round(a["fit_ms"], 1))
        del args, kw
    # Count owned plane bytes, not RSS. No image references may escape solve.
    retired = sum(
        sum(a.nbytes for a in (*prepared.train, *prepared.check))
        + sum(f["disp_q"].nbytes + f["conf"].nbytes for f in tail)
        for _, prepared, tail, _ in book.visits
    )
    gate = book.solve("extent", confirmed=True, same_support=True)
    require(all(v[1] is None and not v[2] and not v[0].images for v in book.visits)
            and gate["evidence"]["visit_sha"] == [v[3]["visit_sha"] for v in book.visits],
            "unexpected_retention")
    print("released planes", retired)
    require(
        not gate["accepted"]
        and "views" not in gate
        and gate["legacy_ok"]
        and gate["reason"] == "unobserved_scale",
        "changed_previous_veto",
    )
    require(gate == book.solve("extent", confirmed=True, same_support=True), "cache")
    print(gate["reason"], gate["detail"]["frozen"], round(gate["solve_ms"], 1))
    book.cut("expired")
    require(book.outcome is None and not book.visits, "stale_cache")


if __name__ == "__main__":
    test()
