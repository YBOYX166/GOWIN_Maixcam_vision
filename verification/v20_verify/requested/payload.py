"""Immutable packet templates. Online authorization is enforced by the sender.

All LIVE frames are different. Build historical replies but send them only
if the actual receiver asks at the proper time. No screen FPS is inferred
from offline encoding or predicted motion timing.
"""

from argparse import ArgumentParser
import ctypes as ct
from time import perf_counter
from zlib import crc32
import shutil
from latch import (
    bind,
    build,
    Latch,
    DIAG,
    Job,
    old,
    ex,
    w,
    BATCH,
    mr,
    np,
    digest,
    path,
    output,
    pulses,
    basis,
    frozen,
    save,
    require,
    LAG,
    CLOSE,
)
from ledger import versions, unchanged
from pathlib import Path

LIVE_LENGTH = w.LIVE * w.LENGTH
HISTORY_LENGTH = BATCH * w.LENGTH


def schedule(scan, meta):
    # This replay needs the initial sequence convention of the virtual MAC.
    require(
        meta["first_index"] == 0 and 1 <= meta["frame_count"] <= 2500,
        "need_prefix_or_entire_sequence",
    )
    starts = [x["first"] for x in scan["session"]["events"]]
    require(
        len(starts) <= 3
        and all(1 < v and v + CLOSE <= meta["frame_count"] for v in starts)
        and all(y > x + CLOSE + 1 for x, y in zip(starts, starts[1:])),
        "history_capacity",
    )
    # Even a subsequently rejected (moving) interval is actually transmitted
    # if and only if the per-request interlock opens at the right exposure.
    return starts


def make(label, seal, folder):
    scan, meta = pulses(path(output(label), "scan.json"), seal, full=False)
    starts = schedule(scan, meta)
    size = meta["frame_count"] * LIVE_LENGTH + len(starts) * HISTORY_LENGTH
    dest = output(folder, create=True)
    require(shutil.disk_usage(dest).free > size + (4 << 30), "low_disk")
    files = versions(Path(__file__), Path(ex.__file__), Path(old.__file__))
    channel = path(dest, "packets.bin")
    codes = {i + j: (k + 1, j) for k, i in enumerate(starts) for j in range(8)}
    history_offset = meta["frame_count"] * LIVE_LENGTH
    with channel.open("xb+") as sink:
        written = 0
        for i, f, c, key in mr.frames(scan["suite"], meta["source"], shard=scan["shard"]):
            require(
                written == i and c == meta["cam"] and crc32(f) == meta["native_crc"][i], "sequence"
            )
            live = ex.expose(f)
            require(
                len(live) == LIVE_LENGTH
                and int.from_bytes(live[-1300:-1296], "big") == meta["live_crc"][i],
                "wire_mismatch",
            )
            sink.seek(i * LIVE_LENGTH)
            require(sink.write(live) == LIVE_LENGTH, "disk_write")
            if i + 1 in codes:
                seq = i + 1
                generation, j = codes[seq]
                args = dict(
                    profile=DIAG,
                    seq=seq,
                    tick=old.tick(seq),
                    dt=-104,
                    ll=865,
                    lr=865,
                    grid=crc32(meta["grid"]),
                    burst=generation,
                    slot=j,
                    age=647333,
                )
                loc = history_offset + ((generation - 1) * 8 + j) * HISTORY_LENGTH // 8
                body = b"".join(ex.generate(f, **args))
                sink.seek(loc)
                require(
                    len(body) == HISTORY_LENGTH // 8 and sink.write(body) == len(body),
                    "incomplete_history",
                )
            written += 1
            if written % 100 == 0:
                print("packed", written, flush=True)
    require(written == meta["frame_count"] and channel.stat().st_size == size, "cache_size")
    unchanged(files)
    note = dict(
        synthetic=True,
        physical=False,
        metric_authorized=False,
        scan=label,
        seal=seal,
        binding=basis(meta),
        starts=starts,
        bytes=size,
        payload=digest(channel),
        versions=files,
    )
    print("CACHE", folder, save(dest, "encoding.json", note))


class Sequence(ex.ExpressSource):
    """One-use local USO replayer with bounded memory and no control pregrant."""

    def __init__(self, folder, receipt):
        root = output(folder)
        manifest = frozen(path(root, "encoding.json"), receipt)
        unchanged(manifest["versions"])
        self.label, self.seal = manifest["scan"], manifest["seal"]
        self.scan, meta = pulses(path(output(self.label), "scan.json"), self.seal, full=False)
        self.starts = schedule(self.scan, meta)
        self.origin = meta["source"]
        self.periods = meta["frame_count"]
        self.grid = meta["grid"]
        self.grid_sha = meta["grid_sha"]
        self.profile = DIAG
        self.camera = meta["cam"]
        self.crcs = list(meta["live_crc"])
        self.history_crc = {
            s + j: meta["native_crc"][s + j - 1] for s in self.starts for j in range(8)
        }
        self.expected = {s + j: self.crcs[s + j - 1] for s in self.starts for j in range(11)}
        channel = path(root, "packets.bin")
        offset = self.periods * LIVE_LENGTH
        size = offset + len(self.starts) * HISTORY_LENGTH
        require(
            manifest["starts"] == self.starts
            and manifest["binding"] == basis(meta)
            and manifest["synthetic"]
            and not manifest["metric_authorized"]
            and not manifest["physical"]
            and len(set(self.crcs)) == self.periods
            and manifest["bytes"] == size == channel.stat().st_size,
            "changed_cache",
        )
        self.library = build()
        self.dll = bind(self.library)
        self.gate = Latch()
        self.jobs = (Job * self.periods)()
        self.spans = (old.Span * self.periods)()
        self.used = False
        self.events = []
        self.mapping = np.memmap(channel, mode="r", dtype="u1", shape=(size,))
        from hashlib import sha256

        require(sha256(self.mapping).hexdigest() == manifest["payload"], "changed_stream")
        address = int(self.mapping.ctypes.data)
        controls = {}
        slots = {}
        for generation, seq in enumerate(self.starts, 1):
            controls[seq - 1] = ex.status(generation, False, seq - 1)
            controls[seq + CLOSE] = ex.status(generation, True, seq + CLOSE)
            pos = 0
            for s in range(seq + 8, seq + CLOSE + 1):
                count = min(192, BATCH - pos)
                require(count in (96, 192) and s not in slots, "history_overlap")
                slots[s] = (address + offset + ((generation - 1) * BATCH + pos) * w.LENGTH, count)
                pos += count
            require(pos == BATCH, "wrong_grant_total")
        self.keep = (self.mapping, None, controls)
        for i in range(self.periods):
            seq = i + 1
            ptr, count = slots.get(seq, (0, 0))
            status = old.address(controls[seq]) if seq in controls else 0
            self.jobs[i] = Job(address + i * LIVE_LENGTH, ptr, count, seq, status)

    def authorize(self, generation, seq):
        """Called at the exact LIVE exposure where the online detector fires."""
        require(
            self.used
            and type(seq) is int
            and 0 < seq <= self.periods
            and generation == 1 + len(self.events)
            and generation <= 3,
            "invalid_live_request",
        )
        first = seq + LAG
        before = perf_counter()
        ok = self.dll.authorize(ct.byref(self.gate), generation, first)
        after = perf_counter()
        require(ok == 1, "duplicate_live_request")
        self.events.append(
            dict(issued=seq, first=first, generation=generation, posted=after, call=before)
        )

    def launch(self, tx, gentle=True):
        require(
            not self.used and tx.getpeername()[0] == tx.getsockname()[0] == old.HOST, "local_once"
        )
        self.used = True
        summary = old.Summary()
        result = self.dll.pace(
            tx.fileno(),
            self.jobs,
            self.periods,
            self.spans,
            summary,
            int(gentle),
            ct.byref(self.gate),
        )
        require(result == 0, "paced_send_" + str(result))
        granted = self.gate.grants if self.gate.grants >= 0 else -1 - self.gate.grants
        require(summary.count == self.periods * w.LIVE + granted * (BATCH + 2), "partial_transport")
        return {field: getattr(summary, field) for field, _ in summary._fields_}

    def evidence(self):
        issued = list(self.events)
        for row in issued:
            idx = row["generation"] - 1
            row["transmit_check"] = self.gate.seen[idx]
            row["fence"] = row["first"] - 1
        return dict(latches=self.gate.grants, planned=self.starts, received=issued)


if __name__ == "__main__":
    ap = ArgumentParser()
    for k in ("label", "seal", "folder"):
        ap.add_argument(k)
    make(**vars(ap.parse_args()))
