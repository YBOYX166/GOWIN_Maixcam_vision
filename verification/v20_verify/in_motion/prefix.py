"""Play contiguous, sealed 720p parts without resetting the LIVE selector at a file cut.
This probe cannot be passed to the scoring or transport entry points.
"""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from zlib import crc32
import cv2

from ledger import mr, digest, path, frozen, versions, unchanged, signals, ensure, output, save
from geometry_v11.v20.auto_pose.timeline import Timeline
from geometry_v11.v20.turn_witness import Track
from geometry_v11.v20 import hd


def public_frames(suite, initial, stamps):
    """Each stamp is one id-independent 22 frame public receipt, in order from zero."""
    p = path(mr.root(suite), "start.json")
    ensure(digest(p) == initial and 0 < len(stamps) <= len(mr.SHARDS), "wrong_session")
    seen = set()
    cam = None
    for shard, stamp in enumerate(stamps):
        meta = mr.info(suite, stamp, shard=shard)
        if cam is None:
            cam = meta["cam"]
        ensure(meta["first_index"] == len(seen) and meta["cam"] == cam, "gap_or_changed_intrinsics")
        for i, f, c, _ in mr.frames(suite, stamp, shard=shard):
            idx = i - meta["first_index"]
            tag = meta["live_crc"][idx]
            ensure(
                i == len(seen)
                and tag not in seen
                and c == cam
                and crc32(f) == meta["native_crc"][idx],
                "duplicate_or_out_of_order",
            )
            seen.add(tag)
            yield i + 1, signals(f), tag, cam
        ensure(len(seen) == meta["first_index"] + meta["frame_count"], "no_full_slot")
    ensure(digest(p) == initial, "source_change")


def sample(iterator):
    tl = track = None
    observed = []
    flow = []
    proof = None
    for seq, channels, tag, c in iterator:
        ensure(seq == len(observed) + 1, "first_frame_or_gap")
        if tl is None:
            tl = Timeline(c)
            track = Track(c)
        observed.append(list(tl.feed(seq, *channels, tag)))
        status = track.feed(seq, *channels)
        flow.append([status[k] for k in ("chain", "tracks", "stereo_links", "reason")])
        if len(tl.entries) == 3 and seq == tl.entries[-1].first + 10:
            proof = track.report([(k.first, k.first + 10) for k in tl.entries])
    ensure(tl is not None, "empty")
    return dict(
        session=tl.snapshot(),
        timeline=observed,
        trace=flow,
        active=sum(bool(r[2]) for r in observed),
        bridge=hd._plain(proof),
        counts=dict(Counter(k[1] for k in observed)),
    )


def prove(prior, doc):
    ensure(prior["suite"] == doc["suite"] and prior["initial"] == doc["initial"], "wrong_suite")
    count = len(prior["timeline"])
    for key in ("trace", "timeline"):
        ensure(len(prior[key]) == count and doc[key][:count] == prior[key], "retrospective_change")
    return count


def probe(suite, initial, name, stamps, previous=None):
    cv2.setNumThreads(1)
    files = versions(Path(__file__))
    data = sample(public_frames(suite, initial, stamps))
    data.update(
        suite=suite,
        initial=initial,
        parts=list(stamps),
        versions=files,
        synthetic=True,
        physical=False,
        metric_authorized=False,
    )
    if previous:
        prior = frozen(path(output(previous[0]), "prefix.json"), previous[1])
        unchanged(prior["versions"])
        ensure(prior["parts"] == list(stamps[: len(prior["parts"])]), "changed_parts")
        data.update(extension_of=previous, checked=prove(prior, data))
    unchanged(files)
    stamp = save(output(name, create=True), "prefix.json", data)
    print(data["session"], data["counts"], data["trace"][-1])
    print("PREFIX", name, stamp)


if __name__ == "__main__":
    p = ArgumentParser()
    for arg in ("suite", "initial", "name"):
        p.add_argument(arg)
    p.add_argument("stamps", nargs="+")
    p.add_argument("--previous", nargs=2)
    probe(**vars(p.parse_args()))
