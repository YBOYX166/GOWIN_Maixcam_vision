"""No sockets, serial devices or saved images. Replays every synthetic raw packet."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import scenes
from scenes import cv2, obs, ROOT
from geometry_v11.v20.calibration import storage


def sources():
    paths = [Path(__file__), Path(scenes.__file__), Path(obs.__file__), Path(storage.__file__),
             Path(scenes.wire.__file__)]
    return {p.resolve().relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest()
            for p in paths}


def main(run):
    cv2.setNumThreads(1)
    start = perf_counter()
    root = storage.folder(run)
    root.mkdir(parents=True, exist_ok=False)
    stamp = sources()
    image_counts = 0
    for i in range(1, obs.SLOTS+1):
        frames, profile = scenes.burst(i)
        row = obs.consume_raw(frames, profile)
        image_counts += len(frames)
        del frames
        assert storage.append(run, scenes.CARD, row, simulated=True) == i
        print(i, "max allowed jitter p95 .45", round(row.jitter_p95, 4),
              "elapsed", round(perf_counter()-start, 2), flush=True)
    assert sources() == stamp
    records = {p.name: sha256(p.read_bytes()).hexdigest() for p in sorted(root.glob("pose*.json"))}
    assert len(records) == obs.SLOTS
    body = obs.json_bytes(dict(simulated=True, poses=records, source=stamp, pairs=image_counts,
                               packets=image_counts*scenes.wire.STILL))
    with (root / "collection.json").open("xb") as fp:
        fp.write(body)
    print("collection_sha256", sha256(body).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    main(parser.parse_args().run)
