"""Fit a simulated camera without opening reserved pose coordinates."""
import argparse
from hashlib import sha256
import json

from capture_sim import scenes, sources, storage
from geometry_v11.v20.calibration import review
from geometry_v11.v20.calibration.observations import need


def main(run, seal):
    scenes.cv2.setNumThreads(1)
    directory = storage.folder(run)
    data = (directory / "collection.json").read_bytes()
    need(sha256(data).hexdigest() == seal, "collection_digest")
    receipt = json.loads(data)
    need(receipt["source"] == sources() and receipt["poses"] == review._manifest(directory)
         and receipt["simulated"] is True and receipt["pairs"] == 160
         and receipt["packets"] == 806400, "collection_provenance")
    print("training_sha256", review.train(run, scenes.CARD, simulated=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("seal")
    main(**vars(parser.parse_args()))
