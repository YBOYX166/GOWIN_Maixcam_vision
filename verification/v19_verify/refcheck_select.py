"""Select only the authorized ten measured and six empty E97 burst digests."""
from hashlib import sha256
from pathlib import Path

import dev_roll as d
from shape_bound import previous

SOURCE = "precision_predictions_20261226_200540_547802.json"
SCORES = "precision_scores_20261226_200545_292818.json"


def identity(name):
    return sha256(d.path(name).read_bytes()).hexdigest()


if __name__ == "__main__":
    prediction, audit = previous(SOURCE, SCORES)
    selection = {row["source"]:row["role"] for row in audit["rows"]
                 if row["role"] in ("measured", "empty")}
    d.require(len(selection) == 16 and list(selection.values()).count("empty") == 6, "bad count")
    d.save("refcheck_selection", dict(type="refcheck_selection", selection=selection,
           prediction=identity(SOURCE), scores=identity(SCORES),
           script=sha256(Path(__file__).read_bytes()).hexdigest(), images=False, labels=False))
