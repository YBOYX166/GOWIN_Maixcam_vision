"""Exact source pairs for the read-only, pre-move E97 development report.

Each tuple binds both complete filename -> SHA256 maps. Paths, added files,
line endings and content are significant. The audited differences in 188bc52
are 12 path edits and two V9 line endings. No differences are permitted in
the runtime, binaries, field records, seals or any other provenance fields.
Only studio_history selects this mode, after it verifies the report digest.

V20 adds a second exact destination tuple for the native-HD branch. In the
VGA case geometry() still uses (640,480), and upright voting still allocates
720 by 384 bins. These hashes only permit reading the pinned old archive.
"""
from hashlib import sha256
import json


SCRIPTS = ("b5667ae0cb205daf65de545a1e1e29961311d8b7f6db7caa5d2b65d396acaa33",
           "1f475b39ff87d6d28c14895019e82e23ab008a2ece695281d54b4f2e8730b868")
BASELINE = ("e50dbaa93162ac66189b50062fafc5fd8f1a81439385f18b6ff8668c6da75cbd",
            "32ba8da753f43ed535e74c994bc9ef8d5e68debb0c672f0015cddd04e7e7a102")
LAB = ("d08165419fe912952d3b321192734b6e68b09b8225601d2ef03bd080b2b5f810",
       "136130d4637139858788e7e4832948b7caf7e342d7bcc80c1cfb8a2bc3a83144")
# field_lab_score.py now accepts the explicit read-only mode.
SCORER = ("cfd40a05fb8d9abd25b7f6bb6f78ac01410d3a4ae5c7d819d7cf3422be0ca087",
          "30c989903cf085e0e113008a8d8db054bef5db8e5c1d0c3a74199df606a0d8c9")


def digest(mapping):
    return sha256(json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _same_except(a, b, *keys):
    return (a.keys() == b.keys() and all(k in a for k in keys)
            and all(a[k] == b[k] for k in a.keys() - set(keys)))


V20_CORE = ("afa7c5aa955fa475541263c97a0956cca317e877752b490176b134c30d4c5e83",
            "ef7dd4483159f834faa22dc7db1337d8982bfea02d08c54711faee49be0b12ed")
E97_JOINT = "e15b9783ce5ef5015fba8d6a7bed001e184b72488f82685f802192f6a8187f82"
V20_JOINT = "c00d29bd924a13096354f7312d87cb603f26efaaee413ccf9cec39d04a501c9f"


def _pair(core):
    return digest(core["scripts"]), digest(core["baseline"])


def same_core(recorded, current):
    return (_same_except(recorded, current, "scripts", "baseline")
            and _pair(recorded) == (SCRIPTS[0], BASELINE[0])
            and _pair(current) in ((SCRIPTS[1], BASELINE[1]), V20_CORE))


def same_engine(recorded, current):
    # Refuse mixed HD / VGA source trees, even when both files are known.
    return (digest(recorded["engine"]) == E97_JOINT and
            (_pair(current["previous"]["core"]), digest(current["engine"])) in
            (((SCRIPTS[1], BASELINE[1]), E97_JOINT), (V20_CORE, V20_JOINT)))


def same_lab(recorded, current):
    return (_same_except(recorded, current, "lab", "core")
            and (digest(recorded["lab"]), digest(current["lab"])) == LAB
            and same_core(recorded["core"], current["core"]))


def same_inputs(recorded, current):
    return (_same_except(recorded, current, "scoring_sha")
            and (recorded["scoring_sha"], current["scoring_sha"]) == SCORER)
