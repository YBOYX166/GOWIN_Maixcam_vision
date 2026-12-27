"""Put one sealed 8+3 optical triplet through the diagnostic sender.

The 44 templates come from the actual raw-camera Verilator input and its
native outputs. Only the first 11 at each visit can be used for inference.
The remaining carriers repeat three LIVE patterns to exercise IOCP, drawing,
and evidence retirement. Never count those as new scene observations.
"""

import ctypes as ct
from hashlib import sha256
from pathlib import Path
import sys
from zlib import crc32

HERE = Path(__file__).resolve().parent
VERIFY = HERE.parent
sys.path[:0] = [str(VERIFY / "cadence"), str(VERIFY / "viewer"), str(VERIFY)]
from express import driver
from express.driver import b
from express import source as ex
from express.source import old, w, BATCH, Job, require, DIAG

sys.path[:0] = [str(VERIFY / "material_set"), str(VERIFY / "shift_set")]
import material_reader as public
import shift_reader as mobile
from material_reader import io
from compact.reference import live as pack_live


def streams(suite, seal, block):
    require(type(block) is int and 0 <= block <= 2, "invalid_group")
    # No recipe, silhouettes, empty subtraction, identities or schedule file.
    require(
        not any(
            k in sys.modules
            for k in (
                "material_grade",
                "recipe",
                "radiance",
                "shift_stage",
                "shift_motion",
                "shift_grade",
            )
        ),
        "isolated_prediction",
    )
    if suite.startswith("shift_"):
        require(block == 0, "one_shift_trial")
        it = mobile.load(suite, seal)
    else:
        it = public.load(suite, seal)
    for i, series, c, key in it:
        if i // 4 == block:
            yield i % 4, tuple(io.np.asarray(f) for f in series), c, key


def schedule(periods):
    require(type(periods) is int and 3 * 110 + 20 <= periods <= 2500, "invalid_length")
    starts = [12 + ((periods - 22) * k) // 3 for k in range(3)]
    # Each visit ends with an independent empty scene. Explicit last 11
    # carriers are required to detect any display/model persistence.
    return [(a, b - 11) for a, b in zip(starts, starts[1:] + [periods + 1], strict=True)]


class Optical(ex.ExpressSource):
    def __init__(self, library, suite, seal, block, periods):
        require(library == ex.build(), "unreviewed_loopback_sender")
        live = schedule(periods)
        self.starts = [a for a, _ in live]
        self.empty = [z for _, z in live]
        self.periods = periods
        self.origin = seal
        self.name = suite
        self.block = block
        self.profile = DIAG
        _, ref, _ = io.fixture()
        self.grid = ref.grid
        self.grid_sha = sha256(self.grid).hexdigest()
        self.camera = io.optics(ref)
        self.inputs = []
        self.history_crc = {}
        self.expected = {}
        poses = []
        for i, series, c, key in streams(suite, seal, block):
            require(
                i == len(self.inputs)
                and c == self.camera
                and len(series) == 11
                and key not in self.inputs,
                "source_order",
            )
            self.inputs.append(key)
            live = []
            body = bytearray()
            for k, p in enumerate(series):
                require(
                    p.shape == (720, 1280) and p.dtype == w.DTYPE and not p.flags.writeable, "native"
                )
                live.append(ex.expose(p))
                if i < 3:
                    seq = self.starts[i] + k
                    # Independent post-wire witness of all eligible pixels.
                    self.expected[seq] = crc32(pack_live(p))
                    if k < 8:
                        self.history_crc[seq] = crc32(p)
                        body.extend(
                            b"".join(
                                ex.generate(
                                    p,
                                    profile=DIAG,
                                    seq=seq,
                                    tick=old.tick(seq),
                                    dt=-104,
                                    ll=865,
                                    lr=865,
                                    grid=crc32(self.grid),
                                    burst=i + 1,
                                    slot=k,
                                    age=647333,
                                )
                            )
                        )
            require(len(body) == (BATCH * w.LENGTH if i < 3 else 0), "replay_length")
            poses.append((live, body))
        require(
            len(poses) == 4 and len(self.history_crc) == 24 and len(self.expected) == 33,
            "complete_suite",
        )
        self.prepare(library, poses)

    def prepare(self, library, poses):
        self.dll = ct.CDLL(str(library))
        self.dll.pace.argtypes = [
            ct.c_uint64,
            ct.POINTER(Job),
            ct.c_uint32,
            ct.POINTER(old.Span),
            ct.POINTER(old.Summary),
            ct.c_uint32,
        ]
        self.dll.pace.restype = ct.c_int
        self.dll.materialize.argtypes = [ct.POINTER(Job), ct.c_void_p, ct.c_uint32]
        self.dll.materialize.restype = ct.c_int
        controls = {}
        for i, start in enumerate(self.starts):
            controls[start - 1] = ex.status(i + 1, False, start - 1)
            controls[start + 90] = ex.status(i + 1, True, start + 90)
        # Buffer ownership must outlive the last DLL call.
        self.keep = (poses, None, controls)
        self.jobs = (Job * self.periods)()
        self.spans = (old.Span * self.periods)()
        self.crcs = []
        j = pos = 0
        for seq in range(1, self.periods + 1):
            if j + 1 < 3 and seq == self.starts[j + 1]:
                require(pos == BATCH, "unfinished_history")
                pos = 0
                j += 1
            dt = seq - self.starts[j]
            current, body = poses[j]
            if dt < 0 or seq >= self.empty[j]:
                buf = poses[3][0][(seq - self.empty[j]) % 11]
            else:
                buf = current[dt if dt < 11 else 8 + (dt - 8) % 3]
            quota = min(192, BATCH - pos) if dt >= 8 else 0
            ptr = old.address(body) + pos * w.LENGTH if quota else 0
            control = old.address(controls[seq]) if seq in controls else 0
            self.jobs[seq - 1] = Job(old.address(buf), ptr, quota, seq, control)
            pos += quota
            checksum = int.from_bytes(buf[-1300:-1296], "big")
            self.crcs.append(checksum)
            if seq in self.expected:
                require(checksum == self.expected[seq], "live_pack_mismatch")
        require(pos == BATCH and len(set(self.crcs)) == 44, "template_diversity")
