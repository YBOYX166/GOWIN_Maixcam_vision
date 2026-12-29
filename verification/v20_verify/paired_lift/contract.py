"""Public, development-only receipt reader. Never imports the scene generator."""
import ctypes
from hashlib import sha256
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "shift_set"), str(HERE.parent / "material_set")]
import shift_reader as public
from shift_reader import ROOT, io, digest, read, require, text, write, np

import psutil


EXPERIMENT = "paired-height-500-v1"
SOURCES = dict(
    shift_walk="73ab71443440643fe181b8a982e03205b951cb5247ac7fce28cd087685a10025",
    material_mid="2dcd4dabc9f78191a848255eb506a2115505d587f59158707428a37219545194",
    material_ready="6495c31d150ed7c5f7d73fc1dac3a9038d131adcdfd67eb5e8069f0ddb819472",
)
A_TRIAL = "2477b134f6bdeb3565171852e7855e9a6d65ed6e8c7fac6f663ee23665a45bd7"
A_RESULT = "6378ad0d2f7887b1cbede11c2209c95f4310f4d262f77049498aab0eea27eef2"
DESIGN = dict(height_change_mm=500, range="constant_rig_per_pose",
              requested=[8, 3], paired_noise=True, same=5, swaps=2, empty=7,
              gates=dict(frame=39, stop_groups=3, numeric_five=5,
                         false_swap=0, false_empty=0), identity_required=True)
SCOPE = dict(experiment=EXPERIMENT, synthetic=True, physical=False, blind=False,
             publishable=False, accuracy_verified=False)
OUTPUT = ROOT / ".sim_out/v20/paired_lift"


def folder(code, key=None):
    require(re.fullmatch(r"[0-9]{2}", code) and key in (*SOURCES, None), "development_scope")
    path = OUTPUT/code if key is None else OUTPUT/code/key
    require(path.resolve() == path, "redirected_experiment")
    return path


def slots(key):
    require(key in SOURCES, "unknown_suite")
    return range(4 if key == "shift_walk" else 12)


def token(obj):
    return sha256(text(obj).encode("utf-8")).hexdigest()


def profile():
    driver, ref, stamps = io.fixture()
    for f in [HERE/"contract.py", HERE/"generate.py", HERE/"lift.py",
              HERE.parent/"shift_set"/"shift_reader.py", HERE.parent/"shift_set"/"shift_motion.py"]:
        stamps[f.relative_to(ROOT).as_posix()] = digest(f)
    return driver, ref, stamps


def room(remaining=0, *, generate=False):
    """New slots stop before an allocation when the workstation is busy."""
    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", mem.rss) / (1 << 20)
    require(peak < (290 if generate else 320), "large_process")
    state = (ctypes.c_uint64 * 8)()
    state[0] = ctypes.sizeof(state)
    require(sys.platform == "win32" and
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)), "memory_status")
    # MEMORYSTATUSEX starts with length + load (2 DWORDs), then 7 DWORDLONGs.
    require(state[2] > 2560*(1 << 20) and state[4] > 9*(1 << 30), "postpone_low_ram")
    require(shutil.disk_usage(ROOT).free > 3*(1 << 30) + remaining*96*(1 << 20), "disk_space")
    return round(peak, 2)


def check_start(code, key, *, binding=None):
    root = folder(code, key)
    start = read(root/"start.json")
    driver, ref, sources = binding if binding is not None else profile()
    require(start == dict(**SCOPE, code=code, key=key, baseline=SOURCES[key],
                          profile=sources, cam=io.optics(ref), design=DESIGN,
                          versions=[np.__version__, io.cv2.__version__],
                          plan_token=start["plan_token"], captures=start["captures"])
            and len(start["captures"]) == len(slots(key)) == len(set(start["captures"]))
            and all(re.fullmatch("[a-f0-9]{64}", h) for h in
                    [start["plan_token"], *start["captures"]])
            and digest(root/"packets.bin") == digest(driver/"packets.bin"),
            "changed_design")
    return start


def complete(code, key, start, seals):
    root = folder(code, key)
    require(read(root/"start.json") == start and len(seals) == len(slots(key))
            and len(set(seals)) == len(seals), "incomplete_capture")
    return dict(**SCOPE, code=code, key=key, baseline=SOURCES[key],
                initial=digest(root/"start.json"), seals=list(seals))


def stream(code, key, expected):
    """Receipts and pixels only. There is no generator or label access here."""
    root = folder(code, key)
    record = root/"receipts.json"
    require(digest(record) == expected, "changed_receipt")
    seals = read(record)["seals"]
    start = check_start(code, key)
    require(read(record) == complete(code, key, start, seals), "unsealed_suite")
    unique = set()
    for index, seal in enumerate(seals):
        room()
        io.verify_slot(root, index, seal)
        slot = io.location(root, index)
        data = read(slot/"data.json")
        exposure_ids = {h for row in data["eyes"] for h in row}
        require(data["capture"] == start["captures"][index] and
                len(exposure_ids) == 2*io.N and unique.isdisjoint(exposure_ids), "repeated")
        unique.update(exposure_ids)
        pixels = np.memmap(slot/"stream.bin", dtype=io.wire.DTYPE, mode="r",
                           shape=(io.N, io.H, io.W))
        yield index, tuple(pixels), dict(start["cam"]), seal
        del pixels
    require(digest(record) == expected and read(root/"start.json") == start, "changed_replay")


def catalogue(code):
    expected = {key:digest(folder(code,key)/"receipts.json") for key in SOURCES}
    return dict(**SCOPE, design=DESIGN, code=code, controls=SOURCES, receipts=expected)
