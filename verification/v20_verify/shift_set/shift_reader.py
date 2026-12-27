"""One new synthetic material-compatible quartet. Never opens private data."""
from hashlib import sha256
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
MATERIAL = HERE.parent / "material_set"
sys.path.insert(0, str(MATERIAL))
import material_reader
from material_reader import io
from protocol import np, require, digest, text, read, wire

require(Path(io.__file__).resolve() == MATERIAL / "protocol.py"
        and Path(material_reader.__file__).resolve() == MATERIAL / "material_reader.py",
        "unexpected_reader")
KIND = "shifted_print_HD_v1"
IDS = [0, 1, 2, 3]
ROOT = io.core.ROOT
write = io.core.write


def public_name(suite):
    # Use the original anonymous reader's group=0 sub-protocol. Its capacity
    # is 12. Only 0..3 are active here. There are no filler or dummy files.
    require(re.fullmatch(r"shift_[a-z0-9_]{1,14}", suite), "use shift_<tag>")
    return "material_" + suite


def root(suite):
    return io.root(public_name(suite))


def dest(name):
    require(re.fullmatch(r"prediction_[a-z0-9_]{1,16}", name), "use prediction_<tag>")
    return io.where(name)


def stamp(value):
    return sha256(text(value).encode("utf-8")).hexdigest()


def instrument(driver, ref):
    names = ("shift_reader.py", "shift_stage.py", "shift_motion.py")
    return dict(schema=KIND, active=IDS, captures=[8, 3],
                optics=stamp(ref.optics), calibration=ref.tag(),
                pixels="uint8[11,720,1280,2]", layout=wire.DTYPE.descr,
                rtl_driver=digest(driver/"trial.exe"), packets=digest(driver/"packets.bin"),
                shift_code={k:digest(HERE/k) for k in names})


def validate(suite):
    folder = root(suite)
    driver, ref, start = io.validate(folder)
    expect = instrument(driver, ref)
    require(start.get("suite") == suite and stamp(start["instrument"]) == stamp(expect)
            and start["numpy"] == np.__version__ and start["opencv"] == io.cv2.__version__
            and start["synthetic"] is True and start["physical"] is False and start["blind"] is False
            and len(start["commitments"]) == len(set(start["commitments"])) == 4
            and all(re.fullmatch(r"[0-9a-f]{64}", s) for s in start["commitments"])
            and all(p.name in [f"slot{i:02d}" for i in IDS] for p in folder.glob("slot*")),
            "changed_shift_instrument")
    return folder, driver, ref, start


def check_commitment(index, start, data):
    require(type(index) is int and index in IDS and data["index"] == index
            and data.get("pose_commitment") == start["commitments"][index],
            "pose_does_not_match_input")


def receipt(suite, seal):
    parent, _, _, start = validate(suite)
    path = parent/"receipts_0.json"
    require(digest(path) == seal, "input_receipt")
    doc = read(path)
    require(doc.get("shift") == KIND and doc.get("suite") == suite
            and doc["kind"] == io.KIND and doc["group"] == 0
            and len(doc["slots"]) == len(set(doc["slots"])) == 4
            and doc["initial"] == digest(parent/"start.json"), "not_one_quartet")
    for ix in IDS:
        check_commitment(ix, start, read(io.location(parent, ix)/"data.json"))
    return start, doc


def load(name, seal, group=None):
    """Yield index, 11 immutable native frames, intrinsics and slot receipt."""
    require(group is None or (type(group) is int and group == 0), "single_quartet_only")
    start, doc = receipt(name, seal)
    count = 0
    for i, batch, cam, tag in material_reader.load(public_name(name), seal, group=0):
        require(i == count and i in IDS and tag == doc["slots"][i] and cam == start["cam"]
                and len(batch) == io.N, "unexpected_source")
        frames = tuple(np.asarray(frame) for frame in batch)
        require(all(a.shape == (720, 1280) and a.dtype == wire.DTYPE and not a.flags.writeable
                    and a.flags.c_contiguous and np.shares_memory(a, b)
                    for a, b in zip(frames, batch, strict=True)), "read_only_native_required")
        count += 1
        yield i, frames, cam, tag
    require(count == 4 and receipt(name, seal) == (start, doc), "changed_quartet")
