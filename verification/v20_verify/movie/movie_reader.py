"""Public, read-only, strictly ordered OSH4 movie reader. No schedule import.

Use info for the camera, grid and sender digest ledger. The actual sender
must consume load() or frames() completely to verify every exposure byte.
A 22-frame shard has its own seal and never impersonates a full movie.
"""
from hashlib import sha256
from pathlib import Path
import re
import sys
from zlib import crc32

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
MATERIAL = BASE / "material_set"
sys.path[:0] = [str(MATERIAL), str(BASE)]
import protocol as io
from protocol import np, require, wire, text, read, digest
from compact import reference as codec

require(Path(io.__file__).resolve() == MATERIAL / "protocol.py"
        and Path(codec.__file__).resolve() == BASE / "compact" / "reference.py",
        "unexpected_protocol")
KIND = "movie_hd_osh4_11_v1"
FPS = 94_400_000. / (3024. * 750.)
H, W, N = io.H, io.W, io.N
SLOTS, COUNT = 55, 605
MATERIALIZED = (N * H * W * 2, N * H * W * 7)
IDS = tuple(range(SLOTS))
SHARDS = tuple(range((SLOTS+1)//2))
require((N,H,W)==(11,720,1280) and COUNT==N*SLOTS and wire.DTYPE.itemsize==7, "frame_spec")


def stamp(x):
    return sha256(text(x).encode("utf-8")).hexdigest()


def _hex(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) and value!="0"*64


def root(suite):
    require(type(suite) is str and re.fullmatch(r"movie_[a-z0-9_]{1,15}",suite),
            "use movie_<slug>")
    return io.where(suite)


def path(folder, name):
    require(re.fullmatch(r"[a-zA-Z0-9_.,-]+",name) and name not in (".",".."),"unsafe_component")
    dest = folder/name
    require(dest.resolve()==dest, "indirect_path")
    return dest


def location(folder, slot):
    require(type(slot) is int and slot in IDS,"invalid_slot")
    return path(folder, f"slot{slot:02d}")


def scope(folder, shard):
    if shard is None:
        return path(folder,"receipts.json"), IDS
    require(type(shard) is int and shard in SHARDS, "invalid_shard")
    return path(folder,f"receipts_{shard:02d}.json"), IDS[2*shard:2*shard+2]


def instrument(driver,ref,sources):
    tools=[HERE/f for f in ("movie_reader.py","movie_motion.py","movie_stage.py")]
    tools.append(Path(codec.__file__))
    versions={f.relative_to(io.core.ROOT).as_posix():digest(f) for f in tools}
    return dict(kind=KIND, synthetic=True, physical=False, blind=False, slots=SLOTS,
                native=[N,H,W,2], layout=[list(field) for field in wire.DTYPE.descr],
                fps=FPS, count=COUNT, rows=[1728]*10+[1280], rtl_continuous=False,
                numpy=np.__version__, opencv=io.cv2.__version__, optics_sha=stamp(ref.optics),
                calibration=ref.tag(), cam=io.optics(ref), tool_sha=versions, fixture=sources,
                grid_sha=sha256(ref.grid).hexdigest(), packets=digest(driver/"packets.bin"),
                trial=digest(driver/"trial.exe"))


def validate(suite):
    folder = root(suite)
    driver,ref,sources = io.fixture()
    start = read(path(folder,"start.json"))
    marks = start["commitments"]
    require(start["suite"] == suite and start["instrument"] == instrument(driver,ref,sources)
            and _hex(start["schedule_commit"]) and len(marks)==len(set(marks))==COUNT
            and all(_hex(x) for x in marks) and set(start)=={
                "suite","instrument","commitments","schedule_commit"}
            and digest(path(folder,"packets.bin"))==start["instrument"]["packets"],
            "wrong_movie_fixture")
    return folder,driver,ref,start


def _marks(start, slot):
    require(type(slot) is int and slot in IDS,"invalid_index")
    return start["commitments"][slot*N:(slot+1)*N]


def check_meta(folder, item, slot, start):
    data = read(path(item,"data.json"))
    marks = data["eyes"]
    require(data["index"]==slot and data["initial"]==digest(path(folder,"start.json"))
            and data["commitments"]==_marks(start,slot)
            and len(marks)==N and all(len(x)==2 for x in marks)
            and all(_hex(k) for pair in marks for k in pair)
            and len(set(k for pair in marks for k in pair))==2*N
            and _hex(data["binary"]) and data["frames"]==list(range(slot*N,(slot+1)*N))
            and set(data)=={"index","initial","commitments","eyes","binary","frames"},
            "unbound_input")
    return data


def raw_check(folder,item,slot,start):
    data = check_meta(folder,item,slot,start)
    raw = path(item,"pairs.bin")
    require(raw.stat().st_size==MATERIALIZED[0]
            and digest(path(item,"packets.bin"))==start["instrument"]["packets"],"input_layout")
    stamp_raw = sha256()
    with raw.open("rb") as f:
        for row in data["eyes"]:
            block = f.read(H*W*2)
            stamp_raw.update(block)
            require(io.native_hashes(np.frombuffer(block,"u1").reshape(H,W,2))==row,
                    "different_eye")
        require(not f.read(1) and stamp_raw.hexdigest()==data["binary"],"changed_y8")
    return data


def check_log(lines):
    require(len(lines)==13 and re.fullmatch(r"boot=[1-9]\d* chunks=30 synthetic=1 calibrated=0",
                                           lines[0]) and
            lines[-1]=="PASS optical 10 images + 1 dense repeat","unfinished_rtl")
    for j,line in enumerate(lines[1:12]):
        period = 1728 if j<10 else 1280
        budget = 1728*750 if j<10 else H*W+54000
        item=re.fullmatch(rf"id={j+1} row={period} n={H*W} first=(\d+) last=(\d+) "
                          r"done=(\d+) commit=(\d+) raw=(\d+) rect=(\d+)",line)
        require(item,"rtl_frame_order")
        first,last,done,commit,raw,rect = map(int,item.groups())
        require(0<first<last<=commit<=budget and 0<done<=budget
                and 0<raw<=32768 and 0<rect<=16384,"invalid_rtl_completion")


def attestation(folder,item,slot,start):
    """Rebuild every pixel's provenance, including the independent 11th input."""
    data = raw_check(folder,item,slot,start)
    check_log(path(item,"sim.log").read_text("ascii").strip().splitlines())
    stream = path(item,"stream.bin")
    require(stream.stat().st_size==MATERIALIZED[1],"stream_size")
    native_crc,live_crc=[],[]
    h=sha256()
    with path(item,"pairs.bin").open("rb") as src, stream.open("rb") as out:
        for _ in range(N):
            raw=np.frombuffer(src.read(W*H*2),"u1").reshape(H,W,2)
            pixels=out.read(W*H*7)
            h.update(pixels)
            image=np.frombuffer(pixels, wire.DTYPE).reshape(H,W)
            require(np.array_equal(np.frombuffer(pixels,"u1").reshape(H,W,7)[:,:,:2], raw),
                    "verilator_reordered_or_changed_input")
            native_crc.append(crc32(pixels))
            live_crc.append(crc32(codec.live(image)))
        require(not src.read(1) and not out.read(1),"extra_exposure")
    files={key:digest(path(item,key)) for key in ("packets.bin","sim.log","data.json")}
    files.update({"pairs.bin":data["binary"],"stream.bin":h.hexdigest()})
    return dict(index=slot,initial=data["initial"],files=files,
                native_crc=native_crc,live_crc=live_crc)


def verify_slot(folder,slot,start,expected=None):
    item=location(folder,slot)
    seal=path(item,"seal.json")
    before=digest(seal)
    require(expected is None or before==expected,"slot_seal")
    require(read(seal)==attestation(folder,item,slot,start) and
            before==digest(seal), "wrong_slot_or_truncated_payload")
    return before


def envelope(folder, start, shard, selected):
    # Compact manifest check. Pixel attestations are re-run before yielding a slot.
    _,ids = scope(folder,shard)
    initial=digest(path(folder,"start.json"))
    require(len(selected)==len(ids) and len(set(selected))==len(ids)
            and all(_hex(h) for h in selected),"wrong_slot_count")
    eyes=set()
    native,live=[],[]
    for i,expected in zip(ids,selected,strict=True):
        loc=location(folder,i)
        seal=path(loc,"seal.json")
        require(digest(seal)==expected, "slot_seal")
        proof=read(seal)
        inputs=check_meta(folder,loc,i,start)
        require(proof["index"]==i and proof["initial"]==initial
                and proof["files"]["data.json"]==digest(path(loc,"data.json"))
                and proof["files"]["pairs.bin"]==inputs["binary"]
                and proof["files"]["packets.bin"]==start["instrument"]["packets"],
                "slot_metadata")
        for batch in (proof["native_crc"],proof["live_crc"]):
            require(len(batch)==N and all(type(z) is int and 0<=z<=wire.MASK32 for z in batch),
                    "wrong_crc_vector")
        for pair in inputs["eyes"]:
            eyes.update(pair)
        native.extend(proof["native_crc"])
        live.extend(proof["live_crc"])
    count=N*len(ids)
    require(len(eyes)==2*count and len(set(native))==len(set(live))==count,
            "repeat_eye_or_duplicate_frame_crc")
    return dict(kind=KIND, suite=start["suite"], initial=initial, shard=shard,
                first_index=N*ids[0], frame_count=count, slots=list(selected),
                native_crc=native, live_crc=live)


def receipt(suite,seal,*,shard=None):
    folder,_,ref,start=validate(suite)
    file,ids=scope(folder,shard)
    require(_hex(seal) and digest(file)==seal,"wrong_public_receipt")
    doc=read(file)
    require(envelope(folder,start,shard,doc["slots"])==doc and digest(file)==seal,
            "wrong_receipt_or_shard")
    return folder,ref,start,doc,ids


def _separate():
    blocked={"movie_motion","movie_stage","movie_grade","movie_score","radiance","recipe"}
    require(not any(key.split(".")[-1] in blocked for key in sys.modules),
            "read_in_fresh_prediction_process")


def info(suite,seal,*,shard=None):
    """Return calibrated simulation fields and independent transmitter CRCs only.

    Validate manifests here. Consume the entire matching load/frames iterator
    before accepting a benchmark. A digest from one scope cannot bind another.
    """
    _separate()
    _,ref,start,doc,_=receipt(suite,seal,shard=shard)
    return dict(cam=dict(start["instrument"]["cam"]), grid=ref.grid,
                grid_sha=start["instrument"]["grid_sha"], source=seal,
                frame_count=doc["frame_count"], first_index=doc["first_index"], fps=FPS,
                synthetic=True,physical=False,blind=False,rtl_continuous=False,
                native_crc=tuple(doc["native_crc"]), live_crc=tuple(doc["live_crc"]))


def load(suite,seal,*,shard=None):
    """Yield (zero-based slot, 11 immutable native planes, cam, slot SHA)."""
    _separate()
    folder,_,start,doc,ids=receipt(suite,seal,shard=shard)
    for i,key in zip(ids,doc["slots"],strict=True):
        _separate()
        verify_slot(folder,i,start,key)
        loc=location(folder,i)
        payload=path(loc,"stream.bin")
        size=payload.stat()
        native=np.memmap(payload,mode="r",dtype=wire.DTYPE,shape=(N,H,W))
        images=tuple(np.asarray(f) for f in native)
        require(all(a.shape==(H,W) and a.flags.c_contiguous and not a.flags.writeable
                    and np.shares_memory(a,native) for a in images),"changed_mapping")
        yield i,images,dict(start["instrument"]["cam"]),key
        require(size.st_mtime_ns==payload.stat().st_mtime_ns and
                size.st_size==payload.stat().st_size and digest(path(loc,"seal.json"))==key,
                "movie_changed_during_read")
        del images,native
    _separate()
    require(receipt(suite,seal,shard=shard)[2:4]==(start,doc),"changed_receipt")


def frames(suite,seal,*,shard=None):
    """Yield (zero-based global exposure index, native plane, cam, slot SHA)."""
    for i,images,cam,key in load(suite,seal,shard=shard):
        for j,image in enumerate(images):
            yield i*N+j,image,dict(cam),key


def audit(suite,seal,*,shard=None):
    """Independent byte audit. This never opens a synthetic owner's plan."""
    meta=info(suite,seal,shard=shard)
    count=0
    slots=set()
    for i,image,cam,token in frames(suite,seal,shard=shard):
        require(i==meta["first_index"]+count and image.dtype==wire.DTYPE and
                not image.flags.writeable and meta["cam"]==cam and
                crc32(image)==meta["native_crc"][count], "native_reader_disagreement")
        count+=1
        slots.add(token)
    require(count==meta["frame_count"]==N*len(slots), "incomplete_reader")
    return dict(total=count, slots=len(slots), first_index=meta["first_index"],
                last_index=meta["first_index"]+count-1, source=seal,
                grid_sha=meta["grid_sha"], physical=False, rtl_continuous=False)


if __name__=="__main__":
    from argparse import ArgumentParser
    p=ArgumentParser(description=__doc__)
    p.add_argument("suite")
    p.add_argument("seal")
    p.add_argument("--shard",type=int)
    print(text(audit(**vars(p.parse_args()))))
