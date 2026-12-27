"""Read actual RTL bytes all the way through the PC verifier. No network.

Frames in burst.gmii are consecutive GMII records without idle samples. We
assign an artificial 12 us spacing to exercise timeout logic. Neither a byte
rate derived from that spacing nor elapsed time includes packet reception.
"""
from hashlib import sha256
import json
from time import perf_counter

from fixture import TEST, ROOT, w, np
from geometry_v11.v20 import wire_native as fast, link


def batched(fp, size=1402, offset=50):
    block = fast.Buffer()
    arr = np.ndarray((fast.BATCH, w.LENGTH), "u1", buffer=block, offset=fast.ABI.size,
                     strides=(fast.STRIDE, 1))
    stamp = np.ndarray((fast.BATCH,), "<f8", buffer=block, strides=(fast.STRIDE,))
    counts = np.ndarray((fast.BATCH, 2), "<u4", buffer=block, offset=8,
                        strides=(fast.STRIDE, 4))
    counts[:] = (w.LENGTH, 1)
    i = 0
    t = np.arange(fast.BATCH)*.000012
    # The returned buffer expires at the next yield.
    while True:
        chunk = fp.read(size*fast.BATCH)
        if not chunk:
            break
        n, rem = divmod(len(chunk), size)
        if rem:
            raise ValueError("short final record")
        arr[:n, :] = np.frombuffer(chunk, "u1").reshape(n, size)[:, offset:offset+w.LENGTH]
        stamp[:] = (1. + .000012*i) + t
        i += n
        yield block, n


def replay():
    root = ROOT / ".sim_out/v20/stream"
    fast.build()
    result = dict(scope="rtl_to_cpu_no_camera_no_socket_no_wall_time_claim",
                  simulated_interval_us=12)
    for name, expected, reference, binding in (
            ("core", 1, 1, w.Profile(0x10203040, 1, 0xda123456, True, TEST.peer)),
            ("raw", 1, 30, w.RawProfile(0, TEST.cfg_epoch, TEST.session_id, False, TEST.peer)),
            ("mix", 1, 10, TEST)):
        decoder = link.Duplex(binding) if name == "mix" else fast.Decoder(binding)
        with (root / (name+".udp")).open("rb") as f:
            read = [x for slot, n in batched(f, w.LENGTH, 0) for x in decoder.batch(slot, n)]
        assert len(read) == expected and read[0].seq == reference
        if name == "raw":
            assert isinstance(read[0], w.RawPair) and not hasattr(read[0], "q")
        else:
            assert not read[0].full
            if name == "mix":
                assert decoder.still.left == w.STILL - 192 and not decoder.still.counts["still"]
        result[name] = (read[0].seq, hex(read[0].crc))
    decoder, join = link.Duplex(TEST), link.Join(TEST)
    raster = fast.Raster()
    obs, pairs = [], []
    total = 0
    stamp = perf_counter()
    with (root/"burst.gmii").open("rb") as fp:
        for slot, n in batched(fp):
            total += n
            for frame in decoder.batch(slot, n):
                complete = join.accept(frame)
                if complete:
                    pairs.append([item.seq for item in complete])
                if not frame.full:
                    image = raster.draw(frame)
                    assert image.shape == (720, 1280, 4)
                    obs.append((frame.seq, frame.tick, frame.crc))
    elapsed = perf_counter() - stamp
    assert total == 218*w.LIVE + 8*w.STILL
    assert [seq for seq, _, _ in obs] == list(range(10, 228)), decoder.live.counts
    assert all(b[1]-a[1] == 648000 for a,b in zip(obs, obs[1:]))
    assert pairs == [list(range(10, 18))], (decoder.still.counts, join.counts)
    assert not join.segment and not join.pending
    result.update(packets=total, reconstructed_group=pairs[0], live=dict(decoder.live.counts),
                  still=dict(decoder.still.counts), evidence=dict(join.counts),
                  distinct_payloads=len(set(c for _, _, c in obs)),
                  event_sha256=sha256(json.dumps(obs).encode()).hexdigest(),
                  file_to_texture_seconds=round(elapsed, 3))
    return result


if __name__ == "__main__":
    print(json.dumps(replay(), sort_keys=True))
