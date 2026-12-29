"""Small lifetime and pairing tests. No DLL, packet stream or physical bind."""
from collections import deque
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase, main
from unittest.mock import patch
from weakref import ref

from mixed import PROFILE, ExpressDuplex, control, np, prepare_history, w
from geometry_v11.v20 import link
from geometry_v11.v20.compact import receiver
from geometry_v11.v20.live_repair.history import RollingHistory


LOCAL = replace(PROFILE, peer=ExpressDuplex.diagnostic)


def reserve(count):
    # Keep this structural test small; mixed.py separately uses real grids,
    # stripe repairs, all native pixel checks and byte-for-byte output tests.
    a = np.frombuffer(bytes(8), np.uint8)
    proxy = NS(tables=((a,a), (a,a)))
    with patch.object(receiver, "Maps", return_value=proxy):
        original = receiver.History.synthetic(LOCAL, b"", "")
    pool = deque([original])
    prepare_history(pool, count)
    return pool, original


def exposure(i):
    q,c,t,y = (np.broadcast_to(np.array(i%8,dtype=d), (w.HEIGHT,w.WIDTH))
               for d in ("<u2","u1","?","u1"))
    return w.Frame(LOCAL, (w.MASK32-3+i)&w.MASK32, (i+2)*650000, 0, 865,865, 101+i,
                   0,0,100,10+i*.024,10+i*.024,2,q,c,t,y,None)


def restore(maps, data, live, start, end, check):
    # Distinct result arrays, so a retained LIVE plane is detectable.
    return replace(exposure(data), first_s=start, complete_s=end, pixels=object()), 1.


class Lifetime(TestCase):
    def armed(self):
        pool, original = reserve(3)
        self.assertEqual(original.phase, "rejected")
        self.assertEqual(len({id(h.bound) for h in pool}), 3)
        self.assertEqual(len({id(h.maps) for h in pool}), 3)
        self.assertEqual(len({id(h.maps.tables[0][0]) for h in pool}), 1)
        h = pool[0]
        self.assertIsInstance(h, RollingHistory)
        self.addCleanup(h.close)
        self.assertTrue(h.begin(exposure(-1), control(0,False), 9.98), h.reason)
        h.first = exposure(0).seq
        return h

    def test_transfer_only_an_unused_loopback_slot(self):
        pool, stale = reserve(1)
        with self.assertRaises(ValueError):
            prepare_history(deque([stale]), 1)
        with self.assertRaises(ValueError):
            prepare_history(pool, 1)
        pool[0].close()

    def reconstruct(self, corrupt):
        h = self.armed()
        retired = []
        with patch.object(receiver,"repair", return_value=0), patch.object(receiver,"restore",restore):
            for i in range(8):
                frame = exposure(i)
                retired.append(ref(frame.q))
                self.assertTrue(h.observe(frame), h.reason)
                s = NS(stamp=(frame.seq,frame.tick,frame.dt,frame.line_l,frame.line_r),
                       tail=(32, frame.invalid, frame.excluded, frame.commit_ticks, frame.crc),
                       left=0, job=None, start=10.24, end=10.25, data=i, seen=None)
                h.pending[i] = s
                h._schedule(i)
                self.assertIsNone(h.bound[i])
                self.assertEqual(s.job.result(timeout=2.)[0].seq, frame.seq)
            del frame
        self.assertTrue(h.observe(exposure(8)), h.reason)
        h.pool.submit(lambda: None).result(timeout=2.)
        self.assertTrue(all(item() is None for item in retired))
        self.assertEqual(len(h._proofs.records), 8)
        self.assertIsNone(h.poll(10.26))
        with patch.object(link.fast,"compact_crc",lambda f:f.crc+int(corrupt and f.crc==106)):
            self.assertTrue(h.seal(control(1,True),10.27), h.reason)
            self.assertIsNone(h._proofs)
            h.final.exception(timeout=2.)
            outcome = h.poll(10.28)
        self.assertIsNone(h.poll(10.29))
        return h, outcome

    def test_live_planes_gone_before_seal_and_exactly_one_release(self):
        h, result = self.reconstruct(False)
        self.assertEqual([f.seq for f in result], [exposure(i).seq for i in range(8)])
        self.assertEqual(dict(h.join.counts), dict(live=8,matched=8,complete=1))

    def test_bad_crc_withdraws_entire_batch(self):
        h, result = self.reconstruct(True)
        self.assertIsNone(result)
        self.assertEqual((h.phase,h.reason),("rejected","join"))

    def test_live_gap_discards_proofs(self):
        h = self.armed()
        self.assertTrue(h.observe(exposure(0)))
        self.assertFalse(h.observe(exposure(2)))
        self.assertIsNone(h._proofs)
        self.assertFalse(h.bound)
        self.assertEqual(h.reason, "live_gap")


def memory_trial(mode):
    """Compare one OHX1 reservation in isolation. Times below are simulated.

    Real codec and native CRC, no sockets or LIVE decoder. Count retained
    LIVE arrays separately from the process working-set high-water mark.
    """
    from hashlib import sha256
    from zlib import crc32
    import psutil
    from mixed import Images, warp, PERIOD, FIRST, REPLAY, codec, require

    def peak():
        info = psutil.Process().memory_info()
        n = getattr(info, "peak_wset", info.rss)/2**20
        free = psutil.virtual_memory().available/2**20
        require(n < 300 and free > 1024, "memory_pressure, peak %.1f free %.1f MiB" % (n, free))
        return round(n, 2)

    def sample(seq):
        check, invalid, excluded, age = images.prepare(seq)
        planes = w.unpack(images.packed, False)
        t = 1.+seq*PERIOD/27e6
        return w.Frame(LOCAL, seq, round(seq*PERIOD), 0, 865, 865, check, invalid,
                       excluded, age, t-.01, t, 1, *planes)

    require(mode in ("prior","rolling"), "unknown_test")
    peak()
    klass = RollingHistory if mode == "rolling" else receiver.History
    grid = np.repeat(np.stack([warp.X*16, warp.Y*16], axis=-1)[:, :, None],
                     2, axis=2).astype("<i2").tobytes()
    images = Images(crc32(grid))
    h = klass.synthetic(LOCAL, grid, sha256(grid).hexdigest())
    del grid
    refs, retired = [], []
    with h:
        first = sample(FIRST-1)
        require(h.begin(first, control(0,False), first.complete_s), h.reason)
        del first
        for seq in range(FIRST, REPLAY):
            live = sample(seq)
            require(h.observe(live), h.reason)
            refs.append(tuple(ref(a) for a in (live.q,live.conf,live.trusted,live.preview)))
            del live
        # Advance to the next exposure so latest no longer owns exposure 8.
        require(h.observe(sample(REPLAY)), h.reason)
        now = h.latest.complete_s
        peak()
        for seq in range(FIRST,REPLAY):
            slot = seq-FIRST
            for i,p in enumerate(images.packets(seq)):
                if i == 3:  # lose a DATA word in each slot
                    continue
                require(h.push(p, LOCAL.peer, now+.01*slot), h.reason)
            h.pending[slot].job.result(timeout=4.)
            h.pool.submit(bool, True).result(timeout=2.)
            retired.append(sum(1 for group in refs if all(a() is None for a in group)))
            require(h.poll(now+.01*slot) is None, "early_publication")
            peak()
        require(retired == (list(range(1,9)) if mode=="rolling" else [0]*8), "retention")
        require(h.seal(control(1,True),now+.08),h.reason)
        h.final.result(timeout=4.)
        output = h.poll(now+.09)
        require(len(output)==8 and h.stats["recovered"] == 8, "bad_recovery")
        digest = sha256()
        for i,f in enumerate(output, FIRST):
            images.check_pixels(f, i)
            digest.update(f.pixels)
        require(h.poll(now+.095) is None, "duplicate_publication")
        return dict(mode=mode,peak_mib=peak(),live_released=retired,
                    lost=8,recovered=h.stats["recovered"],matched=h.join.counts["matched"],
                    pixels=digest.hexdigest(),synthetic=True,network=False)


if __name__ == "__main__":
    import sys
    if len(sys.argv)==3 and sys.argv[1]=="--memory":
        import json
        print(json.dumps(memory_trial(sys.argv[2])))
    else:
        main()
