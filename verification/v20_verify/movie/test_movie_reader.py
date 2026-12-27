"""Independent reader checks. Synthetic miniature bytes only, no motion code.

The ledger tests deliberately patch the raster size and the log validator
inside a private test directory. Their receipts are not Verilator evidence.
The actual log syntax test uses the pinned optical trial's existing public log.
"""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zlib import crc32

import movie_reader as mr
from movie_reader import io, np, digest, stamp, read, text, wire, N

H,W=6,8
SUITE="movie_unit"


def put(p, data):
    io.core.write(p, text(data) if type(data) is dict else data)


class Reader(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.folder=Path(self.stack.enter_context(TemporaryDirectory(prefix=".mini_",dir=mr.HERE)))
        self.ref=SimpleNamespace(grid=b"TEST_ONLY")
        put(self.folder/"packets.bin",self.ref.grid)
        self.start=dict(suite=SUITE,instrument=dict(grid_sha=digest(self.folder/"packets.bin"),
                        packets=digest(self.folder/"packets.bin"),cam={"test":True}),
                        commitments=[stamp(i) for i in range(mr.COUNT)])
        put(self.folder/"start.json",self.start)
        self.stack.enter_context(patch.object(mr,"validate",side_effect=self.folder_for))
        self.stack.enter_context(patch.multiple(mr,H=H,W=W,MATERIALIZED=(H*W*N*2,H*W*N*7)))
        self.stack.enter_context(patch.multiple(io,H=H,W=W))
        self.stack.enter_context(patch.object(mr,"check_log",
            side_effect=lambda lines:self.assertEqual(lines,["UNIT_WITHOUT_RTL"])))

    def folder_for(self,suite):
        self.assertEqual(suite,SUITE)
        self.assertFalse((self.folder/"truth").exists())
        return self.folder,None,self.ref,self.start

    def make(self,i,*,copy=None):
        loc=mr.location(self.folder,i)
        loc.mkdir()
        put(loc/"packets.bin",self.ref.grid)
        put(loc/"sim.log",b"UNIT_WITHOUT_RTL\n")
        rng=np.random.default_rng(i if copy is None else copy)
        p=np.empty((N,H,W),wire.DTYPE)
        for k in p.dtype.names:
            p[k]=rng.integers(0,256,(N,H,W),dtype="u1")
        p["disp_q"]=rng.integers(0,6144,(N,H,W),dtype="u2")
        p["disp_q"][:,0,:3]=[0,6143,65535]
        raw=p.view("u1").reshape(N,H,W,7)[:,:,:,:2].copy()
        put(loc/"pairs.bin",raw.tobytes())
        put(loc/"stream.bin",p.tobytes())
        meta=dict(initial=digest(self.folder/"start.json"),index=i,
                  commitments=mr._marks(self.start,i),frames=list(range(i*N,(i+1)*N)),
                  binary=digest(loc/"pairs.bin"),eyes=[io.native_hashes(k) for k in raw])
        put(loc/"data.json",meta)
        put(loc/"seal.json",mr.attestation(self.folder,loc,i,self.start))
        return digest(loc/"seal.json")

    def seal(self,shard,keys):
        path,_=mr.scope(self.folder,shard)
        put(path,mr.envelope(self.folder,self.start,shard,keys))
        return digest(path)

    def test_22_complete_and_in_order(self):
        keys=[self.make(i) for i in (0,1)]
        seal=self.seal(0,keys)
        m=mr.info(SUITE,seal,shard=0)
        self.assertEqual(m["source"],seal)
        self.assertEqual(m["frame_count"],22)
        ledger=[]
        for i,image,cam,key in mr.frames(SUITE,seal,shard=0):
            self.assertFalse(image.flags.writeable)
            self.assertEqual(cam,m["cam"])
            self.assertEqual(key,keys[i//11])
            self.assertEqual(crc32(image),m["native_crc"][i])
            self.assertEqual(crc32(mr.codec.live(image)),m["live_crc"][i])
            self.assertEqual(int(image["disp_q"][0,2]),65535)
            ledger.append(i)
        self.assertEqual(ledger,list(range(22)))
        self.assertEqual(mr.audit(SUITE,seal,shard=0)["total"],22)
        self.assertRaises(RuntimeError,mr.info,SUITE,seal)
        self.assertRaises(RuntimeError,mr.audit,SUITE,"0"*64,shard=0)

    def test_last_shard_is_eleven(self):
        seal=self.seal(27,[self.make(54)])
        report=mr.audit(SUITE,seal,shard=27)
        self.assertEqual((report["first_index"],report["last_index"]),(594,604))
        self.assertEqual(report["total"],11)
        self.assertRaises(RuntimeError,mr.info,SUITE,seal,shard=28)

    def test_missing_permuted_and_repeat(self):
        a,b=self.make(0),self.make(1,copy=0)
        self.assertRaises(RuntimeError,self.seal,0,[a])
        self.assertRaises(RuntimeError,self.seal,0,[a,a])
        self.assertRaises(RuntimeError,self.seal,0,[b,a])
        self.assertRaisesRegex(RuntimeError,"repeat_eye",self.seal,0,[a,b])

    def test_wrong_commitment(self):
        a,b=self.make(0),self.make(1)
        seal=self.seal(0,[a,b])
        self.start["commitments"][20]=self.start["commitments"][3]
        self.assertRaisesRegex(RuntimeError,"unbound_input",mr.info,SUITE,seal,shard=0)

    def test_tamper_both_layers(self):
        seal=self.seal(0,[self.make(0),self.make(1)])
        file=mr.location(self.folder,1)/"stream.bin"
        payload=file.read_bytes()
        for n in (0,5,7*W*H*10+6):
            file.write_bytes(payload[:n]+bytes([payload[n]^1])+payload[n+1:])
            self.assertRaises(RuntimeError,mr.audit,SUITE,seal,shard=0)
            file.write_bytes(payload)
        file.write_bytes(payload[:-1])
        self.assertRaisesRegex(RuntimeError,"stream_size",mr.audit,SUITE,seal,shard=0)

    def test_public_reader_rechecks_all_605_indices(self):
        seal=self.seal(None,[self.make(i) for i in mr.IDS])
        summary=mr.audit(SUITE,seal)
        self.assertEqual((summary["slots"],summary["total"],summary["last_index"]),(55,605,604))
        self.assertFalse(summary["physical"])
        self.assertFalse(summary["rtl_continuous"])


class Log(unittest.TestCase):
    def test_separate_reader_and_real_log_syntax(self):
        mr._separate()
        lines=(io.where("optics")/"sim.log").read_text("ascii").strip().splitlines()
        mr.check_log(lines)
        wrong=lines.copy()
        wrong[1],wrong[2]=wrong[2],wrong[1]
        self.assertRaisesRegex(RuntimeError,"rtl_frame_order",mr.check_log,wrong)
        self.assertRaisesRegex(RuntimeError,"unfinished_rtl",mr.check_log,lines[:-1])
        wrong=lines.copy()
        wrong[-2]=wrong[-2].replace("row=1280","row=1728")
        self.assertRaisesRegex(RuntimeError,"rtl_frame_order",mr.check_log,wrong)


if __name__=="__main__":
    unittest.main(verbosity=2)
