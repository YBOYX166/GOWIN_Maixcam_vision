"""The only new accepted C1 word is the signed DIM42 exposure/gain pair."""
import binascii
import struct
import unittest
from unittest.mock import patch

import dim_receiver as dim
from geometry_v10 import camera_status as cam, region_status as reg
import panel_watch
import qualification_dim42 as qualification


def frame(data):
    assert len(data)==22
    return data+struct.pack("<H", binascii.crc_hqx(data,0xffff))


def commit(g=372, e=15680, lock=3, l=4992, r=4800, sl=0, sr=0, fg=0, fid=7, decision=0x95):
    body=struct.pack("<HIIHHBB",0x4da5,fid,e+(g<<20)+(lock<<30),l,r,sl,sr)
    return frame(body+fg.to_bytes(3,"little")+bytes([11,decision,0xc1]))


def active():
    return dict(run="dim42_20261226_100000_123456_s1",transport="OSR2",capture_class=42,
                epoch=99,dim_camera=dim.identity())


class TestDim(unittest.TestCase):
    def test_only_one_extension(self):
        observed=[]
        for code in range(1024):
            for e in (0,15,16,15679,15680,15681,0xfffff):
                blob=commit(g=code,e=e)
                normal=16<=code<=248 and 16<=e<=15680
                allowed=normal or (e,code)==(15680,372)
                self.assertEqual(dim.permitted(e,code,True),allowed)
                self.assertEqual(dim.permitted(e,code,False),normal)
                if normal:
                    self.assertEqual(dim.decode(blob),cam.decode(blob))
                elif allowed:
                    with self.assertRaises(ValueError):
                        cam.decode(blob)
                    u=dim.decode(blob)
                    observed.append((u["exposure_q4"],u["gain_code"]))
                    self.assertEqual((u["pair"],u["verified"],u["vts_lock"],u["changes"],u["decision"]),
                                     (7,True,True,11,0x95))
                    self.assertEqual((u["y_l"],u["y_r"]),(26,25))
                else:
                    with self.assertRaises(ValueError):
                        dim.decode(blob)
        self.assertEqual(observed,[(15680,372)])

    def test_malformed_and_fault(self):
        for args in (dict(lock=0),dict(lock=1),dict(lock=2),dict(l=48961),dict(r=48961),
                     dict(sl=193),dict(sr=193),dict(fg=307201)):
            with self.assertRaises(ValueError):
                dim.decode(commit(**args))
        good=commit()
        for bit in range(192):
            bad=bytearray(good)
            bad[bit//8]^=1<<(bit%8)
            with self.assertRaises(ValueError):
                dim.decode(bytes(bad))
        for packet in (good[:-1],good+b"x",frame(good[:21]+b"\xc2"),
                       frame(b"\xa5\x4e"+good[2:22])):
            with self.assertRaises(ValueError):
                dim.decode(packet)
        self.assertEqual(dim.decode(commit(fg=0xf00001))["loc_errors"],15)
        a=panel_watch.Watch(active())
        a.bus.push(commit(fg=0x200003))
        self.assertEqual(a.bus.cnt["loc_error"],1)

    def test_unchanged_framing(self):
        p=commit(g=248)
        wait=frame(commit()[:10]+bytes(11)+b"\xc0")
        self.assertEqual(dim.decode(wait)["kind"], "waiting")
        stream=(b"\x99"+struct.pack("<HBBIihHI",0x39a5,0xa8,0,7,-6,0,0,0)+wait
                +frame(b"\xa5\x3b"+bytes(20))+p+frame(struct.pack("<HIQIHBB",0x4ea5,7,0,0,99,96,0xd1))
                +p[:22]+b"\x5a\x5a"+commit(g=250)+p)
        for i in range(len(stream)+1):
            a,b=reg.Parser(),dim.Parser()
            for buf in (stream[:i],stream[i:]):
                self.assertEqual(a.push(buf),b.push(buf))
                self.assertEqual(a.counters,b.counters)
                self.assertEqual(a.buf,b.buf)
            self.assertEqual(b.counters["malformed"],1)
            self.assertEqual(b.counters["crc_error"],1)
            self.assertEqual(b.counters["commit"],2)
            for key in ("regions","status","echo","waiting"):
                self.assertEqual(b.counters[key],1)

    def test_mixed_stream(self):
        gains=(186,248,372,372,248)
        ids=(0xfffffffd,0xfffffffe,0xffffffff,0,1)
        stream=b"".join(commit(g=g,fid=i) for i,g in zip(ids,gains))
        for i in range(len(stream)+1):
            decoder=dim.parser_for(active())
            rows=decoder.push(stream[:i])+decoder.push(stream[i:])
            self.assertEqual([v["gain_code"] for v in rows],list(gains))
            self.assertEqual([v["pair"] for v in rows],list(ids))
        old=dim.parser_for(dict(run="osr2_guard42_20261226_123456_000000_s1"))
        self.assertEqual([r["gain_code"] for r in old.push(stream)],[186,248,248])
        self.assertEqual(old.counters["malformed"],2)
        a,b=panel_watch.Watch(active()),panel_watch.Watch()
        a.bus.push(stream)
        b.bus.push(stream)
        self.assertEqual(b.bus.cnt["bad_payload"],2)
        self.assertEqual(a.bus.c1,list(ids))
        self.assertEqual(panel_watch.settings(a.optics,ids,binding=active())["gain_min_max"],[186,372])
        with self.assertRaises(ValueError):
            panel_watch.settings(a.optics,ids)

    def test_no_implicit_upgrade(self):
        for key,bad in (("transport","OSR3"),("epoch",98),("capture_class",30),
                        ("run",active()["run"][:-1]+"2"),("run","osr2_guard42_x"),
                        ("host_bridge","bogus"),("dim_camera",{}),("run","../"+active()["run"])):
            with self.assertRaises(ValueError):
                dim.parser_for(dict(active(),**{key:bad}))
        mismatch=active()
        mismatch["dim_camera"]["parser"]="1"*64
        with self.assertRaises(ValueError):
            panel_watch.Watch(mismatch)
        for bad in ("guard42_x","../"+active()["run"],active()["run"][:-1]+"2"):
            with self.assertRaises(ValueError):
                qualification.signature(bad)

    def test_portable_gate_path(self):
        import board19_dim42_gate as gate
        run=active()["run"]
        ok=dict(run=run, firmware="OSR2_DIM42", protocol="OSR2", version=4, adapter_checked=True,
                internal_pass=True, external_pass=None, offline_only=False, programmed=False,
                verified_on_board=False, reused_exposures=84, new_full_exposures=0,
                screen_verified=False, measurement_verified=False, low_light_measured=False,
                bit=gate.base.BIT.as_posix())
        with patch.object(gate,"qualify",return_value=ok):
            got=qualification.signature(run)
            self.assertEqual(got["bit"],str(gate.design.run_path(run)/gate.base.BIT))
        for bad in (dict(bit="../"+ok["bit"]),dict(bit=got["bit"]),dict(protocol="OSR3"),
                    dict(adapter_checked=False),dict(internal_pass=False),dict(external_pass=True),
                    dict(offline_only=True),dict(reused_exposures=0),dict(new_full_exposures=84),
                    dict(screen_verified=True),dict(measurement_verified=True),dict(low_light_measured=True)):
            with patch.object(gate,"qualify",return_value=dict(ok,**bad)):
                with self.assertRaises(ValueError):
                    qualification.signature(run)


if __name__ == "__main__":
    unittest.main()
