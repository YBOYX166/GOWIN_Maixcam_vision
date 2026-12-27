"""Synthetic OSH4 transport with explicit OHG4 binding. No device or serial IO."""
from dataclasses import replace
from hashlib import sha256
from ipaddress import IPv4Address
import json
import struct
import unittest
from zlib import crc32

import scenes
from scenes import cv2, obs, wire, np
from test_calibration import Port, response
from geometry_v11.v20.calibration import binding as b, field, installation, review, warp

RECIPE = sha256(b"simulation-only-y8-mode-no-programming").hexdigest()
PEER = scenes.binding(1).peer
PIN = b.Pin(3,RECIPE)


def state(mode, *, profile=1, recipe=RECIPE, grid=None, swap=False):
    fields = (0,0,0) if grid is None else (crc32(grid),len(grid),30)
    flags = (1 if grid is not None else 0) | (4 if swap else 0)
    body = struct.pack(">4sBBBBIIIIIIII",b"OHG4",1,mode,profile,flags,
                       int(recipe[:8],16),1,0,*fields,int(IPv4Address(PEER[0])),PEER[1])
    return body+crc32(body).to_bytes(4,"big")


def synthetic_port(wire_profile, *, before=3, after=3):
    r = wire_profile
    return Port(state(before),response("status",r,session=0),
                response("raw",r,flags=30),response("status",r,flags=87,counts=(8,8),batches=10),
                state(after))


def y8_burst(i):
    """Encode 40,320 native image packets at the synthetic Y8 cadence."""
    p = scenes.binding(i)
    period = 1892*750*27.e6/59.2e6
    nominal = round(period/750.)
    dec = wire.Decoder(p)
    seq = 0xfffffffc
    out = []
    t = 1.
    for k,frame in enumerate(scenes.raw_arrays(i)):
        tick = round(i*10000000+k*period)
        body = frame.tobytes()
        digest = crc32(body)
        for n in range(wire.STILL):
            end = n+1==wire.STILL
            tail = (digest, wire.COUNT, wire.COUNT, round(period)-100) if end else (0,0,0,0)
            header = wire.HEAD.pack(b"OSH4", (seq+k)&wire.MASK32,n,wire.STILL,
                1280,720,0,p.cfg_epoch,tick,p.session_id,-46,nominal,nominal,10+end,6,56,1,*tail)
            packet = header+body[n*wire.PAYLOAD:(n+1)*wire.PAYLOAD]
            r = dec.push(packet+wire.CRC.pack(crc32(packet)),p.peer,t)
            t += 1.3e-5
            if r is not None:
                out.append(r)
    if len(out)!=8 or dec.counts!={"raw":8}:
        raise AssertionError("incomplete synthetic Y8 sequence")
    return tuple(out)


def capture(index):
    p = scenes.binding(index)
    port = synthetic_port(p)
    burst,proof = b.transaction(port,p,lambda:y8_burst(index),PIN)
    row = obs.consume_raw(burst,p)
    proof.check(row)
    return row,proof


class Bound(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv2.setNumThreads(1)
        cls.row,cls.proof = capture(2)

    def test_fast_cadences_overlap_without_hardware(self):
        self.assertEqual(self.row.sensor_mode,2)
        self.assertEqual(self.proof.pin.mode,3)
        with self.assertRaisesRegex(ValueError,"declared_mode_timing"):
            b.Pin(2,RECIPE).timing(self.row)
        for i,ticks in enumerate(b.PERIODS):
            t = tuple(round(j*ticks) for j in range(8))
            other = replace(self.row,ticks=t,line_l=(round(ticks/750.),)*8,
                            line_r=(round(ticks/750.),)*8)
            b.Pin(i,RECIPE).timing(other)
            if i!=3:
                with self.assertRaisesRegex(ValueError,"declared_mode_timing"):
                    PIN.timing(other)

    def test_wrong_firmware_before_or_after(self):
        p = scenes.binding(2)
        for first,last in [(2,3),(3,2)]:
            port = synthetic_port(p,before=first,after=last)
            with self.assertRaisesRegex(ValueError,"sensor_mode"):
                b.transaction(port,p,lambda:(None,)*8,PIN)
            self.assertEqual(port.written.count(field.codec().request(p.session_id)),int(first==3))
        with self.assertRaisesRegex(ValueError,"build_id"):
            b.Pin(3,"a"*64).check(state(3),False,PEER)
        with self.assertRaisesRegex(ValueError,"wrong_raw_swap"):
            PIN.check(state(3,swap=True),False,PEER)

    def test_immutable_format(self):
        package=b.encode(self.row,self.proof,scenes.CARD,"example",2,simulated=True)
        self.assertEqual(b.decode(package,scenes.CARD,"example",2,simulated=True),(self.row,self.proof))
        with self.assertRaisesRegex(ValueError,"invalid_binding_seal"):
            b.decode(package.replace(b'"Y8"',b'"RGB565"'),scenes.CARD,"example",2,simulated=True)
        with self.assertRaisesRegex(ValueError,"diagnostic_session"):
            b.encode(self.row,self.proof,scenes.CARD,"example",2,simulated=False)
        v1 = obs.encode(self.row,scenes.CARD,"example",2,simulated=True)
        with self.assertRaisesRegex(ValueError,"unbound_legacy_pose"):
            b.decode(v1,scenes.CARD,"example",2,simulated=True)


    def test_status_mismatch_and_bad_crc(self):
        data = state(3)
        with self.assertRaisesRegex(ValueError,"CRC"):
            PIN.check(data[:-1]+bytes([data[-1]^1]),False,PEER)
        with self.assertRaisesRegex(ValueError,"source_ip"):
            PIN.check(data,False,("192.0.2.2",52010))
        with self.assertRaisesRegex(ValueError,"profile"):
            PIN.check(state(3,profile=3),False,PEER)

    def test_no_cross_mode_installation(self):
        # In-memory component fixture just as in test_installation. No
        # credential, profile, disk image or production registration.
        grid = np.stack([16*warp.X,16*warp.Y]*2,axis=2).astype("<i2").tobytes()
        physical_gate = dict(schema=obs.VERSION,simulated=False,calib_id=0,registered=False,
             raw_epoch=1,swap=False,sensor_mode=3,peer=PEER,
             hardware=dict(GRID_CRC=crc32(grid)),
             warp=dict(grid_sha256=sha256(grid).hexdigest(),grid_crc32=crc32(grid)),
             raw_recipe_sha256=RECIPE,raw_status=state(3).hex(),input_schema=b.VERSION,input_format="Y8")
        def check(mode,entry):
            fake = review.Receipt(obs.json_bytes(dict(candidate=entry,validation=dict(heldout=4))),grid)
            reply = state(mode,profile=3,grid=grid)
            return installation.inspect_candidate(fake,reply,expected_build_id=int(RECIPE[:8],16),
                                    expected_epoch=1,review_sha256=fake.digest)
        self.assertFalse(check(3,physical_gate)["can_publish"])
        with self.assertRaisesRegex(ValueError,"status_sensor_mode"):
            check(2,physical_gate)
        with self.assertRaisesRegex(ValueError,"raw_format_mismatch"):
            check(3,dict(physical_gate,input_format="RGB565"))
        with self.assertRaisesRegex(ValueError,"missing_raw_mode_proof"):
            check(3,dict(physical_gate,input_schema=None))
        with self.assertRaisesRegex(ValueError,"physical_candidate"):
            check(3,dict(physical_gate,simulated=True))


if __name__=="__main__":
    unittest.main(verbosity=2)
