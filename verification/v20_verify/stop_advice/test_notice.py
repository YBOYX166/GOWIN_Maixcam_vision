"""Native plane conflicts are advisory and may never change series decisions."""
from copy import deepcopy
from email.message import Message
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import subprocess
import unittest
from zlib import crc32

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"first_view"))
from test_first import CAM, np, pose, report, repeated, server
from geometry_v11.v20 import hd_probe, wire, stop_advice
from geometry_v11.v20.stop_advice import notice


def observation(bias=2.,trust=2):
    pts = pose(27.,x=15.)
    a = np.deg2rad(24.)
    c,s = np.cos(a),np.sin(a)
    r = np.array([[1.,0.,0.],[0.,c,-s],[0.,s,c]])
    center = pts.mean(axis=0)
    item = report(1,(pts-center)@r.T+center)
    item["request"] = "only_this"
    cam = dict(CAM,width=640,height=480)
    pixels = np.zeros((480,640),wire.DTYPE)
    probe = hd_probe.prepare_q6(cam,item["box"])
    for face in probe.faces:
        x,y = face.x,face.y
        d = face.expected+(bias if face.axis==0 else 0.)
        pixels["disp_q"][y,x] = np.rint(64*d).astype(np.uint16)
        pixels["conf"][y,x] = trust if face.axis==0 else 2
    raw = pixels.tobytes()
    item["frame"]["crc"] = crc32(raw)
    _,rec = repeated.Series.add(None,"aimed",item,1,1.)
    return item,raw,rec


def send(item,raw,rec):
    header = Message()
    header["Origin"] = "http://localhost"
    header["Content-Length"] = "0"
    header["X-Upright"] = "confirmed"
    header["X-Observation"] = item["request"]
    header["X-Series"] = "aimed"
    desk = SimpleNamespace(read=lambda request:(item,raw),keep=lambda request,token:rec)
    service = SimpleNamespace(origin="http://localhost",desk=desk,trial=None)
    return server.Web.do_POST(SimpleNamespace(path="/repeat",headers=header,server=service,
                                  authorized=lambda:True,send=lambda r:r,reply=lambda n,m:n))


class Stop(unittest.TestCase):
    def test_real_route_keeps_receipt(self):
        item,raw,rec = observation()
        saved = deepcopy(rec)
        r = send(item,raw,rec)
        self.assertEqual(rec,saved)
        self.assertIsNot(rec,r)
        cue = r.pop("surface_notice")
        self.assertEqual(rec,r)
        self.assertEqual(cue,dict(index=1,frame=167,crc=crc32(raw),exposures=1,
            kind="roof_conflict",diagnostic_only=True,metric_authorized=False,accuracy_verified=False))
        self.assertNotIn("surface_notice",send(*observation(0.)))
        self.assertEqual(send(*observation(trust=18))["surface_notice"]["kind"],"roof_weak")
        subprocess.run(["node",str(HERE/"notice.cjs")],check=True,
                       input=json.dumps(dict(rec,surface_notice=cue),allow_nan=False).encode())

    def test_unavailable_rejected_expired_or_corrupt_is_passthrough(self):
        item,raw,rec = observation()
        def check(obs=item,blob=raw,receipt=rec):
            desk = SimpleNamespace(read=lambda k:(obs,blob))
            self.assertIs(notice.attach(receipt,desk,item["request"]),receipt)
        for wire_data in (None,raw[1:],bytearray(raw),bytes(len(raw))):
            check(blob=wire_data)
        for change in (dict(phase="rejected"),dict(feedback=False),dict(frames=[168]),dict(total=2),
                       dict(accuracy_verified=True),dict(repeat_only=False),dict(guided=False)):
            check(receipt=dict(rec,**change))
        for change in (dict(request="other"),dict(frames=item["frames"][:-1]),dict(live=True),
                       dict(capture_class=30),dict(evidence=dict(item["evidence"],solver="old")),
                       dict(cam=dict(CAM,width=1280,height=720)),dict(origin="archive")):
            check(dict(item,**change))
        self.assertIs(notice.attach(rec,SimpleNamespace(read=lambda k:({},None)),"only_this"),rec)

    def test_window_never_reuses_same_buffer(self):
        item,raw,_ = observation()
        view = np.frombuffer(raw,wire.DTYPE).reshape(480,640)
        state = (view["disp_q"],view["conf"])
        cfg = dict(CAM,width=640,height=480)
        with self.assertRaisesRegex(ValueError,"reused_advice_frame"):
            stop_advice.inspect(item["box"],cfg,[state]*4)
        with self.assertRaisesRegex(ValueError,"advice_length"):
            stop_advice.inspect(item["box"],cfg,[state]*2)
        self.assertFalse(stop_advice.inspect(None,cfg,[state])["metric_authorized"])


if __name__=="__main__":
    unittest.main()
