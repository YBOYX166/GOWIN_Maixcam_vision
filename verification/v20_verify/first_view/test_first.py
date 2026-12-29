"""First-angle planning, physical bounds, live-only route and UI handoff."""
import json
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"aimed"))
from test_aimed import aimed, CAM, pose, report, rotate, sample, repeated, q
from test_arc import HD, VGA, fixture, np
from geometry_v11.v20 import first_view as start, tour
from geometry_v11.v20.first_view import live
from geometry_v11.studio import server


def frame(angle, index=1):
    item = report(index, pose(angle, x=15.))
    t, box = item["frame"], item["box"]
    return dict(origin="hardware", live=True, accuracy_verified=False, capture_class=42,
                frame=t, key=f'{t["id"]:08x}-{int(t["tick"]):016x}-{t["crc"]:08x}',
                rx_generation=1, cam=CAM, dt=.3, loc_ok=True, loc_error=0,
                luma=[120,125], dark=False, dim=False, age_ms=3.,
                confidence_layout="axes_r4_q6_v11", tracking=dict(volume=True),
                solid=dict(state="live", support=12, frame=t["id"], crc=t["crc"],
                           initial=106, box=dict(box,fresh=True)))


def post(meta, proof=True, origin="http://localhost", size="0"):
    hdr = Message()
    hdr["Origin"] = origin
    hdr["Content-Length"] = size
    if proof:
        hdr["X-Upright"] = "confirmed"
    stub = SimpleNamespace(head=lambda *,timeout:(meta, b"never returned"))
    service = SimpleNamespace(desk=object(), stream=stub, origin="http://localhost", trial=None)
    handler = SimpleNamespace(server=service, path="/first-view", headers=hdr, authorized=lambda:True,
                              reply=lambda status,mime:status, send=lambda m:m)
    return server.Web.do_POST(handler)


def signed(cue):
    return cue["angle_deg"]*(1 if cue["away"]=="right" else -1)


def records(a):
    item = frame(a)
    packet = post(item)
    if packet["phase"] != "position":
        raise AssertionError(packet)
    angle = a+signed(packet["setup"])
    visits = []
    state = None
    for n in range(2, 5):
        view = report(n, pose(angle, x=15., swapped=n==3))
        view["request"] = "view"+str(n)
        state, receipt = repeated.Series.add(state, "aimed" if not state else state.token,
                                            view, 1, float(n))
        visits.append(dict(m=view, receipt=receipt))
        if state is not None:
            angle += state.target.turn
    return dict(start=item, rotation=packet, turns=visits)


class FirstView(unittest.TestCase):
    def test_each_start_landing_replans(self):
        for a in (0., 40., -40.):
            p = pose(a, x=15.)
            obj = sample(p, CAM)
            response = start.suggest(p, CAM, obj)
            self.assertTrue(response["first_unrecorded"])
            self.assertFalse(response["accuracy_verified"])
            r = int(response["tolerance_deg"]/q.STEP)
            for k in int(signed(response)/q.STEP)+np.arange(-r, r+1):
                dest = rotate(p, CAM, k)
                found = sample(dest, CAM)
                aimed.check_view(dest, CAM, found)
                self.assertIsNotNone(aimed.plan(dest, CAM, [found]))

    def test_forward_table_matches_independent_single_turn_including_wrap(self):
        outer = 0
        for cam,z in ((HD,2100.),(VGA,930.)):
            pts = fixture(cam,11.,depth=z,roll=7.)["corners"]
            arc = tour.Arc(pts, cam, [sample(pts,cam)])
            src, yaw, end, good = start._sweep(arc)
            self.assertGreater(len(src),12)
            for i in np.unique(np.linspace(0,len(src)-1,13).astype(int)):
                k = int(src[i])-start.Z
                origin = rotate(rotate(pts,cam,k//2),cam,k-k//2)
                one = tour.Arc(origin,cam,[sample(origin,cam)])
                ids = tour.ZERO+np.arange(-start.L,start.L+1)
                baseline = one.direct & one.witness[ids] & (one.width[ids]>=q.MIN_SPAN+aimed.EPS)
                baseline &= one.separation[ids]>=aimed.mv.MIN_SEPARATION+aimed.EPS
                np.testing.assert_array_equal(good[i],baseline)
                np.testing.assert_allclose(yaw[end[i]],one.yaw[ids],atol=1.e-7)
                outer += int(np.count_nonzero(good[i] & (abs(end[i]-start.L-start.Z)>start.Z)))
        self.assertGreater(outer,0)

    def test_bad_view_does_not_become_a_start(self):
        for cam,p in ((VGA,fixture(VGA,31.,width=48.,depth=1600.)["corners"]),
                      (dict(CAM,d_cx=80.),pose(40.))):
            self.assertIsNone(start.suggest(p,cam,sample(p,cam)))
        outside = pose(20.,x=550.)
        with self.assertRaisesRegex(ValueError,"clipped_stereo"):
            start.suggest(outside,CAM,sample(outside,CAM))
        p = pose(10., length=151.)
        possible = start.suggest(p,CAM,sample(p,CAM))
        if possible:
            self.assertLess(abs(signed(possible))+possible["tolerance_deg"],25)
        with self.assertRaisesRegex(ValueError,"pose_mismatch"):
            start.suggest(p,CAM,sample(pose(35.),CAM))

    def test_endpoint_requires_live_and_same_exposure(self):
        self.assertEqual(post(frame(0.),proof=False),400)
        self.assertEqual(post(frame(0.),origin="null"),403)
        self.assertEqual(post(frame(0.),size="1"),403)
        for changes in (dict(live=False),dict(accuracy_verified=True),dict(age_ms=220),
                        dict(luma=[29,130]),dict(capture_class=30),dict(tracking={}),
                        dict(key="old"),dict(dt=1.8),dict(loc_ok=False)):
            self.assertEqual(post(dict(frame(0.),**changes)),dict(phase="unavailable"))
        for changes in (dict(crc=0),dict(frame=1),dict(state="lost"),dict(support=1),
                        dict(box=dict(frame(0.)["solid"]["box"],fresh=False))):
            m = frame(0.)
            m["solid"].update(changes)
            self.assertEqual(post(m),dict(phase="unavailable"))

    def test_operator_handoff(self):
        items = [records(a) for a in (0.,40.)]
        for r in items:
            self.assertFalse(set(r["rotation"]) & {"mm","next","summary","token","box"})
            self.assertEqual(r["rotation"]["total"],0)
            self.assertEqual(r["turns"][-1]["receipt"]["frames"],[327,487,647])
            self.assertTrue(r["turns"][-1]["receipt"]["summary"]["show_model"])
        subprocess.run(["node",str(HERE/"handoff.cjs")],
                       input=json.dumps(items,allow_nan=False).encode(),check=True)


if __name__=="__main__":
    unittest.main()
