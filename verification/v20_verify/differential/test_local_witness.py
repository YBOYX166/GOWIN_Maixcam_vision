"""The local process may only return a veto or a diagnostic. No real images."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import json
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))
from geometry_v11.v20 import constrained, continuity
from geometry_v11.v20.differential import local_witness as lw


class OneCheck(unittest.TestCase):
    def setUp(self):
        self.cam = dict(width=1280,height=720,fx=1100.,fy=1100.,baseline_mm=30.4,
                        cx=640.,cy=360.,d_cx=0.)
        images = [np.full((720,1280),i,'u1') for i in range(6)]
        self.visits = [NS(ordinary=True, check=images[i:i+2],
                          initial=dict(corners=np.zeros((8,3)),extra="must_not_transfer"))
                       for i in range(0,6,2)]

    def test_minimal_packet_and_layout(self):
        self.visits[0].check[0] = self.visits[0].check[0][:,::-1]
        blob = lw.packet(self.visits,self.cam)
        self.assertNotIn(b"must_not_transfer",blob)
        seeds,cam,eyes = lw.unpack(blob)
        self.assertEqual(cam,self.cam)
        self.assertEqual(len(seeds),3)
        self.assertFalse(eyes.flags.writeable)
        for i,img in enumerate(eyes.reshape(6,720,1280)):
            np.testing.assert_array_equal(self.visits[i//2].check[i%2],img)
        for corrupt in (blob[:-1],blob+b"0"):
            with self.assertRaisesRegex(ValueError,"identity_length"):
                lw.unpack(corrupt)

    def test_overlap_rejected_before_serialization(self):
        for copy in (False,True):
            first = self.visits[0].check[0]
            self.visits[2].check[1] = first.copy() if copy else first
            with self.assertRaisesRegex(ValueError,"aliased_checks"):
                lw.packet(self.visits,self.cam)

    def test_memory_timeout_and_missing_pose(self):
        with patch.object(lw.subprocess,"run") as proc:
            with patch.object(lw,"peak",return_value=260*lw.MIB):
                with self.assertRaisesRegex(ValueError,"identity_memory"):
                    lw.check(self.visits,self.cam,{})
            self.visits[-1].ordinary = False
            out = {}
            reply = lw.check(self.visits,self.cam,out)
            self.assertFalse(out["launched"])
            self.assertTrue(reply["additional_veto"])
            proc.assert_not_called()
            self.visits[-1].ordinary = True
            proc.side_effect = subprocess.TimeoutExpired("identity",3)
            with patch.object(lw,"room"),self.assertRaisesRegex(ValueError,"identity_process_failed"):
                lw.check(self.visits,self.cam,{})
            self.assertEqual(proc.call_count,1)

    def test_wrong_job_or_authority(self):
        no = continuity._status("unresolved","weak_edge_support")
        for token,body,size in (("stale",no,100),("here",no,60*lw.MIB),
                ("here",dict(no,identity_verified=True),100),
                ("here",dict(no,accuracy_verified=True),100),
                ("here",dict(no,additional_veto=False),100)):
            with self.assertRaises(ValueError):
                lw.reply(json.dumps([token,body,size]).encode(),"here")

    def test_real_child_preserves_failure(self):
        usage = {}
        got = lw.check(self.visits,self.cam,usage)
        self.assertEqual(got,constrained._identity(self.visits,self.cam))
        self.assertEqual(got["status"],"unresolved")
        self.assertTrue(usage["launched"] and usage["peak_bytes"] < 60*lw.MIB)


if __name__=="__main__":
    unittest.main()
