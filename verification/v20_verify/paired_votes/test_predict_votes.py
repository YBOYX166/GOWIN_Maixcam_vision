"""CPU-only analytic checks for sparse prediction, storage and scoring."""
import base64
import unittest
import zlib
from unittest.mock import patch
if __package__:
    from . import predict_votes as job, ray_votes
else:
    import predict_votes as job
    import ray_votes

np = job.np


class FrozenVotes(unittest.TestCase):
    def setUp(self):
        self.q = np.full((48, 53), 620, "u2")
        self.q[18, 16] = 320
        self.q[33, 34] = 152
        self.q.flags.writeable = False
        self.x = np.array([16, 31, 34], np.int32)
        self.y = np.array([18, 22, 33], np.int32)
        self.valid = np.ones(self.q.shape, dtype=bool)
        self.valid.flags.writeable = False

    def test_exact_round_trip_and_identity(self):
        x, y = self.x, self.y
        q = self.q
        codes, times = job.candidates(q, self.valid, x, y, .75)
        self.assertEqual(tuple(codes), job.METHODS)
        self.assertEqual(len(times), 2)
        restored = job.unpack(job.pack(codes), q[y,x], x, .75)
        self.assertEqual(job.stamp(x,y,codes), job.stamp(x,y,restored))
        self.assertNotEqual(job.stamp(x,y,codes), job.stamp(x+1,y,restored))
        for key in codes:
            np.testing.assert_equal(codes[key], restored[key])
            self.assertFalse(restored[key].flags.writeable)
        self.assertEqual(q[18,16], 320)
        self.assertEqual(codes["near"][0], 620)

    def test_intersection_means_real_agreement(self):
        with patch.object(job.native_mode, "restore", return_value=np.array([602,250,920],"u2")):
            choices, _ = job.candidates(self.q, self.valid, self.x, self.y, .75)
        # Near & wide detect the first and third spikes. Mode agrees only
        # at the first. A disagreement never creates an averaged code.
        np.testing.assert_equal(choices["agreement"], [602,620,152])

    def test_right_hand_support_and_coverage(self):
        with patch.object(job.native_mode, "restore", return_value=np.array([6040,0,1],"u2")):
            choices, _ = job.candidates(self.q, self.valid, self.x, self.y, .75)
        np.testing.assert_equal(choices["mode"], choices["native"])
        with self.assertRaisesRegex(RuntimeError, "unreliable_query"):
            job.candidates(self.q, ~self.valid, self.x, self.y, .75)
        choices["wide"][0] = 7000
        with self.assertRaisesRegex(RuntimeError, "changed_coverage"):
            job.unpack(job.pack(choices), choices["native"], self.x, .75)

    def test_short_trailing_and_inflated_payloads_fail(self):
        n = (len(job.METHODS)-1)*2*len(self.x)
        for raw in (zlib.compress(bytes(n-1)), zlib.compress(bytes(n))+b"trailer",
                    zlib.compress(bytes(n*5000))):
            with self.assertRaisesRegex(RuntimeError, "corrupt_patch"):
                job.unpack(base64.b64encode(raw), self.q[self.y,self.x], self.x, .75)

    def test_conflict_and_gross_are_separate(self):
        target = np.full(4, 10.)
        native = np.array([640, 640+48, 640-49, 640+193], "u2")
        trial = np.array([640+192, 640, 640-51, 641], "u2")
        s = ray_votes.differences(target, native, trial)
        self.assertEqual([s[k] for k in ("conflict", "conflict_fixed", "conflict_added")], [2,1,1])
        self.assertEqual([s[k] for k in ("gross", "gross_fixed", "gross_added")], [0,1,0])


if __name__ == "__main__":
    unittest.main()
