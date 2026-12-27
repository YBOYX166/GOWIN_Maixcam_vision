"""Small analytical, optical and provenance checks. Never starts Verilator."""
from copy import deepcopy
from unittest.mock import patch
import unittest

import shift_reader as public
from shift_reader import np, io
from shift_motion import build, check, commitments
from shift_grade import geometry, compare, checked
from target import reference
from render import eyes
from radiance import exposures


class Sparse:
    def __init__(self, eye):
        self.eye, self.c = eye, eye.c

    def unit_z(self, uv):
        return self.eye.unit_z((uv+.5)*8.-.5)


class Shift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = reference()
        cls.optics = eyes(cls.ref, "fitted")
        cls.cam = io.optics(cls.ref)
        # Only ephemeral unit-test scenes use predictable inputs.
        cls.plan = build(0, cls.optics)

    def test_geometry_and_floor(self):
        for n in range(10):
            plan = build(n, self.optics)
            self.assertTrue(check(plan, self.ref))
            self.assertEqual(len(set(commitments(plan))), 4)
            objects = [s["object"] for s in plan["slots"][:3]]
            views = [io.hd_probe.geometry(b, self.cam) for b in objects]
            fitted = dict(accepted=True, diagnostic_only=True, accuracy_verified=False, seeds=[{}]*3,
                          views=views, detail=dict(print_check=[{}]*4))
            models = checked(fitted, self.cam)
            self.assertTrue(all(compare(a,b)["five"] for a,b in zip(objects, models, strict=True)))
            # Even the best minimax constant radius fails at least one view.
            ranges = [obj["rig_range_mm"] for obj in objects]
            harmonic = 2./(1./max(ranges)+1./min(ranges))
            locked = dict(models[0], rig_range_mm=harmonic)
            self.assertFalse(all(compare(a,locked)["range_ok"] for a in objects))
            self.assertFalse(all(compare(a,b)["five"] for a,b in zip(objects,models[::-1],strict=True)))
            self.assertFalse(compare(objects[0],None)["five"])

    def test_sparse_native_origins(self):
        cameras = [Sparse(o) for o in self.optics]
        signatures = set()
        captures = []
        for item in self.plan["slots"]:
            frames = list(exposures(self.plan["common"], item, cameras, shape=(90,160)))
            self.assertEqual(len(frames), 11)
            for f in frames:
                signatures.update(f[:,:,eye].tobytes() for eye in range(2))
            captures.append(np.mean(frames,axis=0))
        self.assertEqual(len(signatures), 88)
        self.assertTrue(all(np.count_nonzero(abs(a-captures[3])>18.) > 100
                            for a in captures[:3]))

    def test_forged_values_and_volume(self):
        obj = self.plan["slots"][0]["object"]
        m = io.hd_probe.geometry(obj,self.cam)
        for key in ("rig_range_mm", "volume_cm3"):
            with self.assertRaisesRegex(RuntimeError,"geometry_claim_mismatch"):
                geometry(dict(m, **{key:m[key]+1.}),self.cam)
        moved = np.asarray(m["xyz"])+(np.asarray(m["corners"])-m["xyz"])*1.01
        larger = io.hd_probe.geometry(dict(corners=moved),self.cam)
        verdict = compare(obj,larger)
        self.assertTrue(verdict["three"] and verdict["range_ok"])
        self.assertFalse(verdict["five"])
        with self.assertRaisesRegex(RuntimeError,"not_one_body"):
            checked(dict(accepted=True, diagnostic_only=True, accuracy_verified=False,
                         seeds=[{}]*3, views=[m,m,larger], detail=dict(print_check=[{}]*4)),self.cam)

    def test_reject_changed_mount_and_slot(self):
        bad = deepcopy(self.plan)
        bad["common"]["elevation"] += 1
        with self.assertRaisesRegex(RuntimeError,"invalid_floor_or_pose"):
            check(bad, self.ref)
        wrong = deepcopy(self.plan)
        wrong["slots"][0],wrong["slots"][1] = wrong["slots"][1],wrong["slots"][0]
        with self.assertRaisesRegex(RuntimeError,"missing_view_or_control"):
            check(wrong,self.ref)
        keys = commitments(self.plan)
        with self.assertRaisesRegex(RuntimeError,"pose_does_not_match_input"):
            public.check_commitment(1,dict(commitments=keys),dict(index=1,pose_commitment=keys[0]))

    def test_isolated_namespace(self):
        for bad in ("material_old", "shift_", "../shift_new", "shift_/escape","shift_../"):
            with self.assertRaises(RuntimeError):
                public.root(bad)
        self.assertEqual(public.public_name("shift_test"),"material_shift_test")
        self.assertNotEqual(public.root("shift_test"), public.dest("prediction_test"))

    def test_json_roundtrip(self):
        import json
        recovered=json.loads(public.text(self.plan))
        self.assertEqual(recovered,self.plan)
        self.assertEqual(commitments(recovered),commitments(self.plan))
        other=deepcopy(recovered)
        other["slots"][1]["noise_key"]+=1
        before,after=commitments(recovered),commitments(other)
        self.assertEqual([k for k in range(4) if before[k]!=after[k]],[1])
        other=deepcopy(recovered)
        other["common"]["art"]+=1
        self.assertTrue(set(before).isdisjoint(commitments(other)))

    def test_protocol_rejects_repeated_order(self):
        fake = dict(cam=self.cam)
        tags = ["tag"+str(k) for k in range(4)]
        with patch.object(public,"receipt",return_value=(fake,dict(slots=tags))), \
             patch.object(public.material_reader,"load",return_value=[(2,(),self.cam,tags[2])]):
            with self.assertRaisesRegex(RuntimeError,"unexpected_source"):
                list(public.load("shift_test","wrong"))

    def test_negative_control_only_after_fit(self):
        from shift_predict import execute
        trial=dict(accepted=False,reason="deliberate_refusal",accuracy_verified=False,
                   diagnostic_only=True,seeds=[dict(model=None) for _ in range(3)])
        chronology=[]
        def source():
            for index in range(4):
                chronology.append(index)
                if index==3:
                    trial["reason"]="late mutation"
                yield index,tuple(),self.cam,str(index)
        def fit(shots,cam):
            self.assertEqual(len(shots),3)
            chronology.append("fit")
            return trial
        with patch("shift_predict.turnset.bind"), \
             patch("shift_predict.perimeter.propose",return_value={"acquire":{"model":None}}):
            out=execute(source(), fit,{})
        self.assertEqual(chronology,[0,1,2,"fit",3])
        self.assertEqual(out["poses"][0]["reason"],"deliberate_refusal")


if __name__=="__main__":
    unittest.main()
