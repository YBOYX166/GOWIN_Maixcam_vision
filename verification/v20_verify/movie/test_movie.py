"""Analytical owner-side checks. Never runs HD rendering, PDS or Verilator."""
from copy import deepcopy
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

import movie_reader as mr
import movie_motion as motion
import movie_stage as stage
from movie_reader import np
from render import eyes
from target import reference
from radiance import exposures


class Sparse:
    def __init__(self,eye):
        self.eye, self.c=eye,eye.c

    def unit_z(self,uv):
        return self.eye.unit_z((uv+.5)*16.-.5)


class Plan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref=reference()
        cls.eyes=eyes(cls.ref,"fitted")
        cls.plan=motion.build(0,cls.eyes)

    def test_geometry_and_temporal_order(self):
        for n in range(4):
            p=motion.build(n,self.eyes)
            self.assertTrue(motion.check(p,self.ref))
            self.assertEqual(len(set(motion.commitments(p))),605)
            slots=p["frames"]
            self.assertEqual({(f["index"]//11,f["index"]%11) for f in slots},
                             {(i,j) for i in mr.IDS for j in range(mr.N)})
            self.assertEqual(len({(f["noise_key"],f["draw"]) for f in slots}),605)
            a=[f["object"] for f in slots if f["phase"] in ("turn","still")]
            self.assertEqual(len({tuple(obj["xyz"]) for obj in a}),1)
            self.assertEqual(len({obj["yaw_deg"] for obj in a}),
                             3+sum(f["phase"]=="turn" for f in slots))

    def test_forged_schedule(self):
        for category in ("height","frame","repeat","turn","stamp"):
            with self.subTest(category=category):
                p=deepcopy(self.plan)
                first=next(f for f in p["frames"] if f["stop"]==0)
                if category=="height":
                    p["common"]["elevation"]+=.25
                if category=="frame":
                    first["index"]+=1
                if category=="repeat":
                    f=next(f for f in p["frames"] if f["phase"]=="turn")
                    f["object"]=first["object"]
                if category=="turn":
                    first["object"]["corners"][4][0]+=1.
                if category=="stamp":
                    first["noise_key"]=p["frames"][0]["noise_key"]
                with self.assertRaises(RuntimeError):
                    motion.check(p,self.ref)
                self.assertNotEqual(motion.commitments(self.plan),motion.commitments(p))

    def test_full_window_not_just_a_bounding_box(self):
        body=next(f["object"] for f in self.plan["frames"] if f["stop"]==1)
        p=np.array(body["corners"])
        q=p.mean(0)+(p-p.mean(0))*.025
        with self.assertRaisesRegex(RuntimeError,"thin_projected_face"):
            motion._aperture(q,self.ref,self.eyes)
        with self.assertRaisesRegex(RuntimeError,"edge_not_empty"):
            motion._outside(body,self.eyes)

    def test_sparse_static_and_motion(self):
        # 1/256 area per exposure. The same ray and noise functions as material_set.
        sensors=tuple(Sparse(e) for e in self.eyes)
        rows=self.plan["frames"]
        starts={kind:next(i for i in mr.IDS
                          if all(f["phase"]==kind for f in rows[i*11:(i+1)*11]))
                for kind in ("still","turn")}
        static=list(motion.pictures(self.plan,self.ref,starts["still"],
                                    shape=(45,80),sensors=sensors))
        repeat=list(exposures(self.plan["common"],rows[11*starts["still"]],
                              sensors,shape=(45,80)))
        self.assertEqual(len(static),11)
        self.assertTrue(all(np.array_equal(a,b) for a,b in zip(static,repeat,strict=True)))
        # Two successive dynamic samples are separately ray-rendered. Compare
        # the second directly to the unmodified material generator.
        where=starts["turn"]
        g=motion.pictures(self.plan,self.ref,where,shape=(45,80),sensors=sensors)
        start,next_turn=next(g),next(g)
        sample=next(exposures(self.plan["common"],rows[11*where+1],sensors,shape=(45,80)))
        self.assertTrue(np.array_equal(next_turn,sample))
        ids={sha256(a[:,:,k].tobytes()).hexdigest()
             for a in static+[start,next_turn] for k in (0,1)}
        self.assertEqual(len(ids),26)


class Publication(unittest.TestCase):
    def test_partition(self):
        for n in (1,2,3):
            groups=[stage.split(n,j) for j in range(n)]
            self.assertEqual(sorted(i for g in groups for i in g),list(range(55)))
        self.assertEqual(stage.split(2,0,(0,1,2,3)),(0,2))
        self.assertRaises(RuntimeError,stage.split,3,3)
        self.assertRaises(RuntimeError,stage.split,1,0,(17,17))
        self.assertRaises(RuntimeError,stage.split,1,0,(-1,))

    def test_no_label_import_in_reader(self):
        with self.assertRaisesRegex(RuntimeError,"fresh_prediction"):
            mr._separate()
        for bad in ("../movie_escape","movie_","material_old","movie_A","movie_a\\b"):
            self.assertRaises(RuntimeError,mr.root,bad)

    def test_no_replace_or_busy_lock(self):
        with TemporaryDirectory(prefix=".unit_",dir=mr.HERE) as tmp:
            folder=Path(tmp)
            with stage.lock(folder,"job17"):
                with self.assertRaisesRegex(RuntimeError,"busy"):
                    with stage.lock(folder,"job17"):
                        self.fail("simultaneous slot acquisition")
            with stage.lock(folder,"job17"):
                a=stage.publish(folder,"seal.json", {"v":1})
                self.assertEqual(a,stage.publish(folder,"seal.json",{"v":1}))
                with self.assertRaisesRegex(RuntimeError,"refuse_receipt"):
                    stage.publish(folder,"seal.json",{"v":2})
                with self.assertRaisesRegex(RuntimeError,"fresh_destination"):
                    stage.move(folder/"seal.json",folder/"seal.json",folder)
            scratch=folder/".job17"
            scratch.mkdir()
            (scratch/"pairs.bin").write_bytes(b"incomplete")
            stage._recover(folder,scratch,17,{})
            self.assertFalse(scratch.exists())
            self.assertEqual(len(list(folder.glob(".interrupted_17_*"))),1)

    def test_ephemeral_initial_commit(self):
        # This never allocates a real suite or invokes the simulator.
        with TemporaryDirectory(prefix=".unit_",dir=mr.HERE) as tmp:
            target=Path(tmp)/"movie_unit"
            with (patch.object(mr,"root",return_value=target),patch.object(
                    mr.io.core,"command",side_effect=AssertionError("no simulator")),
                  patch.object(stage,"pictures",side_effect=AssertionError("no rendering")),
                  redirect_stdout(StringIO())):
                initial=stage.init("movie_unit")
                folder,_,ref,start,key=stage._load("movie_unit",initial)
                self.assertEqual(initial,key)
                self.assertEqual(len(stage._private(folder,ref,start)["frames"]),605)
                with self.assertRaisesRegex(RuntimeError,"new_movie_required"):
                    stage.init("movie_unit")
                with self.assertRaisesRegex(RuntimeError,"wrong_initial"):
                    stage._load("movie_unit","0"*64)
                with self.assertRaisesRegex(RuntimeError,"unfinished_scope"):
                    stage.finish("movie_unit",initial=initial,shard=0)
                forged=deepcopy(start)
                forged["commitments"][0]=forged["commitments"][1]
                with self.assertRaisesRegex(RuntimeError,"commitment_changed"):
                    stage._private(folder,ref,forged)


if __name__=="__main__":
    unittest.main(verbosity=2)
