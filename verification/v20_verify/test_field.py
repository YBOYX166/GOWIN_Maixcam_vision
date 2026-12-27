"""Synthetic data only. No camera, adapter, field directory or GUI."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"teammate_field_kit/v20"))
import record as f
from record import np


def fake(first):
    a=np.full((480,640),114,np.uint8)
    a[:,140:167]=137
    out=[]
    for i in range(8):
        p=a.copy()
        p[0,0]=100+i
        p[1,1]=first
        out.append(dict(source="osv8",frame_id=first+i,cam1=p,cam2=np.roll(p,-10,1),
                        rows=480,flip_hw=None,ae_locked=None,skew_ms=None))
    return out


class Field(unittest.TestCase):
    def test_full(self):
        cfg,_=f.field.manifest()
        fit=cfg["fit_sha256"]
        plan=f.setup("BoxD",1000,405,963,[291,160,200],[292,160,201],
                     "normal","textured_carton",fit)
        self.assertAlmostEqual(plan["range_mm"],np.hypot(963.,405.-100.25))
        with tempfile.TemporaryDirectory() as dest:
            path=Path(dest).resolve()
            root=path/("set_"+"d"*16)
            root.mkdir()
            f.plain(root/"plan.json",plan)
            for i,yaw in enumerate([None,15.,40.,65.]):
                frames=f.analyze(fake(30*i+1))
                f.save(root,plan,i,yaw,frames)
                with self.assertRaises(FileExistsError):
                    f.save(root,plan,i,yaw,frames)
            _,angles,content=f.audit(root,fit)
            self.assertEqual(angles,[15.,40.,65.])
            self.assertEqual(len(content),64)
            log=io.StringIO()
            with redirect_stdout(log):
                counts,n=f.totals(path,fit)
            self.assertEqual((counts[1000],n),(1,0))
            for item in ("BoxD","963","291.5",root.name,".png",fit):
                self.assertNotIn(item,log.getvalue())
            # Sabotage only a disposable synthetic fixture.
            (root/"03_pose"/"L_06.png").write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                f.audit(root,fit)

    def test_guards(self):
        for a in (0,12,40,53,-65,90):
            with self.assertRaises(ValueError):
                f.angle_ok(a,[15.,40.])
        for k in ("cam1","cam2","frame_id"):
            frames=fake(0)
            frames[5][k]=frames[0][k]
            with self.assertRaises(ValueError):
                f.analyze(frames)
        x=fake(2)
        x[4]["cam1"][100:150,300:350]=0
        with self.assertRaises(ValueError):
            f.analyze(x)
        for box in ([300,160,205],[291,160,203]):
            with self.assertRaises(ValueError):
                f.setup("BoxD",1000,405,963,[291,160,200],box,
                        "normal","textured_carton","test")


if __name__=="__main__":
    unittest.main()
