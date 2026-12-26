"""No camera. Link the hardware witness, browser marker and 3-D strokes."""
from pathlib import Path
import shutil
import subprocess
import unittest

from test_facet_chain import receipt, observation, Profile
from verify_chain import score
from spatial_audit import LAUNCH


def scene():
    item, trace = receipt("depth-xyz")
    v = item["trace"]
    v.update(entry=LAUNCH, pipeline=True, lead=True, headerReads=9, spatial=[])
    trace["xyz_identity"] = []
    for j,i in enumerate(v["ids"]):
        gen, rx = j//350, j//400
        trace["xyz_identity"].append([i,gen,rx,99,2201,72*j,126])
        for key,kind in (("facets","facets"),("models","cuboid"),("poses","pose")):
            if i in v[key] and j%8!=3:
                a,b=(6,7) if kind=="facets" else (8,12)
                v["spatial"].append([i,kind,j*5,j*72,2201,gen,rx,a,b,100,3+j%11])
    return item,trace


class Spatial(unittest.TestCase):
    def test_observer_has_no_points_or_geometry(self):
        f,m,marks=observation()
        p=Profile()
        f.update(xyz_crc=91,xyz_count=100)
        m["rx_generation"]=3
        p.result(f,m,marks)
        self.assertEqual(p.scalar_trace()["xyz_identity"], [(0,7,3,99,444,91,100)])

    def test_ordered_subset_and_wrap(self):
        item, trace = scene()
        result = score(item,trace)
        self.assertTrue(result["strict_gt40"])
        self.assertEqual(result["entry"],LAUNCH)
        s=result["spatial"]
        self.assertGreater(s["withheld"],0)
        self.assertEqual(s["candidates"],182+42+45)
        self.assertEqual(s["painted"],len(item["trace"]["spatial"]))
        for kind in ("facets","pose","cuboid"):
            self.assertGreater(result["stages"]["xyz_"+kind]["count"],0)
            self.assertLess(result["stages"]["xyz_"+kind]["count"],
                            result["stages"]["browser_"+kind]["count"])
        self.assertIn(0,[r[0] for r in item["trace"]["spatial"]])

    def test_absent_is_unknown_empty_is_zero(self):
        legacy, tr = receipt("depth-xyz")
        old=score(legacy,tr)
        self.assertIsNone(old["spatial"])
        self.assertNotIn("xyz_facets",old["stages"])
        item, trace=scene()
        item["trace"]["spatial"]=[]
        r=score(item,trace)
        self.assertEqual(r["stages"]["xyz_facets"]["count"],0)
        self.assertEqual(r["spatial"]["painted"],0)
        self.assertIsNone(r["spatial"]["on_object_p0_p50_p95_max"])

    def test_reject_stale_xyz_or_wrong_strokes(self):
        for j,bad in enumerate((True,"cuboid",123,800,11,4,1,8,12,90,0)):
            item,tr=scene()
            item["trace"]["spatial"][1][j]=bad
            with self.subTest(field=j),self.assertRaises(ValueError):
                score(item,tr)
        for bad in ("oversized","stale","duplicate","reorder","incomplete","wrong_url",
                    "wrong_epoch","no_binding","no_ink","no_xy","no_object","bad_crc"):
            item,tr=scene()
            v=item["trace"]
            ink=v["spatial"]
            if bad=="oversized": ink[0][-1]=101
            if bad=="stale": ink[0][0]=421
            if bad=="duplicate": ink.append(ink[0])
            if bad=="reorder": ink[1],ink[2]=ink[2],ink[1]
            if bad=="incomplete": ink[0].pop()
            if bad=="wrong_url": v["entry"]="?pipeline=1"
            if bad=="wrong_epoch": tr["xyz_identity"][0][3]=98
            if bad=="no_binding": tr["xyz_identity"].pop()
            if bad=="no_ink": del v["spatial"]
            if bad=="no_xy": v["cloud"]["draws"][0][1]=0
            if bad=="no_object": ink[0][-1]=False
            if bad=="bad_crc": tr["xyz_identity"][0][5]+=1
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                score(item,tr)

    def test_callback(self):
        js=r"""
const source=require('node:fs').readFileSync(process.argv[1],'utf8');
const fn=source.split('const sample=await page.evaluate(')[1].split(',[seconds*1000,view')[0];
const assert=require('node:assert/strict'),vm=require('node:vm');
async function sample(edit){
  let time=0;
  const test=vm.runInNewContext('('+fn+')',{
    performance:{now:()=>time},requestAnimationFrame(fn){time+=600;fn()},
    fetch:async()=>({ok:true,json:async()=>({qpc:time,session:1})}),
    window:{studioStatus(){
      const id=(time/600-3)>>>0;
      const key=id.toString(16).padStart(8,'0')+'-0000000000000001-0000000c';
      const kind=['facets','pose','cuboid'][id];
      const ink=kind?{id,key,kind,crc:12,xyzCRC:7,epoch:99,cal:223,generation:5,rxGeneration:2,
          corners:id===0?6:8,strokes:id===0?7:12,points:41,onObject:1,...(id===0?edit:{})}:null;
      return {id,source:'hardware',epoch:99,chipFrame:id,crc:12,age:20,view:'depth',
        keys:key,facetsFrame:id===0?0:null,pose:id===1?1:undefined,poseCRC:id===1?12:undefined,
        cube:id===2,seen:3,rendered:3,headerReads:0,verifyFailures:0,chipFilter:true,chipCRC:7,
        points:41,chipSupport:48,mode:'xyz',renderID:id,renderCRC:12,cloudOnly:false,
        cal:223,generation:5,rxGeneration:2,spatialInk:ink};
    }}
  });
  return test([2000,'depth-xyz',false,'depth','xyz']);
}
(async()=>{
  const s=await sample({});
  assert.equal(s.spatial.length,3);
  assert.equal(s.mismatched,0);
  assert.equal(s.spatial[0].join(','),'0,facets,12,7,223,5,2,6,7,41,1');
  for(const bad of [{id:1},{id:false},{generation:2},{rxGeneration:1},{strokes:12},
        {xyzCRC:0},{onObject:0},{points:40},{cal:222},{kind:'cuboid'},{key:'wrong'}]){
    const trial=await sample(bad);
    assert(trial.mismatched>0&&!trial.ids.includes(0));
  }
})().catch(e=>{console.error(e);process.exitCode=1});
"""
        subprocess.run([shutil.which("node"),"-e",js,str(Path(__file__).with_name("present.cjs"))],
                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),timeout=20,check=True)


if __name__ == "__main__":
    unittest.main()
