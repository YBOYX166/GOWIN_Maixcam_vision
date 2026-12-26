"""Synthetic scalar receipts and a Node VM. No files from a station or browser."""
from copy import deepcopy
from pathlib import Path
import json
import shutil
import subprocess
import unittest

from verify_chain import facet_totals, score
from geometry_v11.v19.throughput import Profile, window


def observation():
    cam=dict(fx=600.,fy=600.,cx=320.,cy=240.,d_cx=.24,baseline_mm=30.)
    f=dict(frame_id=0,cfg_epoch=99,calib_id=444,generation=7,crc32=12,
           seconds=100.,certificate=dict(tick=(1<<63)+123))
    token=dict(id=0,epoch=99,crc=12,tick=str(f["certificate"]["tick"]),generation=7,cal=444)
    corners=[[x,y,z] for x,z in ((0,850),(-110,960),(80,930)) for y in (70,-70)]
    def project(eye):
        return [[320.-eye*.24+600.*(x-eye*30)/z,240.+600.*y/z] for x,y,z in corners]
    face=dict(frame=token.copy(),corners=corners,left=project(0),right=project(1),
              method="observed_facets",measured=[43,17],lines=6,uncertainty_mm=[2.,4.],
              accuracy_verified=False)
    meta=dict(frame=token,key="00000000-800000000000007b-0000000c",cam=cam,
              live=True,origin="hardware",accuracy_verified=False,loc_ok=True,loc_error=0,
              dt=.4,luma=[100.,110.],confidence_layout="axes_r4_q6_v11",
              tracking=dict(volume=False),solid=dict(state="facets",initial=40,facet=face))
    return f,meta,tuple(100.+i*.001 for i in range(1,8))


def receipt(view="depth", all_facets=False):
    ids=[(i-1)&0xffffffff for i in range(504)]  # Exposure ID zero is real.
    times=[j/42.+.016 for j in range(504)]
    v=dict(view=view,thread=False,ids=ids,times=[1000*t for t in times],keys=[],start=2000.,
           duration=12000.,before=[[500.,500.5,100.50025,100.]]*8,
           after=[[15000.,15000.5,115.00025,100.]]*8,stale=0,errors=0,mismatched=0)
    item=dict(trace=v,summary=dict(view=view,frames=len(ids),min10=window(times,0.,12.)["min_count"]))
    tr=dict(begin=100.,end=116.,frequency_hz=27000000,rx=[],analysed=[])
    for j,(i,t) in enumerate(zip(ids,times,strict=True)):
        tick,crc=642512*j,5*j
        v["keys"].append("%08x-%016x-%08x"%(i,tick,crc))
        tr["rx"].append([102.+t-.015,i,tick,crc,24.,22.])
        tr["analysed"].append([102.+t-.005,i])
    for signal,draw,a,b in (("cuboid","models",202,244),("pose","poses",255,300),("facets","facets",0,182)):
        if all_facets:
            a,b=0,len(ids) if signal=="facets" else 0
        tr[signal]=deepcopy(tr["analysed"][a:b])
        v[draw]=ids[a:b]
    if view in ("xyz","full","depth-xyz","depth-full"):
        scene=view.split("-")[-1]
        v["cloud"]=dict(scene=scene,standalone="-" not in view,
                        draws=[[i,100,120 if scene=="xyz" else None] for i in ids])
    return item,tr


class Facets(unittest.TestCase):
    def test_observer(self):
        observer=Profile()
        observer.begin,observer.end=99.,111.
        observer.ingest([dict(frame_id=0,seconds=100.,crc32=12,
                              certificate=dict(tick=(1<<63)+123,commit_ms=24.,alert_ms=22.))])
        observer.result(*observation())
        trace=observer.scalar_trace()
        self.assertEqual(trace["facets"],trace["analysed"])
        self.assertEqual(trace["pose"]+trace["cuboid"],[])
        self.assertNotIn("corners",json.dumps(trace))
        self.assertEqual(observer.report()["live_facets"]["count"],1)

    def test_eight_corner_fit_is_not_partial(self):
        f,m,marks=observation()
        points=[[x,y,z] for x in (0,100) for z in (850,930) for y in (70,-70)]
        # "facets" is also a historical full solver name. Only the explicit
        # preview state with a separate observed_facets payload is partial.
        m["tracking"]["volume"]=True
        m["solid"]=dict(state="live",frame=0,crc=12,box=dict(method="facets",
                        fresh=True,dims=[100.,80.,140.],volume_cm3=1120.,corners=points))
        p=Profile()
        p.result(f,m,marks)
        self.assertEqual(len(p.cube),1)
        self.assertFalse(p.pose or p.facets)
        m["tracking"]["volume"]=False
        m["solid"]=dict(state="checking",pose=dict(frame=0,measured_frame=0,fresh=True,
                        metric_ready=False,crc=12,corners=points))
        p=Profile()
        p.result(f,m,marks)
        self.assertEqual(len(p.pose),1)
        self.assertFalse(p.cube or p.facets)

    def test_reject_stale_partial_and_mixed(self):
        def invalid(f,m,marks):
            observer=Profile()
            with self.assertRaises(ValueError):
                observer.result(f,m,marks)
            self.assertFalse(observer.pc or observer.pose or observer.cube or observer.facets)
        for key in ("epoch","id","cal","crc","tick","generation"):
            args=observation()
            args[1]["solid"]["facet"]["frame"][key]=None
            invalid(*args)
        for case in ("stale","alias","missing","other","crc","pose","box","volume","solid_volume",
                     "metric","six_as_eight","as_pose","projection","nan","fold","dark","too_few"):
            with self.subTest(case=case):
                f,m,marks=observation()
                s=m["solid"]
                h=s["facet"]
                if case=="stale":
                    h["frame"]["generation"]=m["frame"]["generation"]=6
                elif case=="alias": h["frame"]["id"]=False
                elif case=="missing": del h["measured"]
                elif case=="other": s["state"]="live"
                elif case=="crc": m["key"]=m["key"][:-1]+"d"
                elif case=="pose": s["pose"]={}
                elif case=="box": s["box"]={}
                elif case=="volume": m["tracking"]["volume"]=True
                elif case=="solid_volume": s["volume_cm3"]=1.
                elif case=="metric": h["dims"]=[1.,2.,3.]
                elif case=="six_as_eight":
                    m["solid"]=dict(state="live",frame=0,crc=12,box=dict(h,fresh=True,
                                    dims=[1.,2.,3.],volume_cm3=1.))
                elif case=="as_pose":
                    m["solid"]=dict(state="checking",pose=dict(h,frame=0,measured_frame=0,
                                    crc=12,fresh=True,metric_ready=False))
                elif case=="projection": h["right"][4][0]+=1.
                elif case=="nan": h["uncertainty_mm"][0]=float("nan")
                elif case=="fold":
                    for k in ("corners","left","right"):
                        h[k][4:]=h[k][2:4]
                elif case=="dark": m["luma"][1]=17
                else: h["lines"]=3
                invalid(f,m,marks)

    def test_independent(self):
        item,tr=receipt()
        result=score(item,tr)
        for prefix in ("live_","browser_"):
            for name,count in (("cuboid",42),("pose",45),("facets",182)):
                self.assertEqual(result["stages"][prefix+name]["count"],count)
        item,tr=receipt("depth-xyz",all_facets=True)
        for row in item["trace"]["cloud"]["draws"]:
            row[1]=0
        result=score(item,tr)
        self.assertFalse(result["min_300"] or result["min_400"] or result["metric_accuracy_proof"])
        for prefix in ("live_","browser_"):
            self.assertEqual(result["stages"][prefix+"facets"]["count"],504)
            self.assertEqual(result["stages"][prefix+"cuboid"]["count"],0)
            self.assertEqual(result["stages"][prefix+"pose"]["count"],0)

    def test_overlays_only(self):
        for view in ("xyz","full","raw"):
            item,tr=receipt(view)
            if view!="raw":
                with self.assertRaises(ValueError):
                    score(item,tr)
            item["trace"]["facets"]=[] if view!="raw" else [0,12,23]
            stages=score(item,tr)["stages"]
            self.assertEqual(stages["live_facets"]["count"],182)
            self.assertEqual(stages["browser_facets"]["count"],3 if view=="raw" else 0)

    def test_legacy(self):
        item,tr=receipt()
        del item["trace"]["facets"],tr["facets"]
        self.assertNotIn("browser_facets",score(item,tr)["stages"])
        del item["trace"]["poses"],tr["pose"],item["trace"]["models"]
        stages=score(item,tr)["stages"]
        self.assertFalse(set(stages)&{"browser_facets","live_facets","browser_cuboid","browser_pose"})

    def test_reject_counterfeit(self):
        for case in ("repeat","vanished","stale","time","wrong_order","server_repeat","as_pose","as_box",
                     "absent_server","absent_ui","no_box_log","no_pose_log","invent","bool","bad_key"):
            with self.subTest(case=case):
                item,tr=receipt()
                v=item["trace"]
                if case=="repeat": v["facets"].append(0)
                elif case=="vanished": v["facets"].remove(0)
                elif case=="stale": v["facets"][-1]=500
                elif case=="time": tr["facets"][0][0]+=.001
                elif case=="wrong_order": tr["facets"].reverse()
                elif case=="server_repeat": tr["facets"].append(tr["facets"][0])
                elif case=="as_pose": tr["pose"].insert(0,tr["facets"][0])
                elif case=="as_box": v["models"].insert(0,0)
                elif case=="absent_server": del tr["facets"]
                elif case=="absent_ui": del v["facets"]
                elif case=="no_box_log": del v["models"]
                elif case=="no_pose_log": del v["poses"]
                elif case=="invent": v["facets"].append(9999)
                elif case=="bool": v["facets"][1]=False
                else: v["keys"][1]=v["keys"][2]
                with self.assertRaises(ValueError):
                    score(item,tr)

    def test_totals(self):
        _,tr=receipt()
        report=dict(solids=dict(counts=dict(facet_frames=182),states=dict(facets=182)),
                    surface_lane=dict(counts=dict(facet_preview=182)))
        facet_totals(tr,report)
        for src,key in ((report["solids"]["states"],"facets"),(report["solids"]["counts"],"facet_frames"),
                        (report["surface_lane"]["counts"],"facet_preview")):
            src[key]+=1
            with self.assertRaises(ValueError):
                facet_totals(tr,report)
            src[key]-=1

    def test_animation_callback_without_browser(self):
        # Execute just the production sampling function with a synthetic clock.
        js=r"""
const source=require('node:fs').readFileSync(process.argv[1],'utf8');
const fn=source.split('const sample=await page.evaluate(')[1].split(',[seconds*1000,view')[0];
const assert=require('node:assert/strict'),vm=require('node:vm');
async function sample(extra){
  let time=0;
  const test=vm.runInNewContext('('+fn+')',{
    performance:{now:()=>time},requestAnimationFrame(fn){time+=600;fn()},
    fetch:async()=>({ok:true,json:async()=>({qpc:time,session:1})}),
    window:{studioStatus(){
      const id=(time/600-3)>>>0;
      return {id,source:'hardware',epoch:99,chipFrame:id,crc:12,age:20,view:'depth',
        keys:id.toString(16).padStart(8,'0')+'-0000000000000001-0000000c',
        facetsFrame:id===0?0:null,pose:id===1?1:undefined,poseCRC:id===1?12:undefined,
        cube:id===2,seen:3,rendered:3,headerReads:0,verifyFailures:0,...(id===0?extra:{})};
    }}
  });
  return test([2000,'depth',false,'depth','focus']);
}
(async()=>{
  const good=await sample({});
  assert.equal(good.mismatched,0);
  assert.equal(JSON.stringify([good.facets,good.poses,good.models]),'[[0],[1],[2]]');
  for(const bad of [{facetsFrame:2},{facetsFrame:false},{cube:true},{plane:true},
                    {pose:0,poseCRC:12},{crc:13},{frozen:true},{poorLight:true}]){
    const trial=await sample(bad);
    assert(trial.mismatched>0&&!trial.models.includes(0)&&!trial.poses.includes(0)&&!trial.facets.includes(0));
  }
})().catch(()=>{process.exitCode=1});
"""
        subprocess.run([shutil.which("node"),"-e",js,str(Path(__file__).with_name("present.cjs"))],
                       creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0),timeout=12,check=True)


if __name__=="__main__":
    unittest.main()
