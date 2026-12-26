// Production first-view selection with a minimal in-memory DOM. No GUI.
'use strict';
const fs=require("node:fs"),vm=require("node:vm"),path=require("node:path");
const assert=require("node:assert/strict");
const src=fs.readFileSync(path.join(__dirname,"../../software/host_pc/geometry_v11/studio/studio.js"),"utf8");
const i=src.indexOf("const stationXYZ="), j=src.indexOf("function show(pkt)",i);
assert(i>0 && j>i);
const body=src.slice(j,src.indexOf("function clear(msg",j));
assert(body.indexOf("requireCloud(pkt)")>=0);
assert(body.indexOf("requireCloud(pkt)")<body.indexOf("shown={"));
assert(body.indexOf("Space.show(shown)")<body.indexOf("applyFirstView()"));
function make({archive=false, cloud=false, lead=true, prefetch=true, option=true}={}){
  const ctx={archive,cloud,lead,prefetch,subset:[{index:17}],cursor:0,view:"left",snapshot:false,
             frozen:false,config:new URLSearchParams(option?"view=depth-xyz":"")};
  let mode="focus";
  const buttons={'[data-view="depth"]':{click(){ctx.view="depth"}},
                 '[data-scene="xyz"]':{hidden:true,click(){mode="xyz"}}};
  ctx.document={querySelector(name){return buttons[name]}};
  ctx.Space={mode(){return mode}};
  const api=vm.runInNewContext(src.slice(i,j)+'\n({requireCloud,applyFirstView,secondaryURL})',ctx);
  return {ctx,api,button:buttons['[data-scene="xyz"]'],select(m){mode=m}};
}
const packet=()=>({m:{live:true,origin:"hardware",frame:{epoch:99,id:0,crc:0},
                       capture_class:42,xyz8:{crc:1,raw_crc:0}},xyz:{frame:0,crc:1}});
{
  const {api,ctx,button,select}=make();
  assert.equal(api.secondaryURL(),"/?cloud=1&pipeline=1&lead=1&view=depth-xyz");
  api.requireCloud(packet());
  assert.throws(()=>api.applyFirstView(),/点云/);
  button.hidden=false;
  api.applyFirstView();
  assert.equal(ctx.view,"depth");assert.equal(ctx.Space.mode(),"xyz");
  select("shape");ctx.view="disp";
  api.requireCloud(packet());api.applyFirstView();
  assert.equal(ctx.view,"disp");assert.equal(ctx.Space.mode(),"shape");
  for(const change of [p=>delete p.xyz,p=>delete p.m.xyz8,p=>p.xyz.frame++,
                        p=>p.m.capture_class=30,p=>p.m.frame.epoch=98,p=>p.xyz.crc++,
                        p=>p.m.xyz8.raw_crc++,p=>p.m.live=false,p=>p.m.origin="development"]){
    const p=packet();change(p);assert.throws(()=>api.requireCloud(p),/XYZ/);
  }
}
{
  const {api,ctx,button}=make({cloud:true});button.hidden=false;
  api.requireCloud(packet());api.applyFirstView();
  assert.equal(ctx.view,"left");assert.equal(ctx.Space.mode(),"xyz");
}
for(const arg of [{archive:true},{option:false,prefetch:false,lead:false}]){
  const {api,ctx}=make(arg);
  api.requireCloud({});api.applyFirstView();
  assert.equal(ctx.view,"left");assert.equal(ctx.Space.mode(),"focus");
  assert.equal(api.secondaryURL(),arg.archive?"/?cloud=1&review=1&n=17":"/?cloud=1");
}
console.log("PASS approved live view: one-shot selection, subwindow, bind XYZ, refuse mismatch, retain review and user view");
