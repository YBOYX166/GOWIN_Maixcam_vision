'use strict';
// Synthetic E99 slots -> production decoder -> main station -> recording
// canvas. No browser, network, camera, archives, or performance assertion.
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {crc32}=require('node:zlib');
const dir=path.resolve(__dirname,'../../software/host_pc/geometry_v11/studio');
const read=name=>fs.readFileSync(path.join(dir,name+'.js'),'utf8');
const noop=()=>{};
const corners=[[0,80,800],[0,-80,800],[-120,80,890],[-120,-80,890],
  [75,80,900],[75,-80,900],[-45,80,990],[-45,-80,990]];
const project=(c,eye)=>c.map(([x,y,z])=>[320+600*(x-eye*30)/z,240+600*y/z]);
const raw=new Uint8Array(640*480*7),slots=new Uint8Array(12792*8),grid=new DataView(slots.buffer);
const slot=x=>240*640+x;
const ray=x=>800/(1-(x<320?-.75:4/3)*(x-320)/600);
const good=[[273,ray(273)],[345,ray(345)]];
function make(kind,{id=0,gen=3,rx=2,samples=good,alter=noop}={}){
  raw.fill(0);slots.fill(0);
  for(let k=0;k<slots.length;k+=8)slots[k]=255;
  for(const [x,z,flag=195] of samples){
    const i=slot(x),k=8*Math.floor(i/24);
    assert.equal(i%24,9);
    const q=Math.round(64*18000/z),s=64*30/q;
    raw[i*7+4]=q&255;raw[i*7+5]=q>>>8;raw[i*7+6]=flag;
    slots[k]=i%192;slots[k+1]=flag;
    grid.setInt16(k+2,Math.round(4*s*(x-320)));grid.setUint16(k+6,Math.round(4*s*600));
  }
  const crc=crc32(raw),frame={id,epoch:99,cal:13,generation:gen,crc,tick:'9007199254740993'};
  const key=[id.toString(16).padStart(8,'0'),'0020000000000001',crc.toString(16).padStart(8,'0')].join('-');
  const m={live:true,origin:'hardware',age_ms:0,frame,key,accuracy_verified:false,rx_generation:rx,
    cam:{fx:600,fy:600,cx:320,cy:240,d_cx:0,baseline_mm:30},capture_class:42,
    confidence_layout:'axes_r4_q6_v11',luma:[125,127],dt:.1,dark:false,dim:false,weak_eye:0,
    loc_ok:true,loc_error:0,sectors:[2,1,0,1,2],rates:{solids:0,faces:0},
    tracking:{stable:false,volume:kind==='cuboid'},
    xyz8:{valid:samples.length,frame:id,raw_crc:crc,crc:crc32(slots),version:1,slots:12792}};
  const c=structuredClone(corners.slice(0,kind==='facets'?6:8));
  const geom={corners:c,left:project(c,0),right:project(c,1)};
  const evidence={measured:[23,19],lines:6,native_px:.1,contour_px:.25,fold_gain_px:.8};
  const full={...geom,xyz:[-22.5,0,895],fresh:true,hidden_inferred:true,evidence};
  if(kind==='facets')m.solid={state:'facets',facet:{...geom,frame:{...frame},method:'observed_facets',
    accuracy_verified:false,lines:6,measured:[44,29],uncertainty_mm:[1.6,2.3]}};
  else if(kind==='pose')m.solid={state:'checking',pose:{...full,frame:id,crc,measured_frame:id,key_frame:id+1,
    metric_ready:false}};
  else if(kind==='cuboid')m.solid={state:'live',frame:id,crc,support:2,initial:id+1,box:{
    ...full,dims:[150,125,160],rig_range_mm:896,volume_cm3:3000,accuracy_verified:false}};
  else m.solid={state:kind};
  alter(m);
  const head=Buffer.from(JSON.stringify(m));
  const bytes=new Uint8Array(4+head.length+raw.length+slots.length);
  new DataView(bytes.buffer).setUint32(0,head.length,true);
  bytes.set(head,4);bytes.set(raw,4+head.length);bytes.set(slots,4+head.length+raw.length);
  return bytes.buffer;
}
function canvas(){
  let p=[],dash=[];
  const log=[];
  return new Proxy({log,createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
    clearRect(){log.length=0},putImageData(image){this.native=crc32(image.data)},
    drawImage(layer){this.native=layer.getContext().native},
    measureText:t=>({width:t.length*8}),beginPath(){p=[]},moveTo(x,y){p.push([x,y])},
    lineTo(x,y){p.push([x,y])},setLineDash(v){dash=v},stroke(){log.push({p,dash})}
  },{get:(t,k)=>t[k]??noop});
}
function setup(cloud=false){
  let now=1e3,observe;
  const nodes=new Map();
  function create(){
    const ctx=canvas(),events={};
    return {style:{removeProperty:noop},classList:{contains:()=>false,toggle:noop,add:noop,remove:noop},
      getContext:()=>ctx,getBoundingClientRect:()=>({width:640,height:480}),setPointerCapture:noop,
      children:[],dataset:{},events,querySelectorAll(){return this.children},
      addEventListener:(name,f)=>{events[name]=f},setAttribute:noop,getAttribute:()=>null};
  }
  const $=id=>{if(!nodes.has(id))nodes.set(id,create());return nodes.get(id)};
  function buttons(id,key,values){
    const parentNode=$(id);
    return parentNode.children=values.map(v=>({...create(),dataset:{[key]:v},parentNode}));
  }
  const views=buttons('viewButtons','view',['left','right','raw','depth']);
  const scenes=buttons('spaceButtons','scene',['focus','shape','full','xyz']);
  $('chipAxes').checked=true;
  const doc={getElementById:$,createElement:create,querySelector:()=>null,hidden:false,body:create(),
    addEventListener:noop};
  const w={IntersectionObserver:class{constructor(f){observe=f}observe(){}}};
  const scripts=['location-proof','xyz','frame-packet','q6-heat'].map(read).join('\n');
  // Replace startup only. All readback, state validation and painting are production code.
  const source=read('studio'),run=source.replace(/\n init\(\);\s*\n\}\)\(\);\s*$/,`
    window.consume=bytes=>{const pkt=FramePacket.decode(bytes);observedAt=lastOK=when();show(pkt)};
    window.offline=()=>offline(true);
    window.expire=expire;
    client={physical:true};
  })();`);
  assert.notEqual(run,source);
  new Function('window','document','location','ResizeObserver','setInterval','setTimeout','clearTimeout','performance',
    scripts+'\nconst {LocatorProof,XYZSlots,FramePacket,Q6Heat}=window;\n'+read('space')+'\n'+run)
    (w,doc,{search:cloud?'?cloud=1':''},class {observe(){}},noop,noop,noop,{now:()=>now});
  const visible=yes=>observe([{isIntersecting:yes,intersectionRatio:Number(yes)}]);
  visible(true);
  const ctx=$('space').getContext();
  return {w,$,doc,visible,ctx,delay:ms=>{now+=ms},status:w.studioStatus,ink:()=>w.studioStatus().spatialInk,
    send:(...args)=>w.consume(make(...args)),scene:v=>scenes.find(b=>b.dataset.scene===v).onclick(),
    view:v=>views.find(b=>b.dataset.view===v).onclick()};
}
const s=setup(),{$,w,ctx,ink,status}=s;
function verify(kind,n,hit=2){
  const t=ink(),r=status();
  assert.ok(t,kind);
  assert.deepEqual(t,{kind,id:r.id,key:r.keys,crc:r.crc,xyzCRC:r.chipCRC,epoch:99,
    generation:r.generation,rxGeneration:r.rxGeneration,cal:r.cal,corners:n,strokes:n===6?7:12,
    points:r.points,onObject:hit});
  assert.ok(t.points>=t.onObject&&t.points<=r.chipSupport);
  assert.equal(t.id,r.renderID);assert.equal(t.crc,r.renderCRC);
  assert.equal(r.cube,kind==='cuboid');assert.equal(r.pose!=null,kind==='pose');
  assert.equal(r.facetsFrame!=null,kind==='facets');
  const end=ctx.log.length-(r.hasMetric?8:0); // separate hardware diamond
  const lines=ctx.log.slice(end-t.strokes,end);
  const vertices=new Set(lines.flatMap(l=>l.p.map(p=>p.join(','))));
  assert.equal(vertices.size,n);
  const edges=new Set(lines.map(l=>l.p.map(p=>p.join(',')).sort().join(':')));
  assert.equal(edges.size,t.strokes);
  assert.equal(lines.every(l=>l.dash.length>0),kind==='facets');
  assert.ok(lines.some(l=>l.dash.length>0));
  if(kind!=='cuboid')for(const id of ['va','vb','vc','vd'])assert.equal($(id).textContent,'—');
}
s.send('facets');assert.equal(ink(),null);s.scene('xyz');verify('facets',6);
const native=ctx.native,base=ctx.log.length;
assert.equal(ink().id,0);
$('layers').onclick();assert.equal(ink(),null);assert.equal(ctx.native,native);assert.equal(ctx.log.length,base-7);
$('layers').onclick();verify('facets',6);
s.view('raw');assert.equal(ink(),null);s.view('depth');verify('facets',6);
for(const kind of ['pose','cuboid']){
  s.send(kind,{id:7});verify(kind,8);assert.equal(ctx.native,native);
  assert.equal(ctx.log.length,base+5);
}
s.scene('full');assert.equal(ink(),null);s.scene('xyz');verify('cuboid',8);
$('chipAxes').checked=false;$('chipAxes').onchange();assert.equal(ink(),null);
$('chipAxes').checked=true;$('chipAxes').onchange();verify('cuboid',8);
s.visible(false);assert.equal(ink(),null);s.visible(true);assert.equal(ink(),null);
s.send('facets');verify('facets',6);
const e=$('space').events;
function orbit(yaw,pitch=0){
  e.pointerdown({pointerId:1,clientX:0,clientY:0});
  e.pointermove({pointerId:1,clientX:(yaw-.18)/.009,clientY:(pitch-.12)/.009});
  e.lostpointercapture();
}
orbit(1.1);e.wheel({deltaY:-2000,preventDefault:noop});assert.equal(ink(),null);
e.dblclick();verify('facets',6);
// Rotate a foreground distractor into the exact backing pixel of the only
// supported sample. The nonempty native cloud may no longer certify the fold.
s.send('facets',{samples:[[273,500],good[1]]});verify('facets',6,1);
function slotXYZ(x){
  const k=8*Math.floor(slot(x)/24);
  return [grid.getInt16(k+2),grid.getUint16(k+6)];
}
const [ax,az]=slotXYZ(273),[bx,bz]=slotXYZ(345);
orbit(Math.atan(-(ax-bx)/(az-bz)));
assert.equal(status().points,2);assert.equal(ink(),null);
e.dblclick();verify('facets',6,1);
s.send('facets',{samples:[[273,1200],[345,1300]]});assert.equal(status().points,2);assert.equal(ink(),null);
s.send('facets',{samples:good.map(p=>[...p,194])});assert.equal(status().points,0);assert.equal(ink(),null);
s.send('facets',{samples:[]});assert.equal(ink(),null);
for(const alter of [m=>m.rx_generation=-1,m=>delete m.rx_generation,m=>m.luma=[0,120],
  m=>m.key+='0',m=>m.loc_ok=false,m=>m.solid.facet.frame.generation++,m=>m.solid.facet.frame.cal++,
  m=>m.solid.facet.left[2][1]++,m=>m.solid.facet.right[0][0]++,m=>m.tracking.volume=true]){
  s.send('facets',{alter});assert.equal(ink(),null);
}
for(const alter of [m=>m.solid.box.right[3][0]++,m=>m.solid.box.volume_cm3=0,
  m=>m.solid.support=1,m=>m.solid.pose={},m=>m.solid.box.hidden_inferred=false]){
  s.send('cuboid',{alter});assert.equal(ink(),null);
}
s.send('pose',{alter:m=>m.solid.pose.metric_ready=true});assert.equal(ink(),null);
// Entirely consistent geometry is still ineligible if either eye clips
// the model. Keep the upper and lower clipping cases on both sensors.
for(const kind of ['facets','pose','cuboid']){
  const obj=m=>m.solid.facet||m.solid.pose||m.solid.box;
  for(const [axis,offset] of [[0,-345],[0,420],[1,-255],[1,275]]){
    s.send(kind,{alter:m=>{
      const model=obj(m);
      for(const p of model.corners)p[axis]+=offset;
      if(model.xyz)model.xyz[axis]+=offset;
      model.left=project(model.corners,0);model.right=project(model.corners,1);
      assert.ok([...model.left,...model.right].some(([u,v])=>u<0||u>=640||v<0||v>=480));
      if(offset===-345)assert.ok(model.left.every(([u])=>u>=0),'right eye only');
    }});
    assert.equal(ink(),null);
  }
  for(const alter of [m=>m.frame.tick='18446744073709551616',m=>m.frame.cal=-1,
    m=>m.frame.generation=2**32,m=>m.rx_generation=2**32,m=>m.key=m.key.replace('0001-','0002-'),
    m=>m.tracking.volume=!m.tracking.volume,m=>obj(m).right[2][0]++,
    m=>obj(m).left[3][1]--,m=>m.solid.crc=m.frame.crc+1].slice(0,kind==='cuboid'?8:9)){
    s.send(kind,{alter});assert.equal(ink(),null);
  }
}
// A real packet marker enables the close-up button. Close-up point counts
// are not full-view ink. Even if the wire ID is reused, an RX generation
// change must discard the old close-up before painting the next model.
function marker(m){
  const i=slot(273),ordinal=Math.floor(i/24),k=ordinal*8,q6=raw[7*i+4]+256*raw[7*i+5];
  m.surface={available:true,source:'box',elapsed_ms:0,cloud_crc:m.xyz8.crc,token:{...m.frame},
    record:{packet:Math.floor(ordinal/8),slot:slots[k],ordinal,q6,flags:195,uv:[273,240],
      right:[273-q6/64,240],xyz_mm:[grid.getInt16(k+2)/4,0,grid.getUint16(k+6)/4],
      support:8,considered:9,residual_px:0,spread_px:.1,face:[0,1,3,2],clearance_px:10}};
}
s.send('cuboid',{alter:marker});verify('cuboid',8);
assert.equal($('chipFocus').disabled,false);$('chipFocus').onclick();
assert.equal(status().metricClip,true);assert.equal(ink(),null);
s.send('cuboid',{rx:3,alter:marker});assert.equal(status().metricClip,false);verify('cuboid',8);
s.send('facets');s.doc.hidden=true;assert.equal(ink(),null);s.doc.hidden=false;
s.delay(220);assert.equal(ink(),null);w.expire();assert.equal(status().renderID,undefined);
s.send('facets');verify('facets',6);const first=ink();
w.offline();assert.equal(ink(),null);assert.equal(status().points,0);
s.send('facets',{gen:7,rx:4});verify('facets',6);assert.equal(ink().key,first.key);
assert.notEqual(ink().generation,first.generation);assert.notEqual(ink().rxGeneration,first.rxGeneration);
$('hold').onclick();assert.equal(ink(),null);$('hold').onclick();assert.equal(ink(),null);
s.send('cuboid');verify('cuboid',8);s.send('lost');assert.equal(ink(),null);
const remote=setup(true);remote.send('facets');remote.scene('xyz');assert.equal(remote.ink(),null);
assert.ok(remote.status().points>0);
console.log('PASS native XYZ ink, open/pose/closed, z occlusion, raw cloud identity, clipping, stale, restart, refusals');
