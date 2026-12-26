// Synthetic E99 packet -> original validator -> studio scripts in a recording
// canvas. No browser, camera, server or captured data.
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),path=require('node:path');
const {crc32}=require('node:zlib');
const app=path.resolve(__dirname,'../../software/host_pc/geometry_v11/studio');
const read=name=>fs.readFileSync(path.join(app,name+'.js'),'utf8');
const noop=()=>{};
const cam={fx:600,fy:600,cx:320,cy:240,d_cx:0,baseline_mm:30};
const points=[[0,80,800],[0,-80,800],[-120,80,890],[-120,-80,890],[75,80,900],[75,-80,900]];
const project=eye=>points.map(([x,y,z])=>[320+600*(x-eye*30)/z,240+600*y/z]);
const raw=new Uint8Array(640*480*7),side=new Uint8Array(12792*8);
const xyz=new DataView(side.buffer);
let count=0;
for(let j=0;j<12792;j++){
  const p=j*24+9,x=p%640-320,y=Math.floor(p/640)-240;
  // Cast a left-camera ray onto one of the two vertical planes.
  const z=800/(1-(x<0?-.75:4/3)*x/600),X=z*x/600,Y=z*y/600;
  const t=j*8;
  if(X < -120||X>75||Math.abs(Y)>80){side[t]=255;continue}
  const d=Math.round(64*18000/z),s=64*30/d;
  raw[p*7+4]=d&255;raw[p*7+5]=d>>>8;raw[p*7+6]=195;
  side[t]=p%192;side[t+1]=195;
  xyz.setInt16(t+2,Math.round(4*s*x));xyz.setInt16(t+4,Math.round(4*s*y));
  xyz.setUint16(t+6,Math.round(4*s*600));count++;
}
const crc=crc32(raw),cloudCRC=crc32(side);
function packet(id=123,alter=noop){
  const frame={id,epoch:99,cal:13,generation:4,crc,tick:'9007199254740993',extra:'retained'};
  const facet={frame:{...frame},method:'observed_facets',accuracy_verified:false,
    corners:structuredClone(points),left:project(0),right:project(1),
    lines:6,measured:[44,29],uncertainty_mm:[1.6,2.3]};
  const key=[id.toString(16).padStart(8,'0'),'0020000000000001',crc.toString(16).padStart(8,'0')].join('-');
  const m={live:true,origin:'hardware',age_ms:0,frame,key,cam:{...cam},accuracy_verified:false,
    confidence_layout:'axes_r4_q6_v11',luma:[125,127],dt:.1,dark:false,dim:false,weak_eye:0,
    loc_ok:true,loc_error:0,sectors:[2,1,0,1,2],rates:{solids:0,faces:0},tracking:{stable:false},
    xyz8:{valid:count,frame:id,raw_crc:crc,crc:cloudCRC,version:1,slots:12792},
    solid:{state:'facets',facet}};
  alter(facet,m);
  const h=Buffer.from(JSON.stringify(m));
  const buf=new ArrayBuffer(4+h.length+raw.length+side.length),v=new Uint8Array(buf);
  new DataView(buf).setUint32(0,h.length,true);
  v.set(h,4);v.set(raw,h.length+4);v.set(side,h.length+4+raw.length);
  return buf;
}

function context(){
  let current=[],dash=[];
  const log={lines:[],fills:[],text:[]};
  const reset=()=>{log.lines.length=log.fills.length=log.text.length=0};
  return new Proxy({log,reset,
    createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
    measureText:t=>({width:t.length*8}),fillText:t=>log.text.push(t),
    putImageData:reset,clearRect:reset,
    beginPath(){current=[]},moveTo(x,y){current.push([x,y])},lineTo(x,y){current.push([x,y])},
    setLineDash(a){dash=[...a]},stroke(){log.lines.push({dash,pts:current})},
    fill(){log.fills.push(current)}
  },{get:(t,k)=>t[k]??noop});
}
function setup(cloud=false){
  const nodes=new Map(),w={},events={},intervals=[];
  const create=()=>{
    const ctx=context();
    return {style:{removeProperty:noop},classList:{contains:()=>false,toggle:noop,add:noop,remove:noop},
      getContext:()=>ctx,getBoundingClientRect:()=>({width:640,height:480}),
      children:[],dataset:{},parentElement:{},querySelectorAll(){return this.children},
      addEventListener:noop,setAttribute:noop,getAttribute:()=>null};
  };
  const $=key=>{if(!nodes.has(key))nodes.set(key,create());return nodes.get(key)};
  function buttons(id,key,values){
    const parentNode=$(id);
    return parentNode.children=values.map(v=>({...create(),dataset:{[key]:v},parentNode}));
  }
  const views=buttons('viewButtons','view',['left','right','raw','depth','disp']);
  const scenes=buttons('spaceButtons','scene',['focus','shape','photo','full','xyz','axis']);
  $('zones').children=Array.from({length:5},create);
  $('chipAxes').checked=true;
  const doc={getElementById:$,createElement:create,querySelector:()=>null,hidden:false,body:create(),
    addEventListener:(e,h)=>(events[e]??=[]).push(h)};
  const scripts=['location-proof','xyz','frame-packet','q6-heat'].map(read).join('\n');
  // Only replace startup. Bind the same show, clear and status paths as live tick.
  const run=read('studio').replace(/\n init\(\);\s*\n\}\)\(\);\s*$/,"\n window.consume=bytes=>{const packet=FramePacket.decode(bytes);observedAt=lastOK=when();show(packet)};\n window.disconnect=()=>clear('offline',true);\n window.stale=()=>{observedAt=when()-500;expire()};\n client={physical:true};\n})();");
  assert.notEqual(run,read('studio'));
  const script=scripts+'\nconst {LocatorProof,XYZSlots,FramePacket,Q6Heat}=window;\n'+read('space')+'\n'+run;
  new Function('window','document','location','ResizeObserver','setInterval','setTimeout','clearTimeout',
    script)(w,doc,{search:cloud?'?cloud=1':''},class {observe(){}},fn=>intervals.push(fn),noop,noop);
  return {w,$,doc,status:w.studioStatus,view:key=>views.find(el=>el.dataset.view===key).onclick(),
    scene:key=>scenes.find(el=>el.dataset.scene===key).onclick(),send:(...args)=>w.consume(packet(...args)),
    image:$('sensorImage').getContext().log,model:$('space').getContext().log};
}

const s=setup(),{$,w,status}=s;
const dashed=log=>log.lines.filter(l=>l.dash.length);
const blank=()=>{
  for(const id of ['va','vb','vc','vd','range','position','uv'])assert.equal($(id).textContent,'—',id);
  assert.equal(status().cube,false);assert.equal(status().plane,false);assert.equal(status().pose,undefined);
  assert.equal($('solids').textContent,'0.00');
  assert.deepEqual($('zones').children.map(v=>v.dataset.raw),['2','1','0','1','2']);
};
s.send(0);
assert.equal(status().facetsFrame,0);
blank();
assert.match($('modelTitle').textContent,/双面/);
assert.match($('state').textContent,/尺寸待核/);
assert.match($('reason').textContent,/背面/);
assert.equal(s.model.fills.filter(poly=>poly.length===4).length,2);
assert.equal(status().points,0);
assert.equal(status().renderID,undefined);
for(const view of ['left','right','depth','disp']){
  s.view(view);
  const vertices=project(Number(view==='right'));
  const lines=new Set(dashed(s.image).map(({pts})=>pts.map(p=>
    vertices.findIndex(([x,y])=>x===p[0]&&y===p[1])).sort().join(':')));
  assert.deepEqual([...lines].sort(),['0:1','0:2','0:4','1:3','1:5','2:3','4:5']);
  assert.equal(status().facetsFrame,0);
}
s.scene('xyz');
assert.equal(status().renderID,0);assert.equal(status().renderCRC,crc);
assert.ok(status().points>0&&status().points<=status().chipSupport);
s.view('raw');
assert.equal(dashed(s.image).length,0);
assert.equal(status().facetsFrame,null);
s.scene('shape');assert.equal(status().facetsFrame,0);
s.scene('photo');assert.equal(status().facetsFrame,null);
s.view('left');assert.equal(status().facetsFrame,0);
$('layers').onclick();assert.equal(status().facetsFrame,null);
$('layers').onclick();s.scene('focus');
s.doc.hidden=true;assert.equal(status().facetsFrame,null);s.doc.hidden=false;
s.send(15);w.stale();assert.equal(status().facetsFrame,null);
s.send(16);w.disconnect();assert.equal(status().facetsFrame,null);
assert.equal(dashed(s.image).length,0);
s.send(17);$('hold').onclick();assert.equal(status().facetsFrame,null);
$('hold').onclick();
const bad=[
 ...['id','tick','cal','generation','crc','epoch','extra'].map(k=>f=>delete f.frame[k]),
 f=>f.frame.id++,f=>f.frame.extra='other',f=>f.frame.tick='9007199254740992',f=>f.frame.crc++,
 f=>f.method='pose',f=>f.accuracy_verified=true,f=>f.lines=3,f=>f.measured=[0,2],
 f=>f.measured=[12],f=>f.uncertainty_mm=[1,null],f=>f.left[4][0]+=.2,f=>f.right[1][1]+=.2,
 f=>f.corners[2][2]=0,f=>f.left.pop(),f=>f.corners.push(points[0]),
 f=>{for(const k of ['left','right','corners']){f[k][4]=f[k][2];f[k][5]=f[k][3]}},
 f=>{f.corners[4][0]=1000;f.left[4][0]=320+600*1000/900;f.right[4][0]=320+600*970/900},
 ...['dims','volume_cm3','xyz','box','rig_range_mm'].map(k=>f=>f[k]=[1,2,3]),
 (f,m)=>m.solid.state='checking',(f,m)=>m.solid.pose={},(f,m)=>m.solid.box={},
 (f,m)=>m.dim=true,(f,m)=>m.dark=true,(f,m)=>m.weak_eye=1,(f,m)=>m.luma=[120,32],
 (f,m)=>m.loc_ok=false,(f,m)=>m.dt=1.02,(f,m)=>m.key=m.key.replace('00000001-','00000002-')
];
for(const [i,change] of bad.entries()){
  s.send(301+i,change);
  assert.equal(status().facetsFrame,null,'invalid facet '+i);
  assert.equal(dashed(s.image).length,0);
  blank();
}
for(const n of [1,side.byteLength+1]){
  const broken=packet(499);
  const u=new Uint8Array(broken);
  u[u.length-n]^=1;
  assert.throws(()=>w.consume(broken));
  assert.equal(status().facetsFrame,null);
}
s.send(501);assert.equal(status().facetsFrame,501);
s.send(502,(f,m)=>{m.solid={state:'discovering'}});
assert.equal(status().facetsFrame,null);
assert.equal(dashed(s.image).length,0);
const standalone=setup(true);
standalone.send(909);
assert.equal(standalone.status().facetsFrame,909);
standalone.scene('xyz');assert.equal(standalone.status().facetsFrame,null);
console.log('PASS E99 facets, both eyes, heatmaps, XYZ, hidden layers, withdrawal, '+bad.length+' refusals and 2 CRC faults');
