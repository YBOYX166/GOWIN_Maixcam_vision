'use strict';
// Synthetic XYZ slots only. No browser, network, camera, image files or timing gate.
// Pass --bench to compare the two CPU render loops, excluding browser compositing.
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const source=fs.readFileSync(path.resolve(__dirname,'../../software/host_pc/geometry_v11/studio/space.js'),'utf8');

// Frozen scalar reference. Keep the Float32 depth write on every accepted pixel.
function scalar(f){
  const {center:c,extent,scale,u,v,w,x0,y0}=f, buf=live.xyz.v, d=live.raw;
  const pix=new Uint32Array(dots.data.buffer),fw=layer.width,fh=layer.height;
  depth.fill(Infinity);pix.fill(0);
  const s=scale*S;
  const rad=clamp(Math.round(1.6*s*3.2),1,3), restrict=chipAxes.checked;
  let count=0;
  for(let k=0;k<buf.byteLength;k+=8){
    const slot=buf.getUint8(k);
    if(slot===255||(restrict&&!(buf.getUint8(k+1)&1)))continue;
    const i=(k>>6)*192+slot;
    const x=buf.getInt16(k+2)*.25-c[0],y=buf.getInt16(k+4)*.25-c[1],z=buf.getUint16(k+6)*.25-c[2];
    if(closeup&&x*x+y*y+z*z>closeup.radius**2)continue;
    const a=Math.trunc(x0*S+s*(x*u[0]+z*u[2])),b=Math.trunc(y0*S+s*(x*v[0]+y*v[1]+z*v[2]));
    if(a<rad||a>=fw-rad||b<rad||b>=fh-rad)continue;
    const dist=x*w[0]+y*w[1]+z*w[2];
    const h=clamp(Math.round(255*(.51+z/extent)),0,255);
    const color=palette[h*16+(d[i*7+2]>>4)];
    for(let yk=-rad;yk<=rad;yk++){
      const q=(b+yk)*fw+a;
      for(let xk=-rad;xk<=rad;xk++){
        if(xk*xk+yk*yk>rad*rad+.01||dist>=depth[q+xk])continue;
        pix[q+xk]=color;depth[q+xk]=dist;
      }
    }
    count++;
  }
  fg.putImageData(dots,0,0);g.drawImage(layer,0,0,W,H);
  return count;
}

function fixture(legacy){
  const code=legacy?source.replace(/function chipLayer\(f\)\{[\s\S]*?\n  \}/,
    scalar.toString().replace('function scalar','function chipLayer')):source;
  if(legacy)assert.notEqual(code,source);
  const events={},nodes={},bounds={width:320,height:240},win={devicePixelRatio:1};
  const noop=()=>{};
  let pixels=null,clears=0,blits=0;
  const screen=new Proxy({
    clearRect(){pixels=null;clears++},
    drawImage(layer){pixels=layer.image.data;blits++}
  },{get:(t,k)=>t[k]??noop});
  const canvas=nodes.space={
    getContext:()=>screen,dataset:{},getBoundingClientRect:()=>bounds,
    addEventListener:(k,fn)=>events[k]=fn
  };
  const btn={dataset:{scene:'xyz'},classList:{toggle:noop}};
  btn.parentNode={children:[btn]};
  nodes.spaceButtons={querySelectorAll:()=>[btn]};
  nodes.chipAxes={checked:true};
  nodes.chipFocus={getAttribute:noop,setAttribute:noop};
  const doc={
    getElementById:k=>nodes[k]??(nodes[k]={}),querySelector:()=>null,
    createElement(){
      const layer={getContext:()=>({
        createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),
        putImageData:image=>{layer.image=image}
      })};
      return layer;
    }
  };
  const debug=code.replace('return {show(frame){','return {getDepth:()=>depth,show(frame){');
  const Space=new Function('document','window','ResizeObserver',debug+
    '\nreturn Space;')(doc,win,class {observe(){}});
  btn.onclick();
  return {Space,nodes,events,canvas,
    resize(width,height,dpr=1){
      Object.assign(bounds,{width,height});win.devicePixelRatio=dpr;Space.resize();
    },
    state:()=>({projection:Space.projection(),meta:{...canvas.dataset},clears,near:Space.near()}),
    bytes:()=>pixels||new Uint8ClampedArray(canvas.width*canvas.height*4),
    depth:Space.getDepth,blits:()=>blits
  };
}

let serial=0;
function frame(points){
  const id=++serial,v=new DataView(new ArrayBuffer(12792*8));
  const raw=new Uint8Array(640*480*7);
  let supported=0;
  for(let j=0;j<12792;j++){
    const k=8*j;
    if(j>=points.length){v.setUint8(k,255);continue}
    const [x,y,z,lum=128,ok=1]=points[j];
    const slot=j%8*24+3;
    v.setUint8(k,slot);v.setUint8(k+1,ok);supported+=ok;
    v.setInt16(k+2,x*4);v.setInt16(k+4,y*4);v.setUint16(k+6,z*4);
    raw[(24*j+3)*7+2]=lum;
  }
  return {m:{frame:{id,crc:101*id,epoch:99,generation:1},origin:'hardware',cam:{fx:620},
             surface:{component:{window:[0,0,120,80]}}},
    raw,xyz:{v,count:points.length,supported,frame:id}};
}

const a=fixture(true),b=fixture(false);
let checks=0;
function equal(){
  assert.deepEqual(b.state(),a.state());
  assert.equal(Buffer.compare(Buffer.from(b.bytes().buffer),Buffer.from(a.bytes().buffer)),0,'point RGBA');
  if(Number(a.canvas.dataset.points)>0)
    assert.equal(Buffer.compare(Buffer.from(b.depth().buffer),Buffer.from(a.depth().buffer)),0,'Z buffer');
  checks++;
}
function both(fn){fn(a);fn(b);equal()}
function show(f){both(t=>t.Space.show(f))}
let seed=5683;
function rng(n){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed%n}
const dense=frame(Array.from({length:12792},()=>[
  rng(10000)*.25-1250,rng(7000)*.25-875,220+rng(7200)*.25,rng(256),rng(3)?1:0
]));
const center=frame([[0,0,1120]]);
const empty=frame([]),unsupported=frame([[0,0,1120,100,0]]);
for(const [w,h,r] of [[320,250,1],[740,570,2],[1100,800,3]]){
  both(t=>t.resize(w,h));
  show(center);
  assert.equal(new Uint32Array(b.bytes().buffer).filter(x=>x!==0).length,[0,5,13,29][r]);
  const edge=(r+.5-w/2)*2080/(w*Math.cos(.18));
  show(frame([[edge,0,1120],[edge-10,0,1120],[-edge,0,1120],[-edge+10,0,1120]]));
  assert.equal(b.canvas.dataset.points,'2');
  const py=(j)=>(j-h*.515)*2080/(w*Math.cos(.12));
  show(frame([[0,py(r+.5),1120],[0,py(r-.5),1120],[0,py(h-r-.5),1120],[0,py(h-r+.5),1120]]));
  assert.equal(b.canvas.dataset.points,'2');
  const overlap=[[0,0,1120,16],[0,0,1120,255],[0,0,1119.75,112],[0,0,1120.5,32]];
  show(frame(overlap));show(frame(overlap.reverse()));
  assert.equal(b.canvas.dataset.points,'4');
  show(dense);
  const old=b.blits();
  show(empty);show(unsupported);
  assert.equal(b.blits(),old,'zero supported must not blit a stale layer');
  assert.equal(b.canvas.dataset.points,'0');
  assert.equal(b.Space.projection().id,unsupported.m.frame.id);
  both(t=>{t.nodes.chipAxes.checked=false;t.nodes.chipAxes.onchange()});
  assert.equal(b.canvas.dataset.points,'1');
  const beforeEmpty=b.blits();
  show(empty);
  assert.equal(b.blits(),beforeEmpty,'no points even when unfiltered');
  show(dense);
  both(t=>{t.nodes.chipAxes.checked=true;t.nodes.chipAxes.onchange()});
}
both(t=>t.resize(513.25,327.5,1.5));
both(t=>t.events.wheel({preventDefault(){},deltaY:-140}));
const marked=frame([[0,0,1120],[500,200,1120]]);
marked.xyz.surface={xyz_mm:[0,0,1120]};
show(marked);
both(t=>t.nodes.chipFocus.onclick());
assert.equal(b.canvas.dataset.points,'1');
show(empty);show(null);
assert.equal(b.Space.projection(),null);
show(dense);
console.log('PASS',checks,'synthetic comparisons');

if(process.argv.includes('--bench')){
  both(t=>t.resize(740,570));
  const run=(t,n)=>{
    const start=performance.now();
    for(let i=0;i<n;i++)t.Space.show(dense);
    return (performance.now()-start)/n;
  };
  run(a,24);run(b,24);
  const ms=[[],[]];
  for(let i=0;i<9;i++)for(const j of i%2?[1,0]:[0,1])ms[j].push(run(j?b:a,30));
  equal();
  console.log('Synthetic median ms/show (no browser blit), legacy then new',ms.map(x=>x.sort((u,v)=>u-v)[4]));
}
