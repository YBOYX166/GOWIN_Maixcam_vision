// Node-only synthetic VGA E99 wire decoder. No camera, server or browser.
// Optional --bench reports local CPU time, never an estimate of display FPS.
'use strict';
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {crc32}=require('node:zlib');
const app=path.resolve(__dirname,'../../software/host_pc/geometry_v11/studio');
const read=file=>fs.readFileSync(path.join(app,file),'utf8');

// Previous production slice-by-eight checksum, for an independent A/B path.
const table=[Uint32Array.from({length:256},(_,n)=>{
  for(let j=0;j<8;j++)n=(n>>>1)^((n&1)?0xedb88320:0);
  return n>>>0;
})];
for(let i=1;i<8;i++)table.push(table[i-1].map(x=>(x>>>8)^table[0][x&255]));
function oldCRC(bytes){
  const [a,b,c,d,e,f,g,h]=table;
  let crc=-1,k=0;
  for(;k+7<bytes.length;k+=8){
    crc=h[(crc^bytes[k])&255]^g[((crc>>>8)^bytes[k+1])&255]^
      f[((crc>>>16)^bytes[k+2])&255]^e[(crc>>>24)^bytes[k+3]]^
      d[bytes[k+4]]^c[bytes[k+5]]^b[bytes[k+6]]^a[bytes[k+7]];
  }
  for(;k<bytes.length;k++)crc=(crc>>>8)^a[(crc^bytes[k])&255];
  return (crc^-1)>>>0;
}
function decoder(legacy){
  // The scripts use window globals. Keep both validators live without mutating
  // the process global, copying the input or using a slow VM cross-context call.
  const w={};
  if(legacy)w.LocatorProof={checksum:oldCRC};
  else new Function('window',read('location-proof.js'))(w);
  new Function('window','LocatorProof',read('xyz.js'))(w,w.LocatorProof);
  new Function('window','XYZSlots',read('frame-packet.js'))(w,w.XYZSlots);
  return {checksum:w.LocatorProof.checksum,decode:w.FramePacket.decode};
}
const legacy=decoder(true),current=decoder(false);
const N=640*480*7,slots=1599*8,P=slots*8;
const cam={fx:622,fy:622,cx:319.25,cy:241.75,d_cx:0,baseline_mm:30.4};
function build(mode){
  const raw=new Uint8Array(N),xyz=new Uint8Array(P),v=new DataView(xyz.buffer);
  for(let k=0;k<N;k+=7){
    for(let b=0;b<4;b++)raw[k+b]=(k*131+(k>>6)*79+117*b)&255;
  }
  const probes=[9,15,3,21];
  let valid=0;
  for(let j=0;j<slots;j++){
    const t=j*8;
    if(mode==='empty'||(mode==='mixed'&&j%5===0)){xyz[t]=255;continue}
    const best=j%4,pos=j*24+probes[best],d=128+((j*1777)%6016);
    const flag=mode==='mixed'&&j%3===0?194:195;
    for(let n=0;n<4;n++){
      const k=(j*24+probes[n])*7,q=n===best?d:1000;
      raw[k+4]=q&255;raw[k+5]=q>>>8;raw[k+6]=n===best?flag:2;
    }
    const f=cam.baseline_mm*64/d;
    xyz[t]=pos%192;xyz[t+1]=flag;
    v.setInt16(t+2,Math.round(4*f*(pos%640-cam.cx)));
    v.setInt16(t+4,Math.round(4*f*(Math.floor(pos/640)-cam.cy)));
    v.setUint16(t+6,Math.round(4*f*cam.fx));
    valid++;
  }
  const crc=crc32(raw),id=1234;
  const m={frame:{epoch:99,id,crc},live:true,origin:'hardware',age_ms:1,
    key:'000004d2-0000000000000001-'+crc.toString(16).padStart(8,'0'),
    cam,accuracy_verified:false,surface:{available:false,elapsed_ms:0},
    xyz8:{version:1,slots,frame:id,valid,raw_crc:crc,crc:crc32(xyz)}};
  return {m,raw,xyz};
}
function pack({m,raw,xyz},pad=0){
  const meta=Buffer.from(JSON.stringify(m)+' '.repeat(pad));
  const buf=new ArrayBuffer(4+meta.length+N+P),u=new Uint8Array(buf);
  new DataView(buf).setUint32(0,meta.length,true);
  u.set(meta,4);u.set(raw,4+meta.length);u.set(xyz,buf.byteLength-P);
  return buf;
}
function same(a,b){assert.equal(Buffer.compare(a,b),0,'wire bytes changed')}
const dense=build('dense'),mixed=build('mixed'),empty=build('empty');
let checks=0,valid=0,refused=0;
const lengths=[...Array.from({length:81},(_,i)=>i),129,1023,2049,65535,P-3,P,N-31];
for(let j=0;j<24;j++)for(const n of lengths){
  const bytes=dense.raw.subarray(j,j+n),want=crc32(bytes);
  assert.equal(current.checksum(bytes),want);
  assert.equal(legacy.checksum(bytes),want);
  checks++;
}
for(const payload of [dense,mixed,empty])for(const pad of [0,1,2,3,7,13,23,2131]){
  const input=pack(payload,pad);
  const got=current.decode(input),was=legacy.decode(input);
  assert.deepEqual(got.m,payload.m);
  assert.deepEqual(got.m,was.m);
  assert.equal(got.raw.buffer,input);
  assert.equal(got.xyz.v.buffer,input);
  same(got.raw,payload.raw);
  same(new Uint8Array(input,got.xyz.v.byteOffset,got.xyz.v.byteLength),payload.xyz);
  assert.deepEqual({...got.xyz,v:null},{...was.xyz,v:null});
  assert.equal(got.xyz.count,payload.m.xyz8.valid);
  valid++;
}
function reject(input){
  function reason(path){
    try{path.decode(input)}catch(e){return [e.name,e.message]}
    assert.fail('bad packet accepted');
  }
  assert.deepEqual(reason(current),reason(legacy));
  refused++;
}
const packet=pack(dense);
for(const n of [0,1,3,4,1024,packet.byteLength-P,packet.byteLength-1])reject(packet.slice(0,n));
const rawStart=packet.byteLength-P-N;
for(const n of [0,1,2,3,4,5,6,7,11,15,16,19,23,24,25,1029,N-1,N,N+1,N+15,N+P-1]){
  const bad=packet.slice(0);
  new Uint8Array(bad)[rawStart+n]^=1;
  reject(bad);
}
// Matching recomputed data checksums must not bypass independent slot geometry.
for(const [data,offset] of [[dense,0],[dense,1],[dense,3],[dense,5],[dense,7],[empty,1]]){
  const xyz=data.xyz.slice();
  xyz[offset]^=8;
  reject(pack({raw:data.raw,xyz,m:{...data.m,xyz8:{...data.m.xyz8,crc:crc32(xyz)}}}));
}
for(const edit of [{frame:1233},{version:2},{valid:0},{slots:1599},{raw_crc:1},{crc:1}])
  reject(pack({...dense,m:{...dense.m,xyz8:{...dense.m.xyz8,...edit}}}));
console.log('PASS',checks,'reference CRCs,',valid,'byte-exact packets,',refused,'matching refusals');

if(process.argv.includes('--bench')){
  const packets=[packet,pack(mixed,1),pack(dense,2),pack(mixed,3)];
  const work=[
    ['checksum.both',f=>p=>f.checksum(p.raw)^f.checksum(p.xyz)],
    ['decode',f=>p=>f.decode(p.input).xyz.supported]
  ];
  const sets=packets.map(input=>({input,raw:new Uint8Array(input,input.byteLength-P-N,N),
    xyz:new Uint8Array(input,input.byteLength-P,P)}));
  for(const [name,make] of work){
    const ops=[make(legacy),make(current)],timings=[[],[]];
    for(let j=-32;j<96;j++){
      const out=[],data=sets[j&3];
      for(const idx of (j&4)?[0,1]:[1,0]){
        const start=performance.now();
        out[idx]=ops[idx](data);
        if(j>=0)timings[idx].push(performance.now()-start);
      }
      assert.equal(out[0],out[1]);
    }
    const stats=timings.map(ts=>{
      ts.sort((a,b)=>a-b);
      return [.5,.95].map(q=>+ts[Math.ceil(q*ts.length)-1].toFixed(3));
    });
    console.log(name,'Node synthetic [P50, P95] ms', {legacy:stats[0],current:stats[1]});
  }
}
