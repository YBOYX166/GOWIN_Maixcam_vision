// Opt-in offline lifecycle load for mock_present.cjs only. No studio protocol,
// real frames, GPU overrides, workbench ports or HTTP access off loopback.
'use strict';
const http=require('node:http');
const assert=require('node:assert/strict');
const frameBytes=2304*1024;

function draw(){
  const g=document.getElementById('left').getContext('2d',{alpha:false});
  const gl=document.getElementById('right').getContext('webgl2',{alpha:false});
  if(!gl)throw Error('WebGL2 unavailable');
  const program=gl.createProgram();
  function shader(kind,source){
    const s=gl.createShader(kind);
    gl.shaderSource(s,'#version 300 es\n'+source);
    gl.compileShader(s);
    if(!gl.getShaderParameter(s,gl.COMPILE_STATUS))throw Error('shader');
    gl.attachShader(program,s);
    gl.deleteShader(s);
  }
  shader(gl.VERTEX_SHADER,'void main(){gl_Position=vec4(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.,0.,1.);}');
  shader(gl.FRAGMENT_SHADER,'precision highp float;out vec4 c;uniform sampler2D tex;'+
    'void main(){c=texelFetch(tex,ivec2(gl_FragCoord.xy),0);}');
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error('link');
  gl.useProgram(program);
  gl.bindTexture(gl.TEXTURE_2D,gl.createTexture());
  gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.NEAREST);
  gl.texStorage2D(gl.TEXTURE_2D,1,gl.RGBA8,640,480);
  let frozen=false,seen=0,bytes=0,failed=false;
  const abort=new AbortController();
  document.getElementById('hold').onclick=()=>{frozen=true;abort.abort()};
  window.studioStatus=()=>({frozen,seen,bytes,failed});
  const read=()=>fetch('/pixels',{cache:'no-store',signal:abort.signal}).catch(()=>null);
  async function stream(){
    let next=read();
    while(!frozen){
      const response=await next;
      if(frozen)break;
      if(!response?.ok)throw Error('stream');
      next=read();  // One outstanding prefetch while copying this payload.
      const data=await response.arrayBuffer();
      if(frozen)break;
      bytes+=data.byteLength;
      const rows=new Uint8ClampedArray(data,0,4*640*480);
      g.putImageData(new ImageData(rows,640,480),0,0);
      gl.texSubImage2D(gl.TEXTURE_2D,0,0,0,640,480,gl.RGBA,gl.UNSIGNED_BYTE,
        new Uint8Array(data,0,rows.length));
      gl.drawArrays(gl.TRIANGLES,0,3);
      if(gl.isContextLost())throw Error('context');
      seen++;
    }
  }
  stream().catch(()=>{if(!frozen)failed=true});
}

module.exports=async function open(tab){
  assert(process.env.PG200_EXIT_STREAM==='1'&&process.env.PG200_CLIENT_GATE==='1');
  const bytes=Buffer.alloc(frameBytes,0x94);
  const html='<button id="hold">Pause</button><canvas id="left" width="640" height="480"></canvas>'+
    '<canvas id="right" width="640" height="480"></canvas><script>('+draw.toString()+')()</script>';
  let due=0,active=0;
  const listener=http.createServer((req,res)=>{
    res.setHeader('Cache-Control','no-store');
    if(req.url==='/'){
      res.setHeader('Content-Type','text/html');
      res.setHeader('Content-Security-Policy',"default-src 'none'; script-src 'unsafe-inline'; connect-src 'self'");
      return res.end(html);
    }
    if(req.url!=='/pixels'){res.statusCode=404;return res.end()}
    const now=performance.now();
    due=Math.max(now,due+1000/42);
    active++;
    const timer=setTimeout(()=>{
      res.writeHead(200,{'Content-Type':'application/octet-stream','Content-Length':frameBytes});
      res.end(bytes);
    },Math.max(0,due-now));
    res.once('close',()=>{clearTimeout(timer);active--});
  });
  await new Promise((resolve,reject)=>{
    listener.once('error',reject);
    listener.listen(0,'127.0.0.1',resolve);
  });
  listener.unref();
  tab.once('close',()=>listener.close());
  await tab.goto('http://127.0.0.1:'+listener.address().port+'/');
  await tab.waitForFunction(()=>window.studioStatus?.().seen>1,null,{timeout:7000});
  return async ms=>{
    const start=performance.now();
    const before=await tab.evaluate(()=>window.studioStatus());
    await new Promise(resolve=>setTimeout(resolve,ms));
    const end=await tab.evaluate(()=>window.studioStatus());
    const elapsed=performance.now()-start,frames=end.seen-before.seen,size=end.bytes-before.bytes;
    console.log('synthetic-only',Math.round(elapsed),frames,size,active);
    assert(!end.failed&&!end.frozen&&size===frames*frameBytes&&elapsed>=ms&&frames>=ms*.015);
  };
};
