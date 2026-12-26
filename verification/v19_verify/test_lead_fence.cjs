// Deterministic transport, task and refresh ordering. No browser, sockets or captures.
'use strict';
const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
const source=fs.readFileSync(path.join(__dirname,'../../software/host_pc/geometry_v11/studio/studio.js'),'utf8');
function section(a,b){
  const i=source.indexOf(a), j=source.indexOf(b,i+1);
  assert(i>=0&&j>i,'missing production reader section');
  return source.slice(i,j);
}
const code=new vm.Script([
  "'use strict';",
  "let archive=false,cloud=false,snapshot=false,frozen=false,shown=null,last='',client={physical:true};",
  section('let generation=', 'const canvas='),
  section('const headers=', 'const colors='),
  section('function offline(', 'function freeze('),
  section('function currentLive(', 'setInterval(()=>'),
  section("document.addEventListener('visibilitychange'",'function dialog('),
  'function show(p){shown=p;draws.push(p.m.frame.id)}',
  'function clear(){shown=null}',
  'globalThis.api={tick,transport,pause(){frozen=true;newContext()},resume(){frozen=false},',
  '  delayExpiry(){clearTimeout(expiryTimer)},',
  '  state:()=>({id:shown?.m.frame.id,last,seen,accepted,generation,pending:ctrl.size,',
  '    fenced:!!paintTurn,wait:lastFrameTimes?.[3],verifyFailures,age:age()})};'
].join('\n'));
const flush=()=>new Promise(resolve=>setImmediate(resolve));
const key=id=>id.toString(16).padStart(8,'0')+'-0000000000000001-0000002a';
function mock(lead=true){
  let now=1000, serial=0, visibility, closed=0;
  const timers=new Map(), raf=new Map(), draws=[], reads=[], messages=[];
  function later(fn,ms,...args){
    timers.set(++serial,{time:now+ms,fn,args});
    return serial;
  }
  async function step(ms=0){
    const end=now+ms;
    for(let n=0;n<80;n++){
      await flush();
      const first=[...timers].sort((a,b)=>a[1].time-b[1].time)[0];
      if(!first||first[1].time>end){now=end;return}
      const [id,{time,fn,args}]=first;
      now=time;timers.delete(id);fn(...args);
    }
    throw Error('timer loop');
  }
  function fetch(url,{signal}){
    let header,body;
    const result=new Promise(ok=>{header=ok}),payload=new Promise(ok=>{body=ok});
    reads.push({url,signal,
      advertise(id){header({ok:true,status:200,arrayBuffer:()=>payload,
        headers:{get:k=>k==='content-type'?'application/octet-stream':key(id)}})},
      send(id,age_ms=6){this.advertise(id);body({raw:true,m:{origin:'hardware',live:true,
        frame:{id,crc:42,epoch:99},key:key(id),tracking:{stable:true},age_ms,held_ms:0}})},
      reset(){header({ok:true,status:200,headers:{get:()=> 'application/json'},
        json:async()=>({live:false,origin:'hardware'})})},
      empty(){header({ok:true,status:204})}
    });
    return result;
  }
  class MessageChannel{
    constructor(){
      this.port1={close(){closed++}};
      // Deliberately allow an already queued callback to arrive after close.
      this.port2={close(){closed++},postMessage:()=>messages.push(this.port1.onmessage)};
    }
  }
  const document={hidden:false,addEventListener:(kind,fn)=>{assert.equal(kind,'visibilitychange');visibility=fn}};
  const ctx=vm.createContext({fetch,draws,MessageChannel,AbortController,DOMException,document,
    setTimeout:later,clearTimeout:id=>timers.delete(id),performance:{now:()=>now},
    requestAnimationFrame:fn=>{raf.set(++serial,fn);return serial},cancelAnimationFrame:id=>raf.delete(id),
    config:new URLSearchParams('pipeline=1&lead='+Number(lead)),canvas:{classList:{contains:()=>false}},
    $:()=>({open:false}),set(){},status(){},FramePacket:{decode(p,advance){advance?.(p.m);return p}}
  });
  code.runInContext(ctx);
  void ctx.api.tick();
  return {...ctx.api,draws,reads,step,raf,messages,closed:()=>closed,
    visible(value){document.hidden=!value;visibility()},
    async refresh(){
      const pending=[...raf.values()];raf.clear();
      for(const fn of pending){fn(now);await flush()}
      // Observe AFTER microtasks in the same rendering opportunity.
      return ctx.api.state().id;
    },
    async task(){assert(messages.length);messages.shift()();await flush()}
  };
}
async function burst(){
  const f=mock(),r=f.reads;
  r[0].advertise(0xffffffff);await f.step();
  assert(r[1].url.includes('after='+key(0xffffffff)));
  r[1].send(0);await f.step();
  assert.equal(r.length,2);assert.equal(f.state().seen,0);
  r[0].send(0xffffffff);await f.step();
  assert.deepEqual(f.draws,[0xffffffff]);assert.equal(r.length,3);
  assert(r[2].url.includes('after='+key(0)));
  r[2].send(1);await f.step(7);
  assert.equal(r.length,3,'an unarmed successor cannot spawn another read');
  assert.equal(await f.refresh(),0xffffffff);
  await f.task();
  assert.equal(f.state().wait,7);assert.equal(f.state().age,13);
  assert.deepEqual(f.draws,[0xffffffff,0]);
  assert.equal(r.length,4);
  await f.step(7);assert.equal(await f.refresh(),0);
  await f.task();assert.equal(await f.refresh(),1);
  assert.deepEqual(f.draws,[0xffffffff,0,1]);assert.equal(f.closed(),4);
  assert.equal(f.state().seen,3);assert.equal(f.state().accepted,3);
  assert.equal(f.state().fenced,false);
  // No contention requires no wait and no additional message.
  r[3].send(2);await f.step();assert.equal(f.state().id,2);assert(!f.messages.length);
}
async function pair(){
  const f=mock();
  f.reads[0].send(41);await f.step();
  f.reads[1].send(42);await f.step();
  assert.deepEqual(f.draws,[41]);assert.equal(f.state().pending,1);
  return f;
}
async function revoke(){
  for(const action of ['reset','pause','hide']){
    const f=await pair(),r=f.reads;
    assert.equal(await f.refresh(),41);
    if(action==='reset')r[2].reset();
    if(action==='pause')f.pause();
    if(action==='hide')f.visible(false);
    await f.step();
    if(action!=='reset')assert(r[2].signal.aborted);
    assert.equal(f.state().pending,0);assert.equal(f.closed(),2);
    assert.equal(f.state().fenced,false);
    if(action==='reset')assert.equal(f.state().id,undefined);
    if(action==='pause')f.resume();
    if(action==='hide')f.visible(true);
    await f.step(6);
    assert(r[3].url.includes('after=&lead=1'));
    r[3].send(88);await f.step();
    await f.task();
    assert.deepEqual(f.draws,[41,88]);assert.equal(f.state().fenced,true);
  }
}
async function suspended(){
  for(const stalledTimer of [false,true]){
    const f=await pair(),r=f.reads;
    if(stalledTimer)f.delayExpiry();
    await f.step(218);
    assert.equal(f.raf.size,0);assert.equal(f.state().id,undefined);
    assert.equal(f.transport.withdrawn,1);assert(r[2].signal.aborted);
    r[2].send(43);r[3].send(77);await f.step();
    assert.deepEqual(f.draws,[41,77]);assert.equal(f.state().verifyFailures,0);
  }
}
async function expiredOrRejected(){
  const f=mock(),r=f.reads;
  r[0].send(3);await f.step();
  r[1].send(4,210);await f.step(8);
  assert.equal(await f.refresh(),3);await f.task();await f.step();
  assert.equal(f.transport.discarded,1);assert.equal(f.state().age,14);
  assert(r[2].signal.aborted);assert(r[3].url.includes('after='+key(3)));
  r[3].empty();await f.step();assert.equal(f.state().id,3);
  r[4].advertise(7);r[4].send(8);await f.step();
  assert.equal(f.state().verifyFailures,1);assert(r[5].signal.aborted);
  assert.deepEqual(f.draws,[3]);
}
async function ordinary(){
  const f=mock(false);
  f.reads[0].send(1);await f.step();f.reads[1].send(2);await f.step();
  assert.deepEqual(f.draws,[1,2]);assert.equal(f.raf.size,0);
  assert.equal(f.messages.length,0);assert.equal(f.state().fenced,false);
}
(async()=>{
  await burst();await revoke();await suspended();await expiredOrRejected();await ordinary();
  console.log('PASS lead fence: cold start, wrap, single successor, refresh order, reset, pause, hidden, expiry, integrity, ordinary pipeline');
})().catch(error=>{console.error(error);process.exitCode=1});
