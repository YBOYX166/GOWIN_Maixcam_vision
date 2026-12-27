// Run the page's real parser, queue, renderer, text updates and ACKs.
// Only the socket, canvas destination and elapsed time are simulated.
'use strict';
const assert = require('node:assert/strict');
const vm = require('node:vm');
const input = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const N = 1280 * 720;

function boot(mode) {
  let now = 0, sock, timer, queue = [], last = -1;
  const elements = new Map(), ack = [], pixels = [], events = {};
  const element = id => {
    if (!elements.has(id)) elements.set(id, {textContent:''});
    return elements.get(id);
  };
  const canvas = {
    classList:{add(){}, remove(){}},
    getContext(){return {
      createImageData(w,h){return {data:new Uint8ClampedArray(w*h*4)};},
      putImageData(p){pixels.push(p.data[0]);}
    };}
  };
  const fake = {
    document: {getElementById:element,querySelector:()=>canvas,hidden:false,
      body:{dataset:{}},addEventListener(key,f){events[key]=f;}},
    WebSocket: class {
      constructor(){this.readyState=1; sock=this;}
      send(x){ack.push(JSON.parse(x));}
      close(){this.readyState=3;}
    },
    location:{host:'localhost',pathname:'/'},performance:{now:()=>now},
    addEventListener(k,f){events[k]=f;},requestAnimationFrame(fn){queue.push(fn);},
    setTimeout(fn,ms){timer={fn,t:now+ms};return 1;},clearTimeout(){timer=null;},
    console: {error(e){throw e;}}
  };
  vm.runInNewContext(input[mode], fake);
  const push = data=>sock.onmessage({data});
  push(JSON.stringify({age_ms:120,synthetic:true}));
  push(new ArrayBuffer(1024));
  for(let i=0;i<7;++i)push('[0]');
  function advance(at) {
    assert.ok(at>=last);
    now=last=at;
    if(timer && timer.t<=now){const cb=timer.fn;timer=null;cb();}
  }
  function tick(at) {
    advance(at);
    const calls=queue;
    queue=[];
    for(const f of calls) f(at);
  }
  function send(seq, state, at=(seq-1)*24) {
    advance(at);
    if(mode==='packed'){
      const frame=Uint8Array.from(Buffer.from(input.frames[seq+'-'+state],'base64'));
      return push(frame.buffer);
    }
    const data=new ArrayBuffer(52+N);
    const h=new DataView(data);
    new Uint8Array(data,0,4).set([79,80,50,48]);
    for(const [key,value] of [[4,1280],[8,720],[12,seq],[40,12|state],[44,1],[48,N]])
      h.setUint32(key,value,true);
    h.setBigUint64(16,BigInt(seq)*648000n,true);
    h.setFloat64(32,(seq-1)*.024,true);
    new Uint8Array(data,52).fill(seq);
    push(data);
  }
  tick(0);
  assert.deepEqual(ack.pop(),['ready']);
  assert.equal(pixels.pop(),12);
  const labels=()=>Array.from(fake.__pg200DrawLabels,r=>Array.from(r));
  const state=()=>element('state').textContent;
  const results=()=>ack.filter(row=>typeof row[0]==='number').map(r=>[r[0],r[1],r[4]]);
  function hide(yes,at) {advance(at);fake.document.hidden=yes;events.visibilitychange();}
  return {tick,send,hide,labels,state,pixels,results};
}

for(const mode of ['plain','packed']) {
  for(const [from,to] of [[0,3],[1,3],[0,1]]) {
    const t=boot(mode);
    t.send(1,from);t.tick(2);
    t.send(2,to);t.tick(35);
    const promoted=t.state();
    t.send(3,0);const withdrawn=t.state();
    t.tick(51.7);t.tick(68.4);t.tick(85.1);
    const seen=t.labels().map(a=>a[3]);
    console.log(mode,from,'->',to,'-> 0',JSON.stringify(seen),JSON.stringify(t.results()));
    assert.deepEqual(seen,[from,to,0]);
    assert.match(promoted,to===3?/三次历史/:/当前姿态/);
    assert.match(withdrawn,/未确认/);
    assert.deepEqual(t.pixels,[1,2,3]);
    assert.deepEqual(t.results().map(a=>a.slice(0,2)),[[1,'draw'],[2,'draw'],[3,'draw']]);
    assert.equal(t.results()[1][2],35);
  }
  { // The event loop got no opportunity to present the positive exposure.
    const t=boot(mode);
    t.send(1,0);t.tick(2);t.send(2,3);t.send(3,0);t.tick(50);t.tick(75);
    assert.deepEqual(t.labels().map(a=>a[3]),[0,0,0]);
    assert.equal(t.labels()[1][4],false);
    assert.deepEqual(t.pixels,[1,2,3]);
  }
  { // No positive claim from a frame that missed its 120 ms limit.
    const t=boot(mode);
    t.send(1,0);t.tick(2);t.send(2,3);t.tick(146);
    assert.deepEqual(t.results()[1].slice(0,2),[2,'late']);
    assert.equal(t.labels().length,1);
    assert.doesNotMatch(t.state(),/通过复查/);
  }
  { // Stable frames keep their original schedule. Hide also drains the queue.
    const t=boot(mode);
    t.send(1,3);t.tick(2);t.send(2,3);t.tick(35);
    assert.equal(t.labels().length,1);
    t.tick(42);t.send(3,3);t.hide(true,49);t.hide(false,50);t.tick(54);
    assert.deepEqual(t.results()[2].slice(0,2),[3,'hidden']);
    assert.doesNotMatch(t.state(),/通过复查/);
    assert.deepEqual(t.pixels,[1,2]);
  }
}
console.log('PASS promotion, immediate withdrawal, stale/hidden, ordinary pacing');
