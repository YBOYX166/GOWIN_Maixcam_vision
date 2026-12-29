'use strict';
// Run with node test_target_ui.cjs. No browser, camera, network or image arrays.
const test=require('node:test');
const assert=require('node:assert/strict');
const {readFileSync}=require('node:fs');
const {resolve}=require('node:path');
const {runInNewContext}=require('node:vm');
const {crc32}=require('node:zlib');
const studio=resolve(__dirname,'../../../software/host_pc/geometry_v11/studio');
const code=['location-proof.js','target-search.js'].map(f=>readFileSync(resolve(studio,f),'utf8'));

function shot(n,{start=100+n*12,gen=7,dims=[300,137,166],xyz=[50,15,990],reason,moves=0}={}){
  const pixels=id=>Uint8Array.of(id,id>>>8,id>>>16,id>>>24);
  const frames=Array.from({length:8},(_,k)=>{
    const id=(start+k)>>>0;
    return {epoch:99,cal:8,capture_class:42,generation:gen,id,crc:crc32(pixels(id)),
      tick:String((BigInt(start+k)*642512n+9007199254740993n)&0xffffffffffffffffn)};
  });
  const frame={...frames[7]};
  const m={request:String(n).padStart(24,'0'),live:false,origin:'inspection',mode:'target',
    accuracy_verified:false,capture_class:42,frames,frame,rx_generation:gen+3,
    acquisition:{post_trigger:true,motion_restarts:moves},outcome:reason?'rejected':'solid',
    evidence:{solver:'v19_refine',combined:reason||'ok',visibility:'checked',floor_observed:true,
              facets:'ok',used_reference:false,exterior:[{},{}],source:'measured_floor',
              support_policy:'two_walls',motion:1.1,perimeter:{clear:true}},
    box:reason?null:{dims,xyz,accuracy_verified:false}};
  return {packet:{m,raw:pixels(frame.id)}};
}

function setup(...replies){
  const once={},auto={textContent:'自动找箱'},summary={textContent:''},rows=[];
  const log={querySelector:k=>k==='summary'?summary:{
    append:li=>rows.push(li.textContent),replaceChildren:()=>{rows.length=0}}};
  let now=0;
  const timers=new Set();
  const browser={document:{createElement:()=>({})},performance:{now:()=>now},
    setInterval:fn=>{timers.add(fn);return fn},clearInterval:fn=>timers.delete(fn),
    setTimeout:(fn,ms)=>queueMicrotask(()=>{ui.advance(ms);fn()})};
  browser.window=browser;
  code.forEach(js=>runInNewContext(js,browser));
  const ui={available:true,allowed:true,busy:false,fresh:true,once,auto,log,rows,summary,
    shown:[],locks:[],count:0,timers,
    advance(ms){now+=ms;if(now>=this.restoreAt)this.fresh=true;for(const fn of timers)fn()}};
  ui.target=browser.TargetSearch.create({
    once,auto,log,available:()=>ui.available,allowed:()=>ui.allowed,busy:()=>ui.busy,fresh:()=>ui.fresh,
    lock:value=>{ui.locks.push(value);ui.busy=value;ui.target.refresh()},
    show:p=>{ui.shown.push(p);ui.target.stop('newContext')},
    why:k=>k,write:text=>{ui.note=text},
    take:async(mode,valid)=>{
      assert.equal(mode,'target');
      assert.ok(valid()&&ui.busy&&ui.once.disabled&&!ui.auto.disabled);
      ui.count++;
      const item=replies.shift();
      assert.ok(item,'unexpected request');
      return typeof item==='function'?item(ui,valid):item;
    }
  });
  ui.target.refresh();
  return ui;
}

test('global stillness allows a supported roof, never an unsupported single face',async()=>{
  function clean(n){
    const f=shot(n),e=f.packet.m.evidence;
    Object.assign(e,{support_policy:'whole_frame',motion:1,top:'ok',facets:'no_complete_pair'});
    delete e.exterior;
    return f;
  }
  const accepted=setup(clean(1),clean(2));
  await accepted.auto.onclick();
  assert.equal(accepted.shown.length,1);
  assert.match(accepted.rows[1],/全景静止/);
  for(const bad of [{motion:1.01},{top:'rejected'},{source:'unconfirmed'},{perimeter:{clear:false}},
                    {support_policy:'two_walls'},{motion:NaN},{motion:-1},{floor_observed:false}]){
    const f=clean(2);
    Object.assign(f.packet.m.evidence,bad);
    const ui=setup(clean(1),f);
    await ui.auto.onclick();
    assert.equal(ui.shown.length,0);
  }
});

test('capability, archive, other active workflows and single shot',async()=>{
  const one=shot(1),ui=setup(one);
  ui.available=false;ui.target.refresh();
  assert.ok(ui.once.hidden&&ui.auto.hidden&&ui.log.hidden);
  await ui.target.start();
  ui.available=true;ui.allowed=false;ui.target.refresh();
  await ui.auto.onclick();
  ui.allowed=true;ui.busy=true;
  await ui.once.onclick();
  assert.equal(ui.count,0);
  ui.busy=false;
  await ui.once.onclick();
  assert.deepEqual(ui.locks,[true,false]);
  assert.equal(ui.shown[0],one.packet);
  assert.match(ui.note,/仅一次/);
  assert.equal(ui.timers.size,0);
});

test('new batches, ordinary losses and unavailable geometry preserve a pair',async()=>{
  const last=shot(4,{gen:9,dims:[309,142,171],xyz:[62,31,990]});
  const ui=setup(shot(1),{reason:'capture_timeout',peak:7},shot(3,{reason:'missing_views'}),last);
  await ui.auto.onclick();
  assert.equal(ui.count,4);
  assert.deepEqual(ui.shown,[last.packet]);
  assert.match(ui.note,/两次一致/);
  assert.match(ui.summary.textContent,/拒绝 2 组/);
  assert.equal(ui.rows.length,4);
  assert.match(ui.rows[1],/7 帧/);
  assert.match(ui.rows[2],/missing_views/);
});

test('motion and disagreement cannot be skipped to cherry-pick two results',async()=>{
  for(const cut of [{reason:'moved_surface'},shot(2,{reason:'competing_methods'}),
                   shot(2,{xyz:[50,15,1011]}),shot(2,{dims:[309.01,137,166]})]){
    const ui=setup(shot(1),cut,shot(3),shot(4));
    await ui.auto.onclick();
    assert.equal(ui.count,4);
    assert.match(ui.note,/两次一致/);
  }
  const ui=setup(shot(1),shot(2,{moves:1}),shot(3));
  await ui.auto.onclick();
  assert.equal(ui.count,3);
  assert.match(ui.rows[1],/移动/);
});

test('the eighth result is final, even after an earlier success',async()=>{
  const refused={reason:'missing_frames'};
  for(const [last,expected] of [[shot(8,{xyz:[62.01,31,990]}),'两次不符'],
                              [shot(8,{dims:[300,142.01,166]}),'两次不符'],
                              [shot(8,{reason:'unverified_contour'}),'末组未通过']]){
    const ui=setup(...Array(6).fill(refused),shot(7),last);
    await ui.auto.onclick();
    assert.equal(ui.count,8);
    assert.equal(ui.rows.length,8);
    assert.ok(ui.note.includes(expected));
    assert.deepEqual(ui.shown,last.packet.m.box?[last.packet]:[]);
  }
  const ui=setup(...Array(7).fill(refused),shot(8));
  await ui.auto.onclick();
  assert.match(ui.note,/仅一次/);
});

test('duplicate requests, reused frames, clocks, mixed profiles and detached pixels fail closed',async()=>{
  for(const edit of [
    (m,a)=>{m.request=a.request},(m,a)=>{m.frames[0].crc=a.frame.crc},
    (m,a)=>{m.frames[0].id=a.frame.id},m=>{m.frames[3].id++},
    m=>{m.frame.id++},m=>{m.frames[2].generation++},m=>{m.frames[3].tick='0'},
    m=>{m.frames.forEach(f=>f.cal=9);m.frame.cal=9},m=>{m.mode='measure'},
    m=>{m.evidence.visibility='not_confirmed'},m=>{m.box.xyz[0]=NaN},
    (m,a,p)=>{p.raw[0]^=1}
  ]){
    const first=shot(1),bad=shot(2);
    edit(bad.packet.m,first.packet.m,bad.packet);
    const ui=setup(first,bad);
    await ui.auto.onclick();
    assert.equal(ui.count,2);
    assert.equal(ui.shown.length,0);
    assert.match(ui.note,/拒绝 1 组/);
  }
  const ui=setup(shot(1,{start:2**32-4}),shot(2,{start:2**32+6}));
  await ui.auto.onclick();
  assert.match(ui.note,/两次一致/);
});

test('a late completion cannot display, issue another request or unlock a later action',async()=>{
  let release,valid;
  const newer=shot(2);
  const ui=setup((_,check)=>new Promise(resolve=>{release=resolve;valid=check}),newer);
  const pending=ui.auto.onclick();
  assert.equal(ui.target.running,true);
  await ui.auto.onclick();
  assert.equal(valid(),false);
  await ui.once.onclick();
  release(shot(1));
  await pending;
  assert.equal(ui.shown.length,1);
  assert.equal(ui.shown[0],newer.packet);
  assert.deepEqual(ui.locks,[true,false,true,false]);
  assert.equal(ui.count,2);
  assert.match(ui.note,/仅一次/);
});

test('source changes, offline camera, and the global clock revoke the current attempt',async()=>{
  for(const halt of [ui=>{ui.allowed=false;ui.advance(100)},ui=>{ui.available=false;ui.advance(100)},
                     ui=>{ui.fresh=false;ui.advance(100);ui.advance(1000)},ui=>ui.advance(25000)]){
    const ui=setup(shot(1),state=>{halt(state);return shot(2)});
    await ui.auto.onclick();
    assert.equal(ui.count,2);
    assert.equal(ui.shown.length,0);
    assert.deepEqual(ui.locks,[true,false]);
    assert.equal(ui.timers.size,0);
  }
  const ui=setup(shot(1),{reason:'camera_offline'});
  await ui.auto.onclick();
  assert.equal(ui.count,2);
  assert.equal(ui.shown.length,0);
});

test('a gap cannot launch a new group or publish a still until fresh live input returns',async()=>{
  for(const restoreAt of [300,Infinity]){
    for(const final of [false,true]){
      const gap=state=>{state.fresh=false;state.restoreAt=restoreAt;return shot(final?2:1)};
      const ui=final?setup(shot(1),gap):setup(gap,shot(2));
      await ui.auto.onclick();
      if(Number.isFinite(restoreAt)){
        assert.equal(ui.count,2);
        assert.equal(ui.shown.length,1);
        assert.match(ui.note,/两次一致/);
      }else{
        assert.equal(ui.count,final?2:1);
        assert.equal(ui.shown.length,0);
        assert.match(ui.note,/实时画面已中断/);
      }
      assert.equal(ui.timers.size,0);
    }
  }
});

// Execute the production lock, request loop and click handlers together. Only
// their surrounding screen and HTTP transport are replaced by in-memory fakes.
const page=readFileSync(resolve(studio,'studio.js'),'utf8');
function excerpt(begin,end){
  const i=page.indexOf(begin),j=page.indexOf(end,i+begin.length);
  assert.ok(i>=0&&j>i);
  return page.slice(i,j);
}
function station(...replies){
  const buttons={},calls=[],shown=[],summary={},rows=[];
  const $=id=>buttons[id]??={textContent:id,addEventListener(name,fn){this[name]=fn}};
  $('targetLog').querySelector=k=>k==='summary'?summary:{
    append:li=>rows.push(li.textContent),replaceChildren:()=>{rows.length=0}};
  const site={document:{createElement:()=>({})},addEventListener(){},$,performance:{now:()=>0},
    setInterval,clearInterval,client:{physical:true,catalog:true,target_available:true},
    archive:false,snapshot:false,frozen:false,busy:false,cloud:false,trial:null,
    front:null,turning:null,repeatState:null,currentLive:()=>!site.archive,canRotate:()=>true,
    when:()=>0,wait:async()=>{},why:k=>k,write:t=>{site.note=t},set(){},dropRepeat(){},
    back(){site.returned=true},inspectDisplay:p=>shown.push(p),
    request:async(path,opts)=>{
      calls.push({path,opts});
      assert.ok(replies.length,'unexpected '+path);
      const next=replies.shift();
      return typeof next==='function'?next(site):next;
    }};
  site.window=site;
  code.forEach(js=>runInNewContext(js,site));
  runInNewContext(excerpt(' function lock(t){',' function confirmPose(){')+
    excerpt(' async function take(mode,', " $('measure').onclick=")+
    '\nwindow.actions={submit,take,targetSearch}',site);
  site.actions.targetSearch.refresh();
  return {site,buttons,calls,shown,rows};
}

test('shared request path publishes only a matching observation, never a turn receipt',async()=>{
  const response=shot(11),request=response.packet.m.request;
  const ui=station({m:{phase:'running',request,step:'verify'}},
                   {m:{phase:'ready',has_report:true,request}},response.packet);
  await ui.buttons.targetOnce.onclick();
  assert.deepEqual(ui.calls.map(c=>c.path),['/do/target','/state','/observation?id='+request]);
  assert.equal(ui.calls[0].opts.method,'POST');
  assert.deepEqual(Object.keys(ui.calls[0].opts.headers),[]);
  assert.deepEqual(ui.shown,[response.packet]);
  assert.equal(ui.site.busy,false);
  for(const problem of [{request:'other'},{live:true},{mode:'measure'},{origin:'development'}]){
    const bad={...response.packet,m:{...response.packet.m,...problem}};
    const refused=station({m:{phase:'ready',has_report:true,request}},bad);
    await refused.buttons.targetOnce.onclick();
    assert.equal(refused.shown.length,0);
    assert.equal(refused.calls.length,2);
    assert.equal(refused.site.busy,false);
  }
});

test('changing source during a wait or poll cannot trigger another HTTP request',async()=>{
  const pending={m:{phase:'running',request:'first',step:'verify'}};
  const duringWait=station(pending);
  duringWait.site.wait=async()=>duringWait.buttons.archive.click();
  await duringWait.buttons.targetAuto.onclick();
  assert.equal(duringWait.calls.length,1);
  const duringPoll=station(pending,site=>{
    site.archive=true;
    return {m:{phase:'ready',has_report:true,request:'first'}};
  });
  await duringPoll.buttons.targetAuto.onclick();
  assert.equal(duringPoll.calls.length,2);
  assert.equal(duringPoll.shown.length,0);
  const changed=station(pending,{m:{phase:'ready',has_report:true,request:'other'}});
  await changed.buttons.targetAuto.onclick();
  assert.equal(changed.calls.length,2);
  assert.match(changed.rows[0],/任务已变更/);
});

test('legacy submit keeps its modes, front token, reference return and clear action',async()=>{
  for(const mode of ['measure','first','adjacent','reference']){
    const {packet}=shot(1);
    packet.m.mode=mode;
    const ui=station({m:{phase:'ready',request:packet.m.request,has_report:true}},packet);
    ui.site.front='front';
    await ui.site.actions.submit(mode);
    assert.equal(ui.calls[0].path,'/do/'+mode);
    assert.equal(ui.calls[0].opts.headers['X-Front'],mode==='adjacent'?'front':undefined);
    assert.deepEqual(ui.shown,[packet]);
    assert.equal(!!ui.site.returned,mode==='reference');
    assert.equal(ui.site.busy,false);
  }
  const ui=station({m:{phase:'idle'}});
  ui.site.front='front';
  await ui.site.actions.submit('clear');
  assert.equal(ui.site.front,null);
  assert.equal(ui.calls.length,1);
  assert.equal(ui.shown.length,0);
});
