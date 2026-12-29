'use strict';
// No browser, device or network. Drive the actual embedded script, including
// saved state, seek/play, both withdrawals and the final empty background.
const assert=require('node:assert/strict');
const {runInNewContext}=require('node:vm');
const {load,audit,fragment}=require('./inspect.cjs');

function inspect(html,width,full) {
  assert.doesNotMatch(html,/__PG20_|fetch\(|XMLHttpRequest|WebSocket|<iframe|<script\s+src|<html|\\n|\\"/i);
  const [,raw]=html.match(/data-events>([^<]+)<\/script>/);
  const {rows,sampled}=JSON.parse(raw);
  assert.equal(sampled,!full);
  assert.ok(full?rows.length===1178:rows.length<500);
  let drawing=0,pixels=0,frame=null,saved=null,now=0;
  const nodes={},listeners={},buttons=[];
  const height=width>500?310:215;
  const ctx={
    setTransform(){}, clearRect(){drawing=0; pixels=0},
    moveTo(){},lineTo(){},stroke(){drawing++},closePath(){},setLineDash(){},
    fill(){},beginPath(){},fillText(){},fillRect(){},
    arc(x,y,r){
      assert.ok(x>=r&&y>=r&&x<=width-r&&y<=height-r,'clipped point');
      ++pixels;
    }
  };
  for(const [,key] of html.matchAll(/\bdata-([a-z]+)(?=[ =>])/g)){
    const el={setAttribute(k,v){this[k]=v}};
    if(key==='jump')buttons.push(el);
    else nodes[key]=el;
  }
  nodes.events.textContent=raw;
  for(const k of ['scene','tape']){
    nodes[k].getContext=()=>k==='scene'?ctx:{...ctx,clearRect(){}};
    nodes[k].getBoundingClientRect=()=>({width,height:k==='scene'?height:19});
  }
  const root={
    querySelector(s){const el=nodes[s.slice(6,-1)];assert.ok(el,s);return el},
    querySelectorAll(s){assert.equal(s,'[data-jump]');return buttons}
  };
  assert.equal(buttons.length,5);
  const window={
    devicePixelRatio:1.5,matchMedia(){return {addEventListener(){}}},
    openai:{setWidgetState(s){saved=s.modelContent.replayExposure;return Promise.resolve()}},
    addEventListener(k,fn){listeners[k]=fn}
  };
  const api={
    window,document:{getElementById(id){assert.ok(html.includes('id="'+id+'"'));return root}},
    getComputedStyle:()=>({getPropertyValue:x=>x}),atob,
    requestAnimationFrame(cb){frame=cb;return 1},cancelAnimationFrame(){frame=null},
    performance:{now:()=>now}, ResizeObserver:class{constructor(f){this.cb=f} observe(){this.cb()}}
  };
  runInNewContext(html.match(/<script>([\s\S]*?)<\/script>/)[1],api,{timeout:4000});
  assert.equal(saved,null);
  assert.equal(nodes.state.textContent,'三视角重建');
  assert.equal(pixels,8);
  assert.ok(drawing>=12);
  for(const [i,k] of [0,0,1,2,4].entries()){
    const row=rows.find(a=>a[0]>(i===0?539:557)&&a[3]===k);
    buttons[i].onclick();
    assert.equal(saved,row[0]);
    assert.equal(buttons[i]['aria-pressed'],'true');
    if(!k){assert.equal(pixels,0);assert.match(nodes.message.textContent,/已清空/)}
    else if(k<3){assert.ok(pixels>0);assert.match(nodes.message.textContent,/未确认三边/)}
    else assert.match(nodes.message.textContent,/mm/);
  }
  nodes.play.onclick();
  assert.equal(nodes.play.textContent,'暂停');
  now+=1000;
  frame(now);
  assert.ok(rows[nodes.pos.value][0]>=540);
  nodes.play.onclick();
  assert.equal(frame,null);
  for(let i=0;i<rows.length;i++){
    nodes.pos.value=i;nodes.pos.oninput();
    assert.equal(pixels,rows[i][4].length/8);
  }
  nodes.pos.onchange();
  assert.equal(saved,1180);
  const restore=n=>listeners['openai:set_globals']({detail:{globals:{widgetState:{modelContent:{replayExposure:n}}}}});
  restore(540);assert.equal(pixels,0);
  restore(539);assert.equal(nodes.state.textContent,'三视角重建');
  assert.equal(saved,1180);
  console.log('OK',width,rows.length,Buffer.byteLength(html));
}
const [n,pin]=process.argv.slice(2);
const data=load(n,pin);
assert.throws(()=>load(n,'0'.repeat(64)),/trace changed/);
assert.throws(()=>audit({...data,device:true}));
assert.throws(()=>audit({...data,missing:[1,2]}));
for(const full of [false,true]){
  const page=fragment(data,!full);
  for(const width of [320,736])inspect(page,width,full);
}
