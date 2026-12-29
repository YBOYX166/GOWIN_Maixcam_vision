"use strict";
// Offline test. Run with node verification/v20_verify/continuity/test_placement.cjs.
// The only input file is the self-contained HTML. No browser or dependencies.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const page = fs.readFileSync(path.join(__dirname,
  "../../teammate_field_kit/v20/11_Placement.html"), "utf8");
const scripts = Object.fromEntries(Array.from(
  page.matchAll(/<script id="([a-z]+)">([\s\S]*?)<\/script>/g), m => [m[1], m[2]]));
assert.deepEqual(Object.keys(scripts), ["geometry", "interface"]);
assert.match(page, /default-src 'none'/);
assert.match(page, /connect-src 'none'/);
assert.match(page, /form-action 'none'/);
assert.doesNotMatch(page, /\b(?:fetch|XMLHttpRequest|WebSocket|sendBeacon|localStorage|sessionStorage|indexedDB|cookie|postMessage|eval|importScripts)\b/i);
assert.doesNotMatch(page, /(?:src|href|action)\s*=|https?:\/\//i);

const box = vm.createContext({}, {codeGeneration: {strings: false, wasm: false}});
vm.runInContext(scripts.geometry, box);
const inspect = box.inspect;
const base = {fixed:true, op:"600", e:"1", p:"2", t:"20",
              a1:"500", b1:"500", a2:"500", b2:"500", a3:"500", b3:"500"};
const run = change => inspect({...base, ...change});
const num = n => Number(n)/1000;
const mm = n => num(n).toFixed(3);
function encloses(interval, value) {
  assert.ok(num(interval[0]) <= value+1e-8 && value-1e-8 <= num(interval[1]),
    "outside conservative mm interval: "+[...interval].map(num).join("..")+" for "+value);
}
function samePose() {
  const result = run({});
  assert.equal(result.state, "within");
  assert.equal(result.pairs.length, 3);
  for (const pair of result.pairs) {
    assert.equal(pair.lower, 0n);
    assert.ok(pair.upper >= 4000n);
    assert.ok(pair.upper <= 20000n);
    assert.equal(pair.radial[1], 6000n);
  }
  assert.equal(run({t:"0"}).state, "uncertain");
  assert.equal(run({t:""}).state, "uncertain");
  assert.equal(run({t:"1"}).state, "uncertain");
  // Equality at the upper bound suffices for the user-defined <= T.
  assert.equal(run({t:mm(result.pairs[0].upper)}).state, "within");
}
function sameRadiusDifferentPosition() {
  // O=(0,0), P=(600,0). The three true M positions are (300,400),
  // (-300,400), (400,300). A one-anchor radial check cannot see the change.
  const moved = {b2:Math.hypot(900,400).toFixed(3), b3:Math.hypot(200,300).toFixed(3)};
  const result = run(moved);
  assert.equal(result.state, "conflict");
  const expected = [600, Math.sqrt(20000), Math.sqrt(500000)];
  for (const [i, pair] of result.pairs.entries()) {
    assert.equal(pair.state, "conflict");
    assert.ok(pair.lower > 100000n);
    encloses([pair.lower, pair.upper], expected[i]);
    encloses(pair.radial, 0);
  }
  assert.equal(run({...moved,t:""}).state, "moved");
  const t = mm(result.pairs[0].lower);
  assert.equal(run({...moved,t}).pairs[0].state, "uncertain");
  // Reverse stop order. The same uncertainty must describe the same pair.
  const rev = run({b1:moved.b3,b2:moved.b2});
  for (const [i, pair] of rev.pairs.entries()) {
    const prior = result.pairs[2-i];
    assert.equal(pair.lower, prior.lower);
    assert.equal(pair.upper, prior.upper);
  }
}
function ambiguousAndImpossible() {
  for (const field of ["e","p"]) {
    assert.equal(run({[field]:""}).reason,"bounds");
    assert.equal(run({[field]:"0"}).state,"invalid");
  }
  assert.equal(run({fixed:false}).reason,"reference");
  assert.equal(run({fixed:"true"}).reason,"reference");
  assert.equal(run({e:"500"}).reason,"wide");
  assert.equal(run({a3:""}).reason,"incomplete");
  for (const bad of ["-1","1e3","1.0009","NaN","Infinity","300mm","100001","<a>"]) {
    assert.equal(run({a1:bad}).reason,"format");
  }
  assert.equal(run({a1:"20",b1:"50"}).state,"inconsistent");
  // Each alone could explain a different OP, but common OP would have to
  // be both below 608 and above 609 mm. Do not report movement for bad input.
  const first = {e:"10", a1:"299", b1:"289"};
  const second = {e:"10", a2:"909", b2:"280"};
  assert.notEqual(run(first).state,"inconsistent");
  assert.notEqual(run(second).state,"inconsistent");
  const mixed = run({...first,...second});
  assert.equal(mixed.reason,"triangle");
  assert.equal(mixed.pairs.length,0);
  assert.equal(run({op:"1",e:"0.001",p:"0.001",a1:"100000",b1:"100000",
                    a2:"100000",b2:"100000",a3:"100000",b3:"100000",t:"1"}).state,"uncertain");
}
function generatedGeometry() {
  // Fixed deterministic generator. Errors include common OP error, all six
  // readings and independently displaced midpoint marks on either side of O.
  let seed=130317;
  function unit() {
    seed=(Math.imul(1664525,seed)+1013904223)>>>0;
    return seed/4294967296;
  }
  const reading = x => (x+3.99*unit()-1.995).toFixed(3);
  for(let trial=0;trial<180;trial++) {
    const s=80+1650*unit();
    const input={op:reading(s),e:"2",p:"3",t:"15"};
    const actual=[];
    for(let i=1;i<=3;i++) {
      const x=3000*unit()-1500, y=10+3900*unit();
      const angle=2*Math.PI*unit();
      const u=x+3*Math.cos(angle), v=y+3*Math.sin(angle);
      actual.push([x,y]);
      input["a"+i]=reading(Math.hypot(u,v));
      input["b"+i]=reading(Math.hypot(u-s,v));
    }
    const report=run(input);
    assert.equal(report.pairs.length,3);
    let k=0;
    for (const [i,j] of [[0,1],[0,2],[1,2]]) {
      const pair=report.pairs[k++];
      const [xi,yi]=actual[i], [xj,yj]=actual[j];
      const distance=Math.hypot(xi-xj,yi-yj);
      encloses([pair.lower,pair.upper],distance);
      encloses(pair.radial,Math.abs(Math.hypot(xi,yi)-Math.hypot(xj,yj)));
      if(pair.state==="within") assert.ok(distance<=15);
      if(pair.state==="conflict") assert.ok(distance>15);
    }
  }
}
function uiSmoke() {
  const controls=new Map();
  function make() {
    return {dataset:{},children:[],listeners:{},
      addEventListener(key,fn){this.listeners[key]=fn;},
      appendChild(child){this.children.push(child);},
      replaceChildren(){this.children=[];},
      focus(){this.focused=true;}};
  }
  for (const m of page.matchAll(/ id="([^"]+)"/g)) controls.set(m[1], make());
  const get=id=>controls.get(id);
  const form=get("readings");
  form.elements=Array.from(page.matchAll(/<input\b[^>]* name="([^"]+)"[^>]*>/g), m=>{
    const name=m[1];
    return {name,type:name==="fixed"?"checkbox":"text",value:base[name],checked:base[name]};
  });
  assert.equal(form.elements.length,Object.keys(base).length);
  form.reset=function(){this.elements.forEach(el=>{el.value="";el.checked=false;});this.listeners.reset();};
  box.window=make();
  box.document={getElementById:get,createElement:make};
  vm.runInContext(scripts.interface,box);
  let prevented=false;
  const submit=()=>form.listeners.submit({preventDefault(){prevented=true;}});
  submit();
  assert.ok(prevented);
  assert.equal(get("out").hidden,false);
  assert.equal(get("rows").children.length,3);
  assert.equal(get("result").dataset.tone,"ok");
  form.elements.find(el=>el.name==="b3").value="";
  form.listeners.input();
  assert.equal(get("out").hidden,true);
  assert.equal(get("rows").children.length,0);
  submit();
  assert.equal(get("result").dataset.tone,"warn");
  box.window.listeners.pagehide();
  assert.ok(form.elements.every(el=>!el.value&&!el.checked));
  assert.equal(get("out").hidden,true);
}
samePose();
sameRadiusDifferentPosition();
ambiguousAndImpossible();
generatedGeometry();
uiSmoke();
console.log("PASS: three-stop placement bounds, conflicts, 540 generated pairs, interface and offline checks");
