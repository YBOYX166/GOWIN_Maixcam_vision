// Synthetic paper layout only. No browser, photos or calibration required.
const fs = require("node:fs"), path = require("node:path"), vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync(path.resolve(__dirname,
  "../../teammate_field_kit/v20/10_Reference.html"),"utf8");
const script = id => html.match(new RegExp('<script id="'+id+'">([\\s\\S]+?)</script>'))[1];
assert.doesNotMatch(html, /\b(fetch|localStorage|indexedDB|sessionStorage|sendBeacon|WebSocket|cookie)\b|(?:src|href)\s*=/i);
assert.match(html,/default-src 'none'/);
const fields = [...html.matchAll(/<(?:input|select) name="([^"]+)"/g)].map(v=>v[1]);
assert.deepEqual(fields.sort(), ["H","a","band","c","d","datum","e","h","r"]);
const ctx=vm.createContext({});
const evaluate=vm.runInContext(script("math")+"\nassess",ctx);
const base={h:300,H:200,r:400,a:500,c:500,d:600,e:1,band:"0.5"};
const initial=evaluate(base);
assert.equal(initial.within,null);
assert.equal(initial.cross,400);
assert.equal(initial.R,Math.hypot(400,200));
assert.equal(evaluate({...base,datum:1}).within,true);
assert.equal(evaluate({...base,datum:12}).within,false);
assert.equal(evaluate({...base,r:350}).match,false);
assert.equal(evaluate({...base,r:350}).R,undefined);
for (const edit of [{band:"none"},{datum:-1},{d:1000},{d:0},{r:" "},{h:NaN},
                    {H:-10},{e:0},{e:240},{d:Infinity},{a:"12cm"},{a:1101}])
  assert.ok(evaluate({...base,...edit}).error);
for (let i=0;i<400;i++){
  const angle=(i+.31)*Math.PI/400, r=345+i*6, h=375, H=150+(i%2)*600;
  const dx=131*Math.cos(angle), dy=131*Math.sin(angle);
  const a=Math.hypot(r-dx,dy), c=Math.hypot(r+dx,dy);
  const v={h,H,r,a,c,d:262,e:1,datum:3};
  const exact=evaluate(v);
  assert.ok(exact.match && Math.abs(exact.cross-r)<1e-8);
  assert.equal(evaluate({...v,r:r+50}).match,false);
  // All extremes of the three manual readings and the three cross-checks.
  for(let bits=0;bits<64;bits++) {
    const delta=j=>bits&(1<<j)?1:-1;
    const q=evaluate({...v,r:r+delta(0),h:h+delta(1),H:H+delta(2),
                          a:a+delta(3),c:c+delta(4),d:262+delta(5)});
    if (q.error) {assert.match(q.error,/三角形/);continue}
    assert.ok(q.match && q.lo<=r+1e-8 && q.hi>=r-1e-8);
    assert.ok(q.lower<=exact.R-3+1e-8 && q.upper>=exact.R+3-1e-8);
  }
}
// Exercise the form events with a synthetic in-memory input, including invalidation.
const events={}, out={dataset:{}},form={addEventListener:(name,handler)=>events[name]=handler};
ctx.document={getElementById:name=>name==="out"?out:form};
let values=base;
ctx.FormData=class {constructor(){return Object.entries(values)}};
vm.runInContext(script("interface"),ctx);
const submit=()=>events.submit({preventDefault:()=>{}});
submit();
assert.equal(out.dataset.state,"match");
assert.match(out.textContent,/基准未知/);
events.input();
assert.doesNotMatch(out.textContent,/相容/);
values={...base,r:540};
submit();
assert.match(out.textContent,/读数不相容/);
assert.doesNotMatch(out.textContent,/箱心斜距/);
events.reset();
assert.equal(out.dataset.state,"");
console.log("PASS 400 layouts, 25,600 uncertainty corners, invalid inputs, no persistence, form");
