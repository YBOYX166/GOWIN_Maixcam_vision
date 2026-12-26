// Geometry-only instructions, no DOM or camera. All observations are synthetic.
'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),assert=require('node:assert/strict');
const src=fs.readFileSync(path.join(__dirname,'../../software/host_pc/geometry_v11/studio/studio.js'),'utf8');
const start=src.indexOf('function facetAdvice('),stop=src.indexOf('function guideText(',start);
assert(start>0&&stop>start);
const advise=vm.runInNewContext(src.slice(start,stop)+'\nfacetAdvice');
function test({x=18,right=x,y=60,deg=0,swap=false}={}){
  const angle=deg*Math.PI/180,c=Math.cos(angle),s=Math.sin(angle);
  const eye=w=>[0,-120,w].flatMap(u=>[0,-60].map(v=>[320+c*u-s*v,240+s*u+c*v]));
  const corners=[0,-110,15].flatMap(u=>[y,y-90].map(v=>[u,v,700]));
  const a={left:eye(x),right:eye(right),corners};
  if(swap) for(const k of Object.keys(a))a[k]=[0,1,4,5,2,3].map(j=>a[k][j]);
  const old=JSON.stringify(a),result=advise(a,{baseline_mm:31.});
  assert.equal(JSON.stringify(a),old);
  assert(!/mm|cm|厘米|毫米|误差|合格/.test(result));
  return result;
}
for(const swap of [true,false])for(const deg of [0,12,-15]){
  assert.match(test({swap,deg}),/18 px.*抬高.*窄面多转/);
  assert.match(test({swap,deg,x:47,right:17,y:130}),/17 px.*窄面多转/);
  assert.doesNotMatch(test({swap,deg,x:47,y:130}),/抬高|多转/);
  assert.match(test({swap,deg,x:43,y:60}),/43 px.*抬高/);
}
assert(src.includes("facetAdvice(facet,m.cam)"));
console.log('24 positioning cues passed');
