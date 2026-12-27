// All inputs are synthesized from explicit stereo projections, without a DOM.
'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const assert=require('node:assert/strict');
const station=fs.readFileSync(path.join(__dirname,'../../software/host_pc/geometry_v11/studio/studio.js'),'utf8');
const start=station.indexOf('// BEGIN facetGuide'),stop=station.indexOf('// END facetGuide',start);
assert(start>0&&stop>start);
const src=station.slice(start,stop);
const advice=vm.runInNewContext(station.slice(station.indexOf('function facetAdvice('),stop)+'\nfacetAdvice');
const advise=vm.runInNewContext(src+'\nfacetGuide');
const cam={fx:612,fy:618,cx:320,cy:240,d_cx:0,baseline_mm:30};
const rad=d=>d*Math.PI/180;
const project=([x,y,z],e,c)=>[c.cx-e*c.d_cx+c.fx*(x-e*c.baseline_mm)/z,c.cy+c.fy*y/z];
function scene(options={}){
  const {c=cam,z=720,u=0,y=62,l=170,w=90,h=122,theta=15,
    roll=0,pitch=0,mirror=false,swap=false}=options;
  const a=rad(theta),ca=Math.cos(a),sa=Math.sin(a);
  const b=rad(roll),cb=Math.cos(b),sb=Math.sin(b);
  const g=rad(pitch),cg=Math.cos(g),sg=Math.sin(g);
  let corners=[[0,0],[-l*ca,l*sa],[w*sa,w*ca]].flatMap(([x,d])=>[y,y-h].map(v=>{
    const xx=x+u,yy=v*cg-d*sg;
    return [c.baseline_mm/2+(mirror?-1:1)*(xx*cb-yy*sb),xx*sb+yy*cb,z+d*cg+v*sg];
  }));
  if(swap)corners=[0,1,4,5,2,3].map(i=>corners[i]);
  return {corners,left:corners.map(q=>project(q,0,c)),right:corners.map(q=>project(q,1,c)),
    method:'observed_facets',accuracy_verified:false,measured:[16,18],lines:5,uncertainty_mm:[1.,2.]};
}
function check(options={}){
  const f=scene(options),c=options.c||cam,before=JSON.stringify([f,c]);
  const result=advise(f,c);
  if(result)assert(advice(f,c).endsWith(result));
  assert.equal(JSON.stringify([f,c]),before);
  assert.equal(typeof result,'string');
  assert(!/尺寸|体积|合格|必能|保证|抬高|支架|相机高度/.test(result));
  assert(!result||(result.match(/°|厘米/g)||[]).length===1);
  return result;
}

// Independently re-project a known synthetic yaw, rather than using the
// implementation's axis rotation to assess its own turn.
function projectedWidth(f){
  const cover=[];
  for(const p of [f.left,f.right]){
    const [x,y]=p[0];
    const dx=p[1][0]-x,dy=p[1][1]-y;
    for(let i=2;i<=5;i++)cover.push(Math.abs((p[i][0]-x)*dy-(p[i][1]-y)*dx)/Math.hypot(dx,dy));
  }
  return Math.min(...cover);
}
function safe(f,c=cam){
  return projectedWidth(f)>=22&&
    [...f.left,...f.right].every(([x,y])=>x>=12&&x<=628&&y>=12&&y<=468)&&
    f.corners.every(p=>c.fx*c.baseline_mm/p[2]+c.d_cx<=92);
}
function decodeTurn(answer,mirror){
  const match=answer.match(/竖棱底角.*画面(左|右)端(往远处推|往镜头拉).*转约 (\d+)°/);
  assert(match,answer);
  const left=(match[1]==='左')!==mirror,away=match[2]==='往远处推';
  return Number(match[3])*(left===away?1:-1);
}
let turns=0;
for(const options of [
    {theta:12},{theta:15},{theta:18},{theta:80},{theta:15,roll:-7,pitch:5},
    {theta:14,z:900,u:-140},{theta:35,u:-228,z:650},
    {theta:10,z:900,l:50,w:260},
    {theta:15,c:{...cam,d_cx:1.25,fx:615,fy:604}}]){
  for(const mirror of [false,true])for(const swap of [false,true]){
    const input={...options,mirror,swap};
    const result=check(input);
    const yaw=decodeTurn(result,mirror);
    assert.equal(yaw,decodeTurn(check(options),false));
    if(options.l===50)assert.match(result,/往镜头拉/);
    else assert.match(result,/往远处推/);
    assert(Math.abs(yaw)<=45&&yaw%5===0);
    const fit=delta=>[-2.5,0,2.5].every(d=>
      safe(scene({...input,theta:input.theta+delta+d}),input.c));
    assert(fit(yaw),'turn or its tolerance fails the image-space target');
    for(let j=5;j<Math.abs(yaw);j+=5){
      assert(!fit(j)&&!fit(-j),'a smaller safe turn is available');
    }
    turns++;
  }
}

// A centered square at 45 degrees already balances the widths. Moving it
// toward the rig is the only way to enlarge both. The second scene has a
// pivot right beside a frame boundary, which no turn can move away from.
for(const mirror of [false,true])for(const swap of [false,true]){
  const near={mirror,swap,w:60,l:60,theta:45,z:1260};
  const far={mirror,swap,theta:35,y:260,z:700};
  for(const [options,dir,expected] of [[near,-1,/朝镜头平移约 (\d+) 厘米/],
                                        [far,1,/远离镜头的方向平移约 (\d+) 厘米/]]){
    const reply=check(options),match=reply.match(expected);
    assert(match,reply);
    const mm=10*Number(match[1]);
    const safeMove=d=>[-25,0,25].every(delta=>safe(
      scene({...options,z:options.z+dir*(d+delta)})));
    assert(mm>0&&mm<=350&&mm%50===0&&safeMove(mm));
    for(let d=50;d<mm;d+=50)assert(!safeMove(d));
  }
}

// Good framing, a sliver with no reliable fold, and cases with no useful
// one-step action must not invite arbitrary motion or fabricate dimensions.
assert.equal(check({theta:42}),'');
assert.equal(check({theta:7}),'');
assert.equal(check({theta:45,w:55,l:55,z:1680}),'');
assert.equal(check({theta:45,w:21,l:21,z:540}),''); // cannot move inside 0.5 m
assert.equal(check({theta:15,roll:38}),'');
assert.equal(check({theta:15,pitch:32}),'');
assert.equal(check({theta:20,z:180,l:45,w:35,y:32,h:60}),''); // D96 exceeded
assert.equal(check({theta:14,u:-219}),''); // one eye clips
for(const bad of [undefined,null,{}, {corners:[]}])assert.equal(advise(bad,cam),'');
for(const bad of [undefined,null,{}, {...cam,d_cx:NaN}, {...cam,fx:0},
    {...cam,baseline_mm:-30}, {...cam,fy:Infinity}])assert.equal(advise(scene(),bad),'');
for(const mutate of [
   f=>{f.measured[0]=7;}, f=>{f.lines=3;}, f=>{f.method='other';},
   f=>{f.accuracy_verified=true;}, f=>{f.left[0][0]+=.3;}, f=>{f.right[2][1]=NaN;},
   f=>{f.corners[5][1]+=6;}, f=>{f.corners[2]=f.corners[0];}, f=>{f.corners.length=5;},
   f=>{f.uncertainty_mm[0]=100;}, f=>{f.uncertainty_mm[1]=-1;},
   f=>{f.left[3]=[1,2,3];}, f=>{f.corners[5][2]=Infinity;}
]){
  const f=scene();mutate(f);assert.equal(advise(f,cam),'');
}
// Deterministic sweep checks symmetry even for slanted and off-centre poses.
let cases=0,reprojected=0;
for(const theta of [6,10,12,15,20,30,45,55,65,75,82])
for(const u of [-160,0,160])for(const z of [470,720,1100,1600,2000])
for(const w of [60,100,200])for(const l of [100,170,250]){
  const opt={theta,u,z,w,l,roll:4,pitch:6};
  const a=check(opt),mirror=check({...opt,mirror:true}),swap=check({...opt,swap:true});
  cases++;
  assert.equal(a,swap);
  assert.equal(a.replace(/画面(左|右)端/,(_,s)=>'画面'+(s==='左'?'右':'左')+'端'),mirror);
  if(a.includes('°')){
    const yaw=decodeTurn(a,false);
    for(const d of [-2.5,0,2.5])assert(safe(scene({...opt,theta:theta+yaw+d})));
    reprojected++;
  }
}
assert(reprojected>0);
console.log('facetGuide: '+turns+' oriented turns, 8 translations and refusal controls passed; '+
  cases+' mirrored cases, '+reprojected+' yaw instructions independently reprojected.');
