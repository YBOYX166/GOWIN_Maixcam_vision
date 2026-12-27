// Load the real workstation pure formatter. No browser, camera or live session.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const src=fs.readFileSync(path.join(__dirname,'../../software/host_pc/geometry_v11/studio/studio.js'),'utf8');
const a=src.indexOf(' function repeatTurn('),b=src.indexOf(' function guideRepeat()',a);
assert.ok(a>0&&b>a);
const render=Function(src.slice(a,b)+';return repeatTurn;')();
const values={simulated:true,accuracy_verified:false,away:'right',min_face_px:40,separation_deg:19,angle_deg:30};
assert.equal(render(null),'');
assert.equal(render({total:3,next_view:values}),'');
const show=(x={},short=true)=>render({total:2,next_view:{...values,...x}},short);
assert.match(show(),/右端.*30°/);
assert.match(show({away:'left'},false),/第 2 次.*左端.*40 像素/);
for(const bad of [{angle_deg:90},{angle_deg:20.2},{away:'bad'}, {separation_deg:14},
                  {min_face_px:21},{accuracy_verified:true},{simulated:false}])assert.equal(show(bad),'');
const reportSource=src.slice(src.indexOf(' function showRepeat('),src.indexOf(' async function keepVisit('));
let report;
const showReport=Function('fmt','nicePercent','table','dialog','dropRepeat',reportSource+'; return showRepeat;')(
  (v,n=1)=>v.toFixed(n),v=>String(v),a=>a,(title,parts)=>{report={title,parts}},()=>{});
const summary={ok:true,median_mm:[200,100,100],median_volume_cm3:2000,angle_deg:23,ratio:1,
  span_pct:[1,1,1],projection:{compatible:false,visit:2,reason:'large_shift',movement_px:[0,5,0]}};
const serial={mm:[[199,100,100],[201,100,100],[200,100,100]],frames:[11,31,51],summary};
showReport(serial);
assert.match(report.title,/建议复核/);
assert.match(report.parts.join(' '),/2\.000 L.*1\.990～2\.010 L.*第 2 次/);
showReport({...serial,summary:{...summary,ok:false,reason:'different_shapes'}});
assert.match(report.title,/未通过/);
assert.doesNotMatch(report.parts.join(' '),/中位数相乘/);
console.log('PASS guided turns, stale/old/invalid receipts, liters and conflicts');
