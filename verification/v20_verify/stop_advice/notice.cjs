'use strict';
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),assert=require('node:assert/strict');
const code=fs.readFileSync(path.join(__dirname,'../../../software/host_pc/geometry_v11/studio/studio.js'),'utf8');
const m=JSON.parse(fs.readFileSync(0,'utf8')),v=m.surface_notice,p={id:v.frame,crc:v.crc};
const scope={};
vm.runInNewContext(code.slice(code.indexOf(' function surfaceIssue('),code.indexOf(' function faceNote(')),scope);
const {surfaceIssue:issue,surfaceNote:note}=scope;
assert.equal(issue(m,p,0),'roof_conflict');
assert.equal(issue(m,p,1),null);
assert.equal(issue(m,{...p,crc:0},0),null);
for(const change of [{kind:'<tag>'},{exposures:4},{index:2},{crc:0},{frame:0},{metric_authorized:true},
                     {accuracy_verified:true},{diagnostic_only:false}]){
  assert.equal(issue({...m,surface_notice:{...v,...change}},p,0),null);
}
assert.equal(note({...m,roofViews:['roof_conflict',null]}),'');
const memo={...m,total:3,roofViews:['roof_conflict','roof_weak','roof_conflict']};
assert.match(note(memo),/第 1、3 次.*相机保持不动/);
assert.match(note(memo,true),/第 1、3 次.*第 2 次.*不判定尺寸误差/);
assert.equal(note({total:3,feedback:true,roofViews:[null,null,null]},true),'');
