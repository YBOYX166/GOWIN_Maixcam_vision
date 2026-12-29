'use strict';
(() => {
 const $=id=>document.getElementById(id);
 const config=new URLSearchParams(location.search);
 let archive=config.has('review'), cloud=config.has('cloud'), frozen=false, snapshot=false;
 let view='left',palette=0,overlay=true,pin=null,selected='auto',busy=false,last='',shown=null,client=null;
 let index=null,subset=[],cursor=0,front=null;
 let repeatState=null,trialView=false;
 let generation=0,lastOK=0,lastOpen=0,lastFPS=0,accepted=0,seen=0,rendered=0;
 // A callback scheduled exactly at the certificate limit can run after
 // the next display refresh. Reserve two 60 Hz scans for timer dispatch
 // and the repaint. The independent 250 ms audit stays unchanged.
 const visits=[], maxAge=250, withdrawAt=maxAge-2*1000/60;
 let observedAt=null,expiryTimer=0,gapMessage=0,lastFrameTimes=null;
 const age=()=>observedAt==null?Infinity:when()-observedAt;
 const when=()=>performance.now();
 const canvas=$('sensorImage'),g=canvas.getContext('2d',{alpha:false});
 const image=g.createImageData(640,480), rgba=new Uint32Array(image.data.buffer);
 const offset={left:2,right:3};
 const fmt=(n,d=1)=>Number.isFinite(n)?n.toFixed(d):'—';
 const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
 const set=(id,str)=>{if($(id).textContent!==String(str))$(id).textContent=str};
 const active=(id,t)=>$(id).classList.toggle('active',!!t);
 const write=(s)=>set('notice',s);
 const band=t=>t?((t/1000)+' m'):'空场';
 const nicePercent=(n,d=1)=>Number.isFinite(n)?fmt(n,d)+'%':'—';
 const tierNames={measured:'尺量',earlier:'早期',empty:'空场'};
 const routes={top:'正面与顶面',walls:'两个立面',facets:'双立面 · 无空场',two_poses:'两次转面',other:'正交拟合',missing_views:'可见面不足'};
 const explain={
  discovering:'正在自动拟合三边，请保持静止。',
  competing_methods:'两种观测不一致，换个角度再测。',
  lost_second_surface:'当前帧缺第二面的可靠深度。',
  single_plane_explains_corner:'单个平面也能解释，尚不能确定箱角。',
  missing_frames:'未收齐连续 8 帧，请静置片刻后再测',poor_signal:'亮度不足，增加照明后再测',
  camera_offline:'真板数据已中断，请检查网线和供电',
  capture_timeout:'未收到连续 8 帧，检查整帧接收率后重试',
  weak_floor_consensus:'地面点不够一致，请露出箱底和周围的地面',
  mixed_seed:'定位区域内有多组物体，请移开紧邻箱体的杂物',
  incoherent_lines:'箱体棱线不一致，请让两眼都看清相邻的面',
  insufficient_views:'未在足够多的帧中确认四条边',invalid_seed:'片上区域范围无效',unverified_seed:'片上区域缺少同深度支持',
  unstable_edges:'边界变化太大，请保持相机和箱子静止',last_unsupported:'末帧没有独立支持',
  no_ground_direction:'未观测到支撑面',sparse_confirmed_floor:'地面可用深度不足',
  no_reference:'未设置空场',unverified_locator:'片上定位状态异常',moved_surface:'检测到移动，请松手静置后再试',
  object_continues:'两侧边线外仍有大片近表面。请让箱子和背景分开，再测。',
  unresolved_silhouette:'看不清箱体两边。请留出四周空隙。',unresolved_outer_edge:'箱边过短，请靠近一些。',
  too_few_optical_lines:'两眼能共同确认的直边太少。请移开遮挡或改变摆放方向。',
  no_roof_range:'顶面与侧面的实测深度不足，请让两眼看见箱顶。',
  missing_wall_range:'两个立面的深度证据不足，请转动箱子露出相邻面。',
  side_reaches_border:'箱面可能伸出画面。请留出四周空隙，再静置。',occluding_layer:'前面有近物遮挡。移开遮挡物后再静置。',
  missing_views:'请斜放约 40°，让双目都看清窄面和箱底',repeated_eye:'有一路图像重复，等待新帧后再测',not_upright:'请保持原底面，正对相机',duplicate_view:'两次观测必须独立',
  turn_to_front:'请让要测的面正对镜头，并将它居中',different_support:'两次拍摄的箱底高度不一致',
  height_conflict:'两次测到的共同高度不一致',different_base:'转面时请保持底面不变',
  similar_views:'两个面过于相似，无法确定是相邻面',different_profile:'画面中断，请重新记录第一面',
  expired_series:'本组复测已过期，请重记第一次',expired_report:'本次观测已过期，请重新静置测量',
  only_six_planes:'复测需要未使用空场的静置主解',static_measurement_required:'请重新做静置测量',
  expired_front:'第一面已过期，请重新开始',inconsistent_floor:'两段支撑面估计不一致',
  discontinuity:'采集存在间断，请重新拍摄',busy:'正在处理本组观测',no_seed:'片上未给出目标区域',
  independent_fits_disagree:'两条路线的几何结果不一致',no_compatible_background:'空场和当前机位不匹配',
  collecting:'正在核对连续观测',ambiguous_border:'存在多个候选边界',weak_optical_border:'双目边缘不清楚',
  unknown_exterior:'尚未确认目标外缘',sparse_perimeter:'边缘深度支持不足',
  recheck_failed:'正在重新确认四条边',nested_outline:'外沿与内侧线冲突，正在核对四边',printed_rectangle:'检测到平面延续，排除印刷线'
 };
 const why=k=>explain[k]||('当前证据不足'+(k?' · '+k:''));
 const headers={'X-OmniStereo':'studio-v11'};
 const ctrl=new Map();
 // Anonymous counters for the direct /live reader. They are independent of
 // the verified exposure and paint counters, and never contain frame data.
 const transport={requests:0,headers:0,bodies:0,empty:0,resets:0,failed:0,
   cancelled:0,headerTimeouts:0,bodyTimeouts:0,withdrawn:0,discarded:0,
   maxHeaderMs:0,maxBodyMs:0};
 // Stream.head can hold a long poll for 85 ms. A transfer can no longer
 // qualify once its own duration reaches the existing withdrawal cutoff.
 const liveReadLimit=Math.ceil(85+withdrawAt);
 async function request(path,opts={},timeout=3500,advance,reader){
   const abort=new AbortController();
   let phase='header',bodyStart=0,timedOut=false,retire=null;
   const abortError=()=>new DOMException('暂停','AbortError');
   const cancel=()=>{
     if(reader)transport[phase==='header'?'headerTimeouts':'bodyTimeouts']++;
     timedOut=true;
     abort.abort();
   };
   let id=setTimeout(cancel,timeout);
   ctrl.set(abort,path);
   // An aborted fetch / body stream may settle later. Unblock the one
   // active read immediately and never decode a late body from that stream.
   const revoked=reader?new Promise((_,reject)=>{
     transport.requests++;
     reader.cancel=()=>abort.abort();
     retire=()=>{
       if(!timedOut)transport.cancelled++;
       if(phase==='header')transport.maxHeaderMs=Math.max(transport.maxHeaderMs,when()-reader.start);
       if(phase==='body')transport.maxBodyMs=Math.max(transport.maxBodyMs,when()-bodyStart);
       reject(abortError());
     };
     abort.signal.addEventListener('abort',retire,{once:true});
   }):null;
   const bound=promise=>revoked?Promise.race([promise,revoked]):promise;
   try{
     const r=await bound(fetch(path,{...opts,cache:'no-store',headers:{...headers,...opts.headers},signal:abort.signal}));
     const head=when();
     if(reader){
       if(abort.signal.aborted)throw abortError();
       transport.headers++;
       transport.maxHeaderMs=Math.max(transport.maxHeaderMs,head-reader.start);
       phase='body';bodyStart=head;
       clearTimeout(id);
       id=setTimeout(cancel,Math.ceil(withdrawAt));
     }
     if(!r.ok)throw Error('HTTP '+r.status);
     if(r.status===204){if(reader)transport.empty++;return null}
     if(!r.headers.get('content-type').includes('octet-stream')){
       const m=await bound(r.json());
       if(reader&&abort.signal.aborted)throw abortError();
       if(reader&&m?.live===false)transport.resets++;
       return {m};
     }
     const hint=reader?.lead?r.headers.get('X-OmniStereo-Frame'):null;
     if(hint!==null){
       if(!/^[0-9a-f]{8}-[0-9a-f]{16}-[0-9a-f]{8}$/.test(hint)){
         verifyFailures++;abort.abort();throw Error('无效的预读标识');
       }
       // Issue at most one successor while the payload is copied by fetch.
       // This header never updates last, timing, pose, measurements or pixels.
       advance({live:true,key:hint},true);
     }
     const bytes=await bound(r.arrayBuffer()), ready=when();
     if(reader){
       if(abort.signal.aborted)throw abortError();
       phase='verify';
       transport.bodies++;
       transport.maxBodyMs=Math.max(transport.maxBodyMs,ready-head);
     }
     try{
       const packet=FramePacket.decode(bytes,advance);
       if(hint!==null&&(packet.m.key!==hint||packet.m.frame.epoch!==99||
           packet.m.frame.id!==parseInt(hint.slice(0,8),16)||
           packet.m.frame.crc!==parseInt(hint.slice(-8),16)))throw Error('预读标识与校验帧不符');
       if(packet.m.live)packet.perf=[head,ready,when()];
       return packet;
     }catch(error){
       if(path.startsWith('/live?'))verifyFailures++;
       throw error;
     }
   }catch(error){
     if(reader&&phase!=='verify'&&!abort.signal.aborted)transport.failed++;
     throw error;
   }finally{
     clearTimeout(id);ctrl.delete(abort);
     if(reader){reader.cancel=null;abort.signal.removeEventListener('abort',retire)}
   }
 }
 const colors=[], gray=new Uint32Array(256);
 for(let j=0;j<256;j++)gray[j]=(255<<24)|(j<<16)|(j<<8)|j;
 // A single, fixed display transfer for both eyes. No per-frame normalization,
 // raw-pixel writes or feedback to the matching and measurement paths.
 const darkGray=gray.map((_,code)=>gray[Math.round(Math.sqrt(255*code))]);
 let darkView=false;
 $('darkView').onclick=()=>{
   if(!shown?.poorLight||!['raw','left','right'].includes(view))return;
   darkView=!darkView;draw();
 };
 for(const stops of [
   [[30,23,75],[38,73,172],[26,163,212],[41,216,161],[213,236,72],[255,163,41],[204,41,31]],
   [[14,17,39],[34,41,84],[36,99,150],[42,172,191],[97,226,211],[222,250,185]],
   [[26,26,26],[248,248,248]]]){
   colors.push(Array.from({length:1024},(_,k)=>{
     const a=k*(stops.length-1)/1023,lo=Math.min(stops.length-2,a|0),t=a-lo;
     const [r,g,b]=stops[lo].map((x,i)=>Math.round(x*(1-t)+stops[lo+1][i]*t));
     return (255<<24)|(b<<16)|(g<<8)|r;
   }));
 }
 const qAt=(d,i)=>d[i+4]|(d[i+5]<<8);
 let heatLock=null, heatMap=null, heatStrict=true, signature='', heightView=false, above=null;
 function shade(raw,m){
   const cam=m.cam,ramp=colors[palette];
   above=(archive||snapshot||frozen)&&shown.box?Q6Heat.relief(cam,shown.box.corners):null;
   if(!above)heightView=false;
   $('heatHeight').hidden=!above;
   $('heatHeight').setAttribute('aria-pressed',String(heightView));
   $('heatFilter').hidden=$('heatZoom').hidden=heightView;
   set('heatHeight',heightView?'相对箱底 · 返回':'相对高度');
   const sig=[cam.fx,cam.baseline_mm,cam.d_cx,view,palette,heatLock?.px,heatLock?.from,heightView].join('_');
   if(sig!==signature){
     heatMap=Q6Heat.mapper(cam,view,heatLock,ramp);
     set('heatFar',heightView?'≤0 mm':heatMap.left);set('heatNear',heightView?'≥400 mm':heatMap.right);
     $('heatScale').title=heightView?'纵向零点来自箱底拟合，背景也会着色。仅显示强可信原生点。':
       '两端颜色包含越界值。深色缺口无填充。';
     const bar=$('heatLegend').getContext('2d',{alpha:false});
     const strip=bar.createImageData(1024,1);
     new Uint32Array(strip.data.buffer).set(ramp);
     bar.putImageData(strip,0,0);
     set('heatZoom',heatLock?'还原全程':'局部色阶');
     $('heatZoom').setAttribute('aria-pressed',String(!!heatLock));
     $('heatZoom').title=heatLock?'色阶已按'+heatLock.from+'锁定。点击恢复全程。':
       '按选点、当前箱心、面心或画面中央锁定色阶，不跟随噪声变化';
     signature=sig;
   }
   const n=heightView?Q6Heat.paintRelief(raw,rgba,above,ramp):Q6Heat.fill(raw,rgba,heatMap.lut,heatStrict);
   set('heatSummary','着色 '+fmt(n*100/rgba.length,1)+'%');
 }
 $('heatHeight').onclick=()=>{
   if(!shown||!above)return;
   heightView=!heightView;
   clearProbe();draw();
   if(heightView)set('probe','相对箱底平面的有符号高度 · 仅强可信点 · 点击查原值');
 };
 $('heatFilter').onclick=()=>{
   heatStrict=!heatStrict;
   $('heatFilter').setAttribute('aria-pressed',String(heatStrict));
   set('heatFilter',heatStrict?'仅可信':'全有效');
   draw();
 };
 $('heatZoom').onclick=()=>{
   if(!shown)return;
   const releasing=!!heatLock;
   heatLock=releasing?null:Q6Heat.focus(shown,pin);
   if(!heatLock&&!releasing){
     set('probe','缺少可靠中心。在箱面上选取可信点后再点局部色阶。');return;
   }
   draw();
 };
 function line(a,b,c,l=2,pattern=[]){
   g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.setLineDash(pattern);g.strokeStyle=c;g.lineWidth=l;g.stroke();g.setLineDash([]);
 }
 function caption(x,y,s,c){
   g.font='600 12px Consolas,"Microsoft YaHei UI",sans-serif';g.textBaseline='middle';
   const w=g.measureText(s).width;
   x=Math.min(630-w,Math.max(9,x));y=Math.min(462,Math.max(14,y));
   g.fillStyle='#07131cee';g.beginPath();g.roundRect(x-5,y-10,w+10,20,5);g.fill();
   g.fillStyle=c;g.fillText(s,x,y);
 }
 // Pose-only packets can draw a wireframe for this exact exposure. They
 // never qualify for dimensions, placement, packing or a static snapshot.
 function currentPose(m){
   const p=m.solid?.pose;
   if(!m.live||m.solid?.state!=='checking'||!p||m.solid.box||m.box||
      p.fresh!==true||p.metric_ready!==false||p.hidden_inferred!==true||
      p.frame!==m.frame.id||p.measured_frame!==p.frame||p.crc!==m.frame.crc||
      !Number.isInteger(p.key_frame)||p.key_frame===p.frame||
      ['dims','volume_cm3','rig_range_mm'].some(k=>k in p))return null;
   const e=p.evidence;
   const vec=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite);
   const rows=(a,n)=>Array.isArray(a)&&a.length===8&&a.every(b=>vec(b,n));
   if(!e||!Array.isArray(e.measured)||!e.measured.every(n=>Number.isInteger(n)&&n>=0)||
      e.measured.filter(n=>n>0).length<2||!Number.isInteger(e.lines)||e.lines<4||
      ![e.native_px,e.contour_px,e.fold_gain_px].every(Number.isFinite)||
      e.native_px<0||e.native_px>=.3||e.contour_px<0||e.contour_px>=.82||e.fold_gain_px<=2/64||
      !vec(p.xyz,3)||!rows(p.corners,3)||!rows(p.left,2)||!rows(p.right,2))return null;
   const c=m.cam;
   const center=[0,0,0];
   for(const [i,[x,y,z]] of p.corners.entries()){
     if(z<=0)return null;
     [x,y,z].forEach((v,j)=>center[j]+=v/8);
     for(const eye of [0,1]){
       const [u,v]=(eye?p.right:p.left)[i];
       const px=c.cx-eye*c.d_cx+c.fx*(x-eye*c.baseline_mm)/z,py=c.cy+c.fy*y/z;
       if(!(Math.hypot(px-u,py-v)<.1))return null;
     }
   }
   return center.every((v,j)=>Math.abs(v-p.xyz[j])<.1)?p:null;
 }
 // An open fold is a drawing, never a box, a measured center or a pose.
 // Decode has already checked the complete Q6 and XYZ payloads. Bind this
 // additional hint to the same exposure before rendering either eye.
 function currentFacet({m,xyz}){
   const f=m.solid?.facet,t=m.frame,c=m.cam;
   if(!f||m.solid.state!=='facets'||m.solid.pose||m.solid.box||m.box||
      m.live!==true||m.origin!=='hardware'||m.accuracy_verified!==false||
      !m.loc_ok||m.loc_error||!Number.isFinite(m.dt)||Math.abs(m.dt)>1||
      !Array.isArray(m.luma)||m.luma.length!==2||poorLight(m)||
      t?.epoch!==99||!xyz||xyz.frame!==t.id||xyz.crc!==m.xyz8?.crc||m.xyz8.raw_crc!==t.crc||
      m.confidence_layout!=='axes_r4_q6_v11'||f.method!=='observed_facets'||
      f.accuracy_verified!==false||!Number.isSafeInteger(f.lines)||f.lines<4||
      !Array.isArray(f.measured)||f.measured.length!==2||!f.measured.every(n=>Number.isSafeInteger(n)&&n>0)||
      !Array.isArray(f.uncertainty_mm)||f.uncertainty_mm.length!==2||
      !f.uncertainty_mm.every(n=>Number.isFinite(n)&&n>0)||
      Object.keys(f).some(k=>!['frame','left','right','corners','method','measured','lines',
                                'uncertainty_mm','accuracy_verified'].includes(k)))return null;
   if(!f.frame||Object.keys(f.frame).length!==Object.keys(t).length||
      Object.keys(t).some(k=>t[k]!==f.frame[k]&&JSON.stringify(t[k])!==JSON.stringify(f.frame[k]))||
      !['id','crc','cal','generation'].every(k=>Number.isSafeInteger(t[k])&&t[k]>=0)||
      typeof t.tick!=='string'||!/^\d{1,20}$/.test(t.tick)||
      m.key!==[t.id.toString(16).padStart(8,'0'),BigInt(t.tick).toString(16).padStart(16,'0'),
               t.crc.toString(16).padStart(8,'0')].join('-'))return null;
   const rows=(a,n)=>Array.isArray(a)&&a.length===6&&a.every(r=>
     Array.isArray(r)&&r.length===n&&r.every(Number.isFinite));
   if(!rows(f.corners,3)||!rows(f.left,2)||!rows(f.right,2))return null;
   for(const eye of [0,1]){
     const poly=eye?f.right:f.left;
     for(const [i,[x,y,z]] of f.corners.entries()){
       const [u,v]=poly[i];
       if(z<=0||u<0||u>=640||v<0||v>=480||
          !(Math.hypot(c.cx-eye*c.d_cx+c.fx*(x-eye*c.baseline_mm)/z-u,c.cy+c.fy*y/z-v)<.1))return null;
     }
     // Both visible quadrilaterals must be convex, on opposite sides of
     // the shared edge, with each bottom/top pair in image order.
     if([0,2,4].some(i=>poly[i][1]<=poly[i+1][1]))return null;
     let side=0;
     for(const edge of [2,4]){
       const q=[poly[0],poly[1],poly[edge+1],poly[edge]];
       for(let i=0;i<4;i++){
         const [x,y]=q[i],[a,b]=q[(i+1)%4],[u,v]=q[(i+2)%4];
         const turn=Math.sign((a-x)*(v-y)-(b-y)*(u-x));
         if(!side)side=turn;
         if(!turn||turn!==(edge===2?side:-side))return null;
       }
     }
   }
   return f;
 }
 // Only the decoded hardware packet can authorize ink over the FPGA cloud.
 // A 2-D annotation, historical box or pose from another packet cannot.
 function spatialKind({m,xyz},box,pose,facet){
   const t=m.frame,s=m.solid;
   if(cloud||archive||snapshot||!xyz||!s||!(box||pose||facet)||
      !m.live||m.origin!=='hardware'||m.accuracy_verified!==false||t?.epoch!==99||
      !m.loc_ok||m.loc_error||!Number.isFinite(m.dt)||Math.abs(m.dt)>1||
      !Array.isArray(m.luma)||m.luma.length!==2||m.confidence_layout!=='axes_r4_q6_v11'||
      m.xyz8?.raw_crc!==t.crc||m.xyz8?.frame!==t.id||xyz.frame!==t.id||xyz.crc!==m.xyz8.crc||
      ![t.id,t.crc,xyz.crc,t.cal,t.generation,m.rx_generation].every(n=>Number.isInteger(n)&&n>=0&&n<=0xffffffff)||
      (s.frame!=null&&s.frame!==t.id)||(s.crc!=null&&s.crc!==t.crc)||
      m.tracking?.volume!==(s.state==='live')||
      typeof t.tick!=='string'||!/^\d{1,20}$/.test(t.tick)||BigInt(t.tick)>0xffffffffffffffffn||
      m.key!==[t.id.toString(16).padStart(8,'0'),BigInt(t.tick).toString(16).padStart(16,'0'),
               t.crc.toString(16).padStart(8,'0')].join('-')||
      ['box','pose','volume','dims','volume_cm3'].some(k=>m[k]!=null))return null;
   // Even a self-consistent reprojection can leave the sensor. Check both
   // eyes before projecting a model or indexing rows of the native slots.
   const target=facet||pose||box;
   for(const poly of [target.left,target.right]){
     if(!Array.isArray(poly)||poly.length!==(facet?6:8)||!poly.every(v=>
       Array.isArray(v)&&v.length===2&&v.every(Number.isFinite)&&
       v[0]>=0&&v[0]<640&&v[1]>=0&&v[1]<480))return null;
   }
   // currentFacet and currentPose have already checked both projections.
   if(facet)return facet===s.facet?'facets':null;
   if(s.facet)return null;
   if(pose)return pose===s.pose&&pose.method!=='observed_facets'&&!('facet' in pose)?'pose':null;
   if(s.state!=='live'||s.pose||s.box!==box||box.fresh!==true||box.hidden_inferred!==true||
      s.frame!==t.id||s.crc!==t.crc||!Number.isSafeInteger(s.support)||s.support<2||
      box.method==='observed_facets'||'facet' in box||box.accuracy_verified!==false||
      !Array.isArray(box.dims)||box.dims.length!==3||!box.dims.every(d=>Number.isFinite(d)&&d>0)||
      !Number.isFinite(box.volume_cm3)||box.volume_cm3<=0||
      !Array.isArray(box.corners)||box.corners.length!==8||!box.corners.every(v=>
        Array.isArray(v)&&v.length===3&&v.every(Number.isFinite)))return null;
   const c=m.cam;
   for(const [i,[x,y,z]] of box.corners.entries()){
     if(z<=0)return null;
     for(const eye of [0,1]){
       const [u,v]=(eye?box.right:box.left)[i];
       if(!(Math.hypot(c.cx-eye*c.d_cx+c.fx*(x-eye*c.baseline_mm)/z-u,c.cy+c.fy*y/z-v)<.1))return null;
     }
   }
   return 'cuboid';
 }
 function spatialReady(frame){
   return frame===shown&&frame.owner===generation&&overlay&&view!=='raw'&&
     currentLive()&&!$('sheet').open&&!frame.poorLight&&age()<withdrawAt;
 }
 let facetInk=null;
 function annotate(shot){
   if(shot.facet&&overlay&&view!=='raw'){
     const poly=view==='right'?shot.facet.right:shot.facet.left;
     for(const [i,j,color] of Space.facetEdges){
       line(poly[i],poly[j],'#04131dcc',3.8,[6,4]);
       line(poly[i],poly[j],color,1.9,[6,4]);
     }
     for(const [x,y] of poly){
       g.fillStyle='#071820';g.fillRect(x-3,y-3,6,6);
       g.fillStyle='#fff';g.fillRect(x-1.5,y-1.5,3,3);
     }
     const top=Math.min(...poly.map(v=>v[1]));
     caption(Math.min(...poly.map(v=>v[0])),top>42?top-15:Math.max(...poly.map(v=>v[1]))+15,
             '双面候选 · 尺寸待核','#ffd38b');
     facetInk=shot.m.frame.id;
     return;
   }
   const obj=shot.box||shot.pose||shot.plane;
   if(!obj||!overlay||view==='raw')return;
   const poly=obj[view==='right'?'right':'left'],closed=!!(shot.box||shot.pose);
   const edges=closed?[1,2,4].flatMap(bit=>poly.map((_,i)=>[i,i^bit]).filter(([i,j])=>i<j)):
         [[0,1],[1,2],[2,3],[3,0]];
   let hidden=[];
   if(closed){
     // A rear edge is hidden only when neither incident outward face points at this eye.
     const eye=[view==='right'?shot.m.cam.baseline_mm:0,0,0], c=obj.corners;
     hidden=edges.map(([i,j])=>[1,2,4].filter(k=>k!==(i^j)).every(k=>
       c[i].reduce((s,x,q)=>s+(x-c[i^k][q])*(eye[q]-x),0)<0));
   }
   for(const [k,[i,j]] of edges.entries()){
     const a=poly[i],b=poly[j],pat=hidden[k]?[5,4]:[];
     line(a,b,'#03131ab0',3.2,pat);
     line(a,b,shot.pose?'#ffc65b':hidden[k]?'#ffd38b':closed?'#55ffe5':(k%2?'#85c7ff':'#67ffe1'),1.65,pat);
   }
   const guide=shot.m.tracking?.view||shot.m.face?.view;
   if(!closed&&guide?.angle_deg&&shot.m.outcome!=='first'){
     // Highlight the physical end that should move away. Never displace the
     // measured contour to show the suggested position.
     const [i,j]=guide.away==='right'?[1,2]:[0,3];
     const a=poly[i],b=poly[j];
     line(a,b,'#ffc670',2.8);
     const tip=guide.away==='right'?'右端':'左端';
     const l=(a[0]+b[0])*.5;
     caption(l+(guide.away==='right'?10:-90),(a[1]+b[1])*.5,tip+'往远处转','#ffcf82');
   }
   for(const [x,y] of poly){g.fillStyle='#10212a';g.fillRect(x-3.2,y-3.2,6.4,6.4);g.fillStyle='#fff';g.fillRect(x-1.7,y-1.7,3.4,3.4)}
   const x=Math.min(...poly.map(a=>a[0])),y=Math.min(...poly.map(a=>a[1]));
   const p=obj.xyz,cam=shot.m.cam,side=view==='right'?1:0;
   const u=(p[0]-side*cam.baseline_mm)*cam.fx/p[2]+cam.cx-side*cam.d_cx,v=p[1]*cam.fy/p[2]+cam.cy;
   line([u-6,v],[u+6,v],'#fff',1.4);line([u,v-6],[u,v+6],'#fff',1.4);
   if(!exhibit||!canvas.style.transform)caption(x+4,y>54?y-14:Math.max(...poly.map(a=>a[1]))+16,
       shot.pose?'姿态跟随 · 等待静止':(closed?'箱心':'面心')+' Z '+fmt(p[2])+' mm',shot.pose?'#ffc65b':closed?'#65ffe3':'#e5f6ff');
 }
 function surfaceMark(shot){
   const p=shot.xyz?.surface;
   if(!p||shot.pose||shot.facet||!overlay||view==='raw')return;
   const [u,v]=view==='right'?p.right:p.uv,color='#e7acff';
   const rim=shot.m.surface?.rim;
   if(rim){
     const [a,b]=view==='right'?rim.right:rim.left;
     line(a,b,'#041019',4);
     line(a,b,'#75f6d8',2);
     for(const [x,y] of [a,b]){
       g.fillStyle='#061a21';g.fillRect(x-4,y-4,8,8);
       g.fillStyle='#75f6d8';g.fillRect(x-2.5,y-2.5,5,5);
     }
   }
   const d=[[u-8,v],[u,v-8],[u+8,v],[u,v+8]];
   for(let i=0;i<4;i++)line(d[i],d[(i+1)%4],'#07131c',4);
   for(let i=0;i<4;i++)line(d[i],d[(i+1)%4],color,2);
   if(!shot.box&&!shot.plane){
     caption(u+11,v-15,'FPGA 表面点 · Z '+fmt(p.xyz_mm[2])+' mm',color);
   }
 }
 // Enlarge only the viewport. The original 640 x 480 canvas, raw Q6
 // packet, re-projection and inverse pointer transform keep one coordinate system.
 let exhibit=false, closeBox=true;
 function frameBox(){
   const poly=shown?.box?.[view==='right'?'right':'left'];
   const enable=exhibit&&archive&&!!poly&&view!=='raw';
   let scale=1;
   if(enable){
     const x=poly.map(p=>p[0]),y=poly.map(p=>p[1]);
     const left=Math.min(...x),right=Math.max(...x),top=Math.min(...y),bottom=Math.max(...y);
     const fit=Math.min(3,640/Math.max(1,right-left)/1.7,480/Math.max(1,bottom-top)/1.85);
     $('region').hidden=!(fit>1.12);
     if(closeBox&&fit>1.12){
       scale=fit;
       const center=(a,b,size)=>Math.max(size/(2*fit),Math.min(size-size/(2*fit),(a+b)/2));
       const pane=canvas.parentElement;
       const s=fit*Math.min(pane.clientWidth/640,pane.clientHeight/480);
       const dx=s*(320-center(left,right,640)),dy=s*(240-center(top,bottom,480));
       canvas.style.transform='translate('+dx+'px,'+dy+'px) scale('+scale+')';
     }
   }else $('region').hidden=true;
   if(scale===1)canvas.style.removeProperty('transform');
   $('region').setAttribute('aria-pressed',String(scale>1));
   set('region',scale>1?'看全图':'箱体近景');
   if(archive&&shown)set('exposure',scale>1?'实拍局部 · '+fmt(scale,1)+'×':'开发实拍 · '+shown.m.sample.ref);
 }
 new ResizeObserver(()=>{if(exhibit)frameBox()}).observe(canvas.parentElement);
 $('region').onclick=()=>{closeBox=!closeBox;clearProbe();draw()};
 function layout(on){
   exhibit=!!(on&&archive&&!cloud);
   document.body.classList.toggle('exhibit',exhibit);
   $('exhibit').setAttribute('aria-pressed',String(exhibit));
   set('exhibit',exhibit?'分析布局':'演示布局');
   $('methodNote').hidden=!exhibit;
   closeBox=true;
   if(!exhibit)frameBox();
   if(shown&&archive){
     clearProbe();show(shown);
     if(exhibit&&shown.box)document.querySelector('[data-scene="shape"]').click();
   }else frameBox();
 }
 $('exhibit').onclick=()=>layout(!exhibit);
 function draw(){
   facetInk=null;
   if(!shown||cloud)return;
   if(exhibit)frameBox();
   const {raw:d,m}=shown,depth=view==='depth'||view==='disp';
   const assist=shown.poorLight&&!depth;
   const lut=assist&&darkView?darkGray:gray;
   $('darkView').hidden=!assist;
   $('darkView').setAttribute('aria-pressed',String(assist&&darkView));
   set('darkView',assist&&darkView?'恢复原亮度':'暗场提亮');
   canvas.classList.toggle('nativeQ',depth);
   $('heatBar').hidden=!depth;
   if(depth){
     shade(d,m);
   }else if(view==='raw'){
     for(let y=0;y<240;y++){
       for(let x=0;x<320;x++){
         const k=(y*1280+2*x)*7,b=y*640+x;
         rgba[b]=lut[d[k]];rgba[b+320]=lut[d[k+1]];
         rgba[b+153600]=lut[d[k+2]];rgba[b+153920]=lut[d[k+3]];
       }
     }
   }else{
     for(let i=0,k=offset[view];i<rgba.length;i++,k+=7)rgba[i]=lut[d[k]];
   }
   g.putImageData(image,0,0);
   if(view==='raw'){
     ['原始左目','原始右目','校正左目','校正右目'].forEach((t,i)=>caption(i%2*320+14,Math.floor(i/2)*240+219,t,'#d0ebf6'));
     line([320,0],[320,480],'#112030');line([0,240],[640,240],'#112030');
   }
   annotate(shown);surfaceMark(shown);
   if(assist&&darkView)caption(15,53,'提亮预览 · 测距暂停','#ffcf82');
   if(pin&&['left','depth','disp'].includes(view)){
     for(const [i,p] of pin.entries()){
       const [x,y]=p.uv;
       line([x-6,y],[x+6,y],'#ffd391');line([x,y-6],[x,y+6],'#ffd391');
       caption(x+10,y-14,(i?'B':'A')+' '+fmt(p.xyz[2])+' mm','#ffd391');
     }
     if(pin.length===2)line(pin[0].uv,pin[1].uv,'#ffd391',1.2,[4,3]);
   }
 }
 function clearProbe(){
   pin=null;$('clearProbe').hidden=true;
   set('probe',view==='right'||view==='raw'?'选择左校正、深度或视差图即可点选测距':'点击两点测距 · 坐标和视差取自同一次曝光');
 }
 canvas.onclick=e=>{
   if(!shown||view==='right'||view==='raw')return;
   if(shown.poorLight){
     set('probe','当前画面过暗，暂停像素测距。请补光后再选点。');return;
   }
   const rect=canvas.getBoundingClientRect(),s=Math.min(rect.width/640,rect.height/480);
   const x=Math.floor((e.clientX-rect.left-rect.width/2)/s+320);
   const y=Math.floor((e.clientY-rect.top-rect.height/2)/s+240);
   if(x<0||y<0||x>=640||y>=480)return;
   if(!archive&&!snapshot&&!frozen)freeze(true);
   const {m,raw}=shown,cam=m.cam,i=(y*640+x)*7,q=qAt(raw,i);
   const d=q/64-cam.d_cx;
   if(q<=0||q>=6144||!(d>0)){set('probe','('+x+', '+y+') 无有效视差，换一个点');return}
   const z=cam.fx*cam.baseline_mm/d;
   const xyz=[(x-cam.cx)*z/cam.fx,(y-cam.cy)*z/cam.fy,z];
   let desc='('+x+', '+y+')  '+fmt(q/64,3)+' px　Z '+fmt(z)+' mm';
   if((view==='depth'||view==='disp')&&(heatStrict||heightView)&&!Q6Heat.original(q,raw[i+6])){
     set('probe','('+x+', '+y+')  未通过原生强可信检查，不参与两点测量');return;
   }
   if(heightView&&above)desc+='　相对箱底 '+fmt(above(x,y,q))+' mm';
   if((raw[i+6]&18)!==2){set('probe',desc+' · 低可信，不参与两点测量');return}
   if(!pin||pin.length===2)pin=[];
   pin.push({uv:[x,y],xyz});
   if(pin.length===2){
     const distance=Math.hypot(...xyz.map((x,i)=>x-pin[0].xyz[i]));
     desc+='　AB '+fmt(distance)+' mm';
   }else desc+='　已选 A 点';
   $('clearProbe').hidden=false;set('probe',desc);draw();
 };
 $('clearProbe').onclick=()=>{clearProbe();draw()};
 for(const b of $('viewButtons').children)b.onclick=()=>{
   if(heightView)clearProbe();
   heightView=false;above=null;
   const wasRaw=view==='raw';
   view=b.dataset.view;
   for(const el of b.parentNode.children)el.classList.toggle('active',el===b);
   $('palette').hidden=!(view==='disp'||view==='depth');
   $('layers').hidden=view==='raw';
   if(!pin)clearProbe();
   draw();
   if(wasRaw!==(view==='raw'))Space.refreshInk();
 };
 $('palette').onclick=()=>{palette=(palette+1)%colors.length;draw()};
 $('layers').onclick=()=>{overlay=!overlay;set('layers',overlay?'测量线':'已隐藏');active('layers',overlay);draw();Space.refreshInk()};
 function badge(t,c=''){
   set('state',t);$('state').className='badge '+c;
 }
 function status(t,c=''){
   set('source',t);$('linkState').className='badge '+c;
 }
 function stats(m){
   if(archive)return;
   const rates=m?.rates;
   for(const [id,key] of [['sensor','sensor'],['rx','intact'],['poses','faces'],['solids','solids']])set(id,fmt(rates?.[key],2));
   set('miss',rates?.counts?.missing??'—');
   set('display',m?.live&&!frozen?fmt(lastFPS,1):'—');
   set('key',m?.frame?('#'+m.frame.id):'—');
   set('profile',m?.frame?('E'+m.frame.epoch+' · VGA · D96 / Q6'):'VGA · D96 / Q6');
   set('skew',m?fmt(m.dt,3)+' 行':'—');
   set('alert',m?fmt(m.alert_ms,2)+' ms':'—');
   set('loc',m?fmt(m.location_ms,2)+' ms':'—');
   const low=poorLight(m);
   set('nearest',low?'未知':m?.nearest?fmt(m.nearest.z_mm,0)+' mm':'—');
   set('zoneTitle',low?'低光预警':'片上预警');
   const levels=['未报警','预警','危险','未知'];
   for(const [i,el] of [...$('zones').querySelectorAll('span')].entries()){
     const raw=m?.sectors?.[i]??3;
     // Keep red and yellow hardware alarms. A dark, silent sector cannot
     // be presented as clear. Expose the original vote in the tooltip.
     const level=low&&raw===0?3:raw;
     if(el.dataset.raw!==String(raw)||el.dataset.level!==String(level)||el.dataset.low!==String(low)){
       el.dataset.raw=String(raw);el.dataset.level=String(level);el.dataset.low=String(low);
       el.title='硬件'+(levels[raw]||'未知')+(low?' · 光照不足，距离未知':'');
     }
   }
 }
 const number=(x,n=1)=>x==null?'—':fmt(x,n);
 function row(i,label,value,extra='',fail=false){
   const c='abcd'[i];set('l'+c,label);set('v'+c,value);set('e'+c,extra);$('e'+c).classList.toggle('warn',fail);
 }
 function blocked(m){
   const reason=m?.solid?.reason||m?.evidence?.combined;
   return ['side_reaches_border','occluding_layer','object_continues','unresolved_silhouette','unresolved_outer_edge','too_few_optical_lines','no_roof_range','missing_wall_range'].includes(reason)?reason:null;
 }
 function facetAdvice(f,cam){
   // Guidance for THIS exposure only. Does not publish dimensions or change a verdict.
   const spans=[2,4].map(side=>Math.min(...[f.left,f.right].flatMap(poly=>{
     const ax=poly[1][0]-poly[0][0],ay=poly[1][1]-poly[0][1],height=Math.hypot(ax,ay);
     return [0,1].map(end=>Math.abs(ax*(poly[side+end][1]-poly[end][1])-
       ay*(poly[side+end][0]-poly[end][0]))/height);
   })));
   const short=Math.min(...spans),up=f.corners[1].map((x,j)=>x-f.corners[0][j]);
   const above=([x,y,z],eye)=>up[0]*(x-eye*cam.baseline_mm)+up[1]*y+up[2]*z;
   const level=[0,1].every(eye=>above(f.corners[0],eye)<0&&above(f.corners[1],eye)>0);
   // Two matching-window widths are a positioning cue, never a confidence threshold.
   const cue=facetGuide(f,cam);
   if(cue)return '窄面投影约 '+Math.round(short)+' px。'+cue;
   const steer=short<22?'将窄面多转向镜头。':'';
   const lift=level?'抬高整副双摄，向下看见箱顶。':'';
   return '窄面投影约 '+Math.round(short)+' px。'+(lift+steer||'让箱底和四周地面清晰可见。');
 }
 // BEGIN facetGuide
 // Use only on a current, authenticated open fold (studio.js: currentFacet).
 // Returns a single suggestion, or the empty string when no safe move follows.
 // No hidden vertices, estimated package dimensions or state from past frames.
 function facetGuide(f,cam){
   const finite=Number.isFinite;
   const rows=(a,k)=>Array.isArray(a)&&a.length===6&&a.every(
     r=>Array.isArray(r)&&r.length===k&&r.every(finite));
   if(!cam||!['fx','fy','cx','cy','baseline_mm','d_cx'].every(k=>finite(cam[k]))||
      cam.fx<=0||cam.fy<=0||cam.baseline_mm<=0||
      !f||f.method!=='observed_facets'||f.accuracy_verified!==false||
      !Number.isSafeInteger(f.lines)||f.lines<4||
      !Array.isArray(f.measured)||f.measured.length!==2||
      !f.measured.every(n=>Number.isSafeInteger(n)&&n>=8)||
      !Array.isArray(f.uncertainty_mm)||f.uncertainty_mm.length!==2||
      !f.uncertainty_mm.every(n=>finite(n)&&n>0)||
      !rows(f.corners,3)||!rows(f.left,2)||!rows(f.right,2))return '';

   const p=f.corners,q=p[0],B=cam.baseline_mm;
   const sub=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
   const add=(a,b,t)=>[a[0]+t*b[0],a[1]+t*b[1],a[2]+t*b[2]];
   const dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
   const norm=a=>Math.hypot(...a);
   const unit=a=>{const r=norm(a);return a.map(x=>x/r);};
   const cross=([x,y,z],[a,b,c])=>[y*c-z*b,z*a-x*c,x*b-y*a];
   const up=sub(p[1],q),n=unit(up),arm=[sub(p[2],q),sub(p[4],q)];
   const center=[B/2,0,0],ray=sub(q,center),flat=add(ray,n,-dot(ray,n)),g=unit(flat);
   // The observed upright is a local axis, not a calibrated floor. Only
   // recommend a pivot for two perpendicular sides meeting at the near corner.
   // uncertainty_mm is a local displacement per projected pixel. It is not a
   // standard deviation. Abstain when one pixel can already move an end by 1/8.
   if(!(norm(up)>0&&norm(flat)>0&&n[1]<-.90&&Math.abs(n[2])<.30&&g[2]>.75)||
      arm.some((a,i)=>!(norm(a)>8*f.uncertainty_mm[i]&&dot(g,a)>0&&Math.abs(dot(unit(a),n))<.025&&
        norm(sub(sub(p[3+2*i],p[2+2*i]),up))<.02*norm(up)))||
      Math.abs(dot(unit(arm[0]),unit(arm[1])))>.025)return '';

   // Return the worst perpendicular width of each wall in either eye,
   // checking both ends. Reject a sign change (lost or swapped wall).
   function inspect(points,original=false){
     let border=Infinity,near=0;
     const spans=[Infinity,Infinity],signs=[0,0];
     for(let eye=0;eye<2;eye++){
       const uv=[];
       for(let i=0;i<6;i++){
         const [x,y,z]=points[i];
         const u=cam.cx-eye*cam.d_cx+cam.fx*(x-eye*B)/z,v=cam.cy+cam.fy*y/z;
         const d=cam.fx*B/z+cam.d_cx;
         if(!(z>0&&u>4&&u<636&&v>4&&v<476&&d>0&&d<96))return null;
         if(original){
           const m=(eye?f.right:f.left)[i];
           if(Math.hypot(u-m[0],v-m[1])>=.1)return null;
         }
         border=Math.min(border,u,v,640-u,480-v);
         near=Math.max(near,d);
         uv.push([u,v]);
       }
       const [x,y]=uv[0],ux=uv[1][0]-x,uy=uv[1][1]-y,h=Math.hypot(ux,uy);
       if(!(h>12&&uy<0))return null;
       for(let a=0;a<2;a++){
         const j=2+2*a;
         if(uv[j][1]<=uv[j+1][1])return null;
         for(let k=j;k<=j+1;k++){
           const w=(ux*(uv[k][1]-y)-uy*(uv[k][0]-x))/h;
           if(!(Math.abs(w)>12)||(signs[a]&&Math.sign(w)!==signs[a]))return null;
           signs[a]=Math.sign(w);
           spans[a]=Math.min(spans[a],Math.abs(w));
         }
       }
       if(signs[0]===signs[1])return null;
     }
     return {width:Math.min(...spans),sign:signs[0],border,near};
   }
   const now=inspect(p,true);
   if(!now)return '';
   // Two ZNCC windows are a framing target only. Keep room for imperfect
   // hand placement, calibration error and the D96 and image boundaries.
   const goal=22;
   const enough=s=>s&&s.width>=goal&&s.border>=12&&s.near<=92&&s.sign===now.sign;
   if(enough(now))return '';
   const path=s=>s&&s.sign===now.sign;

   // Rotate around the ACTUAL common upright. The unobserved centre of
   // the box is not a valid pivot. Rodrigues preserves each visible corner.
   const side=p.map(a=>sub(a,q)),radial=side.map(a=>add(a,n,-dot(a,n)));
   const sweep=side.map(a=>cross(n,a));
   function rotate(deg){
     const angle=deg*Math.PI/180,c=Math.cos(angle)-1,s=Math.sin(angle);
     return p.map((a,i)=>add(add(a,radial[i],c),sweep[i],s));
   }
   // A 5 degree instruction must still work half a step on either side.
   // Test intermediate steps too so the visible fold never swaps sides.
   const open=[true,true];
   for(let step=5;step<=45;step+=5){
     const choices=[];
     for(const k of [0,1]){
       if(!open[k])continue;
       const sign=k===0?-1:1;
       const moved=rotate(sign*step);
       const a=inspect(rotate(sign*(step-2.5))),b=inspect(moved),c=inspect(rotate(sign*(step+2.5)));
       open[k]=path(a)&&path(b)&&path(c);
       if(!open[k]||!enough(a)||!enough(b)||!enough(c))continue;
       const dz=[2,4].map(i=>moved[i][2]-p[i][2]);
       // Point to the end with the clearer depth motion. "Left" and "right"
       // always refer to the image, independent of the order of the faces.
       const pick=Math.abs(Math.abs(dz[0])-Math.abs(dz[1]))<.01?
          (dz[0]>dz[1]?0:1):(Math.abs(dz[0])>Math.abs(dz[1])?0:1),idx=2+2*pick;
       const travel=norm(sub(moved[idx],center))-norm(sub(p[idx],center));
       if(!(travel*dz[pick]>0&&Math.abs(travel)>1))continue;
       const left=(pick===0)===(now.sign<0);
       choices.push({left,away:travel>0,width:Math.min(a.width,b.width,c.width)});
     }
     if(!choices.length)continue;
     choices.sort((a,b)=>b.width-a.width);
     if(choices.length>1&&choices[0].width-choices[1].width<1)break;
     const {left,away}=choices[0],end=left?'左端':'右端',move=away?'往远处推':'往镜头拉';
     return '按住两面交界的竖棱底角，把画面'+end+move+'，转约 '+step+'° 后松手静置。';
   }

   // Translating in the plane normal to the upright assumes a standing box.
   // Only a short move along the line to the rig's midpoint is meaningful.
   const direction=now.near>92||now.border<12?1:-1;
   const slide=d=>p.map(a=>add(a,g,d*direction));
   const limit=Math.min(350,.35*norm(flat));
   for(let d=50;d<=limit;d+=50){
     const moves=[slide(d-25),slide(d),slide(d+25)];
     if(direction<0&&norm(sub(moves[2][0],center))<500)break;
     if(direction>0&&moves[2].some(a=>norm(sub(a,center))>3000))break;
     const views=moves.map(a=>inspect(a));
     if(!views.every(path))break;
     if(views.every(enough)){
       const where=direction>0?'向远离镜头的方向':'朝镜头';
       return '保持朝向，将整盒'+where+'平移约 '+(d/10)+' 厘米后静置。';
     }
   }
   return '';
 }
 // END facetGuide
 function guideText(m){
   if(blocked(m))return why(blocked(m));
   const hint=m?.tracking?.view||m?.face?.view;
   if(hint?.angle_deg){
     const turn=hint.away==='right'?'右端':'左端';
     return (hint.common?'侧面太窄。':'仅一面可见。')+'把'+turn+'往远处转约 '+hint.angle_deg+'°，露出相邻面后静置。';
   }
   if(m.solid?.state==='discovering')return '正在用 8 帧找第二面，保持盒子静止。';
   if(hint?.common&&['partial_floor','weak_floor_consensus','no_lower_span'].includes(m.solid?.reason))
     return '地面依据不足。让箱底四周露出桌面，或点“分两次测”。';
   return '当前只量到一面。斜放露出相邻面，或选择“分两次测”。';
 }
 function heightEvidence(e){
   if(!e?.anchor_method)return '';
   const note={native:'顶面有原生视差支持',line:'顶边由图像线段复核',
     band:'顶边由双目窄带复核',unresolved:'顶面证据不足，高度和体积待复核'};
   const half=e.temporal_faces?'前后各 4 帧核过 '+e.temporal_faces+' 个面。':'';
   return half+(note[e.anchor_roof]||'未独立复核顶面')+'。';
 }
 function poorLight(m){
   return !!(m?.live&&(m.dark||m.dim||m.weak_eye||
     (Array.isArray(m.luma)&&m.luma.some(y=>!Number.isFinite(y)||y<33||y>255))));
 }
 function lightNote(m){
   if(m?.weak_eye===1||m?.weak_eye===2){
     return (m.weak_eye===1?'左':'右')+'目偏暗。请检查该镜头是否被挡住。暂停双目测距，保留片上预警。';
   }
   return '请照亮纸盒和桌面。保留片上预警，当前无法确认障碍距离。';
 }
 function geometry(m,box,plane,pose,facet){
   const score=m?.compare?.[selected];
   const distanceError=score?.rel_pct?.[4];
   $('rangeError').hidden=!(exhibit&&box&&Number.isFinite(distanceError));
   if(!$('rangeError').hidden){
     const goal={500:1,1000:1.5,2000:2,3000:3}[m.sample.tier];
     set('rangeError','误差 '+nicePercent(distanceError,2));
     $('rangeError').classList.toggle('warn',distanceError>=goal);
   }
   const surface=m?.origin==='inspection'?m.face:null;
   const point=!poorLight(m)&&!pose&&!facet&&m?.live&&['standing','patch'].includes(m.surface?.source)?shown?.xyz?.surface:null;
   const xyz=box?.xyz||plane?.xyz||point?.xyz_mm;
   let range;
   if(box){
     const values=[...box.dims,box.volume_cm3/1000];
     ['长 L','宽 W','高 H','体积 / L'].forEach((label,i)=>{
       const err=score?.rel_pct?.[i];
       const lim=m.sample?.tier?({500:1,1000:1.5,2000:2,3000:3}[m.sample.tier]):0;
       row(i,label,number(values[i],i===3?2:1),err==null?'':'误差 '+fmt(err,2)+'%',err>=lim);
     });
     const e=archive?(selected==='v19'?m.v19_evidence:null):m.live&&box.fresh?box.evidence:null;
     const tentative=e?.anchor_method&&(!e.anchor_roof||e.anchor_roof==='unresolved');
     badge(tentative?'高度待复核':(routes[e?.anchor_method||box.method]||'箱体候选'),tentative?'wait':'');
     set('modelTitle',m.live&&box.fresh?(tentative?'同帧估计':'同帧量测'):'箱体估计');
     set('rangeCaption','箱心距');set('pointCaption','箱心 XYZ');range=box.rig_range_mm;
     set('reason',m.mode==='adjacent'?'两个独立姿态，按同底面和公共高度配准。':
       m.live&&box.fresh?'初始帧 #'+m.solid.initial+' · '+heightEvidence(e)+'本帧核对 '+box.evidence.lines+' 条边、'+box.evidence.measured.reduce((a,b)=>a+b,0)+' 个深度点。虚线为推断边。':
       '箱心距以双目中点为原点。虚线表示由正交约束推断的遮挡边。');
     if(archive&&selected==='v19'){
       const err=score?.rel_pct?.[4];
       set('modelTitle','V19 · 8 帧自动建模');
       set('reason',(err==null?'本组无独立尺量中心距。':'箱心距误差 '+fmt(err,2)+'%。')+
          heightEvidence(e)+'仅使用这组双目图和原生视差。虚线为推断边。');
     }else if(archive&&selected==='registered'&&m.registered_check){
       const r=m.registered_check;
       set('modelTitle',r.applied?'空场校边':'沿用六面复核');
       set('reason',r.applied?'两眼确认 '+r.boundaries+' 条边从前景过渡到原空场。当前是校边对照解。':
         m.ground?.registered?'地面对齐通过，但轮廓证据不足，保留原三边。':'两眼无法共同确认空场对齐，保留原三边。');
     }else if(m.contact&&(archive?selected==='support':snapshot&&trialView)){
       const k=m.contact,wall=k.kind==='two_walls';
       set('modelTitle',k.applied?(wall?'双立面对照':'接地对照'):'沿用主解');
       set('reason',!k.applied?'额外几何约束不足，保留静置主解。':wall?
          '用两个立面的视差变化复核箱子朝向。当前是对照解，虚线表示推断边。':
          '用四周地面复核箱底，高度变化 '+(k.delta_mm>=0?'+':'')+fmt(k.delta_mm,2)+' mm。当前是对照解。');
     }else if(m.boundary&&(archive?selected==='review':m.origin==='inspection')){
       const c=m.boundary.checks;
       if(m.evidence?.solver==='v19_refine'&&m.evidence.floor_observed===false){
         set('modelTitle',m.evidence.source==='roof_and_wall'?'顶面与立面建模':'双立面建模');
         set('reason','地面缺少可靠深度，使用当前两个可见面定姿。未使用接地修正，虚线表示推断边。');
       }else if(m.boundary.applied&&c){
         const n=c.tiles.filter(v=>v>0).length;
         set('modelTitle',m.evidence?.solver==='v19_refine'&&m.evidence?.solution!=='six'?'双目联合精测':'六面复核');
         const roof=c.roof_evidence==='unresolved'?'顶缘未独立复核，高度和体积待确认。':'虚线表示推断边。';
         set('reason','原生视差支持 '+n+' 个可见面，轮廓最大修正 '+fmt(c.contour_shift_px,2)+' px。'+roof);
       }else{
         set('modelTitle','保留初始解');
         set('reason','复核未通过，保留原有三边。'+(m.boundary.reason==='few_supported_planes'?'深度支持面不足。':'修正证据不足。'));
       }
     }
   }else if(pose){
     ['长 L','宽 W','高 H','体积 / L'].forEach((s,i)=>row(i,s,'—'));
     set('modelTitle','姿态跟随');badge('等待静止','wait');
     set('pointCaption','箱心 XYZ');set('rangeCaption','箱心距');
     set('reason','第 '+pose.frame+' 帧双目核对 '+pose.evidence.lines+' 条边。金色线框表示当前位置，静止确认后再显示尺寸。');
   }else if(facet){
     ['长 L','宽 W','高 H','体积 / L'].forEach((s,i)=>row(i,s,'—'));
     set('modelTitle','双面重建');badge('尺寸待核','wait');
     set('pointCaption','箱心 XYZ');set('rangeCaption','箱心距');
     set('reason','第 '+facet.frame.id+' 帧 · 支持点 '+facet.measured.join(' / ')+
       '。背面未观测，暂不报尺寸。'+facetAdvice(facet,m.cam));
   }else if(plane){
     const ext=surface?.observed_median_mm||plane.observed;
     row(0,'横向 A',number(ext[0]));row(1,'纵向 B',number(ext[1]));row(2,'厚度','—');row(3,'体积 / L','—');
     badge(m.outcome==='first'?'已记录第一面':surface?'静置核对':'已定位正面');
     set('modelTitle',surface?'可见面中位值':'可见面投影');
     set('pointCaption','面心 XYZ');set('rangeCaption','面心距');
     range=Math.hypot(xyz[0]-m.cam.baseline_mm/2,xyz[1],xyz[2]);
     set('reason',surface?'静置 '+surface.votes+'/8 帧支持，两边极差 '+surface.span_mm.map(x=>fmt(x,2)).join(' / ')+' mm。'+(blocked(m)?why(blocked(m)):'厚度未观测。'):
       guideText(m));
   }else if(point){
     ['长 L','宽 W','高 H','体积 / L'].forEach((s,i)=>row(i,s,'—'));
     const rim=m.surface.rim;
     badge('定位到表面','info');
     set('modelTitle',rim?'可见边与表面点':m.surface.source==='standing'?'离地物体候选':'局部表面');
     set('rangeCaption','点距');set('pointCaption','采样点 XYZ');
     range=Math.hypot(xyz[0]-m.cam.baseline_mm/2,xyz[1],xyz[2]);
     set('reason',rim?'青线标出双目确认的'+(rim.edge==='top'?'上沿，底边':'底边，上沿')+
       '待确认。菱形是板端实测点。保留箱底四周的桌面，露出相邻面。':m.surface.source==='standing'?
       '两眼边缘和连续观测支持这个离地点。紫色菱形标出板端采样点。三边尚未确认。':
       '片上候选有连续的双目纹理和视差支持。紫色菱形标出实测点。外轮廓尚未确认。');
   }else{
     ['长 L','宽 W','高 H','体积 / L'].forEach((s,i)=>row(i,s,'—'));
     set('modelTitle','测量结果');set('pointCaption','左目 XYZ');set('rangeCaption','中心距');
     let k=archive?m?.evidence?.[selected]:m?.solid?.state==='discovering'?'discovering':blocked(m)||m?.tracking?.reason||m?.evidence?.combined;
     if(archive&&score)k=score.reason;
     const empty=m?.sample?.partition==='empty'||m?.outcome==='reference';
     badge(poorLight(m)?'光照不足':!m?'等待观测':empty?'空场':archive?'本组拒测':snapshot?'未解出箱体':'寻找边界',empty?'info':'wait');
     set('reason',poorLight(m)?lightNote(m):
          !m?'尚无当前帧。旧读数已清空。':empty?'当前没有可信的箱体三边。':
          (k&&k!=='ok'?why(k):'可见证据不足，请让双目同时看见完整箱体。'));
   }
   if(point&&!box&&!plane)set('uv','u '+point.uv[0]+'  v '+point.uv[1]);
   else if(xyz){
     const cam=m.cam;
     set('uv','u '+fmt(cam.cx+cam.fx*xyz[0]/xyz[2])+'  v '+fmt(cam.cy+cam.fy*xyz[1]/xyz[2]));
   }else set('uv','—');
   set('position',xyz?xyz.map(v=>fmt(v)).join(' / '):'—');
   set('range',number(range));set('units','mm');
 }
 function frameTools(available){
   if(archive)return;
   for(const id of ['hold','alignment','chipCompare','pack'])$(id).disabled=!available;
 }
 // Explicit station intent. Layout selection never creates an observation.
 const stationXYZ=!archive&&config.get('view')==='depth-xyz';
 let stationApplied=false, missingCloud=false;
 function requireCloud(pkt){
   if(!stationXYZ||archive||snapshot||frozen)return;
   const {m,xyz}=pkt, id=m.frame, tag=m.xyz8;
   missingCloud=!(m.live===true&&m.origin==='hardware'&&id?.epoch===99&&
                  m.capture_class===42&&Number.isSafeInteger(id.id)&&
                  Number.isSafeInteger(id.crc)&&xyz&&xyz.frame===id.id&&
                  Number.isSafeInteger(xyz.crc)&&tag?.crc===xyz.crc&&tag?.raw_crc===id.crc);
   if(missingCloud)throw Error('缺少同帧硬件 XYZ，暂停显示');
 }
 function applyFirstView(){
   if(!stationXYZ||stationApplied||archive||snapshot||frozen)return;
   const depth=document.querySelector('[data-view="depth"]');
   const xyz=document.querySelector('[data-scene="xyz"]');
   if(!xyz||xyz.hidden||(!cloud&&!depth))throw Error('缺少已验证点云入口');
   if(!cloud&&view!=='depth')depth.click();
   if(Space.mode()!=='xyz')xyz.click();
   if((!cloud&&view!=='depth')||Space.mode()!=='xyz')throw Error('无法启动深度与同帧点云');
   stationApplied=true;
 }
 function secondaryURL(){
   let url='/?cloud=1';
   if(archive)return url+'&review=1&n='+String(subset[cursor]?.index||0);
   if(prefetch)url+='&pipeline=1';
   if(lead)url+='&lead=1';
   if(stationXYZ)url+='&view=depth-xyz';
   return url;
 }
 function show(pkt){
   const m=pkt.m;
   if(!pkt.raw)throw Error('没有可读取的图像');
   requireCloud(pkt);
   const now=m.live&&m.solid?.state==='live';
   if(now&&(!m.solid.box?.fresh||m.frame.id!==m.solid.frame||m.frame.crc!==m.solid.crc))
     throw Error('实时量测与当前帧不一致');
   const support=archive?selected==='support':snapshot&&trialView;
   const low=poorLight(m);
   const partial=m.live&&m.solid?.state==='facets';
   const facet=partial&&!archive&&!snapshot&&!low?currentFacet(pkt):null;
   const box=low||partial?null:support?m.contact?.model:archive?m[selected==='combined'?'box':selected]:now?m.solid.box:m.box;
   if(snapshot){
     $('checkContact').hidden=!(m.contact?.applied&&m.contact.model&&m.box);
     set('checkContact',trialView?'返回主解':m.contact?.kind==='contact'?'接地对照':'双立面对照');
     active('checkContact',trialView);
   }
   const pose=low||box||archive||snapshot?null:currentPose(m);
   const plane=low||box||pose||partial||m.solid?.pose?null:m.tracking?.plane||m.face?.plane;
   const restored=shown?.poorLight&&!low;
   if(!shown){
     clearTimeout(gapMessage);
     canvas.style.transition='';
     frameTools(true);
     clearProbe();
   }
   if(!low)darkView=false;
   shown={...pkt,box,plane,pose,facet,poorLight:low,owner:generation,
          spatialKind:low?null:spatialKind(pkt,box,pose,facet),spatialReady};
   $('emptyView').hidden=true;
   if(low){
     pin=null;$('clearProbe').hidden=true;
     set('probe','光照不足 · 暂停测距，保留原始图像与硬件预警');
   }else if(restored)clearProbe();
   canvas.classList.remove('past');
   $('groundProof').hidden=!(m.ground&&!m.live);
   if(m.ground){
     $('groundProof').dataset.found=m.ground.accepted?'yes':'no';
     set('groundProof',m.ground.accepted?'核对表面点 ↗':'查看空场检查 ↗');
   }
   if(!archive){
     status(snapshot?'静置原帧':frozen?'定格中':'真板在线',snapshot||frozen?'info':'');
     const light=low&&m.luma?'  ·  亮度 '+m.luma.map(v=>fmt(v,0)).join(' / '):'';
     set('exposure',(snapshot?'静置末帧':frozen?'定格':'实时')+'  #'+m.frame.id+light);
     set('stamp','CRC '+Number(m.frame.crc).toString(16).padStart(8,'0').toUpperCase());
   }else{
     set('exposure','开发实拍 · '+m.sample.ref);
     set('stamp','校验 '+m.sensor_digest);
     set('truth',m.ruler?'尺量 '+m.ruler.map(v=>fmt(v,1)).join(' × ')+' mm'+
       (m.compare?.combined?.truth?.[4]?'　箱心距 '+fmt(m.compare.combined.truth[4])+' mm':''):'留出本组空场，检查误报');
     if(m.ruler&&!m.compare?.combined?.truth?.[4]&&m.compare?.prior?.truth?.[4]){
       set('truth',$('truth').textContent+'　箱心距 '+fmt(m.compare.prior.truth[4])+' mm');
     }
     const score=m.compare?.[selected];
     let verdict=m.ruler?(box?(score.pass_sides?'三边达到内部目标':'三边未全达标'):'拒测，计入分母'):(box?'出现空场误报':'无三边误报');
     if(exhibit){
       const group=({measured:'尺量',earlier:'早期',empty:'对照'})[m.sample.partition];
       set('methodNote',group+' · '+(algorithms.find(b=>b.dataset.fit===selected)?.textContent||''));
       if(box&&score?.rel_pct?.length===5){
         const goal={500:1,1000:1.5,2000:2,3000:3}[m.sample.tier];
         const bad=['长','宽','高','体积','箱心距'].filter((_,i)=>!(score.rel_pct[i]<goal));
         verdict='目标 < '+goal+'% · '+(bad.length?bad.join('、')+'未达标':'五项达标');
       }
       $('caseStatus').dataset.ok=!m.ruler&&!box||!!score?.pass_all?'yes':'no';
     }
     set('caseStatus',verdict);
   }
   set('invalid',nicePercent(m.invalid,2));set('trusted',nicePercent(m.trusted,2));
   stats(m);geometry(m,box,plane,pose,facet);draw();Space.show(shown);
   applyFirstView();
   rendered++;document.body.dataset.source=m.origin;
   document.body.dataset.frame=m.frame?.id??m.sample?.ref??'';
 }
 function clear(msg,retain=false){
   clearTimeout(gapMessage);
   frameTools(false);
   // The brightness aid belongs to one exposure. A retained background
   // must not show transformed pixels after their caption has disappeared.
   if(retain&&shown?.poorLight&&darkView&&['raw','left','right'].includes(view)){
     darkView=false;draw();
   }
   darkView=false;$('darkView').hidden=true;
   heightView=false;above=null;heatLock=null;$('heatBar').hidden=true;
   shown=null;facetInk=null;pin=null;clearProbe();$('groundProof').hidden=true;
   if(exhibit){frameBox();set('methodNote','')}
   // Withdraw every observation immediately. Delay only the visual dimming
   // and the central message, so a short break doesn't flash the preview.
   canvas.style.transition=retain?'opacity 180ms ease-in 90ms':'';
   canvas.classList.toggle('past',retain);
   // Retain just the last unannotated pixels across a short gap. No target,
   // geometry, or selectable measurement survives the withdrawn exposure.
   if(retain)g.putImageData(image,0,0);
   else{g.fillStyle='#070d12';g.fillRect(0,0,640,480)}
   $('emptyView').hidden=retain;set('emptyView',msg);
   if(retain){
     set('probe','已暂停测距，等待新帧');
     gapMessage=setTimeout(()=>{$('emptyView').hidden=false},150);
   }
   set('exposure',retain?'上一帧 · 读数已撤下':'—');set('stamp','—');set('invalid','—');set('trusted','—');
   geometry(null);Space.show(null);stats(null);
   document.body.dataset.source='';document.body.dataset.frame='';
 }
 function offline(gap=false,cutPending=false){
   if(!archive&&!snapshot&&!frozen){
     if(lastOK||shown||cutPending)newContext();
     if(shown)clear(gap?'上一帧 · 已停更，读数已撤下':'未收到新帧，已撤下读数',gap&&!cloud);
     else if(!canvas.classList.contains('past'))set('emptyView','等待完整双目帧');
     if(typeof missingCloud!=='undefined'&&missingCloud){
       set('emptyView','缺少同帧硬件 XYZ，等待完整输入');
       status('点云未核验','err');
     }else status('等待硬件','wait');
     last='';visits.length=0;lastFPS=0;lastOK=0;
   }
 }
 const threaded=config.get('verify')==='worker'&&typeof Worker==='function';
 const prefetch=!threaded&&config.get('pipeline')==='1';
 const lead=prefetch&&config.get('lead')==='1';
 let headerReads=0;
 // A header-led successor can finish decoding while the previous body
 // is still in flight. Do not replace the first canvas in the same
 // rendering opportunity. This fence is never evidence of presentation.
 let paintTurn=null;
 function endTurn(turn,ready=false){
   if(!turn||turn!==paintTurn)return;
   paintTurn=null;
   if(turn.raf!==null)cancelAnimationFrame(turn.raf);
   turn.pipe?.port1.close();turn.pipe?.port2.close();
   clearTimeout(turn.timer);
   turn.release?.(ready);
 }
 function markTurn(){
   const turn=paintTurn={};
   turn.raf=requestAnimationFrame(()=>{
     if(turn!==paintTurn)return;
     turn.raf=null;
     if(!turn.release){paintTurn=null;return}
     // A Promise resolved inside rAF can run its microtasks before other
     // callbacks in the same refresh. Resume in a subsequent task instead.
     const pipe=turn.pipe=new MessageChannel();
     pipe.port1.onmessage=()=>endTurn(turn,true);
     pipe.port2.postMessage(0);
   });
 }
 function waitTurn(turn){
   return new Promise(resolve=>{
     turn.release=resolve;
     // A suspended rAF must not keep a frame or its successor alive past
     // the ordinary withdrawal deadline, even when no redraw is possible.
     turn.timer=setTimeout(()=>endTurn(turn),Math.max(0,Math.ceil(withdrawAt-age())));
   });
 }
 let verifier=null,ticket=null,token=0,verifyFailures=0;
 function stopReader(fault){
   const prev=ticket;
   ticket=null;
   if(verifier)verifier.terminate();
   verifier=null;
   if(prev){
     clearTimeout(prev.timer);
     prev.finish({error:fault||new DOMException('暂停','AbortError')});
   }
 }
 function offThread(after){
   if(!verifier){
     const worker=new Worker('/live-reader.js');
     verifier=worker;
     const failed=()=>{
       if(worker===verifier){verifyFailures++;stopReader(Error('校验进程中断'))}
     };
     worker.onerror=e=>{e.preventDefault();failed()};
     worker.onmessageerror=failed;
     worker.onmessage=({data})=>{
       if(worker!==verifier)return;
       if(!ticket||ticket.token!==data.token||data.error||!Number.isFinite(data.start))return failed();
       const task=ticket;
       clearTimeout(task.timer);
       ticket=null;
       task.finish({packet:data.packet,start:data.start-performance.timeOrigin});
     };
   }
   if(ticket)throw Error('同时读取重复');
   return new Promise(finish=>{
     const seq=++token;
     ticket={token:seq,finish,timer:setTimeout(()=>{
       if(ticket?.token===seq){verifyFailures++;stopReader(Error('等待校验超时'))}
     },1050)};
     verifier.postMessage({token:seq,after});
   });
 }
 function newContext(){
   if(turning)endTurns('页面状态已变化，自动三视角已结束。');
   endTurn(paintTurn);
   stopReader();
   clearTimeout(expiryTimer);observedAt=null;lastFrameTimes=null;
   generation++;last='';lastOK=0;lastOpen=when();lastFPS=0;visits.length=0;
   if(shown?.spatialKind)Space.revokeInk();
   for(const [abort,path] of ctrl)if(path.startsWith('/live')||path.startsWith('/sample'))abort.abort();
 }
 function freeze(value){
   frozen=value;document.body.classList.toggle('paused',value);newContext();
   if(value&&shown){
     set('hold','继续实时');set('exposure','定格  #'+shown.m.frame.id);status('定格中','info');
     write('当前画面已锁定，两点测距共用同一次曝光。');set('display','—');draw();
   }else{
     set('hold','定格');clearProbe();
     if(shown){clear('连接实时测量');status('接入中','wait')}
     write('保持箱体静止，尽量露出两个相邻面');
   }
 }
 function back(){
   trialView=false;$('checkContact').hidden=true;
   snapshot=false;document.body.classList.remove('inspection');
   $('return').hidden=true;
   freeze(false);
 }
 $('hold').onclick=()=>{if(shown)freeze(!frozen)};
 $('return').onclick=back;
 $('assisted').onclick=()=>{
   if(busy||snapshot||frozen)return;
   if(tour)exitTour();
   const recorded=archive?shown?.m:null;
   if(archive&&(!recorded||recorded.origin!=='development'||recorded.sample?.index!==subset[cursor]?.index))return;
   const item=recorded?{crc:recorded.sensor_crc,index:recorded.sample.index}:null;
   if(!archive)newContext();
   LocalRuler.open(request,item,()=>{if(!archive)newContext()});
 };
 function currentLive(){
   return !$('ruler').open&&!archive&&!frozen&&!snapshot&&client?.physical&&!document.hidden;
 }
 function readOne(after=last,armed=true){
   const start=when(),owner=generation;
   // At most one successor. Never arm it until this response is accepted.
   if(threaded)return {after,start,owner,answer:offThread(after)};
   const read={after,start,owner,armed,lead};
   // At most one speculative GET. No speculative packet is painted or
   // used by a tool until its complete CRC and XYZ checks have finished.
   const advance=prefetch?(m,fromHeader=false)=>{
     if(read.armed&&!read.next&&m.live&&m.key!==after&&m.key.length<=80&&currentLive()&&
         owner===generation&&after===last){
       if(fromHeader)headerReads++;
       read.next=readOne(m.key,false);
     }
   }:undefined;
   read.answer=request('/live?after='+encodeURIComponent(after)+(lead?'&lead=1':''),{},liveReadLimit,advance,read)
     .then(packet=>{
       // A header-triggered successor can observe the reset before the
       // preceding image body arrives. Retire that body even on first load.
       if(!read.armed&&!read.abandoned&&packet?.m.live===false&&
          owner===generation&&currentLive())offline(true,true);
       return {packet};
     },error=>({error}));
   return read;
 }
 function expire(){
   if(!currentLive()||observedAt==null)return;
   const left=withdrawAt-age();
   if(left>0)expiryTimer=setTimeout(expire,left);
   else{transport.withdrawn++;offline(true)}
 }
 async function tick(pending){
   if(!currentLive())return setTimeout(tick,120);
   let interval=0,read;
   try{
     read=pending||readOne();
     read.armed=true;
     const {packet,error,start=read.start}=await read.answer;
     if(read.owner!==generation||read.after!==last||!currentLive())return setTimeout(tick,5);
     if(error)throw error;
     let entered=when();
     const held=packet?.m.held_ms??0;
     const origin=start+Math.min(held,entered-start)-packet?.m.age_ms;
     if(packet?.raw&&packet.m.live&&packet.m.origin==='hardware'&&Number.isFinite(held)&&
        held>=0&&held<=entered-start+2&&start<=entered+1&&entered-origin<withdrawAt&&packet.m.key!==last){
       if(lead&&paintTurn){
         // Retain only the ordinary one unarmed successor. A reset from
         // that read still revokes the whole generation immediately.
         if(!read.next)read.next=readOne(packet.m.key,false);
         const ready=await waitTurn(paintTurn);
         entered=when();
         if(read.owner!==generation||read.after!==last||!currentLive())return setTimeout(tick,5);
         if(!ready||age()>=withdrawAt||entered-origin>=withdrawAt){
           transport.discarded++;
           if(age()>=withdrawAt)expire();
           return setTimeout(tick,0);
         }
       }
       observedAt=origin;
       last=packet.m.key;lastOK=when();visits.push(lastOK);
       while(visits.length>2&&visits[1]<lastOK-2000)visits.shift();
       if(visits.length>1)lastFPS=1000*(visits.length-1)/(lastOK-visits[0]);
       const next=read.next||readOne();
       read.next=null;
       next.armed=true;
       try{
         show(packet);seen++;accepted+=Number(packet.m.tracking.stable);
         if(turning)onTurnFrame();
         else if(!repeatState&&canRotate())set('repeatView','自动三视角');
         lastFrameTimes=packet.perf?[packet.m.age_ms,packet.perf[1]-packet.perf[0],
           packet.perf[2]-packet.perf[1],entered-packet.perf[2],when()-entered]:null;
         if(lead)markTurn();
         clearTimeout(expiryTimer);expire();
       }catch(e){
         verifyFailures++;
         newContext();offline();throw e;
       }
       // The next fetch is already issued. No queue of older frames.
       if(prefetch)void tick(next);else setTimeout(tick,0,next);
       return;
     }else if(packet&&!packet.m.live){
       // An explicit reset cuts the measurement immediately. A normal
       // HTTP 204 long-poll timeout has no packet and retains the age gate.
       if(packet.m.fault)targetSearch?.stop('相机连接中断，已停止找箱');
       offline(true);
       interval=12;
     }else if(packet?.m.live)transport.discarded++;
   }catch(e){if(e.name!=='AbortError')interval=85}
   finally{
     // A successor of a bad, expired or invalidated frame must never be
     // promoted into a subsequent request chain.
     if(read?.next){read.next.abandoned=true;read.next.armed=false;read.next.cancel?.()}
   }
   setTimeout(tick,interval);
 }
 setInterval(()=>{
   if($('ruler').open)return;
   if(!archive&&!frozen&&!snapshot&&lastOK&&age()>=maxAge)offline(true);
   else if(!archive&&!frozen&&!snapshot&&!lastOK&&when()-lastOpen>1500&&canvas.classList.contains('past'))clear('等待完整双目帧');
   else if(!archive&&!frozen&&!snapshot&&!lastOK&&when()-lastOpen>maxAge)offline();
   else if(!archive&&!frozen&&!snapshot&&shown&&lastOK&&when()-lastOK>180){
     status('等待新帧','wait');set('exposure','上一帧 #'+shown.m.frame.id);set('display','—');
   }
 },80);
 document.addEventListener('visibilitychange',()=>{
   if(document.hidden)targetSearch?.stop('页面已转入后台，停止找箱');
   if(!archive&&!frozen&&!snapshot){
     newContext();
     if(!document.hidden)offline();
   }
 });
 function dialog(title,parts,buttons=[]){
   set('sheetTitle',title);
   const area=$('sheetText');area.replaceChildren();
   for(const part of parts){
     if(typeof part!=='string'){area.append(part);continue}
     const el=document.createElement(part.startsWith('#')?'h3':'p');
     el.textContent=part.replace(/^#/,'');area.append(el);
   }
   $('dialogActions').replaceChildren();
   for(const [text,fn] of buttons){
     const b=document.createElement('button');b.className='go';b.textContent=text;
     b.onclick=()=>{$('sheet').close();fn()};$('dialogActions').append(b);
   }
   $('sheet').showModal();
 }
 // The server counts all analysed frames. The page supplies cues, never measurements.
 const steps={before:['静置','让长面和相邻面同时入镜，保持静止'],
   slide:['横移','缓慢横移一小段，两眼都要看全箱子'],
   still:['再静置','松手离开画面，箱子保持不动'],
   remove:['取走','请把箱子完全移出双目画面'],
   empty:['空场','保持无人、无箱，检查残留读数']};
 const flags={guide:'提示中断',gap:'输入中断',lineage:'帧不匹配或切换设备',source:'来源变化',
   age:'过期帧',malformed:'元数据不全',interval:'帧时钟异常',cancel:'手动结束',shutdown:'工作站关闭'};
 const blockers={floor:'地面依据不足',motion:'表面变化',views:'缺少第二面或完整边界',
   stream:'帧状态异常',light:'光线不足',checking:'正在建立初值',rejected:'几何校验未通过',
   waiting:'等待连续观测',lineage:'帧身份不一致'};
 let trial=null,lastTrial=null;
 function trialTable(r){
   const table=document.createElement('table');table.id='motionTable';
   for(const cells of [['提示阶段','已分析','稳定面','本帧三边','三边连帧峰值','分析跳号'],
       ...r.steps.map(s=>[steps[s.name][0],s.analysed,s.faces,s.boxes,s.longest,s.id_skips])]){
     const row=table.insertRow();
     for(const c of cells)row.insertCell().textContent=String(c);
   }
   return table;
 }
 function trialReport(r){
   const again=[['重测 20 秒',beginTrial]];
   if(!r?.steps)return;
   const still=r.steps.find(s=>s.name==='still'),empty=r.steps.find(s=>s.name==='empty');
   const notes=[trialTable(r)];
   if(!r.valid)notes.push('这轮数据不完整。'+r.flags.map(k=>flags[k]||k).join('、')+'。');
   const ms=x=>Number.isFinite(x)?(x/1000).toFixed(2)+' 秒':'未获得';
   if(r.valid){
     notes.push('按再次静置提示起算，首次三边 '+ms(still.first_ms)+'，完全使用提示后八帧建立新初值并输出三边 '+ms(still.fresh_seed_ms)+'。');
     notes.push('空场提示期间，仍有三边的帧为 '+empty.boxes+' / '+empty.analysed+'。请确认当时箱子已拿走。');
   }
   const top=Object.entries(still.reasons).sort((a,b)=>b[1]-a[1]).slice(0,3);
   if(top.length)notes.push('再次静置时未更新三边的主要原因包括'+top.map(([k,n])=>(blockers[k]||k)+' '+n+' 帧').join('、')+'。');
   notes.push('按电脑收到分析结果的时间分段。提示不证明物体在那一刻移动，分析跳号也可能来自主机跳帧。没有保存图像或核对尺量精度。');
   dialog(r.valid?'移箱检查 · 20 秒':'移箱检查 · 不完整',notes,again);
 }
 function guide(active){
   document.body.classList.toggle('motionRun',active);
   $('motionCue').hidden=!active;
   for(const el of ['archive','hold','assisted','alignment','help','pack','chipCompare','sensorImage']){
     $(el).inert=active;
   }
 }
 async function stopTrial(t,why){
   if(trial!==t||!t)return;
   trial=null;guide(false);
   if(why)write(why);
   if(t.id){
     try{await request('/motion/stop/'+t.id,{method:'POST'},850)}catch{}
   }
 }
 async function beginTrial(){
   if(trial||!currentLive()||!shown?.m.live||busy||age()>=maxAge||!client?.motion){
     write('等待稳定的真板实时数据后再试');return;
   }
   const t={owner:generation,id:0};
   trial=t;guide(true);set('cueTime','—');set('cueName','准备');set('cueNote',steps.before[1]);
   set('cueReadout','等待帧');$('cueProgress').value=0;
   try{
     let r=(await request('/motion/start',{method:'POST'},850)).m;
     if(r.state!=='active'){
       await stopTrial(t,r.state==='busy'?'另一个窗口正在测试':'请检查真板实时输入');return;
     }
     t.id=r.sequence;
     if(trial!==t){
       await request('/motion/stop/'+t.id,{method:'POST'},850);return;
     }
     while(r.state==='active'&&trial===t){
      if(!currentLive()||generation!==t.owner||!lastOK||age()>=maxAge){
         await stopTrial(t,'实时提示中断，本轮终止');return;
       }
       set('cueName',steps[r.phase][0]);set('cueNote',steps[r.phase][1]);
       set('cueTime',Math.ceil(r.remaining_ms/1000)+' s');
       set('cueReadout','三边 '+r.boxes+' / '+r.analysed+' 帧');
       $('cueProgress').value=r.elapsed_ms/1000;
       await wait(155);
       if(trial!==t)return;
       r=(await request('/motion/pulse/'+t.id,{method:'POST'},850)).m;
     }
     if(trial!==t)return;
     trial=null;guide(false);
     if(!r.steps){write('本轮已退出');return}
     lastTrial=r;
     if(currentLive()&&t.owner===generation&&!$('sheet').open)trialReport(r);
   }catch{
     await stopTrial(t,'未获得完整引导回执，请重试');
   }
 }
 $('startMotion').onclick=()=>{
   if(trial||busy)return;
   if(lastTrial){trialReport(lastTrial);return}
   dialog('移箱检查 · 20 秒',[
     '双目固定，先让两眼都看全箱子和周围地面。按开始后跟随下方倒计时。',
     '静置 5 秒 → 横移 3 秒 → 再静置 7 秒 → 取走 2 秒 → 空场 3 秒。',
     '只统计真板分析结果。保留本机数值摘要，不录像，不上传。'
   ],[['开始 20 秒',beginTrial]]);
 };
 $('stopMotion').onclick=()=>stopTrial(trial,'已结束移箱检查');
 document.addEventListener('visibilitychange',()=>{if(document.hidden&&trial)stopTrial(trial,'引导暂停，本轮结束')});
 $('dismiss').onclick=()=>$('sheet').close();
 $('pack').onclick=()=>{
   if(tour)exitTour();
   const item=shown;
   const stale=busy||(item?.m.live&&!frozen&&(!lastOK||age()>=maxAge));
   const data=item&&!stale?PackBench.read(item.m,item.box,item.plane):null;
   const sample=PackBench.panel(data);
   dialog('装箱试算 · 单次读数',[sample]);
 };
 $('groundProof').onclick=()=>{
   if(tour)exitTour();
   if(busy||!shown?.m.ground||shown.m.live)return;
   try{
     const part=window.LocatorProof.groundPanel(shown);
     dialog('空场与表面定位 · '+(archive?'开发组 '+shown.m.sample.ref:'静置末帧 #'+shown.m.frame.id),[part]);
   }catch(e){dialog('原始观测不一致',['本次核对未通过，无法展示定位点。请重新载入对应的观测。'])}
 };
 $('chipCompare').onclick=()=>{
   if(shown?.poorLight){write('光照不足，当前不提供片上目标距离。');return}
   const s=shown;
   if(archive||s?.m.origin!=='hardware'||!s.m.live){
     dialog('片上定位',['回到实时测量，收到一帧后再查看。']);return;
   }
   try{
     const data=window.LocatorProof.panel(s);
     dialog('三维定位核对 · 第 '+s.m.frame.id+' 帧',[data]);
   }catch(e){dialog('核对未通过',['这一帧的数据不完整或校验不一致。请用下一帧复核。'])}
 };
 $('sheet').addEventListener('close',()=>{
   const p=$('sheetText').querySelector('.locationProof, .packing');
   if(p&&!$('sheet').open)p.remove();
 });
 $('alignment').onclick=()=>{
   const m=shown?.m;
   if(archive||m?.origin!=='hardware'){
     dialog('双目自检',['等待收到同一组双目数据。']);return;
   }
   const q=m.optical;
   const parts=[
     '#采集时差  /  第 '+m.frame.id+' 帧',
     '两路帧起点相差 '+fmt(m.dt,3)+' 行。以传感器的行周期为单位，显示采集时间差。运动物体还需另做曝光同步验证。'
   ];
   if(q){
     parts.push('#图像对齐  /  第 '+q.id+' 帧',
       '相对上方样本早 '+q.lag_ms+' ms。候选 '+q.features+' 个，左右往返一致 '+q.pairs+' 个，覆盖 '+q.cells+' / 24 格。');
   }
   if(q?.status==='sample'){
     parts.push('竖直残差绝对值的中位数 '+fmt(q.median_px,2)+' px，P90 为 '+fmt(q.p90_px,2)+' px。');
     const grid=document.createElement('div');grid.className='dyGrid';
     for(const value of q.grid){
        const t=document.createElement('b');
        const missing=value==null;
        t.textContent=missing?'—':(value>0?'+':'')+fmt(value,2);
        if(!missing){
          t.style.backgroundColor='rgba('+(value>0?'245,164,86,':'99,164,253,')+Math.min(.55,.06+Math.abs(value)*.45)+')';
        }
        grid.append(t);
     }
     parts.push(grid,'每格为左目纵坐标减右目纵坐标的中位数，单位为像素。橙色为正，蓝色为负。少于 3 对时留空。');
   }else parts.push(q?'可用纹理分布不足，暂不报告误差。':'暂无近期样本。');
   parts.push('这是点击时的快照。仅在片上可信点附近做双向匹配检查，可能低估大错位。结果仅帮助检查相机，不能代替棋盘标定，也不参与深度计算。');
   const buttons=busy||frozen||snapshot?[]:[['棋盘核验与在线标定',()=>{
   TargetGauge.open(dialog,request,()=>currentLive()&&lastOK&&age()<maxAge?shown:null);
   }]];
   dialog('双目自检',parts,buttons);
 };
 $('help').onclick=()=>dialog('观测、定位和测量',[
   '#实时测量','左侧为同一曝光的亮度或 Q6 结果。切换“双目”核对校正前后。点选左校正、视差或深度图锁定一帧，连续点两个可信点可测三维间距。视差颜色覆盖 0～96 px，深度按 0.2～3.6 m 对数着色，范围外颜色饱和。点击读数不截断。',
   '#在线标定','实时模式点底部“校正与标定”。取景中横放 10 × 7 格棋盘，量准 18 或 24 mm 的实际格长。可以先核验一次，再采多姿态。候选参数仅在本次工作站进程中复核。',
   '#片上定位','点击底部“片上定位 ↗”，在同一帧核对芯片候选与电脑的识别结果。橙点是连通区域的坐标，蓝绿十字是可见面中心或估计箱心。紫色菱形是主机选中的本帧 FPGA 原始表面点。右眼的点由左眼投影得到。在“片上 XYZ”里可用“以点取景”固定观察位置，点云继续更新。',
   '#三维模型','拖动旋转点云，滚轮缩放。目标模式只画模型邻域内的原生可信点。全场模式每隔一个像素取样。几何模式只画测到的轮廓或正交包围盒。网格是观察标尺，不是测出的地面。',
   '#从正面到三边','以镜头看去的左右为准。橙色标线提示该把哪一端往远处转，角度是几何建议。保持箱子完整，露出底部周围的桌面和相邻的两个面，静置后自动尝试三边。点“静置测量”可单次检查。清空桌面记录空场可辅助两立面拟合。没有地面或只有一个面，可在同一底面上分别让两相邻面正对镜头，点“分两次测”。',
   '#数值含义','左相机为 XYZ 原点，X 向右、Y 向下、Z 向前。面心和箱心距均从双目光心中点计算。面上尺寸为可见投影。箱体背面由正交模型推断。体积单位为升。片上预警按 5 个方向显示，红色为近距离。',
   '#实拍回放','回放和实时是两条独立通路。走廊为开发组，不参与实时输出。颜色和线框只用于显示，测量不使用真实尺寸或人工标出的距离。']);
 $('full').onclick=async()=>{
   try{if(document.fullscreenElement)await document.exitFullscreen();else await document.documentElement.requestFullscreen()}
   catch(e){write('浏览器未允许全屏')}
 };
 $('window').onclick=()=>window.open(secondaryURL(),'_blank','noopener');
 function lock(t){
   busy=t;
   for(const id of ['measure','pose','background','archive','repeatView','checkContact','return'])$(id).disabled=t;
   if(targetSearch?.running||!t)$('archive').disabled=!client?.catalog;
   targetSearch?.refresh();
 }
 function confirmPose(){
   if(front){
     dialog('第二面 · 保持同一个箱底',[
       '只把同一箱子绕竖直方向旋转约 90°，让相邻面正对两镜头。相机保持不动，确保两眼都看到四边。',
       '确认两个面相邻，且箱底没有调换。两次高度和接地位置一致时才计算体积。'],[
         ['重新记录第一面',()=>submit('first')],['相邻面已正对，测量',()=>submit('adjacent')]]);
   }else{
     dialog('第一面 · 平放并正对',[
       '先让一个面正对镜头，两个画面中均能完整看见目标。记录后再转到相邻的面。',
       '两次都要保持箱子直立，底面不变。仅在本次进程中保存几何量，3 分钟内完成。'],[
         ['记录第一面',()=>submit('first')]]);
   }
 }
 // BEGIN guided-turn
 // Use the two optical centres and all eight corners, not a bounding box.
 // Axes are unsigned except for the upward edge. The receiver independently
 // checks a fresh, stationary eight-frame result before adding a view.
 const dot3=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
 const sub3=(a,b)=>[a[0]-b[0],a[1]-b[1],a[2]-b[2]];
 function turnSight(cam,p,basis){
   const {fx,fy,cx,cy,baseline_mm:B,d_cx:dx,width:w=640,height:h=480}=cam;
   if(![fx,fy,cx,cy,dx].every(Number.isFinite)||fx<=0||fy<=0||
      !(w===640&&h===480||w===1280&&h===720)||basis[0].u[1]>=-.45)return 'pose';
   const views=[[],[]];
   for(const [x,y,z] of p){
     const q=fx*B/z+dx,u=fx*x/z+cx,v=fy*y/z+cy;
     if(z<=60||q<=1||q>=94)return 'range';
     if(v<8||v>=h-8||Math.min(u,u-q)<8||Math.max(u,u-q)>=w-8)return 'edge';
     views[0].push([u,v]);views[1].push([u-q,v]);
   }
   let narrow=Infinity,limited='';
   for(let k=1;k<=2;k++){
     const {n,u}=basis[k],l=-dot3(u,p[0]),r=l+B*u[0];
     const back=Math.min(l,r)>n,stride=1<<(3-k),start=back?1<<k:0;
     let span=0;
     if(back||Math.max(l,r)<0){
       span=Infinity;
       for(const eye of views){
         const f=[start,start+1,start+1+stride,start+stride].map(i=>eye[i]);
         for(let i=0;i<4;i++){
           const a=f[i],b=f[(i+1)%4],c=f[(i+2)%4];
           const x=b[0]-a[0],y=b[1]-a[1],t=c[0]-a[0],v=c[1]-a[1];
           span=Math.min(span,Math.abs(x*v-y*t)/Math.max(1e-8,Math.hypot(x,y),Math.hypot(t,v)));
         }
       }
     }
     if(span<narrow){narrow=span;limited=n>=basis[3-k].n?'short':'long'}
   }
   return narrow>=22?'':limited;
 }
 function turnSample(m,b){
   if(!m||!b||!Array.isArray(b.corners)||b.corners.length!==8||
      !b.corners.every(p=>Array.isArray(p)&&p.length===3&&p.every(Number.isFinite)&&p[2]>0)||
      !Array.isArray(b.dims)||b.dims.length!==3||!b.dims.every(x=>Number.isFinite(x)&&x>0)||
      b.dims[0]<b.dims[1]||!Number.isFinite(m.cam?.baseline_mm)||m.cam.baseline_mm<=0)return null;
   const p=b.corners,center=[-m.cam.baseline_mm/2,0,0];
   for(const v of p)for(let i=0;i<3;i++)center[i]+=v[i]/8;
   const len=Math.hypot(...center);
   const axes=[1,2,4].map(k=>{
     const d=sub3(p[k],p[0]),n=Math.hypot(...d);
     return {n,u:d.map(x=>x/n)};
   });
   const [major,minor]=axes.slice(1).sort((a,b)=>b.n-a.n),up=axes[0].u;
   if(![major,minor,axes[0]].every(({n},i)=>n>0&&Math.abs(n-b.dims[i])<.1))return null;
   const x=dot3(major.u,center),y=dot3(minor.u,center);
   const angle=Math.atan2(Math.abs(x),Math.abs(y))*180/Math.PI;
   if(!Number.isFinite(angle)||Math.hypot(x,y)<=.25*len)return null;
   return {angle,dims:b.dims.slice(),center,len,id:m.frame.id,crc:m.frame.crc,
           up,axis:major.u,sight:turnSight(m.cam,p,axes)};
 }
 function turned(a,b){
   const u=a.up,x=a.axis,y=b.axis;
   if(dot3(u,b.up)<=0)return NaN;
   const c=dot3(x,y),s=dot3(u,[x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0]]);
   if(Math.hypot(s,c)<=.5)return NaN;
   const period=Math.min(a.dims[0]/a.dims[1],b.dims[0]/b.dims[1])<=1.08?90:180;
   return (Math.atan2(s,c)*180/Math.PI+2.5*period)%period-period/2;
 }
 function isTurnTarget(c){
   const band=c?.stop_deg;
   return c?.feedback_required===true&&c.simulated===true&&c.accuracy_verified===false&&
     c.support_checked===true&&['left','right'].includes(c.away)&&
     Number.isInteger(c.angle_deg)&&c.angle_deg>=20&&c.angle_deg<=60&&[2,5].includes(c.tolerance_deg)&&
     Number.isInteger(c.min_face_px)&&c.min_face_px>=22&&Number.isInteger(c.separation_deg)&&c.separation_deg>=15&&
     Array.isArray(band)&&band.length===2&&band.every(Number.isFinite)&&
     band[0]>=0&&band[0]<band[1]&&band[1]<=90&&band[1]-band[0]<=2*c.tolerance_deg+1e-6;
 }
 function isOpening(c){
   const band=c?.stop_deg;
   return c?.first_unrecorded===true&&c.future_turns===2&&c.accuracy_verified===false&&
     c.simulated===true&&c.feedback_required===true&&c.support_checked===true&&
     ['left','right'].includes(c.away)&&Number.isInteger(c.angle_deg)&&
     c.angle_deg>=5&&c.angle_deg<=60&&[2,5].includes(c.tolerance_deg)&&
     Number.isInteger(c.min_face_px)&&c.min_face_px>=22&&Array.isArray(band)&&
     band.length===2&&band.every(Number.isFinite)&&band[0]>=0&&band[1]<=90&&
     band[1]>band[0]&&band[1]-band[0]<=2*c.tolerance_deg+1e-6;
 }
 function openingCue(s){
   return !s.prior.length&&s.setup&&isOpening(s.setup.cue)?s.setup:null;
 }
 function matchOpening(s,from,proof,now,elapsed){
   const m=shown?.m,c=proof?.setup,t=proof?.frame;
   if(!m||turning!==s||s.prior.length||s.setup||s.generation!==generation||
      s.profile!==cameraKey(m)||!canRotate()||shown.spatialKind!=='cuboid'||$('sheet').open||
      document.hidden||now-s.started>180000||elapsed<0||elapsed>=200||
      proof?.phase!=='position'||proof.total!==0||proof.next||proof.metric_authorized!==false||
      proof.diagnostic_only!==true||proof.accuracy_verified!==false||!isOpening(c)||!t||
      !Number.isFinite(proof.age_ms)||proof.age_ms<0||proof.age_ms+elapsed>=215||
      cameraKey(proof)!==s.profile||!Number.isInteger(proof.initial)||
      proof.initial!==m.solid?.initial||!Number.isInteger(t.id)||!Number.isInteger(t.crc)||
      t.id<0||t.id>0xffffffff||t.crc<0||t.crc>0xffffffff||
      ((t.id-from.id)>>>0)>6||t.id===from.id&&t.crc!==from.crc||
      Math.abs((m.frame.id-t.id)|0)>6||t.id===m.frame.id&&t.crc!==m.frame.crc)return null;
   // The server may have reached a newer exposure. Check the original,
   // advisory and currently displayed cubes, including heading and centre.
   const p=turnSample({frame:t,cam:m.cam},proof.anchor),a=turnSample(m,shown.box);
   if(!turnStable(from,p)||!turnStable(p,a)||!turnStable(from,a))return null;
   return {from:p,cue:c};
 }
 async function preposition(s,a){
   if(s.probing||s.setup||s.prior.length||!Number.isInteger(shown?.m?.solid?.initial))return false;
   const start=when(),initial=shown.m.solid.initial;
   s.probing=a;s.probeLost=false;
   try{
     const res=await request('/first-view',{method:'POST',headers:{'X-Upright':'confirmed'}});
     if(s.probeLost||initial!==res?.m?.initial)return false;
     const landed=matchOpening(s,a,res.m,when(),when()-start);
     if(!landed)return false;
     s.setup=landed;s.anchor=s.last=null;s.count=0;
     s.message='rotate';s.cueAt=when();s.cueText=null;
     const c=landed.cue;
     write('试摆 · 0 / 3。底心不动，把画面'+(c.away==='right'?'右':'左')+
       '端往远处转约 '+c.angle_deg+'°。这次试摆不记录。');
     return true;
   }catch(_){return false}
   finally{s.probing=false}
 }
 function tryOpening(s,a,now){
   // Request geometric advice only after the same complete live box
   // persists. Never request the eight-frame measurement of a thin view.
   if(!a||s.setup||s.prior.length||!['short','long'].includes(a.sight)||
      !Number.isInteger(shown.m.solid?.initial)){s.waitingView=null;return}
   const old=s.waitingView;
   if(!old||now-old.at>180||((a.id-old.last.id)>>>0)>6||!turnStable(old.first,a)||
      old.initial!==shown.m.solid.initial){
     s.waitingView={first:a,last:a,at:now,since:now,n:1,initial:shown.m.solid.initial};return;
   }
   if(a.id===old.last.id||a.crc===old.last.crc)return;
   old.last=a;old.n++;old.at=now;
   if(old.n>=8&&now-old.since>=250&&old.tries!==2&&(!old.tries||now-old.sent>=750)){
     old.tries=(old.tries||0)+1;old.sent=now;
     void preposition(s,a);
   }
 }
 function turnArrival(s,a){
   if(!a)return 'wait';
   if(a.sight)return a.sight;
   const setup=openingCue(s);
   if(!s.prior.length&&!s.setup)return '';
   const cue=setup?.cue??s.target;
   if(!setup&&!isTurnTarget(cue))return 'plan';
   const step=turned(setup?.from??s.prior.at(-1),a),goal=cue.angle_deg*(cue.away==='right'?1:-1);
   if(!Number.isFinite(step)||Math.abs(goal-step)>cue.tolerance_deg+1e-7||
      a.angle<cue.stop_deg[0]-1e-7||a.angle>cue.stop_deg[1]+1e-7||!turnFresh(a,s.prior))return 'rotate';
   return '';
 }
 function turnHelp(s,a,reason){
   if(reason==='adjust')return s.adjust.note;
   const note={edge:'纸箱靠近画面边缘，保持相机不动，将箱子居中。',range:'当前距离超出视差范围，请停止后调整取景。',
     pose:'取景信息不完整，请检查相机和标定。',plan:'缺少可信转向，请停止本组并重新开始。',
     short:'窄面太薄，请多露出窄面。',long:'宽面太薄，请多露出宽面。'};
   const setup=openingCue(s);
   if(!s.prior.length&&!setup)return note[reason]||'请让双眼都看清两个侧面。';
   if(!['short','long','rotate'].includes(reason)||(!setup&&!isTurnTarget(s.target)))return note[reason]||'等待测量依据';
   const cue=setup?.cue??s.target,move=turned(setup?.from??s.prior.at(-1),a),goal=cue.angle_deg*(cue.away==='right'?1:-1);
   if(!Number.isFinite(move))return '转向不清楚，请保持同一个底面。';
   const diff=goal-move;
   if(Math.abs(diff)>cue.tolerance_deg)
     return '把画面'+(diff>0?'右':'左')+'端再往远处转约 '+Math.round(Math.abs(diff))+'°，到位后松手。';
   if(note[reason])return note[reason];
   const mid=(cue.stop_deg[0]+cue.stop_deg[1])/2;
   return '当前视角 '+a.angle.toFixed(1)+'°，请靠近 '+mid.toFixed(1)+'°。若挪动了箱子，请对准原底心。';
 }
 function turnStable(a,b){
   return !!a&&!!b&&Math.abs(turned(a,b))<=3&&Math.abs(a.angle-b.angle)<=3&&
     Math.hypot(...a.center.map((x,i)=>x-b.center[i]))<=Math.max(3,.009*a.len)&&
     a.dims.every((x,i)=>Math.abs(x/b.dims[i]-1)<.035);
 }
 function turnFresh(a,prior){
   return prior.every(p=>Math.abs(a.angle-p.angle)>=15&&
     (Math.min(a.dims[0]/a.dims[1],p.dims[0]/p.dims[1])>1.08||
      Math.abs(a.angle+p.angle-90)>=15));
 }
 function lastTurnCorrection(s,trigger,precise,live){
   // Only before /repeat, while both live poses still agree with the
   // measurement. Accepted visits, token and original deadline stay intact.
   const cue=s.target,prior=s.prior.at(-1);
   if(![1,2].includes(s.prior.length)||!isTurnTarget(cue)||!turnStable(trigger,live)||
      turnArrival(s,precise)!=='rotate')return null;
   const goal=cue.angle_deg*(cue.away==='right'?1:-1),step=turned(prior,precise);
   const [low,high]=cue.stop_deg,tol=cue.tolerance_deg;
   const off=Math.abs(step)-cue.angle_deg;
   if(!Number.isFinite(step)||Math.sign(step)!==Math.sign(goal))return null;
   const turnMiss=Math.abs(off)>tol+1e-7;
   if(!turnMiss&&precise.angle>=low-1e-7&&precise.angle<=high+1e-7)return null;
   // Intersect the signed turn and folded bearing intervals for BOTH
   // estimates. The sign of d(bearing)/d(turn) can reverse across the box.
   let lo=-Infinity,hi=Infinity;
   for(const p of [precise,live]){
     const u=p.up,x=p.axis,r=p.center;
     const slope=Math.sign(dot3(x,r)*dot3(u,[x[1]*r[2]-x[2]*r[1],
       x[2]*r[0]-x[0]*r[2],x[0]*r[1]-x[1]*r[0]]));
     if(!slope)return null;
     const move=goal-turned(prior,p),mid=((low+high)/2-p.angle)*slope;
     lo=Math.max(lo,move-tol,mid-(high-low)/2);
     hi=Math.min(hi,move+tol,mid+(high-low)/2);
   }
   if(!(lo<hi&&lo*hi>0))return null;
   const sign=Math.sign(lo);
   // Require at least a degree of deliberate motion from both live
   // samples. Do not count the solver's own disagreement as movement.
   const min=Math.max(1,1-sign*turned(trigger,live),Math.min(Math.abs(lo),Math.abs(hi)));
   const max=Math.max(Math.abs(lo),Math.abs(hi));
   if(!(min<max))return null;
   const why=turnMiss?'精测转角比目标'+(off>0?'多':'少')+'了 '+Math.abs(off).toFixed(1)+'°':
     '精测视角 '+precise.angle.toFixed(1)+'°，目标 '+low.toFixed(1)+'°～'+high.toFixed(1)+'°';
   const next=s.prior.length===1?'第二次':'第三次';
   const note=(s.prior.length===1?'第一次已保留。':'前两次已保留。')+next+why+
     '。固定箱底中心，从刚才的位置把画面'+(sign>0?'右':'左')+'端往远处转约 '+
     ((min+max)/2).toFixed(1)+'°，松手后只重测'+next+'。';
   return {from:live,sign,min,max,note};
 }
 function turnStep(s,a,now){
   let help=turnArrival(s,a);
   if(!help&&s.adjust){
     const {from,sign,min,max}=s.adjust,delta=sign*turned(from,a),gap=(a.id-from.id)>>>0;
     if(!gap||gap>=0x80000000||a.crc===from.crc||!(delta>=min-1e-7&&delta<=max+1e-7))
       help='adjust';
   }
   if(help){
     s.anchor=null;s.last=null;s.count=0;
     return help;
   }
   if(s.last){
     const delta=(a.id-s.last.id)>>>0;
     if(!delta||a.crc===s.last.crc)return 'wait';
     if(delta>6||now-s.lastAt>180)s.anchor=null;
   }
   s.last=a;s.lastAt=now;
   if(!turnStable(s.anchor,a)){
     s.anchor=a;s.since=now;s.count=1;
   }else s.count++;
   return s.count>=8&&now-s.since>=250?'take':'settle';
 }
 // END guided-turn
 let turning=null;
 function cameraKey(m){
   return [m.frame.cal,m.frame.epoch,m.frame.generation,m.rx_generation,m.capture_class].join('/');
 }
 function canRotate(){
   const m=shown?.m;
   return currentLive()&&!trial&&!cloud&&lastOK&&age()<withdrawAt&&m?.origin==='hardware'&&
     m.live===true&&m.capture_class===42&&m.frame?.epoch===99&&m.accuracy_verified===false;
 }
 function endTurns(msg){
   dropRepeat();write(msg);
 }
 function startTurns(compare=false){
   if(!canRotate()||busy||repeatState){write('等待双摄实时画面，确认没有正在进行的测量。');return}
   turning={profile:cameraKey(shown.m),generation,prior:[],started:when(),lastSeen:when(),waitUntil:0,compare:compare===true};
   refreshRepeat();
   write('自动三视角 0 / 3 · 两眼都需看清宽面和窄面。松手后静置，再点自动按钮可停止。');
 }
 function onTurnFrame(){
   const s=turning;
   if(!s)return;
   const now=when();
   if(!canRotate()||generation!==s.generation||s.profile!==cameraKey(shown.m)||now-s.started>180000){
     endTurns('自动复测已停止。请核对连接、机位和当前实物，重新开始。');return;
   }
   // Check the previous LIVE observation before accepting a reappearance.
   // The solver may still be busy when this group becomes ineligible.
   if(now-s.lastSeen>15000){
     endTurns('超过 15 秒没有完整模型。本组结束，重新确认实物再测。');return;
   }
   if($('sheet').open){s.anchor=null;return}
   const m=shown.m;
   const a=shown.spatialKind==='cuboid'?turnSample(m,shown.box):null;
   if(a&&(!s.seen||a.id!==s.seen.id&&a.crc!==s.seen.crc)){
     s.seen=a;s.lastSeen=now;
     if(s.reading){
       if(turnStable(s.reading,a))s.conflict=null;
       else{
         // Two nearby independent poses must agree with each other and
         // disagree with the request. One noisy pose cannot kill the turn.
         const old=s.conflict;
         if(old&&now-old.at<=180&&((a.id-old.pose.id)>>>0)<=6&&turnStable(old.pose,a)){
           endTurns('静置期间检测到纸箱移动，本组停止。请保持原位直到测量结束。');return;
         }
         s.conflict={pose:a,at:now};
       }
     }
   }
   if(s.probing&&!turnStable(s.probing,a))s.probeLost=true;
   if(s.reading||busy||s.probing||now<s.waitUntil)return;
   tryOpening(s,a,now);
   const state=turnStep(s,a,now);
   if(state==='wait')return;
   if(state!=='settle'&&state!=='take'){
     const note=turnHelp(s,a,state);
     if(s.message!==state||now-s.cueAt>=250&&s.cueText!==note){
       write('已记 '+s.prior.length+' / 3。'+surfaceNote(repeatState)+note);
       s.cueAt=now;s.cueText=note;
     }
   }else if(state==='settle'&&s.message!=='settle'){
     write('取景到位 · 保持纸箱和相机静止，正在检查连续新帧。');
   }
   s.message=state;
   if(state==='take'){
     s.reading=a;s.conflict=null;
     void recordTurn(s,a);
   }
 }
 async function recordTurn(s,a){
   const valid=()=>turning===s&&canRotate()&&s.generation===generation&&
     s.profile===cameraKey(shown.m)&&!$('sheet').open&&when()-s.lastSeen<=15000&&when()-s.started<=180000;
   if(!valid()){endTurns('取景已改变，停止自动复测。');return}
   const index=s.prior.length;
   lock(true);
   try{
     write('自动三视角 · 第 '+(index+1)+' 次，采集新 8 帧，保持不动。');
     const token=repeatState?.next||'aimed';
     let t=(await (s.compare
       ?request('/do/compare',{method:'POST',headers:{'X-Front':token}})
       :request('/do/measure',{method:'POST'}))).m;
     const id=t.request,start=when();
     while(t.phase==='running'){
       if(!valid()||t.request!==id||when()-start>25000)throw Error('取景或任务已变化');
       await wait(120);t=(await request('/state')).m;
     }
     if(!valid()||!id||t.request!==id||t.phase!=='ready'||!t.has_report)
       throw Error(why(t.reason||'missing_views'));
     const r=await request('/observation?id='+id);
     const m=r.m, p=turnSample(m,m.box);
     if(!valid()||!r.raw||m.request!==id||m.live!==false||m.origin!=='inspection'||
        m.mode!=='measure'||m.outcome!=='solid'||m.evidence?.solver!=='v19_refine'||
        m.evidence?.used_reference!==false||m.evidence?.visibility!=='checked'||
        cameraKey(m)!==s.profile||!p)throw Error('未获得本次静置主解。确认没有加载空场，露出两面重试。');
     // /repeat can finish after the last live cuboid changed or vanished.
     // Read the view afresh on both sides of the asynchronous write.
     const liveSample=()=>shown.spatialKind==='cuboid'?turnSample(shown.m,shown.box):null;
     const sameView=c=>!s.conflict&&!turnArrival(s,c)&&turnStable(a,c)&&turnStable(p,c);
     const live=liveSample();
     if(!turnStable(a,p)||!sameView(live))
       throw Error('静置期间取景已改变，当前角度未记录。请等测量完成后再转动');
     if(s.adjust){
       const gap=(p.id-s.adjust.frame)>>>0;
       if(!gap||gap>=0x80000000||s.adjust.request===id||p.crc===s.adjust.crc)
         throw Error('未收到新的静置测量，请重新开始。');
     }
     if(turnArrival(s,p)){
       const adjust=index>0&&repeatState?.total===index&&repeatState.next===token&&
         lastTurnCorrection(s,a,p,live);
       if(!adjust)throw Error('精测取景偏离目标，当前角度未记录。请重新开始。');
       s.adjust={...adjust,request:id,frame:p.id,crc:p.crc};
       s.reading=s.conflict=s.anchor=s.last=null;s.count=0;
       s.message='adjust';s.cueAt=when();s.cueText=adjust.note;
       write(adjust.note);
       return;
     }
     const headers={'X-Series':token,'X-Observation':id,'X-Upright':'confirmed'};
     const receipt=(await request('/repeat',{method:'POST',headers})).m;
     if(!valid()||!sameView(liveSample()))throw Error('取景已改变，本组结果已丢弃。请等记录完成后再转动。');
     if(receipt.phase!=='recorded'){
       if(index===0&&receipt.phase==='rejected'&&['aim_no_route','aim_two_walls','aim_support'].includes(receipt.reason)&&
          await preposition(s,a)){
         s.reading=null;s.conflict=null;s.waitUntil=when()+350;
         return;
       }
       const hint={different_shapes:'三边跨度过大，无法确认为同一只箱',repeat_bearing:'与已记录的朝向太相似',
          aim_turn:'精测转向与建议不符',aim_bearing:'实测视角偏离目标范围。保持箱底中心不动，按提示微调朝向',
          aim_outside:'两眼内都需给箱子四周留边',aim_two_walls:'请让宽窄两面都看得清',
          aim_support:'两眼看清的区域不够，请调整角度',
          aim_no_route:'当前角度无法安排剩余取景。请换个起始角度，或用手动静置复测'};
       throw Error(hint[receipt.reason]||why(receipt.reason));
     }
     if(receipt.feedback!==true||index<2&&!isTurnTarget(receipt.next_view)||
        !receipt.guided||!receipt.repeat_only||receipt.accuracy_verified!==false||
        receipt.total!==index+1||receipt.frames?.[index]!==p.id||
        receipt.mm?.length!==index+1||Boolean(receipt.summary)!==(index===2)||
        Math.abs(receipt.bearings?.[index]-p.angle)>.01||
        !Number.isFinite(receipt.bearings?.[index])||index<2&&!receipt.next)
       throw Error('自动复测回执不匹配');
     const roofViews=[...(s.roofViews||[]),surfaceIssue(receipt,p,index)];
     s.roofViews=roofViews;
     repeatState={...receipt,saved:id,roofViews,compareRequested:s.compare};
     s.setup=s.waitingView=s.adjust=null;
     s.prior.push(p);s.anchor=s.last=null;s.message='rotate';s.target=receipt.next_view;
     s.cueAt=when();s.cueText=null;
     if(receipt.summary){
       turning=null;refreshRepeat();write('三视角完成 · 实时画面仍显示当前帧。');showRepeat(repeatState);
     }else{
       s.reading=null;s.conflict=null;s.waitUntil=when()+350;
       refreshRepeat();
       write('已记 '+receipt.total+' / 3。'+surfaceNote(repeatState)+(repeatTurn(receipt,true,p.angle)||
         '同一箱子换个角度，保持箱底朝下。与每次视向差至少 15°。'));
     }
   }catch(e){
     if(turning===s)endTurns('自动复测停止 · '+e.message);
   }finally{lock(false)}
 }
 document.addEventListener('visibilitychange',()=>{
   if(document.hidden&&turning)endTurns('页面转到后台，已停止自动三视角。');
 });
 function refreshRepeat(){
   const n=repeatState?.total||0;
   set('repeatView',turning?'停止自动 '+n+' / 3':n===3?'复测报告':n?'复测 '+n+' / 3':'三次复测');
   $('repeatView').classList.toggle('recorded',n>0);
 }
 function dropRepeat(){
   const stop=turning?.compare&&repeatState?.next;
   turning=null;repeatState=null;refreshRepeat();
   if(stop)void request('/do/compare-stop',{method:'POST',headers:{'X-Front':stop}}).catch(()=>{});
 }
 function readyVisit(){
   const m=shown?.m;
   return snapshot&&m?.origin==='inspection'&&m.mode==='measure'&&m.outcome==='solid'&&
          m.evidence?.route==='review'&&m.evidence?.visibility==='checked'&&m.box&&!trialView;
 }
 function surfaceIssue(memo,p,index){
   const v=memo?.surface_notice;
   if(!v||memo.guided!==true||memo.feedback!==true||memo.repeat_only!==true||
      memo.accuracy_verified!==false||!Number.isInteger(index)||index<0||index>2||
      memo.total!==index+1||v.index!==memo.total||memo.frames?.[index]!==p.id||
      v.frame!==p.id||v.crc!==p.crc||v.exposures!==1||v.diagnostic_only!==true||
      v.metric_authorized!==false||v.accuracy_verified!==false||
      ![p.id,p.crc].every(n=>Number.isInteger(n)&&n>=0&&n<=0xffffffff))return null;
   if(v.kind==='roof_conflict'||v.kind==='roof_weak')return v.kind;
   return null;
 }
 function surfaceNote(memo,full=false){
   const a=memo?.roofViews;
   if(!Array.isArray(a)||!memo.feedback||memo.total!==a.length||a.length<1||a.length>3)return '';
   const slots=k=>a.flatMap((v,i)=>v===k?[i+1]:[]).join('、');
   const bad=slots('roof_conflict'),weak=slots('roof_weak');
   if(!bad&&!weak)return '';
   if(!full)return bad?'第 '+bad+' 次箱顶视差有冲突，本组相机保持不动。':
     '第 '+weak+' 次箱顶证据不足。';
   return (bad?'第 '+bad+' 次箱顶视差与静置模型冲突。':'')+
     (weak?'第 '+weak+' 次箱顶缺少可靠支持。':'')+
     '仅核对各次末帧，不判定尺寸误差。下组可抬高整副支架，让箱顶更清楚，重新核对距离和空场。';
 }
 function faceNote(memo,all=false){
   const rows=memo?.wall_coverage;
   if(memo?.guided!==true||!Array.isArray(rows)||rows.length!==memo.total||
      ![1,2,3].includes(memo.total))return '';
   const notes=[];
   for(const [i,r] of rows.entries()){
     if(!all&&i+1!==memo.total)continue;
     if(r?.diagnostic_only!==true||r.verified_depth!==false||r.sufficient!==false||
        !['short','long'].includes(r.limited_face)||!['across','height'].includes(r.direction)||
        !Number.isFinite(r.min_fraction)||r.min_fraction<0||r.min_fraction>1||
        !Number.isInteger(r.count_min)||r.count_min<0)continue;
     const side=r.limited_face==='short'?'窄面':'宽面';
     const axis=r.direction==='across'?'横向':'纵向';
     const why=r.count_min<4?'双眼共同可用的位置太少':
       side+axis+'可覆盖约 '+(100*r.min_fraction).toFixed(1)+'%';
     notes.push('第 '+(i+1)+' 次'+why);
   }
   if(!notes.length)return '';
   return '取景估计 · '+notes.join('，')+'。'+(all?'下组让两个侧面都露得更充分。覆盖率不代表实际尺寸误差。':'');
 }
 function repeatTurn(memo,brief=false,current=null){
   const cue=memo?.next_view;
   if(!cue||!cue.simulated||cue.accuracy_verified!==false||![1,2].includes(memo.total)||
      !['left','right'].includes(cue.away)||!Number.isInteger(cue.angle_deg)||
      cue.angle_deg<20||cue.angle_deg>60||
      (cue.angle_deg%5&&!(memo.guided===true&&cue.support_checked===true))||
      !Number.isInteger(cue.min_face_px)||cue.min_face_px<22||
      !Number.isInteger(cue.separation_deg)||cue.separation_deg<15)return '';
   const side=cue.away==='left'?'左端':'右端';
   const turn='绕箱底中心，把画面'+side+'往远处转约 '+cue.angle_deg+'°';
   if(memo.feedback&&isTurnTarget(cue)){
     return '从上一次静置位置'+turn+'。跟随剩余角度提示，误差在 ±'+cue.tolerance_deg+'° 内且两面清楚时松手。';
   }
   const band=cue.bearing_window_deg;
   if(memo.guided===true&&cue.support_checked===true&&Array.isArray(band)&&band.length===2&&
      band.every(Number.isInteger)&&band[0]>=0&&band[0]<band[1]&&band[1]<=90){
     const read=Number.isFinite(current)&&current>=0&&current<=90?'当前约 '+Math.round(current)+'°，':'';
     const aim=cue.aim_deg;
     const partial=memo.total===1&&cue.future_opening===false&&cue.third_min_face_px===null&&
       Array.isArray(aim)&&aim.length===2&&aim.every(Number.isInteger)&&
       band[0]<=aim[0]&&aim[1]<=band[1]&&aim[1]-aim[0]>=3;
     const range=partial?aim:band;
     const target='宽面正对为 0°，'+read+'建议停在 '+range[0]+'°～'+range[1]+'°。'+
       (partial?'到位后还需核对第三个角度。':'');
     const next=memo.total!==1||partial?'':cue.future_opening===true?
       '预计还能转到第三个角度。':'转好后再判断第三个角度。';
     if(brief)return faceNote(memo)+'从上次静置位置'+turn+'，松手静置。'+target;
     return '从第 '+memo.total+' 次静置位置'+turn+'。'+target+next+
       '按实测姿态重新规划。仍须核对遮挡和实际视差。';
   }
   if(brief)return faceNote(memo)+turn+'，松手后静置测量。';
   return '从已记的第 '+memo.total+' 次姿态出发，'+turn+'。若已经转过，请勿重复转动。预计两眼都能看见两个立面，较窄处约 '+cue.min_face_px+' 像素以上。仅为几何建议，仍须核对遮挡和真实视差。';
 }
 function guideRepeat(){
   if(turning){endTurns('自动三视角已停止，本组记录已释放。');return}
   if(busy||archive)return;
   const memo=repeatState;
   if(memo?.total===3){showRepeat(memo);return}
   const title=memo?'同一箱子 · 已记录 '+memo.total+' / 3':'同一箱子 · 三次静置复测';
   const rules=['整组保持同一实物，同一条边朝上，每次都能看见顶面和侧面或两个立面。移动后完全松手再测。',
      '在 3 分钟内完成。至少有两次视线方向相差 15°，或距离比达到 1.20。三条边各自的最大相对跨度须不超过 8%。',
      '只记录当前静置主解。确认同一实物后加入复测，三次取中位数，不叠加图像。'];
   const reset=['结束本组',()=>{dropRepeat();write('已退出本次复测。下次从第一组开始。')}];
   if(!readyVisit()||memo?.saved===shown?.m.request){
     const note=trialView?'请先点“返回主解”。':snapshot&&shown?.m?.evidence?.route==='joint'?
          '当前使用了空场参照。先在“空场参照”中清除参照，再做静置测量。':
          memo?'返回实时，换角度或距离，点“静置测量”。能量出三边时再点“复测”。':
          '点“静置测量”，能量出三边后点“三次复测”。单面、转面拼合和空场辅助结果不能加入。';
     const plan=repeatTurn(memo);
     if(!memo&&canRotate()){
       dialog('三视角自动建模',[
         '只转同一个箱子，保持同一底面。请勿换箱、离开或移动相机。外观相同的箱子无法仅靠画面区分。',
         '先斜放，宽面窄面都看清。看到“已记”再转，按剩余角度微调后松手。三次各测全新 8 帧，限时 3 分钟。',
         '两种模式都取三次中位数。有清晰印刷的纸箱可加做复核，核对三对图案和第三次的原始视差。',
         '只在内存保留读数和对照特征，不保存照片。选择任一项即确认三次使用同一只箱。'],
         [['确认同一只箱，开始自动三视角',startTurns],['印刷纸箱 · 复核中位数',()=>startTurns(true)]]);
       return;
     }
     dialog(title,[...(plan?[plan]:[]),note,...rules],[...(memo?[reset]:[]),...(snapshot&&!trialView?[['返回实时',back]]:[])]);
     return;
   }
   const m=shown.m;
   const who=memo?'确认同一箱、底面不变，加入本次':'确认底面，记录第一次';
   dialog(title,['#观测末帧 #'+m.frame.id+'　'+m.box.dims.map(v=>fmt(v)).join(' × ')+' mm',...rules],
          [...(memo?[reset]:[]),[who,()=>keepVisit(m.request,memo?.next||'start')]]);
 }
 function dimensionDrawing(mm){
   const c=document.createElement('canvas');
   c.width=880;c.height=346;c.style.width='100%';c.style.height='auto';
   c.setAttribute('role','img');
   c.setAttribute('aria-label','按三边中位尺寸等比例绘制，局部坐标，无实时位置');
   const g=c.getContext('2d'),[l,w,h]=mm;
   const k=Math.min(560/(.866*(l+w)),196/(h+.5*(l+w)));
   const pts=Array.from({length:8},(_,i)=>{
     const a=(i&2 ? .5:-.5)*l,b=(i&4 ? .5:-.5)*w,z=(i&1 ? .5:-.5)*h;
     return [440+k*.866*(a-b),162+k*(.5*(a+b)-z)];
   });
   g.fillStyle='#0b1722';g.fillRect(0,0,c.width,c.height);
   g.lineWidth=2;g.strokeStyle='#68e5d0';g.lineJoin='round';
   const draw=(ids,color)=>{
     g.fillStyle=color;g.beginPath();ids.forEach((i,n)=>n?g.lineTo(...pts[i]):g.moveTo(...pts[i]));
     g.closePath();g.fill();g.stroke();
   };
   draw([2,3,7,6],'#154e54');draw([4,6,7,5],'#22776a');draw([1,3,7,5],'#429f91');
   g.setLineDash([6,7]);g.strokeStyle='#95d7d9';
   for(const i of [1,2,4]){g.beginPath();g.moveTo(...pts[0]);g.lineTo(...pts[i]);g.stroke()}
   g.setLineDash([]);g.fillStyle='#e0fffa';g.font='bold 24px sans-serif';
   const label=(a,b,x,y,s,align)=>{
     g.textAlign=align;g.fillText(s,(pts[a][0]+pts[b][0])/2+x,(pts[a][1]+pts[b][1])/2+y);
   };
   label(4,6,-12,38,'长 '+fmt(l),'right');label(2,6,12,38,'宽 '+fmt(w),'left');
   label(2,3,20,7,'高 '+fmt(h),'left');
   g.fillStyle='#9cc5d3';g.font='20px sans-serif';g.textAlign='left';
   g.fillText('三视角汇总 · mm',20,30);g.textAlign='right';
   g.fillText('局部坐标 · 不表示当前姿态',859,329);
   return c;
 }
 function comparisonLine(memo){
   if(!memo.compareRequested)return null;
   const c=memo.turn_comparison;
   const no='没有获得完整的联合核验记录，保留普通复测结果。';
   if(!c||c.method!=='median'||c.count!==3||c.diagnostic_only!==true||
      c.metric_authorized!==false||c.accuracy_verified!==false||!Array.isArray(c.frames)||
      c.frames.length!==3||!c.frames.every((id,i)=>Number.isInteger(id)&&id===memo.frames?.[i])||
      !Number.isInteger(c.links)||c.links<0||c.links>3)return {note:no};
   const reason={
     unverified:'至少一次缺少可核对的地面或原始曝光。',
     weak_print:'箱面图案不足。下一组尽量让同一处印刷在三个角度都清晰可见。',
     weak_depth:'有一面缺少足够的可信视差。',
     no_cycle:'三个视角中只有 '+c.links+' / 3 对图案能互相确认。',
     depth_conflict:'候选尺寸未通过第三次静置的原生视差或几何复核。',
     different_projection:'换回其他角度后，候选尺寸对不上原来的箱角。',
     base_conflict:'普通复测的三边或投影不一致。'
   };
   if(c.kind!=='compared')return {note:'中位数未通过额外复核。'+(Object.hasOwn(reason,c.kind)?reason[c.kind]:no)};
   const mm=c.mm, px=c.view_shift_px;
   if(memo.summary?.show_model!==true||memo.summary.ok!==true||memo.guided!==true||
      memo.feedback!==true||memo.repeat_only!==true||memo.accuracy_verified!==false||
      c.links!==3||!Array.isArray(mm)||mm.length!==3||mm[0]<mm[1]||
      !Array.isArray(memo.summary.median_mm)||memo.summary.median_mm.length!==3||
      !mm.every((n,i)=>Number.isFinite(n)&&n>0&&n===memo.summary.median_mm[i])||
      !Number.isFinite(c.volume_cm3)||
      Math.abs(c.volume_cm3-mm[0]*mm[1]*mm[2]/1000)>.001||
      !Number.isFinite(c.shift_px)||c.shift_px<0||c.shift_px>4||
      !Array.isArray(px)||px.length!==3||!px.every(x=>Number.isFinite(x)&&x>=0&&x<=4)||
      Math.abs(c.shift_px-px[2])>1e-6)return {note:no};
   return {mm,note:'中位数已复核。三对图案一致，第三次静置的原生视差通过。三个角度的箱角最大偏移 '+
     fmt(Math.max(...px),2)+' px。仅用于复测，不替代实时读数。'};
 }
 function setupNote(memo){
   const r=memo?.next_setup;
   if(memo?.guided!==true||memo.total!==3||memo.summary?.ok!==true||
      r?.diagnostic_only!==true||r.simulated!==true||r.metric_authorized!==false||
      r.accuracy_verified!==false||!Array.isArray(r.views)||r.views.length!==3)return '';
   const hidden=[],thin=[],angled=[];
   for(const [i,x] of r.views.entries()){
     if(x?.reason==='hidden')hidden.push(i+1);
     else if(x?.reason==='footprint')thin.push(i+1);
     else if(x?.reason==='slope')angled.push(i+1);
     else if(!['covered','wall','framing'].includes(x?.reason))return '';
   }
   if(hidden.length+thin.length+angled.length===0)return '';
   const risk=hidden.length?'第 '+hidden.join('、')+' 次看不到完整箱顶':
     thin.length?'第 '+thin.join('、')+' 次箱顶可匹配区域偏小':
     '第 '+angled.join('、')+' 次箱顶窗口内的视差变化较大';
   const cue=r.suggested;
   if(r.status==='different_floor')return '取景预估 · '+risk+'。支撑面估计不一致，请先核对支架和箱底。';
   if(r.status==='no_common_setup')return '取景预估 · '+risk+'。未找到三次都合适的高度，可先换取景位置试拍。';
   if(r.status!=='next_setup'||!Number.isInteger(cue?.lift_mm)||cue.lift_mm<0||
      cue.lift_mm>500||cue.lift_mm%50||!Array.isArray(cue.views)||cue.views.length!==3||
      !cue.views.every(x=>x?.reason==='covered'&&x.roof_spread===true&&x.wall_samples===true))return '';
   const lift=cue.lift_mm?'将整副双摄抬高约 '+cue.lift_mm/10+' 厘米，':'保持原高度，';
   return '下组试拍 · '+risk+'。建议'+lift+'重新对准箱心并复量距离，从第一面开始。仅为取景预估。';
 }
 function showRepeat(memo){
   const summary=memo.summary;
   const body=[['静置末帧','长 mm','宽 mm','高 mm']];
   for(const [i,a] of memo.mm.entries())body.push(['#'+memo.frames[i],...a.map(v=>fmt(v))]);
   if(summary.ok)body.push(['复测中位值',...summary.median_mm.map(v=>fmt(v))]);
   const secondary=comparisonLine(memo);
   if(secondary?.mm)body[body.length-1][0]='中位数 · 已复核';
   body.push(['相对跨度',...summary.span_pct.map(v=>nicePercent(v,2))]);
   const desc=summary.ok?'三边中位数 '+summary.median_mm.map(v=>fmt(v)).join(' × ')+' mm，三边中位数相乘为 '+fmt(summary.median_volume_cm3/1000.,3)+' L。':
     summary.reason==='different_shapes'?'至少一边的跨度大于 8%。三次结果不一致，暂不汇总。':'距离和视角过于相似，暂不汇总。换大一些的角度重测。';
   const extra=[];
   if(memo.guided&&summary.ok){
     if(summary.show_model)extra.push(dimensionDrawing(summary.median_mm));
     extra.push('三个视角相对于宽面正向的夹角约为 '+summary.views_deg.map(x=>fmt(x)+'°').join('、')+'。');
     const alt=summary.aspect_check;
     if(alt?.diagnostic_only)extra.push('按三边比例交叉复核，单边最大差 '+fmt(alt.max_change_mm,2)+' mm。该差值不代表真实误差。');
     if(!summary.show_model)extra.push('共同尺寸与某次投影不一致。保留三次读数，暂停汇总模型。');
   }
   const volumes=memo.mm.map(([l,w,h])=>l*w*h/1e6);
   const volumeSpan='三次分别计算的体积范围为 '+fmt(Math.min(...volumes),3)+'～'+fmt(Math.max(...volumes),3)+' L。';
   const check=summary.ok&&summary.projection;
   const advice=[];
   if(secondary)advice.push(secondary.note);
   const roof=surfaceNote(memo,true);
   if(roof)advice.push(roof);
   const coverage=faceNote(memo,true);
   if(coverage)advice.push(coverage);
   const setup=setupNote(memo);
   if(setup)advice.push(setup);
   if(check){
     const n=check.visit;
     if(check.compatible)advice.push('三次姿态下，两眼角点最大移动 '+fmt(Math.max(...check.movement_px),2)+' px。');
     else if(check.reason==='large_shift')advice.push('把中位尺寸放回第 '+n+' 次姿态，角点最多移动 '+fmt(check.movement_px[n-1],1)+' px。请复核当次箱角、接地边和遮挡，不能据此认定哪次有误。');
     else advice.push('第 '+n+' 次姿态无法完整投影中位尺寸。请检查两眼中有没有贴边或看不清的棱。');
     advice.push('仅用八角坐标核对中位尺寸，固定两眼都看见的面，未重读照片。');
   }
   dialog('同箱复测 · '+(summary.ok?(check&&!check.compatible?'建议复核':'跨度通过'):'未通过'),[
     desc,...extra,table(body),volumeSpan,...advice,'视线方向最大相差 '+fmt(summary.angle_deg)+'°，最远距离为最近的 '+fmt(summary.ratio,2)+' 倍。',
     '仅检验重复性。复测后的汇总不对应单张图，画面中仍显示当次观测和当次距离。'],
     [['结束本组',dropRepeat]]);
 }
 async function keepVisit(id,token){
   if(busy||!readyVisit()||shown.m.request!==id)return;
   const before=generation;
   lock(true);
   try{
     const {m}=await request('/repeat',{method:'POST',headers:{'X-Series':token,'X-Observation':id,'X-Upright':'confirmed'}});
     if(before!==generation||!readyVisit()||shown.m.request!==id)return;
     if(m.phase!=='recorded'){
       if(['expired_series','different_profile','discontinuity'].includes(m.reason))dropRepeat();
       write(why(m.reason));return;
     }
     const t=token==='start'?1:1+repeatState.total;
     if(!m.repeat_only||m.accuracy_verified!==false||m.total!==t||m.frames?.[t-1]!==shown.m.frame.id||
         m.mm?.length!==t||Boolean(m.summary)!==(t===3))throw Error('复测回执不匹配');
     repeatState={...m,saved:id};refreshRepeat();
     if(m.summary)showRepeat(m);
     else{
       back();
       write('已记 '+m.total+' / 3。'+(repeatTurn(m,true)||'同一箱子换个角度，静置测量后点“复测”。'));
     }
   }catch(e){write('复测未确认 · '+e.message)}
   finally{lock(false)}
 }
 $('repeatView').onclick=guideRepeat;
 $('checkContact').onclick=()=>{
   if(busy||!snapshot||!shown?.m.contact?.applied||!shown.m.contact.model)return;
   if(heightView){heightView=false;above=null;clearProbe()}
   trialView=!trialView;show(shown);
   write(trialView?'仅查看对照解。三次复测使用静置主解。':'当前为主解，可以核对三边。');
 };
 function inspectDisplay(packet){
   trialView=false;
   newContext();heightView=false;above=null;heatLock=null;clearProbe();snapshot=true;frozen=false;
   document.body.classList.remove('paused');document.body.classList.add('inspection');
   $('return').hidden=false;set('hold','定格');
   const m=packet.m;
   if(m.token)front=m.token;
   if(m.outcome==='two_poses')front=null;
   const messages={
     first:'第一面已记录。将原箱转 90°，点击“测相邻面”。',
     reference:'空场已在内存中就绪。请放回箱子，再点击“静置测量”。',
     surface:'当前只测到一块面，厚度和体积尚无充分证据。',
     rejected:why(m.evidence?.combined||m.evidence?.face),
     solid:'已从该组 8 帧解出候选三边，保持原帧供核对。',
     two_poses:'已核对共同高度与底面，模型取第二次观测坐标。'
   };
   set('pose',front?'测相邻面':'分两次测');
   write(messages[m.outcome]||'本组已完成');show(packet);
 }
 // One request owns both the report and its pixels. A retired search may
 // finish on the server, but must never poll again or replace a later view.
 async function take(mode,valid=()=>true){
   if(!valid())return;
   const opts={method:'POST',headers:mode==='adjacent'&&front?{'X-Front':front}:{}};
   let t=(await request('/do/'+mode,opts)).m;
   if(!valid())return;
   const id=t.request;
   if(mode==='clear'||t.phase==='rejected')return t;
   if(!id)throw Error('没有独立的观测编号');
   const started=when();
   while(t.phase==='running'){
     if(t.step==='acquire'){
       const status=t.motion_restarts?'刚才有移动，请松手静置':t.receiver_changes?'收到断帧，已重新计数':'请保持静止';
       write(status+' · 新帧 '+t.contiguous+' / 8 · '+(t.wait_ms/1000).toFixed(1)+' 秒');
     }else if(t.step==='verify')write('连续 8 帧已收齐 · 正在核验静止和几何');
     await wait(130);
     if(!valid())return;
     t=(await request('/state')).m;
     if(!valid())return;
     if(t.request!==id||when()-started>25000)throw Error('任务已变更或超时');
   }
   if(t.phase==='rejected')return t;
   if(t.phase!=='ready'||!t.has_report)throw Error('未得到独立报告');
   const packet=await request('/observation?id='+encodeURIComponent(id));
   if(!valid())return;
   const m=packet?.m;
   if(m?.request!==id||m.mode!==mode||m.live!==false||m.origin!=='inspection'||!packet.raw)
     throw Error('报告已过期，请重新静置');
   return {packet,request:id};
 }
 const targetSearch=window.TargetSearch?.create({
   once:$('targetOnce'),auto:$('targetAuto'),log:$('targetLog'),take,lock,show:inspectDisplay,why,write,
   available:()=>!cloud&&client?.physical===true&&client.target_available===true,
   allowed:()=>currentLive()&&!trial&&!turning&&!repeatState&&!front,
   busy:()=>busy,fresh:()=>Boolean(canRotate())
 });
 // Brief receiver resets clear the live overlay as before. Only a real
 // switch of activity revokes the search immediately, even during a fetch.
 for(const id of ['hold','assisted','startMotion','archive','measure','pose','background','repeatView']){
   $(id).addEventListener('click',()=>{
     targetSearch?.stop('已切换操作，停止找箱');
     $('targetLog').hidden=true;
     $('targetLog').querySelector('summary').textContent='';
   },true);
 }
 window.addEventListener('pagehide',()=>targetSearch?.stop());
 async function submit(mode){
   if(busy||archive)return;
   if(turning||mode!=='measure')dropRepeat();
   if(snapshot||frozen)back();
   lock(true);write('正在核验 8 对完整观测，实时流继续更新…');
   try{
     const t=await take(mode);
     if(t.phase==='rejected'){
       write(why(t.reason)+(t.reason==='capture_timeout'?' · 最多连续收到 '+t.peak+' 帧':''));
       if(t.reason==='expired_front'){front=null;set('pose','分两次测')}
       return;
     }
     if(mode==='clear'){
       front=null;set('pose','分两次测');write('已清除本机参照与转面记录');return;
     }
     inspectDisplay(t.packet);
     if(mode==='reference'){back();write('已记录空场。请放回箱子，保持相机不动。')}
   }catch(e){write('无法完成本组 · '+e.message)}
   finally{lock(false)}
 }
 $('measure').onclick=()=>submit('measure');
 $('pose').onclick=confirmPose;
 $('background').onclick=()=>dialog('记录同机位空场',[
   '相机保持固定，将所有箱子和人移出两眼画面，保留干净地面与原背景。记录连续 8 组原生数据，只存内存，有效期 10 分钟。',
   '之后放回纸箱，点击“静置测量”。相机被挪动后请重新记录。清除会删除内存中的空场、转面和静置报告。'],[
   ['清除参照与报告',()=>submit('clear')],['画面已清空，记录',()=>submit('reference')]]);
 // Show the same recorded sample through each representation. The short
 // presentation takes the first ruler sample at each range in sealed order,
 // a known abstention and one empty control. No best-score selection.
 let tour=null;
 const exitTour=()=>{
   if(!tour)return;
   cancelAnimationFrame(tour.raf);tour=null;
   $('tourText').hidden=true;$('tour').setAttribute('aria-pressed','false');
   set('tour','▶  四档巡览');document.body.classList.remove('touring');
 };
 function chapter(t,phase){
   const fit=phase>=2?(index.v19_digest?'v19':index.static_digest?'review':'auto'):'auto';
   if(selected!==fit)choose(fit);
   const good=Boolean(shown.box);
   const names=['双目输入','片上视差',good?'三边重建':'几何核查',good?'可见面贴图':'保留全场'];
   const note=good?['同一帧的原图与校正图','由原生 Q6 还原可信点','虚线为推断边，误差见下方','只投影实拍可见纹理']:
        ['同一帧的原图与校正图','检查原生 Q6 覆盖','没有足够证据生成箱体',
         shown.m.ruler?'本组拒测，计入分母':'空场对照，无三边输出'];
   set('chapter',String(t.position+1).padStart(2,'0')+' / '+t.queue.length+'   '+names[phase]);
   if(good&&phase===2&&selected==='review'){
     note[phase]=shown.m.boundary?.applied?'六面复核，虚线表示推断边':'支持不足，保留初始测量';
   }
   if(good&&phase===2&&selected==='v19')note[phase]='V19 自动建模 · 虚线为推断边';
   set('tourNote',note[phase]);
   const viewName=['raw','disp','left','left'][phase];
   const spaceName=good?['full','focus','shape','photo'][phase]:'full';
   if(view!==viewName)document.querySelector('[data-view="'+viewName+'"]').click();
   if(Space.mode()!==spaceName)document.querySelector('[data-scene="'+spaceName+'"]').click();
   t.phase=phase;
 }
 async function present(t){
   if(t!==tour||!archive)return;
   if(t.position>=t.queue.length){exitTour();$('compare').click();return}
   const item=t.queue[t.position];
   $('tourText').hidden=true;
   await select(item.tier,item.index);
   if(t!==tour)return;
   if(!shown||shown.m?.sample?.index!==item.index||shown.m.origin!=='development'){exitTour();return}
   if(selected!=='auto')choose('auto');
   if(!overlay)$('layers').click();
   $('tourText').hidden=false;
   const start=when();
   let previous=0;
   const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
   function frame(now){
     if(t!==tour)return;
     const elapsed=Math.max(0,now-start);
     if(elapsed>=10000){t.position++;present(t);return}
     const phase=elapsed<1950?0:elapsed<4200?1:elapsed<6500?2:3;
     if(phase!==t.phase)chapter(t,phase);
     if(now-previous>38){
       $('tourProgress').style.transform='scaleX('+(elapsed/10000)+')';
       if(!reduced)Space.inspect(elapsed/10000);
       previous=now;
     }
     t.raf=requestAnimationFrame(frame);
   }
   t.raf=requestAnimationFrame(frame);
 }
 function beginTour(all=false){
   if(!archive||!index||!shown)return;
   if(exhibit)layout(false);
   exitTour();
   heatStrict=true;set('heatFilter','仅可信');$('heatFilter').setAttribute('aria-pressed','true');
   const first=tier=>index.items.find(s=>s.tier===tier&&s.partition==='measured');
   const custom=[500,1000,2000,3000].map(first);
   custom.push(index.items.find(s=>s.partition==='earlier'&&s.worst===null));
   custom.push(index.items.find(s=>s.partition==='empty'));
   const queue=all?index.items:custom.filter(Boolean);
   tour={position:0,phase:-1,raf:0,queue};
   set('tour','Ⅱ  停在本组');$('tour').setAttribute('aria-pressed','true');
   document.body.classList.add('touring');
   present(tour);
 }
 $('tour').onclick=()=>{if(tour)exitTour();else beginTour()};
 // Inspection should never fight a user action. Programmatic chapter
 // changes do not dispatch pointer events. Do not change an unseen tab.
 for(const event of ['pointerdown','keydown','wheel']){
   document.addEventListener(event,e=>{
     if(tour&&!e.target.closest('#tour,#full'))exitTour();
   },{capture:true,passive:true});
 }
 document.addEventListener('visibilitychange',()=>{if(document.hidden)exitTour()});
 function archiveControls(){
   active('live',!archive);active('archive',archive);
   $('live').disabled=!client?.physical;$('archive').disabled=!client?.catalog;
   document.body.classList.toggle('archive',archive);
   if(!archive){$('groundProof').disabled=false;$('pack').disabled=false}
 }
 async function openArchive(n){
   newContext();const my=generation;
   dropRepeat();trialView=false;$('checkContact').hidden=true;
   frozen=false;snapshot=false;archive=true;selected='auto';
   document.body.classList.remove('paused','inspection');archiveControls();
   $('return').hidden=true;set('hold','定格');
   clear('正在核验 27 组走廊实拍，每组 8 对双目图像');
   set('caseStatus','');set('truth','本地校验中…');$('compare').disabled=true;
   lockAlgorithms(true);
   $('caseList').disabled=true;$('prevCase').disabled=$('nextCase').disabled=true;
   try{
     const start=when();
     while(!index&&my===generation){
       const {m}=await request('/archive');
       if(m.phase==='ready'&&m.live===false&&m.origin==='development')index=m;
       else if(m.phase!=='loading'||when()-start>120000)throw Error('开发组不可用，请核查本机资料和光学绑定');
       else await wait(140);
     }
     if(generation!==my)return;
     $('sixFit').hidden=!index.static_digest;$('extraFit').hidden=!index.check_digest;
     $('registeredFit').hidden=!index.registered_digest;
     $('v19Fit').hidden=!index.v19_digest;
     const roster=$('roster');roster.replaceChildren();
     for(const k of [500,1000,2000,3000,0]){
       const b=document.createElement('button');
       b.textContent=band(k);b.dataset.tier=k;
       b.onclick=()=>select(k);roster.append(b);
     }
     $('compare').disabled=false;
     const choice=index.items.find(x=>x.index===n)||index.items[0];
     if(!client.physical&&index.v19_digest)selected='v19';
     if(!client.physical&&config.get('fit')==='auto')selected='auto';
     if(!client.physical&&!cloud&&config.get('fit')==='review'&&index.static_digest)selected='review';
     await select(choice.tier,choice.index);
     if(!client.physical&&!cloud&&config.get('demo')==='1'&&shown?.m.origin==='development'&&shown.m.sample.index===choice.index)layout(true);
   }catch(e){if(generation===my){clear(e.message);set('truth','未加载实拍，未切换数据源')}}
 }
 function select(k,desired=-1){
   for(const el of $('roster').children)el.classList.toggle('active',Number(el.dataset.tier)===k);
   subset=index.items.filter(t=>t.tier===k);
   const list=$('caseList');list.replaceChildren();
   for(const [i,v] of subset.entries()){
     const name=tierNames[v.partition]+' '+String(i+1).padStart(2,'0')+'  ·  '+(v.object||v.ref);
     list.add(new Option(name,i));
   }
   list.disabled=false;
   $('prevCase').disabled=$('nextCase').disabled=subset.length<2;
   return loadCase(Math.max(0,subset.findIndex(v=>v.index===desired)));
 }
 async function loadCase(i){
   if(!archive||!subset.length)return;
   newContext();const my=generation;
   cursor=(i+subset.length)%subset.length;
   $('caseList').value=String(cursor);
   const chosen=subset[cursor];heightView=false;above=null;heatLock=null;clearProbe();
   set('truth','核对原帧…');set('caseStatus','');
   lockAlgorithms(true);
   try{
     const packet=await request('/sample?n='+chosen.index);
     if(my!==generation)return;
     if(!packet.raw||packet.m.live||packet.m.origin!=='development'||
        packet.m.sample.index!==chosen.index)throw Error('回放组不一致');
     lockAlgorithms(false);shown=packet;choose(selected);
   }catch(e){if(my===generation){clear('本组读取失败');set('truth',e.message)}}
 }
 const algorithms=[...$('algorithms').querySelectorAll('button')];
 function lockAlgorithms(yes){
   for(const el of algorithms)el.disabled=yes;
   $('groundProof').disabled=yes;
   $('pack').disabled=yes;
   $('tour').disabled=yes&&!tour;
   $('exhibit').disabled=yes;
 }
 function choose(value){
   if(!archive||shown?.m.origin!=='development')return;
   if(heightView){heightView=false;above=null;clearProbe()}
   selected=value;
   for(const el of algorithms)el.classList.toggle('active',el.dataset.fit===selected);
   show(shown);
 }
 for(const el of algorithms)el.onclick=()=>choose(el.dataset.fit);
 $('caseList').onchange=()=>loadCase(Number($('caseList').value));
 $('prevCase').onclick=()=>loadCase(cursor-1);$('nextCase').onclick=()=>loadCase(cursor+1);
 $('archive').onclick=()=>{if(!archive&&!busy)openArchive()};
 $('live').onclick=()=>{
   if(archive&&client?.physical){
     exitTour();if(exhibit)layout(false);
     archive=false;archiveControls();back();clear('正在连接实时画面…');status('连接中','wait');
   }
 };
 function table(rows){
   const t=document.createElement('table');
   rows.forEach((row,i)=>{
     const tr=document.createElement('tr');t.append(tr);
     for(const text of row){
       const cell=document.createElement(i?'td':'th');cell.textContent=text;tr.append(cell);
     }
   });
   return t;
 }
 $('compare').onclick=()=>{
   if(!index)return;
   const a=index.summary.measured,b=index.summary.earlier;
   const rows=[['方法','尺量组','早期组','空场误报','三边达标¹','体积中位误差¹']];
   for(const [k,name] of [['prior','首轮'],['single','实时单帧'],['lines','单帧轮廓'],['walls','两立面'],['top','正面与顶面'],['combined','有空场可用'],['facets','无空场双立面'],['auto','自动 · 无空场'],['joint','联合精修'],['review','六面复核 · 无空场'],['support','双面与接地 · 对照'],['registered','空场校边 · 对照']]){
     if(k==='registered'&&!index.registered_digest)continue;
     if(k==='support'&&!index.check_digest)continue;
     if(k==='review'&&!index.static_digest)continue;
     rows.push([name,a[k].candidates+'/'+a[k].total,b[k].candidates+'/'+b[k].total,a[k].false+'/'+a[k].empty,
       a[k].pass_sides+'/'+a[k].total,nicePercent(a[k]?.median_pct?.[3],2)]);
   }
   if(index.v19_digest){
     rows.splice(1,0,['V19 自动建模',a.v19.candidates+'/'+a.v19.total,b.v19.candidates+'/'+b.v19.total,
        a.v19.false+'/'+a.v19.empty,a.v19.pass_sides+'/'+a.v19.total,nicePercent(a.v19.median_pct?.[3],2)]);
   }
   const ranges=[['距离档','初始输出','初始达标','最大误差']];
   if(index.static_digest)ranges[0].push('复核达标','复核最大误差');
   if(index.v19_digest)ranges[0].push('V19 达标','V19 最大误差');
   for(const k of [500,1000,2000,3000]){
     const group=index.items.filter(t=>t.tier===k);
     const valid=group.filter(t=>t.worst!==null);
     ranges.push([band(k),valid.length+'/'+group.length,group.filter(t=>t.sides).length+'/'+group.length,
            valid.length?nicePercent(Math.max(...valid.map(t=>t.worst)),2):'—']);
     if(index.static_digest){
       const after=group.filter(t=>t.review_worst!=null);
       ranges[ranges.length-1].push(group.filter(t=>t.review_pass).length+'/'+group.length,
            after.length?nicePercent(Math.max(...after.map(t=>t.review_worst)),2):'—');
     }
     if(index.v19_digest){
       const fitted=group.filter(t=>t.v19_worst!=null);
       ranges.at(-1).push(group.filter(t=>t.v19_pass).length+'/'+group.length,
            fitted.length?nicePercent(Math.max(...fitted.map(t=>t.v19_worst)),2):'—');
     }
   }
   dialog('走廊实拍 · 21 组实物与 6 组空场',[
     '#同组输入，多种几何路线',table(rows),
     '¹ 只统计 10 组尺量数据。误差中位数只包含有输出的样本。无输出计为未通过。空场为同一批 6 组。',
     ...(index.v19_digest?['V19 三边、体积和箱心距五项同时达标 '+a.v19.pass_all+'/'+a.v19.total+'。开发组静置回放，未验证现场精度。预测 '+index.v19_digest+'，评分 '+index.v19_score+'。']:[]),
     '#四档距离，合并两批开发实物',table(ranges),
     '长、宽、高均严格低于各档内部目标才算达标，分别为 1%、1.5%、2%、3%。两批有重复实物，早期缺少尺量中心距。私有盲测未使用。',
     '回放组签名 '+index.digest+'。无空场行是自动模式的 8 帧初始解，后续每帧另行验证。联合精修行允许同机位空场，两个结果相互冲突时拒测。',
     ...(index.static_digest?['六面复核 '+index.static_digest+'。静置时按三个正交方向调整六个边界位置，只使用可见轮廓和原生视差。未通过复核的初始解有单独标记。']:[]),
     ...(index.check_digest?['双面与接地 '+index.check_digest+'。在尺量组上体积误差中位数降低，高度误差尾部增大。默认显示主解。']:[]),
     ...(index.registered_digest?['空场校边 '+index.registered_digest+'。21 组实物中 '+index.ground_stats.aligned+' 组确认地面对齐，'+index.ground_stats.updates+' 组调整轮廓。其余保留六面复核的结果或拒测。页面下方可核对 '+index.ground_stats.points+' 组的末帧表面点。空地报点 '+index.ground_stats.empty_points+'/6。']:[]),
     '四档巡览按封存顺序选每档第一组尺量实拍，再检查一次拒测和一次空场。每组约 10 秒，可随时点击画面停下。'],
     [['四档巡览 · 约 1 分钟',()=>beginTour()],['完整 27 组 · 约 4 分半',()=>beginTour(true)]]);
 };
 // The diagnostic probe exposes counts and identifiers, never an unbounded frame history.
 window.studioStatus=()=>{
   // The legacy marker must not expire a few microseconds before a 3-D
   // token already sampled from the same exposure in this readback.
   const elapsed=age();
   return {archive,snapshot,frozen,seen,accepted,rendered,lastFPS,mode:Space.mode(),
   threaded,verifyFailures,prefetch,lead,headerReads,lastFrameTimes,transport:{...transport},
   id:shown?.m.frame?.id,crc:shown?.m.frame?.crc,epoch:shown?.m.frame?.epoch,
   cal:shown?.m.frame?.cal,generation:shown?.m.frame?.generation,rxGeneration:shown?.m.rx_generation,
   spatialInk:Space.ink3D(shown),
   chipSupport:shown?.xyz?.supported,chipFilter:!$('chipFilter').hidden?$('chipAxes').checked:undefined,
   poorLight:shown?.poorLight,hasMetric:!!shown?.xyz?.surface&&!shown?.poorLight,metricSource:shown?.m.surface?.source,metricRim:shown?.m.surface?.rim?.edge,
   metricFrame:shown?.m.surface?.token?.id,metricOrdinal:shown?.xyz?.surface?.ordinal,
   metricClip:Space.near(),chipCount:shown?.xyz?.count,chipMax:shown?.xyz?.worst,chipCRC:shown?.xyz?.crc,chipFrame:shown?.xyz?.frame,
   source:shown?.m.origin,caseIndex:shown?.m.sample?.index,keys:shown?.m.key,plane:!!shown?.plane,
   repeatCount:repeatState?.total||0,hasExtra:!!shown?.m.contact?.applied,trialView,
   hasGround:!!shown?.m.ground,groundPoint:!!shown?.m.ground?.accepted,registeredFit:!!shown?.m.registered_check?.applied,
   method:archive?selected:undefined,cube:!!shown?.box,points:Number($('space').dataset.points),type:shown?.m.outcome,
   pose:shown?.pose?.frame,poseCRC:shown?.pose?.crc,
   facetsFrame:shown?.facet&&currentLive()&&elapsed<withdrawAt&&
     (facetInk===shown.m.frame.id||Space.facetsFrame()===shown.m.frame.id)?shown.m.frame.id:null,
   cloudOnly:cloud,renderID:Space.projection()?.id,renderCRC:Space.projection()?.crc,
   hidden:document.hidden,age:elapsed,view,tour:tour?[tour.position,tour.phase,tour.queue.length]:null};
 };
 async function init(){
   document.body.classList.toggle('cloud',cloud);active('layers',true);
   clearProbe();lastOpen=when();
   try{
     client=(await request('/about')).m;
     if(client.name!=='OmniStereo-Studio')throw Error('绑定错误');
     targetSearch?.refresh();
     $('startMotion').hidden=!client.physical||!client.motion||cloud;
     if(stationXYZ&&!client.physical){
       clear('增强工作站需要实板输入，当前没有实板服务');status('等待硬件','err');return;
     }
     archive=archive&&client.catalog||!client.physical;
     archiveControls();
     if(archive)openArchive(Number(config.get('n')||0));
     tick();
   }catch(e){clear('本机服务不可用，请重新启动');status('未连接','err')}
 }
 init();
})();
