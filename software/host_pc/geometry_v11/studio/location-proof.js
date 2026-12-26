'use strict';
// The proof is a one-exposure browser calculation, independent of 3D fitting.
// Only calibrated left pixels have measured disparities. A right-eye marker
// always denotes reprojection, never a separate match or depth reading.
window.LocatorProof=(()=>{
 // One contiguous table for all byte positions. The reflected CRC32,
 // initial state, final xor and complete input range are unchanged.
 const crcTable=new Int32Array(20*256);
 for(let i=0;i<256;i++){
   let n=i;
   for(let j=0;j<8;j++)n=(n>>>1)^((n&1)?0xedb88320:0);
   crcTable[i]=n;
 }
 for(let i=256;i<crcTable.length;i++){
   const n=crcTable[i-256];
   crcTable[i]=(n>>>8)^crcTable[n&255];
 }
 function checksum(bytes){
   const t=crcTable;
   let crc=-1,k=0;
   if(bytes.BYTES_PER_ELEMENT===1){
     // The JSON prefix has variable length. DataView permits unaligned
     // words and explicitly reads memory in wire order without copying.
     const view=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
     for(;k+19<bytes.length;k+=20){
       const a=crc^view.getUint32(k,true), b=view.getUint32(k+4,true);
       const c=view.getUint32(k+8,true), d=view.getUint32(k+12,true), e=view.getUint32(k+16,true);
       crc=t[19*256+(a&255)]^t[18*256+((a>>>8)&255)]^t[17*256+((a>>>16)&255)]^t[16*256+(a>>>24)]^
           t[15*256+(b&255)]^t[14*256+((b>>>8)&255)]^t[13*256+((b>>>16)&255)]^t[12*256+(b>>>24)]^
           t[11*256+(c&255)]^t[10*256+((c>>>8)&255)]^t[ 9*256+((c>>>16)&255)]^t[ 8*256+(c>>>24)]^
           t[ 7*256+(d&255)]^t[ 6*256+((d>>>8)&255)]^t[ 5*256+((d>>>16)&255)]^t[ 4*256+(d>>>24)]^
           t[ 3*256+(e&255)]^t[ 2*256+((e>>>8)&255)]^t[   256+((e>>>16)&255)]^t[e>>>24];
     }
   }
   for(;k<bytes.length;k++)crc=(crc>>>8)^t[(crc^bytes[k])&255];
   return (crc^-1)>>>0;
 }
 const el=(tag,text='',cls='')=>{
   const n=document.createElement(tag);
   if(text!=='')n.textContent=text;
   if(cls)n.className=cls;
   return n;
 };
 const vec=(q,k=1)=>q.map(n=>n.toFixed(k)).join('  /  ');
 const proj=(c,p,i)=>[(p[0]-c.baseline_mm*i)*c.fx/p[2]+c.cx-c.d_cx*i,
                        p[1]*c.fy/p[2]+c.cy];
 const dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0);
 const delta=(a,b)=>a.map((x,i)=>x-b[i]);
 const cross=([a,b,c],[d,e,f])=>[b*f-c*e,c*d-a*f,a*e-b*d];
 function margin(boundary,xy){
   const d=boundary.map((p,i)=>{
     const [x,y]=delta(boundary[(i+1)%4],p),[u,v]=delta(xy,p);
     return (x*v-y*u)/Math.hypot(x,y);
   });
   return Math.max(Math.min(...d),-Math.max(...d));
 }
 function scan(raw,uv,axial,cam,face){
   const [x,y]=uv.map(Math.round);
   if(x<0||y<0||x>=640||y>=480)return null;
   let n=0,code=null,axis,scale;
   const errors=[];
   if(face){
     const [a,b,,d]=face.corners;
     axis=cross(delta(b,a),delta(d,a));
     scale=cam.fx*cam.baseline_mm/dot(axis,a);
   }
   for(let r=Math.max(0,y-6);r<=Math.min(479,y+6);r++)
    for(let c=Math.max(0,x-6);c<=Math.min(639,x+6);c++){
     const off=7*(r*640+c),f=raw[off+6],q=raw[off+4]|raw[off+5]<<8;
     if(q<=0||q>=6144||(f&18)!==2||(axial&&!(f&1)))continue;
     if(r===y&&c===x)code=q;
     n++;
     if(face){
       const ray=[(c-cam.cx)/cam.fx,(r-cam.cy)/cam.fy,1];
       errors.push(Math.abs(q/64.-cam.d_cx-scale*dot(ray,axis)));
     }
   }
   errors.sort((a,b)=>a-b);
   const median=errors.length>=8 ? .5*(errors[n>>1]+errors[(n-1)>>1]) : null;
   return {n,code,median,axial,x,y};
 }
 function inspect({m,box,plane,raw}){
   if(!m.live||m.origin!=='hardware'||m.accuracy_verified!==false||raw.length!==7*640*480||
      checksum(raw)!==m.frame.crc)throw Error('frame');
   const hw=m.loc_ok&&!m.loc_error?m.hw:null,cam=m.cam;
   const obj=box||plane;
   if(box&&(!m.solid?.box?.fresh||m.frame.id!==m.solid.frame||m.frame.crc!==m.solid.crc))
     throw Error('model');
   const point=hw?[hw.x_mm,hw.y_mm,hw.z_mm]:null;
   if(point&&(!point.every(Number.isFinite)||point[2]<=0))throw Error('chip');
   const chip=point?[0,1].map(i=>proj(cam,point,i)):null;
   const center=obj?[0,1].map(i=>proj(cam,obj.xyz,i)):null;
   const both=chip&&plane&&!box?[margin(plane.left,chip[0]),margin(plane.right,chip[1])]:null;
   const measured=chip?scan(raw,chip[0],m.confidence_layout==='axes_r4_q6_v11',cam,box?null:plane):null;
   return {obj,chip,center,both,point,hw,measured};
 }
 function outline(ctx,pts,color,thick=2,pattern=[]){
   ctx.beginPath();ctx.moveTo(...pts[0]);for(const xy of pts.slice(1))ctx.lineTo(...xy);
   ctx.setLineDash(pattern);
   ctx.lineWidth=thick+2;ctx.strokeStyle='#061119d0';ctx.stroke();
   ctx.lineWidth=thick;ctx.strokeStyle=color;ctx.stroke();ctx.setLineDash([]);
 }
 function render(s,a,eye){
   const section=el('div','','eyeProof'),canvas=el('canvas');
   canvas.width=640;canvas.height=480;
   const label=eye?'右目校正 · 坐标重投影':'左目校正 · 片上区域';
   canvas.setAttribute('aria-label',label);
   const ctx=canvas.getContext('2d',{alpha:false}),p=ctx.createImageData(640,480);
   for(let i=2+eye,j=0;j<p.data.length;j+=4,i+=7){
     p.data[j]=p.data[j+1]=p.data[j+2]=s.raw[i];p.data[j+3]=255;
   }
   ctx.putImageData(p,0,0);
   ctx.translate(.5,.5);
   if(a.hw&&!eye){
     const {x0,y0,x1,y1}=a.hw;
     outline(ctx,[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]],'#ffbe67',2,[7,5]);
   }
   if(a.obj){
     const pts=eye?a.obj.right:a.obj.left;
     if(s.box){
       for(let k=0;k<8;k++)for(const t of [1,2,4]){
         if(k&t)continue;
         const c=a.obj.corners,observer=[s.m.cam.baseline_mm*eye,0,0];
         const hidden=[1,2,4].filter(b=>b!==t).every(b=>dot(delta(c[k],c[k^b]),delta(observer,c[k]))<0);
         outline(ctx,[pts[k],pts[k^t]],'#47ffdf',2,hidden?[4,5]:[]);
       }
     }else outline(ctx,[...pts,pts[0]],'#47ffdf',2);
     const [x,y]=a.center[eye];
     outline(ctx,[[x-10,y],[x+10,y]],'#47ffdf',3);
     outline(ctx,[[x,y-10],[x,y+10]],'#47ffdf',3);
   }
   if(a.chip){
     const [x,y]=a.chip[eye];
     ctx.beginPath();ctx.arc(x,y,6,0,Math.PI*2);
     ctx.lineWidth=6;ctx.strokeStyle='#13181a';ctx.stroke();
     ctx.lineWidth=3;ctx.strokeStyle='#ffbe67';ctx.stroke();
   }
   if(s.xyz?.surface){
     const rim=s.m.surface?.rim;
     if(rim)outline(ctx,eye?rim.right:rim.left,'#75f6d8',2.5);
     const [x,y]=eye?s.xyz.surface.right:s.xyz.surface.uv;
     outline(ctx,[[x-11,y],[x,y-11],[x+11,y],[x,y+11],[x-11,y]],'#e7acff',2.5);
   }
   section.append(canvas,el('span',label));
   return section;
 }
 function panel(s){
   const {m,box}=s,a=inspect(s);
   const n=el('section','','locationProof');
   n.dataset.exposure=m.frame.id;
   const top=el('div','','proofHead');
   const digest=m.frame.crc.toString(16).toUpperCase().padStart(8,'0');
   top.append(el('span','点击时定格 · E'+m.frame.epoch+' · 640 × 480'),
              el('b','CRC32 一致  '+digest,'checksum'));
   const sides=el('div','','proofImages');
   sides.append(render(s,a,0),render(s,a,1));
   const table=el('div','','proofData');
   const unit=box?'估计箱心':'可见面中心';
   function row(label,l,r,xyz,cls){
     const tr=el('div','','proofRow '+cls);
     tr.append(el('span',label),el('span',l),el('span',r),el('span',xyz));table.append(tr);
   }
   row('定位来源','左目 u / v','右目 u / v','左相机 X / Y / Z · mm','headers');
   const coords=(p,i)=>p?vec(p[i]):'—';
   row('○ 片上候选',coords(a.chip,0),coords(a.chip,1),a.hw?vec(a.point,0):'—','seed');
   row('＋ '+(a.obj?unit:'主机测量'),coords(a.center,0),coords(a.center,1),
         a.obj?vec(a.obj.xyz):'—','fitted');
   const mark=s.xyz?.surface;
   if(mark)row('◇ FPGA 表面点',vec(mark.uv,0),vec(mark.right,3),vec(mark.xyz_mm,2),'metric');
   const details=el('div','','proofReadings');
   const push=(name,value)=>{const p=el('div');p.append(el('span',name),el('b',value));details.append(p)};
   push('采集至片上定位',Number.isFinite(m.location_ms)?m.location_ms.toFixed(2)+' ms':'—');
   push('深度至预警',Number.isFinite(m.alert_ms)?m.alert_ms.toFixed(2)+' ms':'—');
   const obs=a.measured;
   if(obs){
     push('橙圈中心视差',obs.code===null?'未通过筛选':(obs.code/64.).toFixed(3)+' px');
     push('邻域'+(obs.axial?'双轴支持':'原生可信'),obs.n+' 点');
   }
   const lines=[];
   if(mark){
     n.dataset.ordinal=String(mark.ordinal);
     if(m.surface.rim){
       lines.push('青线表示当前双目共同支持的'+(m.surface.rim.edge==='top'?'上沿':'底边')+
         '。两侧分别有 '+m.surface.edge_counts.slice(0,2).join('、')+' 条采样线看到了更远的背景，每侧共 19 条。另一条横边尚未确认。');
     }
     const why=m.surface.source==='standing'?'离地候选经双眼边缘和连续帧确认':
       m.surface.source==='patch'?'局部平面经过两眼纹理和连续帧确认':'两眼均落在当前可见面内';
     lines.push('紫色菱形由主机在本帧选取，'+why+'。数据包序号 '+mark.packet+'，包内像素偏移 '+mark.slot+
       '，原始 Q6 为 '+mark.q6+'，支持点 '+mark.support+'。本帧筛点 '+m.surface.elapsed_ms.toFixed(2)+' ms。右目为投影。');
   }
   if(!a.hw)lines.push(m.loc_ok&&!m.loc_error?'本帧片上定位记录有效，未返回候选。':'片上定位无效。');
   else if(!a.obj)lines.push('本帧的轮廓证据不足，未拟合出完整表面。');
   else if(a.both){
     lines.push(Math.min(...a.both)>=0?'橙点在两眼的面内。':'至少一眼的橙点落在面外，请检查定位。');
     if(obs?.median!=null)lines.push('13 × 13 邻域与拟合面的视差残差中位数 '+obs.median.toFixed(3)+' px。');
     else lines.push('邻域可用点不足，暂不计算残差。');
   }
   if(s.xyz){
     lines.push('FPGA 传来 '+s.xyz.count.toLocaleString('en-US')+' 个有效三维点。逐点核对像素和视差，最大全轴量化差 '+
       s.xyz.worst.toFixed(3)+' mm，仅反映数字换算。');
   }
   if(a.hw)lines.push('橙圈来自连通区域汇总，中心像素可能无效。');
   lines.push(box?'青色虚线为推断边。两种中心含义不同。':'只有可见面时不估计箱心。');
   lines.push('本页核对同帧几何关系，不能代替尺量。');
   n.append(top,sides,table,details,el('p',lines.join('')));
   return n;
 }
 const groundReasons={
   no_checked_plane:'两眼的地面纹理或分布不足，未通过空场对齐。',
   invalid_precision:'本帧的支撑面精度不足。',reference_time_changed:'两次记录时间不连续，请重新记录空场。',
   reference_overlap:'两次拍摄有重叠或重复，请放回物体再测。',
   reference_profile_changed:'输入或标定已变化，请重新记录空场。',
   unavailable_floor:'没有当前支撑面的可靠观测。',no_support_polygon:'地面的实测覆盖不足。',
   illumination_shift:'光照变化过大。',too_many_changes:'可比的背景区域不足。',
   no_floor_contrast:'地面纹理过弱，无法校准亮度。',too_little_floor:'可比地面太少。',
   competing_changes:'发现几块相互分开的变化区域，无法唯一定位。',
   no_supported_ray:'末帧测点未通过邻域平面与前后四帧交叉核对。',
   too_few_stable_rays:'没有足够的双目变化和稳定视差同时成立。',
   disjoint_surfaces:'候选区存在多层深度。',too_few_joint_rays:'缺少连续的双眼变化证据。',
   no_spatial_group:'有效观测过于分散。',unresolved_patch:'观测区域太窄。'
 };
 function groundCheck({m,raw}){
   const a=m.ground;
   if(m.live!==false||!['development','inspection'].includes(m.origin)||m.accuracy_verified!==false||
      !a||typeof a.registered!=='boolean'||typeof a.accepted!=='boolean'||
      raw.length!==640*480*7||!!a.point!==a.accepted)throw Error('source');
   const crc=m.origin==='inspection'?m.frame.crc:m.sensor_crc;
   if(crc!==a.terminal_crc||checksum(raw)!==crc)throw Error('observation');
   if(m.origin==='inspection'&&(m.mode!=='measure'||m.frames?.length!==8||
      m.frames[7].id!==m.frame.id||m.frames[7].crc!==crc))throw Error('sequence');
   if(a.registered&&(a.depth_remapped!==false||a.holdout_px.length!==2||
     !a.holdout_px.every(x=>Number.isFinite(x)&&x>=0&&x<.85)||a.inliers.length!==2||
     !a.inliers.every(x=>Number.isSafeInteger(x)&&x>=12)))throw Error('registration');
   if(!a.accepted)return a;
   const p=a.point;
   if(!a.registered||p.frame_index!==7||p.measured_center!==false||p.kind!=='observed_patch'||
       p.accuracy_verified!==false||p.uv.length!==2||p.right.length!==2||
       p.xyz_mm.length!==3||!p.xyz_mm.every(Number.isFinite)||p.xyz_mm[2]<=0||
       !p.right.every(Number.isFinite)||!p.uv.every(Number.isInteger)||
       !p.half_counts.every(n=>Number.isInteger(n)&&n>=2&&n<=4)||p.half_counts.length!==2||
       p.half_counts[0]+p.half_counts[1]<6||!(p.above_floor_mm>0))throw Error('burst');
   const [x,y]=p.uv;
   if(x<0||x>=640||y<0||y>=480||p.right[0]<0||p.right[0]>=640)throw Error('bounds');
   const o=(640*y+x)*7,q=raw[o+4]|raw[o+5]<<8;
   if(q<=0||q>=6144||p.q6!==q||(raw[o+6]&210)!==194)throw Error('code');
   const cam=m.cam,d=q/64;
   const z=cam.fx*cam.baseline_mm/(d-cam.d_cx);
   const xyz=[z*(x-cam.cx)/cam.fx,z*(y-cam.cy)/cam.fy,z];
   if(!xyz.every((v,i)=>Math.abs(p.xyz_mm[i]-v)<1e-5)||
      Math.abs(p.right[0]-(x-d))>1e-7||p.right[1]!==y)throw Error('projection');
   return a;
 }
 function groundPanel(s){
   const a=groundCheck(s),p=a.point;
   const n=el('section','','locationProof groundPanel');
   const top=el('div','','proofHead');
   top.append(el('span','静置 8 帧 · 第 8 帧校正图'),
              el('b','CRC32 一致  '+a.terminal_crc.toString(16).toUpperCase().padStart(8,'0'),'checksum'));
   const sides=el('div','','proofImages'),obj=s.box||s.plane;
   const center=obj?[0,1].map(i=>proj(s.m.cam,obj.xyz,i)):null;
   const model={obj,center,chip:p?[p.uv,p.right]:null};
   for(const i of [0,1]){
     const v=render(s,model,i);
     const label=['左目校正','右目校正'][i]+(!p?'':i?' · 右图投影':' · 实测点');
     v.querySelector('span').textContent=label;
     v.querySelector('canvas').setAttribute('aria-label',label);
     sides.append(v);
   }
   const cards=el('div','','proofReadings');
   function add(k,v){const d=el('div');d.append(el('span',k),el('b',v));cards.append(d)}
   add('空场对齐',a.registered?'已通过':'未通过');
   add('左右眼留出中位差',a.registered?vec(a.holdout_px,2)+' px':'—');
   add('前四帧与后四帧支持',p?p.half_counts.join(' + ')+' 帧':'—');
   add('实测点离支撑面',p?p.above_floor_mm.toFixed(1)+' mm':'—');
   n.append(top,sides,cards);
   if(!p)n.append(el('p',groundReasons[a.reason]||'没有满足条件的表面点。保留当前尺寸检查结果。'));
   else{
     const table=el('div','','proofData');
     for(const [row,cls] of [[['原生 Q6','左目 u / v','右目 u / v','左相机 X / Y / Z · mm'],'headers'],
       [[p.q6+' · '+(p.q6/64).toFixed(3)+' px',vec(p.uv,0),vec(p.right),vec(p.xyz_mm)],'seed']]){
       const tr=el('div','','proofRow '+cls);row.forEach(v=>tr.append(el('span',v)));table.append(tr);
     }
     n.append(table,el('p','橙圈标出有实测视差的表面点。右眼位置由原码投影，核对该处相对空场的亮度变化。'+
       (obj?'青色线框和中心来自本次选中的几何模型。':'还没有可确认的完整尺寸。')+
       '测点只用于定位，不参与三边、体积或预警的计算。'));
   }
   return n;
 }
 return Object.freeze({inspect,panel,checksum,groundCheck,groundPanel});
})();
