"use strict";
(()=>{
 const $=id=>document.getElementById(id);
 const canvas=document.querySelector('canvas'),ctx=canvas.getContext('2d',{alpha:false});
 const W=1280,H=720,N=W*H,MIN_AGE=16;
 const pane=ctx.createImageData(W,H),pixels=new Uint32Array(pane.data.buffer);
 const linear=Uint32Array.from({length:256},(_,i)=>0xff000000+i*65793);
 const stamp=()=>performance.now();
 const ws=new WebSocket('ws://'+location.host+location.pathname+'screen');
 ws.binaryType='arraybuffer';
 const send=obj=>{if(ws.readyState===1)ws.send(JSON.stringify(obj));};
 let valid=false,boot,palette,gray=false;
 let syncs=0,start=0,rtt=Infinity,zero=0;
 let previous=null,serial=0,cut=0;
 let overdue=true,deadline=-Infinity,timer=0,requested=false;
 let backlog=[],history=[],run=0;
 const text=(id,v)=>{const e=$(id);if(e.textContent!==v)e.textContent=v;};
 const labels=['未确认当前箱体','当前姿态通过复查','', '三次历史观测相符 · 当前姿态通过复查'];
 function withdraw(reason,stale) {
   // Do not silently re-assert a cancelled claim from an older queued frame.
   cut=serial;text('state',reason);
   if(stale){
     overdue=true;
     deadline=-Infinity;
     canvas.classList.add('old');
     text('rate','—');
     text('budget','仅保留上次画面');
     history.length=0;
     clearTimeout(timer);
   }
 }
 function expire() {
   if(overdue)return;
   const left=deadline-stamp();
   if(left<=0){withdraw('没有新帧，保留末帧',true);return;}
   timer=setTimeout(expire,Math.ceil(left));
 }
 function sync(){start=stamp();send(['sync']);}
 function setup(data,now) {
   const v=JSON.parse(data);
   if(!boot){
     if(!v||typeof v.synthetic!=='boolean'||v.age_ms!==120)throw Error('来源不明');
     boot=v;
     text('source',v.synthetic?'合成双目 · RTL 回放 · 本机 UDP':'本机直连 · 等待完整帧');
     return;
   }
   if(valid||!palette||!Array.isArray(v)||v.length!==1||!Number.isFinite(v[0]))
     throw Error('时钟异常');
   // Same seven-probe one-sided freshness bound as the reference sink.
   // The offset is never applied to raw acknowledgement timestamps.
   if(now-start<rtt){rtt=now-start;zero=v[0]*1000-start;}
   if(++syncs<7){sync();return;}
   valid=true;pixels.fill(0xff15120c);ctx.putImageData(pane,0,0);
   requestAnimationFrame(()=>{if(valid){send(['ready']);document.body.dataset.ready='1';}});
 }
 function schedule(){
   if(!requested&&backlog.length&&valid){
     requested=true;
     requestAnimationFrame(draw);
   }
 }
 function reason(f){
   if(f.flags&16)return '未标定 · 只显示图像';
   return labels[f.flags&3];
 }
 function binary(data,arrival) {
   if(!palette){
     if(!boot||data.byteLength!==256*4)throw Error('色表错误');
     palette=new Uint32Array(512);
     palette.fill(0xff000000);palette.set(new Uint32Array(data),256);
     sync();return;
   }
   if(!valid||data.byteLength<52)throw Error('数据不足');
   const a=new DataView(data),u=p=>a.getUint32(p,true);
   const id=u(12),chip=a.getBigUint64(16,true),done=a.getFloat64(32,true)*1000,flags=u(40);
   const n=flags&8?1:9;
   if(a.getUint32(0)!==0x4f503230||u(4)!==W||u(8)!==H||a.getBigUint64(24,true)!==0n||
      !Number.isFinite(done)||!!(flags&4)!==boot.synthetic||flags>31||
      (flags&3)===2||((flags&16)&&(flags&3))||u(44)!==n||u(48)!==N||
      data.byteLength!==52+N+(n===9?N/8:0))throw Error('数据格式或来源改变');
   const d=previous?((id-previous.id)>>>0):1;
   const dt=previous?BigInt.asUintN(64,chip-previous.chip):1n;
   if(!d||d>0x7fffffff||!dt||dt>0x7fffffffffffffffn||(previous&&done<previous.done))
      throw Error('重复或过期曝光');
   if(backlog.length>=2)throw Error('待画帧过多');
   const transition=!previous||d!==1||previous.flags!==flags;
   const f={id,chip,done,flags,arrival,transition,words:new Uint8Array(data,52),serial:serial+1};
   // A negative observation revokes stale claims on message delivery, not
   // at presentation. A *positive* claim waits for its own canvas update.
   if(d!==1){withdraw('帧号中断，等待复查',false);}
   else if(previous&&((previous.flags&3)&~(flags&3))){
     withdraw(flags&1?'等待当前帧复查':reason(f),false);
   }
   previous={id,chip,done,flags};
   serial=f.serial;
   if(document.hidden){
     withdraw('页面不可见，已停用模型',true);
     send([id,'hidden',arrival,stamp(),stamp()]);
     return;
   }
   backlog.push(f);
   schedule();
 }
 function draw(){
   requested=false;
   if(!valid||!backlog.length)return;
   const f=backlog[0],{id,flags,arrival,done,words}=f,now=stamp();
   const age=now+zero-done;
   // One deadline, evaluated against actual host receive completion. No
   // estimated camera FPS, sleep(24ms), credit-driven repeat, or ACK rewrite.
   if(backlog.length===1&&!document.hidden&&!overdue&&!f.transition&&age>=0&&age<MIN_AGE){
     schedule();return;
   }
   backlog.shift();
   schedule();
   if(document.hidden||age>boot.age_ms||age< -1){
     withdraw('当前观测过期，已停用模型',true);
     send([id,document.hidden?'hidden':'late',arrival,now,stamp()]);
     return;
   }
   if(flags&8){
     for(let i=0;i<N;i++)pixels[i]=linear[words[i]];
   }else{
     for(let i=0;i<N;i++){
       const offset=((words[N+(i>>3)]>>>(i&7))&1)<<8;
       pixels[i]=palette[offset|words[i]];
     }
   }
   ctx.putImageData(pane,0,0);
   const t=stamp();
   if(t+zero-done>boot.age_ms){
     withdraw('此帧绘制超时',true);
     send([id,'late',arrival,now,t]);
     return;
   }

   if(overdue){overdue=false;canvas.classList.remove('old');run=t;}
   const last=done-zero;
   deadline=last+boot.age_ms;
   clearTimeout(timer);
   timer=setTimeout(expire,Math.max(0,Math.ceil(deadline-t)));
   history.push(t);
   while(history.length&&history[0]<=t-1000)history.shift();
   text('seq','#'+id);
   if(!boot.synthetic)text('source',flags&16?'本机直连 · 未标定':'本机直连 · 标定已加载');
   if(f.serial>cut)text('state',reason(f));
   text('info',flags&8?'左目亮度 · 16 级预览':'视差 0–96 px · 黑色为未采信');
   text('rate',t-run<1000?'—':String(history.length));
   text('budget','收齐至绘制 ≤ '+Math.ceil(t-last+1)+' ms');
   send([id,'draw',arrival,now,t]);
 }
 ws.onmessage=e=>{
   const now=stamp();
   try{
     if(typeof e.data==='string')setup(e.data,now);else binary(e.data,now);
   }catch(err){
     valid=false;withdraw(err.message,true);ws.close();console.error(err);
   }
 };
 document.addEventListener('visibilitychange',()=>{
   if(document.hidden){
     withdraw('页面不可见，已停用模型',true);
     for(const f of backlog)send([f.id,'hidden',f.arrival,stamp(),stamp()]);
     backlog.length=0;
   }
 });
 addEventListener('pagehide',()=>{
   valid=false;withdraw('页面已退出',true);
   if(ws.readyState===1)ws.close(1000);
 });
 ws.onclose=()=>{valid=false;withdraw('接收已停止，保留末帧',true);};
 $('mode').onclick=()=>{
   if(!valid)return;
   gray=!gray;send([gray?'gray':'color']);
   text('mode',gray?'看视差':'看灰度预览');
 };
})();
