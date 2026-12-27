"use strict";
(() => {
  const $ = id=>document.getElementById(id);
  const {cam, sessions} = JSON.parse($('records').textContent);
  $('records').remove();
  const flat=$('photo'), scene=$('scene'), photo=flat.getContext('2d'), iso=scene.getContext('2d');
  let set=0,view=1,eye=0,layer=0,mode=1,overlay=true;
  let spin=0,tilt=.40,zoom=1,drag=null,epoch=0,drawId=0;
  const group=()=>sessions[set], pose=()=>group().views[view];
  const fmt=(v,n=1)=>v.toFixed(n), how=v=>v.toLocaleString('zh-CN');
  const edges=[];
  for(let i=0;i<8;i++) for(let n=0;n<3;n++) if(!(i&(1<<n)))edges.push([i,i+(1<<n),n]);
  const B64=a=>{
    const t=atob(a),u=new Uint8Array(t.length);
    for(let i=0;i<t.length;i++)u[i]=t.charCodeAt(i);
    return u.buffer;
  };
  function reset(){
    spin=group().views[1].angle*Math.PI/180;
    tilt=.43; zoom=1; schedule();
  }
  function buttons(container,labels,index,go){
    $(container).replaceChildren(...labels.map((text,i)=>{
      const b=document.createElement('button');
      b.setAttribute('aria-pressed',i===index);
      b.textContent=text;
      b.onclick=()=>{if(i!==index)go(i)};
      return b;
    }));
  }
  function screen(node,ctx){
    const {width:w,height:h}=node.getBoundingClientRect();
    const scale=Math.min(2,window.devicePixelRatio||1), nw=Math.round(w*scale),nh=Math.round(h*scale);
    if(nw!==node.width||nh!==node.height){node.width=nw;node.height=nh}
    ctx.setTransform(scale,0,0,scale,0,0);
    ctx.clearRect(0,0,w,h);return [w,h]
  }

  const src=t=>'data:image/png;base64,'+t;
  const mint='#53ffd1',gold='#ffcc78';
  function line(ctx,p,q,solid,ink=mint){
    ctx.save();
    ctx.setLineDash(solid?[]:[5,4]);
    ctx.strokeStyle=solid?ink:gold;
    ctx.lineWidth=solid?1.75:1.25;
    ctx.beginPath();ctx.moveTo(p[0],p[1]);ctx.lineTo(q[0],q[1]);ctx.stroke();
    ctx.restore();
  }
  function guide(){
    $('probe').textContent=eye===1?'右目校正 · 在左目读取深度':'指向画面读取原生视差';
  }
  async function detail(){
    const token=++epoch,s=pose(),source=eye;
    const [w,h]=screen(flat,photo);
    const k=Math.min(w/s.w,h/s.h);
    const x=(w-k*s.w)/2, y=(h-k*s.h)/2;
    if(!s.decoded)s.decoded=[];
    const img=s.decoded[source]||new Image();
    if(!s.decoded[source]){
      img.src=src(s.im[source]);
      await img.decode();s.decoded[source]=img;
    }
    if(token!==epoch)return;
    photo.imageSmoothingEnabled=source!==2;
    photo.imageSmoothingQuality='high';
    photo.drawImage(img,x,y,k*s.w,k*s.h);
    flat.loc=[x,y,k];
    if(overlay){
      const proj=s.uv[(source===1?2:0)+mode].map(([a,b])=>[x+k*(a+.5),y+k*(b+.5)]);
      const real=([a,b])=>s.edges.some(([i,j])=>(i===a&&j===b)||(i===b&&j===a));
      photo.shadowBlur=2;photo.shadowColor='#000b';
      for(const flag of [false,true]) for(const ab of edges)
        if(real(ab)===flag)line(photo,proj[ab[0]],proj[ab[1]],flag,mode?mint:'#a4d7ff');
      photo.shadowBlur=0;
    }

    $('framelabel').textContent='姿态 0'+(view+1)+'　'+s.w+' × '+s.h+' px';
    document.body.dataset.photo=[set,view,eye,mode].join('-');
  }
  flat.onpointerleave=guide;
  flat.onpointermove=e=>{
    if(!flat.loc||eye===1)return;
    const r=flat.getBoundingClientRect(),[x,y,k]=flat.loc,s=pose();
    const dx=Math.floor((e.clientX-r.left-x)/k),dy=Math.floor((e.clientY-r.top-y)/k);
    if(dx<0||dy<0||dx>=s.w||dy>=s.h){guide();return}
    const v=(s.codes||=new Uint16Array(B64(s.q)))[dy*s.w+dx];
    $('probe').textContent=(s.x+dx)+', '+(s.y+dy)+'　'+((v&32768)?
      fmt((v&8191)/64,3)+' px　Z '+fmt(cam.fx*cam.baseline_mm/((v&8191)/64-cam.d_cx),1)+' mm':'无可信视差');
  };
  function schedule(){if(!drawId)drawId=requestAnimationFrame(render)}
  function render(){
    drawId=0;
    const [w,h]=screen(scene,iso);
    const s=group(), box=s.dims, radius=Math.hypot(...box)/2,raw=layer===2;
    const pitch=s.metrics.cell_pitch;
    const c=Math.cos(spin),d=Math.sin(spin),a=Math.sin(tilt),b=Math.cos(tilt);
    const k=Math.min(w*.41,h*.425)/radius*zoom;
    const project=(x,y,z)=>[w*.5+k*(x*c-y*d),h*.5-k*(z*b+a*(x*d+y*c))];
    const camera=[-d*b,-c*b,a];
    iso.fillStyle='#203344';
    for(let i=w/2%23;i<w;i+=23)for(let j=h/2%23;j<h;j+=23)iso.fillRect(i,j,1.3,1.3);
    const projected=Array.from({length:8},(_,i)=>project(...box.map((v,n)=>(i&(1<<n))?v/2:-v/2)));

    const faces=s.metrics.faces;
    const front=i=>camera[i>>1]*(i&1?1:-1)>1e-5;
    const visible=([p,q,n])=>[0,1,2].some(t=>t!==n&&front(2*t+((p>>t)&1)));
    for(const e of edges)if(!visible(e))line(iso,projected[e[0]],projected[e[1]],false);
    if(raw){
      const data=s.samples||=new Float32Array(B64(s.raw));
      const inks=['#66c5ffb8','#40ebc3ae','#d2b1ffa6','#f9ad7761'];
      const size=Math.max(1,Math.min(2.1,k*pitch*.59));
      let selected=-1;
      for(let i=0;i<data.length;i+=6){
        const [x,y]=project(data[i],data[i+1],data[i+2]);
        if(x<0||y<0||x>=w||y>=h)continue;
        const slot=data[i+4]?data[i+5]:3;
        if(slot!==selected){iso.fillStyle=inks[slot];selected=slot}
        iso.fillRect(x-size/2,y-size/2,size,size);
      }
    }else if(layer!==3){
      if(!s.cache)s.cache=[];
      const list=s.cache[layer]||=textures(s,layer);
      for(const t of list){
        if(!front(t.face))continue;
        const j=t.base;
        const [x,y]=projected[j],[r,l]=projected[j+t.i],[m,n]=projected[j+t.j];
        iso.save();
        iso.transform((r-x)/t.image.width,(l-y)/t.image.width,(m-x)/t.image.height,(n-y)/t.image.height,x,y);
        iso.imageSmoothingEnabled=false;
        iso.drawImage(t.image,0,0);iso.restore();
      }
    }
    for(const e of edges)if(visible(e))line(iso,projected[e[0]],projected[e[1]],true);
    const blank=faces.every((v,i)=>!v||!front(i));
    $('legend').textContent=['投影纹理 · 空格未补','姿态覆盖','原生 Q6 · 三姿态','联合拟合'][layer];
    const label=(hex,txt)=>'<span style="color:'+hex+'">● '+txt+'</span>';
    $('help').innerHTML=blank&&layer<2?'这个方向没有观测支持，未填充背面。':[
      '仅在原生视差与箱面相差 ≤ 0.5 px 的位置投影。翻到背面可看缺口。',
      label('#70aaff','单姿态')+'　'+label('#51e3bd','双姿态')+'　'+label('#ffe5a8','三个姿态')+'　暗处缺测',
      label('#66c5ff','01')+'　'+label('#40ebc3','02')+'　'+label('#d2b1ff','03')+'　'+label('#f9ad77','偏离箱面')+'　含轮廓内离群点',
      '框线按三视角联合尺寸绘制。背面和底面由长方体约束推算。'
    ][layer];
    document.body.dataset.surface=[set,layer].join('-');
  }
  function textures(s,layer){
    const data=s.cells||=new Float32Array(B64(s.active));
    const output=[];
    for(const [face,count] of s.metrics.faces.entries()){
      if(!count)continue;
      const axis=face>>1;
      const [u,v]=[0,1,2].filter(i=>i!==axis);
      const image=document.createElement('canvas');
      const w=image.width=Math.ceil(s.dims[u]/s.metrics.cell_pitch);
      const h=image.height=Math.ceil(s.dims[v]/s.metrics.cell_pitch);
      const ctx=image.getContext('2d'),buff=ctx.createImageData(w,h);
      for(let i=0;i<data.length;i+=6){
        if(data[i+5]!==face)continue;
        const x=Math.floor(w*(data[i+u]/s.dims[u]+.5)), y=Math.floor(h*(data[i+v]/s.dims[v]+.5));
        const t=(x+w*y)*4, gray=data[i+3],mask=data[i+4];

        const rgb=layer===0?[gray,gray,gray]:mask===7?[255,229,168]:
          (mask&(mask-1))?[81,227,189]:[112,170,255];
        buff.data.set(rgb,t);buff.data[t+3]=255;
      }
      ctx.putImageData(buff,0,0);
      output.push({face,image,base:(face%2)<<axis,i:1<<u,j:1<<v});
    }
    return output;
  }
  const clamp=(t,min,max)=>Math.min(max,Math.max(min,t));
  scene.onpointerdown=e=>{
    if(e.button!==0)return;
    scene.focus({preventScroll:true});scene.setPointerCapture(e.pointerId);
    drag={x:e.clientX,y:e.clientY,spin,tilt,id:e.pointerId};scene.classList.add('grabbing');
  };
  scene.onpointermove=e=>{
    if(!drag||e.pointerId!==drag.id)return;
    spin=drag.spin+.012*(e.clientX-drag.x);
    tilt=clamp(drag.tilt+.009*(e.clientY-drag.y),-1.55,1.55);schedule();
  };
  scene.onlostpointercapture=()=>{drag=null;scene.classList.remove('grabbing')};
  scene.addEventListener('wheel',e=>{
    if(!e.deltaY)return;
    e.preventDefault();
    zoom=clamp(zoom*Math.exp(-.0015*e.deltaY),.25,3.5);schedule();
  },{passive:false});
  scene.onkeydown=e=>{
    if(e.key==='Home'||e.key==='0'){e.preventDefault();reset();return}
    const [x,y]=({ArrowLeft:[-1,0],ArrowRight:[1,0],ArrowDown:[0,1],ArrowUp:[0,-1]})[e.key]||[];
    if(x===undefined)return;
    e.preventDefault();spin+=x*.13;tilt=clamp(tilt+.11*y,-1.55,1.55);schedule();
  };
  const dataList=[['长 L','mm'],['宽 W','mm'],['高 H','mm'],['体积 V','L'],['中心距 R','mm']];

  function display(){
    const s=group(),p=pose(),met=s.metrics;
    $('focus').textContent='共用旋转中心 · 三个独立姿态 · 右图始终显示联合模型';
    $('poses').replaceChildren(...s.views.map((v,i)=>{
      const b=document.createElement('button'),img=document.createElement('img');
      b.setAttribute('aria-pressed',view===i);
      b.innerHTML='<span>姿态 0'+(i+1)+'<b>'+fmt(v.angle)+'°</b></span>';
      img.alt='';img.src=src(v.im[0]);b.prepend(img);
      b.onclick=()=>{view=i;display()};
      return b;
    }));
    buttons('sets',sessions.map((a,i)=>'样例 '+String.fromCharCode(65+i)+' · 约 '+fmt(a.range/1000,0)+' m'),set,i=>{
      set=i;reset();display();
    });
    buttons('eyes',['左目','右目','视差'],eye,i=>{eye=i;display()});
    buttons('mode',['当前单姿态','三姿态联合'],mode,i=>{mode=i;display()});
    buttons('layers',['融合纹理','覆盖次数','原生点云','线框'],layer,i=>{layer=i;display()});
    const dims=mode?s.dims:p.single;
    const numbers=[...dims,dims.reduce((x,y)=>x*y,1)/1e6,mode?s.range:p.range];
    $('numbers').innerHTML=numbers.map((v,i)=>'<div><div class="muted">'+dataList[i][0]+
      '</div><b>'+fmt(v,i===3?3:2)+'</b><small>'+dataList[i][1]+'</small></div>').join('');
    $('quality').innerHTML=[['原生可信点',how(s.views.reduce((a,b)=>a+b.count,0))],
        ['有观测的网格',how(met.cells)],['覆盖增量','+'+fmt(met.gain_pct)+'%']].map(([k,v])=>
        '<div><span class="sub">'+k+'</span><strong class="green">'+v+'</strong></div>').join('');

    $('compare').textContent='当前姿态在轮廓内有 '+how(p.count)+' 个可信点，其中 '+how(p.kept)+' 个用于投影。';
    $('qualityHint').textContent='覆盖增量按同一模型和网格对比覆盖最广的单姿态，不能等同精度增益。';
    $('tick').style.background=mode?mint:'#a4d7ff';
    $('overlay').setAttribute('aria-pressed',overlay);
    $('warning').textContent=overlay?(mode?'联合':'单姿态')+'可见边　虚线为推算边':'原图显示';
    guide();detail().catch(notice);schedule();
  }
  const notice=e=>{$('error').textContent='图层读取失败，请检查本地复核文件。';console.error(e)};
  $('reset').onclick=reset;
  $('overlay').onclick=()=>{overlay=!overlay;display()};
  const resize=new ResizeObserver(()=>{schedule();detail().catch(notice)});
  resize.observe(scene);resize.observe(flat);
  reset();display();
})();
