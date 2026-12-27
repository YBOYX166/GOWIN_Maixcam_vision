"use strict";
(() => {
  const $ = id => document.getElementById(id);
  const { rtl, sessions } = JSON.parse($('records').textContent);
  $('records').remove();
  const W = 1280, H = 720, flat = $('flat'), scene = $('scene');
  const ink = '#64ffcf', honey = '#ffd78b';
  const ctx = flat.getContext('2d'), iso = scene.getContext('2d');
  let which = 0, angle = 1, mode = 1, eye = 0, layer = 0, outline = true;
  let token = 0, state, turn, tilt, scale, drag = null, pointer, animation = 0;
  const plus = (a,b) => a.map((n,i)=>n+b[i]);
  const minus = (a,b) => a.map((n,i)=>n-b[i]);
  const mul = (a,f) => a.map(n=>n*f);
  const norm = a => Math.hypot(...a);
  const avg = a => mul(a.reduce(plus),1/a.length);
  const fmt = (v,p=2) => v.toFixed(p);
  function select(id, names, key, update) {
    const box = $(id);
    box.replaceChildren(...names.map((name,index) => {
      const b = document.createElement('button');
      b.textContent = name;
      b.setAttribute('aria-pressed', String(key === index));
      b.onclick = () => { if(index !== key) update(index); };
      return b;
    }));
  }
  function xyz(x,y) {
    const v = state.words[y*W+x];
    if (!(v&0x8000)) return;
    const c = state.cam, z = c.fx*c.baseline_mm/((v&8191)/64-c.d_cx);
    return [(x-c.cx)*z/c.fx,(y-c.cy)*z/c.fy,z];
  }
  function coordinates(ev) {
    const r = flat.getBoundingClientRect();
    return [Math.min(W-1,Math.max(0,Math.floor((ev.clientX-r.left)*W/r.width))),
      Math.min(H-1,Math.max(0,Math.floor((ev.clientY-r.top)*H/r.height)))];
  }
  const stars = [0,1,2,3,4,5,6,7].flatMap(i =>
    [1,2,4].filter(k=>!(i&k)).map(k=>[i,i+k]));
  function path(c,a,b,solid,px=1.5) {
    c.beginPath(); c.moveTo(...a); c.lineTo(...b);
    c.strokeStyle = solid ? ink : honey;
    c.lineWidth = px; c.setLineDash(solid ? [] : [px*3,px*2.3]); c.stroke();
    c.setLineDash([]);
  }
  function edges(c,view,p,w) {
    const known = (a,b) => view.edges.some(([x,y])=> a===x && b===y || a===y && b===x);
    for (const solid of [false,true]) for (const [a,b] of stars)
      if(known(a,b)===solid) path(c,p[a],p[b],solid,w);
  }
  function heat() {
    if(state.heat) return state.heat;
    const buf=ctx.createImageData(W,H), bytes=buf.data;
    const colors = [[17,33,47],[56,87,168],[23,191,192],[255,224,119],[255,113,71]];
    const lut = Array.from({length:6144},(_,i)=>{
      const t = Math.min(3.9999, 4*Math.sqrt(i/6144)), k = Math.floor(t);
      return colors[k].map((a,j)=>a+(t-k)*(colors[k+1][j]-a));
    });
    for (let i=0; i<state.words.length; i++) {
      const bits=state.words[i];
      if(bits&32768) {
        const col=lut[bits&8191];
        bytes[4*i]=col[0]; bytes[4*i+1]=col[1]; bytes[4*i+2]=col[2];
      } else {
        bytes[4*i]=6; bytes[4*i+1]=12; bytes[4*i+2]=17;
      }
      bytes[4*i+3]=255;
    }
    return state.heat=buf;
  }
  function display() {
    if(!state) return;
    const facet = state.view.model[mode];
    if(eye===2) ctx.putImageData(heat(),0,0);
    else ctx.drawImage(state.photos[eye],0,0,W,H);
    if(outline) {
      ctx.save(); ctx.shadowColor='#06252e'; ctx.shadowBlur=3;
      edges(ctx,facet,facet.uv[eye===1?1:0],Math.max(2,2.1*W/flat.clientWidth)); ctx.restore();
    }
    $('note').textContent = '姿态 0'+(angle+1)+'  /  '+['左目','右目','视差 0–96 px · 黑色为无效'][eye];
    if(eye===1 || !pointer) {
      $('inspect').textContent=eye===1?'深度以左目为准':'点击像素查深度';
    } else {
      const [x,y]=pointer, v=xyz(x,y);
      ctx.beginPath(); ctx.arc(x,y,6,0,2*Math.PI);
      ctx.strokeStyle='#fff';ctx.lineWidth=3;ctx.stroke();
      $('inspect').textContent = '('+x+', '+y+')  '+(v?
        fmt((state.words[y*W+x]&8191)/64,3)+' px  ·  Z '+fmt(v[2],1)+' mm' : '无可信深度');
    }
    flat.style.cursor = eye===1?'default':'crosshair';
  }
  // Keep real 3D samples in camera coordinates, never flatten surfaces.
  function getCloud(box) {
    const origin=avg(box.xyz), r=norm(box.dims)*.55;
    const u=box.uv[0].map(p=>p[0]), v=box.uv[0].map(p=>p[1]);
    const l=Math.floor(Math.min(...u)), t=Math.floor(Math.min(...v));
    const w=Math.ceil(Math.max(...u))-l, h=Math.ceil(Math.max(...v))-t;
    const step=Math.max(1,Math.ceil(Math.sqrt(w*h/16000)));
    const points=[];
    for(let y=t;y<=t+h;y+=step) for(let x=l;x<=l+w;x+=step) {
      const p=xyz(x,y);
      if(!p || Math.hypot(...minus(p,origin))>r) continue;
      points.push(mul(minus(p,origin),1/r));
    }
    return points;
  }
  function paint() {
    animation=0;
    if(!state) return;
    const rect=scene.getBoundingClientRect();
    const w=rect.width, h=rect.height, dpi=Math.min(window.devicePixelRatio||1,2);
    if(!(w>0 && h>0)) return;
    if(scene.width!==Math.round(w*dpi)) scene.width=Math.round(w*dpi);
    if(scene.height!==Math.round(h*dpi)) scene.height=Math.round(h*dpi);
    iso.setTransform(dpi,0,0,dpi,0,0); iso.clearRect(0,0,w,h);
    const box=state.view.model[mode], origin=avg(box.xyz), r=norm(box.dims)*.55;
    const cs=Math.cos(turn), sn=Math.sin(turn), ct=Math.cos(tilt), st=Math.sin(tilt);
    const k=Math.min(w*.405,h*.442)*scale;
    function project([x,y,z]) {
      return [w/2+k*(x*cs+z*sn),h/2+k*(ct*y-st*(z*cs-x*sn))];
    }
    iso.fillStyle='#243441';
    for(let x=w/2%24; x<w; x+=24)for(let y=h/2%24; y<h; y+=24) iso.fillRect(x,y,1.4,1.4);
    const cloud=state.clouds[mode] ||= getCloud(box);
    if(layer!==1) {
      iso.fillStyle=layer===0?'#77cfff9e':'#84e3f6da';
      const d=cloud.length<1100?2.35:cloud.length<5300?1.7:1.15;
      for (const v of cloud) {
        const p=project(v);
        iso.fillRect(p[0]-d/2,p[1]-d/2,d,d);
      }
    }
    if(layer!==2) {
      const uv=box.xyz.map(p=>project(mul(minus(p,origin),1/r)));
      edges(iso,box,uv,1.65);
      const labels=[];
      box.order.forEach((axis,n)=>{
        const cand=stars.filter(([a,b])=> (b-a)===(1<<axis)).map(([a,b])=>{
          const mid=avg([uv[a],uv[b]]), v=minus(mid,[w/2,h/2]);
          const p=plus(mid,mul(v,17/Math.max(norm(v),1)));
          const x=Math.min(w-40,Math.max(40,p[0])),y=Math.min(h-31,Math.max(19,p[1]));
          const overlap=labels.some(q=>Math.abs(x-q[0])<75 && Math.abs(y-q[1])<27);
          const mask=(x>w-100 && y<55) || (y>h-45 && x>w-150);
          return {x,y,score:norm(v)-4*norm(minus(p,[x,y]))-10000*(overlap||mask)};
        });
        const {x,y,score}=cand.sort((a,b)=>b.score-a.score)[0];
        if(score < -9000) return;
        labels.push([x,y]);iso.fillStyle='#0e282c';
        iso.fillRect(x-36,y-11,72,22);
        iso.fillStyle='#c7ffec';iso.font='13px "Segoe UI", sans-serif';
        iso.textAlign='center';iso.fillText('LWH'[n]+' '+fmt(box.dims[n],1),x,y+4);
      });
    }
    $('cloud').textContent=layer!==1?'邻域采样 '+cloud.length.toLocaleString()+' 点':'按实测比例绘制';
  }
  function request() { if(!animation) animation=requestAnimationFrame(paint); }
  function reset() { turn=.07; tilt=.18; scale=1; request(); }
  function update() {
    if(!state) return;
    select('sessions',sessions.map(s=>{
      const a=avg(s.views[1].model[0].xyz);
      return '约 '+(norm(minus(a,[s.cam.baseline_mm/2,0,0]))/1000).toFixed(1)+' m';
    }),which,i=>open(i,1));
    select('mode',['单次测量','三次合并'],mode,i=>{mode=i;update()});
    select('eyes',['左校正','右校正','视差'],eye,i=>{eye=i;pointer=null;update()});
    select('layers',['叠加','线框','点云'],layer,i=>{layer=i;update()});
    select('comparison',state.all.map((p,i)=>'姿态 0'+(i+1)),angle,i=>open(which,i));
    Array.from($('comparison').children).forEach((b,i)=>{
      const t=document.createElement('b');
      t.textContent = state.all[i].model[0].dims.map(v=>fmt(v,2)).join(' × ');
      b.appendChild(t);
      b.title='切换到该角度的独立观测';
    });
    const box=state.view.model[mode], dims=box.dims;
    const distance=norm(minus(avg(state.view.model[0].xyz),[state.cam.baseline_mm/2,0,0]));
    const values=[...dims,dims[0]*dims[1]*dims[2]*1.e-6,distance];
    $('metrics').replaceChildren(...['长 L','宽 W','高 H','体积','当前姿态中心距'].map((name,i)=>{
      const d=document.createElement('div'), t=document.createElement('small');
      t.textContent=name; d.append(t,document.createElement('br'));
      const s=document.createElement('strong');s.textContent=fmt(values[i],i===3?3:i===4?1:2);
      const u=document.createElement('span');u.textContent=i===3?'L':'mm';
      d.append(s,u);return d;
    }));
    $('shift').textContent=mode===1?'合并最大位移 '+fmt(state.view.move)+' px':'单次原始角点';
    $('source').textContent = '1280 × 720   ·   D96 / Q6   ·   B '+fmt(state.cam.baseline_mm,1)+' mm';
    display();request();
    document.body.dataset.review=[which,angle,mode,eye,layer].join('-');
  }
  async function decode(encoded) {
    const str=atob(encoded), a=new Uint8Array(str.length);
    for(let i=0;i<a.length;i++) a[i]=str.charCodeAt(i);
    const stream=new Blob([a]).stream().pipeThrough(new DecompressionStream('deflate'));
    const bytes=await new Response(stream).arrayBuffer();
    if(bytes.byteLength!==2*W*H) throw new Error('Q6 size');
    return new Uint16Array(bytes);
  }
  async function open(i,j) {
    const id=++token, src=sessions[i], v=src.views[j];
    $('alert').textContent=''; $('note').textContent='正在读取观测';
    try {
      const photos=v.stereo.map(s=>{const t=new Image();t.src='data:image/png;base64,'+s;return t});
      const [words]=await Promise.all([decode(v.codes),...photos.map(p=>p.decode())]);
      if(id!==token) return;
      if(photos.some(p=>p.width!==W || p.height!==H)) throw new Error('image size');
      state={words,photos,all:src.views,cam:src.cam,view:v,clouds:[]};
      pointer=null; drag=null; which=i;angle=j;
      update();
    } catch(e) {
      if(id!==token) return;
      state=null;
      for(const c of [ctx,iso])c.clearRect(0,0,c.canvas.width,c.canvas.height);
      $('alert').textContent='无法读取这一组。请使用支持解压流的新版浏览器并核对记录。';
      $('note').textContent='读取失败';
      $('metrics').replaceChildren();
      $('comparison').replaceChildren();
      document.body.dataset.review='error';console.error(e);
    }
  }
  flat.onclick=ev=>{if(eye!==1){pointer=coordinates(ev);display();}};
  $('overlay').onclick=()=>{
    outline=!outline;
    $('overlay').setAttribute('aria-pressed',String(outline));display();
  };
  $('reset').onclick=reset;
  scene.onpointerdown=e=>{
    scene.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,turn,tilt,e.pointerId];
  };
  scene.onpointermove=e=>{
    if(!drag || e.pointerId!==drag[4])return;
    turn=drag[2]+(e.clientX-drag[0])*.011;tilt=drag[3]-(e.clientY-drag[1])*.011;
    request();
  };
  scene.onlostpointercapture=()=>{drag=null;};
  scene.addEventListener('wheel',e=>{
    e.preventDefault();
    scale=Math.max(.55,Math.min(2.55,scale*Math.exp(-e.deltaY*.001)));request();
  },{passive:false});
  scene.onkeydown=e=>{
    const delta={ArrowUp:[0,.1],ArrowDown:[0,-.1],ArrowLeft:[-.1,0],ArrowRight:[.1,0]}[e.key];
    if(delta){e.preventDefault();turn+=delta[0];tilt+=delta[1];request();}
  };
  new ResizeObserver(()=>{display();request();}).observe($('solid'));
  $('origin').textContent=rtl?'合成双目 · RTL 离线仿真 · 非实拍':'已确认的三次历史观测 · 非实时';
  reset();open(0,1);
})();
