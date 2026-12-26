'use strict';
// Calibrated points in the left camera frame, x right, y down, z positive.
// Point rasterization has a z buffer and never adds a pixel with missing Q6.
const Space = (() => {
  const $ = id => document.getElementById(id);
  const canvas = $('space'), g = canvas.getContext('2d');
  const chipFilter = $('chipFilter'), chipAxes = $('chipAxes');
  const chipFocus = $('chipFocus');
  let closeup=null;
  const layer = document.createElement('canvas'), fg = layer.getContext('2d');
  let W=1,H=1,S=1,dots,depth,live=null,yaw=.54,pitch=.31,zoom=1,mode='focus',drag=null;
  const ink='#68f5e0', blue='#91c7ff', neutral='#d2e2f1', gold='#ffd38d';
  const clamp = (x,l,h) => Math.min(h,Math.max(l,x));
  const mag = a => Math.hypot(...a);
  const diff = (a,b) => a.map((v,i)=>v-b[i]);
  const mix = (a,b,t) => a.map((v,i)=>v*(1-t)+b[i]*t);
  const norm = a => a.map(v=>v/(mag(a)||1));
  const dot = (a,b) => a.reduce((s,x,i)=>s+x*b[i],0);
  const model = () => live && (live.box||live.pose||live.plane);
  const axes3 = ['X','Y','Z'];
  const palette = new Uint32Array(256*16);
  for(let k=0;k<256;k++) for(let h=0;h<16;h++){
    const t=k/255, lum=.55+.5*Math.sqrt(h/15);
    const r=clamp(64+Math.pow(1-t,3)*122+t*30,0,255);
    const b=clamp(210+35*t,0,255);
    const a=clamp(117+125*(1-t),0,255);
    palette[k*16+h]=(253<<24)|(Math.min(255,b*lum)<<16)|(Math.min(255,a*lum)<<8)|(Math.min(255,r*lum)|0);
  }
  function fit(facet=null){
    const target=facet||model(), broad=mode==='full'||mode==='xyz';
    // This pivot only centers the viewport. It is not a measured box center.
    const center=closeup?closeup.center:broad?[0,0,1120]:facet?
      [0,1,2].map(k=>facet.corners.reduce((s,p)=>s+p[k]/6,0)):target.xyz;
    const sy=Math.sin(yaw),cy=Math.cos(yaw),st=Math.sin(pitch),ct=Math.cos(pitch);
    let u=[cy,0,sy],v=[sy*st,ct,-cy*st],w=[-sy*ct,st,cy*ct],basis=null;
    if(mode==='shape'&&live.box&&document.body.classList.contains('exhibit')){
      // Object-aligned drawing. Transform the viewer axes, never the measurements.
      const p=target.corners;
      const down=norm(diff(p[1],p[0])),a=diff(p[2],p[0]),b=diff(p[4],p[0]);
      const across=norm(mag(a)>=mag(b)?a:b);
      if(down[1]<0)down.forEach((value,i)=>down[i]=-value);
      if(across[0]<0)across.forEach((value,i)=>across[i]=-value);
      const cross=(l,r)=>l.map((_,i)=>l[(i+1)%3]*r[(i+2)%3]-l[(i+2)%3]*r[(i+1)%3]);
      const forward=norm(cross(across,down));
      basis=[norm(cross(down,forward)),down,forward];
      const orient=coeff=>[0,1,2].map(j=>basis.reduce((acc,dir,i)=>acc+coeff[i]*dir[j],0));
      [u,v,w]=[u,v,w].map(orient);
    }
    const rel=a=>diff(a,center);
    const extent=closeup?2*closeup.radius:broad?1600:Math.max(...target.corners.map(a=>mag(rel(a))))*2;
    const measure=broad?[]:target.corners.map(rel);
    const ex=Math.max(extent*.31,...measure.map(p=>Math.abs(dot(p,u))));
    const ey=Math.max(extent*.22,...measure.map(p=>Math.abs(dot(p,v))));
    const scale=zoom*(closeup?Math.max(1,Math.min(W-56,H-76))/extent:broad?Math.min(W/2080,H/1420):Math.min((W-110)/(2*ex),(H-78)/(2*ey))*.91);
    const x0=W*.5, y0=H*.515;
    const project=a=>{
      const p=rel(a);
      return [x0+scale*dot(p,u), y0+scale*dot(p,v), dot(p,w)];
    };
    return {center,scale,extent,u,v,w,x0,y0,project,basis};
  }
  function line(a,b,color,width=1,dash=[]){
    g.beginPath();g.moveTo(a[0],a[1]);g.lineTo(b[0],b[1]);g.lineWidth=width;
    g.strokeStyle=color;g.setLineDash(dash);g.stroke();g.setLineDash([]);
  }
  function dotAt(p,r,col){
    g.beginPath();g.arc(p[0],p[1],r,0,Math.PI*2);g.fillStyle=col;g.fill();
  }
  function roundPanel(x,y,w,h,r){
    g.beginPath();g.roundRect(x,y,w,h,r);g.fill();
  }
  function glyph(x,y,label,col,sz=12){
    g.fillStyle=col;g.textAlign='center';g.textBaseline='middle';
    g.font='600 '+sz+'px "Cascadia Mono",Consolas,"Microsoft YaHei UI",sans-serif';
    g.fillText(label,x,y);
  }
  function grid(f){
    // This neutral lattice is a viewer aid, never included in the point count.
    const base=f.center.slice(), step=10**Math.floor(Math.log10(f.extent/3));
    const spacing=step*(f.extent/step > 24?5:f.extent/step > 10?2:1);
    if(!f.basis)base[1]+=f.extent*.36;
    const p=(x,z)=>f.project(f.basis?
      base.map((a,i)=>a+(x*f.basis[0][i]+z*f.basis[2][i])*spacing+live.box.dims[2]*.5*f.basis[1][i]):
      [base[0]+x*spacing,base[1],base[2]+z*spacing]);
    g.save();
    for(let i=-18;i<=18;i++){
      const fade=.22/(1+Math.abs(i)*.16);
      g.globalAlpha=fade;
      line(p(-18,i),p(18,i),'#598da4',.75);
      line(p(i,-18),p(i,18),'#598da4',.75);
    }
    g.restore();
    return spacing;
  }
  // Project the measured LEFT image onto only the simultaneously visible
  // faces. This is a separate layer, never a point in the native depth cloud.
  // A nearly edge-on patch can consist of only one or two rows. A pair
  // of disjoint bilinear footprints needs four source pixels across the face.
  // This is a display rule only. It never edits Q6 or the fitted solid.
  function narrowFace(p,a,b,c){
    const [x,y]=p[a],ex=p[b][0]-x,ey=p[b][1]-y,hx=p[c][0]-x,hy=p[c][1]-y;
    return Math.abs(ex*hy-ey*hx)<4*Math.max(Math.hypot(ex,ey),Math.hypot(hx,hy));
  }
  let thin=0;
  function photo(f){
    if(!live?.raw||live.pose||!model()||model().method==='two_poses')return 0;
    const m=model(),p=m.corners,d=live.raw,cam=live.m.cam;
    const pix=new Uint32Array(dots.data.buffer),fw=layer.width,fh=layer.height;
    pix.fill(0);
    const faces=live.box?[[0,2,4],[1,3,5],[0,1,2],[4,5,6],[0,1,4],[2,3,6]]:[[0,1,3]];
    let painted=0;
    for(const [a,b,c] of faces){
      const origin=p[a],e=diff(p[b],origin),h=diff(p[c],origin);
      const center=origin.map((v,k)=>v+.5*(e[k]+h[k]));
      let outward=live.box?norm(diff(center,m.xyz)):m.normal;
      if(!live.box&&dot(outward,center)>0)outward=outward.map(x=>-x);
      // Both source camera and interactive view must see the outside.
      if(dot(outward,center)>=-1.||dot(outward,f.w)>-.025)continue;
      if(live.box&&document.body.classList.contains('exhibit')&&narrowFace(m.left,a,b,c)){
        thin++;
        continue;
      }
      const tint=.83+.17*Math.max(0,-dot(outward,f.w));
      const [o,bx,cy]=[origin,p[b],p[c]].map(pt=>f.project(pt).map(v=>v*S));
      const U=diff(bx,o),V=diff(cy,o),det=U[0]*V[1]-U[1]*V[0];
      if(Math.abs(det)<10)continue;
      const sx=[o[0],bx[0],cy[0],bx[0]+cy[0]-o[0]],sy=[o[1],bx[1],cy[1],bx[1]+cy[1]-o[1]];
      const x0=Math.max(0,Math.floor(Math.min(...sx))),x1=Math.min(fw-1,Math.ceil(Math.max(...sx)));
      const y0=Math.max(0,Math.floor(Math.min(...sy))),y1=Math.min(fh-1,Math.ceil(Math.max(...sy)));
      let wrote=0;
      for(let y=y0;y<=y1;y++)for(let x=x0;x<=x1;x++){
        const dx=x+.5-o[0],dy=y+.5-o[1];
        const r=(dx*V[1]-dy*V[0])/det,t=(dy*U[0]-dx*U[1])/det;
        if(r<0||r>1||t<0||t>1)continue;
        const Z=origin[2]+r*e[2]+t*h[2];
        const u=cam.cx+cam.fx*(origin[0]+r*e[0]+t*h[0])/Z;
        const v=cam.cy+cam.fy*(origin[1]+r*e[1]+t*h[1])/Z;
        if(!(Z>0&&u>=0&&u<639&&v>=0&&v<479))continue;
        const i=u|0,j=v|0,tx=u-i,ty=v-j,k=7*(640*j+i)+2;
        const value=((d[k]*(1-tx)+d[k+7]*tx)*(1-ty)+(d[k+4480]*(1-tx)+d[k+4487]*tx)*ty)*tint;
        const lum=clamp(Math.round(value),0,255);
        pix[y*fw+x]=(255<<24)|(lum*65793);
        wrote++;
      }
      if(wrote)painted++;
    }
    fg.putImageData(dots,0,0);g.drawImage(layer,0,0,W,H);
    return painted;
  }
  function pointLayer(f){
    if(!live || !live.raw || mode==='shape')return 0;
    const cam=live.m.cam, {center:c,extent,scale,u,v,w,x0,y0}=f;
    const roi=model(), d=live.raw, all=mode==='full';
    let l=1,r=639,t=1,b=479;
    if(!all){
      const xy=roi.left, x=xy.map(a=>a[0]),y=xy.map(a=>a[1]);
      l=clamp(Math.floor(Math.min(...x)-4),0,639);r=clamp(Math.ceil(Math.max(...x)+5),0,640);
      t=clamp(Math.floor(Math.min(...y)-4),0,479);b=clamp(Math.ceil(Math.max(...y)+5),0,480);
    }
    const stride=all?2:1;
    const fw=layer.width, fh=layer.height;
    const pix=new Uint32Array(dots.data.buffer);
    pix.fill(0);depth.fill(Infinity);
    const s=scale*S,fb=cam.fx*cam.baseline_mm;
    const rad=Math.min(2,Math.max(0,Math.floor(scale*S*c[2]/cam.fx*.5*stride)));
    const U=!all?roi.corners[0]:null;
    let axes,half;
    if(!all){
      axes=(live.box||live.pose?[1,2,4]:[1,3]).map(i=>diff(roi.corners[i],U));
      half=axes.map(a=>mag(a)/2);
      axes=axes.map(norm);
      if(!live.box&&!live.pose){axes.push(roi.normal);half.push(0)}
    }
    let count=0;
    for(let j=t;j<b;j+=stride){
      const py=(j-cam.cy)/cam.fy;
      for(let i=l;i<r;i+=stride){
        const k=(640*j+i)*7;
        const q=d[k+4]|(d[k+5]<<8);
        if(q<=0||q>=6144||(d[k+6]&18)!==2)continue;
        if(mode==='axis'&&(d[k+6]&193)!==193)continue;
        const den=q/64-cam.d_cx;
        if(den<=0)continue;
        const z=fb/den,x=(i-cam.cx)*z/cam.fx-c[0],y=py*z-c[1],a=z-c[2];
        if(!all){
          const tol=Math.min(.09*extent,Math.max(3,z*z/fb*.32));
          let inside=true;
          for(let h=0;h<3;h++){
            const n=axes[h];
            if(Math.abs(x*n[0]+y*n[1]+a*n[2])>half[h]+(half[h]?Math.min(5,tol):tol)){
              inside=false;break;
            }
          }
          if(!inside)continue;
        }
        const px=(S*x0+s*(x*u[0]+a*u[2]))|0,py2=(S*y0+s*(x*v[0]+y*v[1]+a*v[2]))|0;
        if(px<rad||px>=fw-rad||py2<rad||py2>=fh-rad)continue;
        const dist=x*w[0]+y*w[1]+a*w[2];
        const idx=clamp((255*(.51+a/extent))|0,0,255);
        const col=palette[idx*16+(d[k+2]>>4)];
        for(let k1=-rad;k1<=rad;k1++){
          const start=(py2+k1)*fw+px;
          for(let k2=-rad;k2<=rad;k2++){
            if(depth[start+k2]>dist){depth[start+k2]=dist;pix[start+k2]=col}
          }
        }
        count++;
      }
    }
    fg.putImageData(dots,0,0);g.drawImage(layer,0,0,W,H);
    return count;
  }
  // These coordinates are transmitted by the FPGA. The rasterizer reads
  // Q6 only in other modes. Use the transmitted pixel slot to fetch luma.
  // Compile each circular footprint once per backing-store stride. Keep the
  // scalar scan order and the original Float32 depth comparison for every hit.
  let disks;
  function diskOffsets(width,r){
    const offsets=[];
    for(let y=-r;y<=r;y++)for(let x=-r;x<=r;x++){
      if(x*x+y*y<=r*r+.01)offsets.push(y*width+x);
    }
    return Int32Array.from(offsets);
  }
  function chipLayer(f){
    // render() already cleared the visible canvas. Empty verified exposures
    // still get their own projection identity and zero count, never a stale blit.
    const restrict=chipAxes.checked;
    if(live.xyz.count===0||(restrict&&live.xyz.supported===0))return 0;
    const {center:c,extent,scale,u,v,w,x0,y0}=f, buf=live.xyz.v, d=live.raw;
    const pix=new Uint32Array(dots.data.buffer),fw=layer.width,fh=layer.height;
    depth.fill(Infinity);pix.fill(0);
    const s=scale*S;
    const rad=clamp(Math.round(1.6*s*3.2),1,3), offsets=disks[rad];
    let count=0;
    for(let k=0;k<buf.byteLength;k+=8){
      const slot=buf.getUint8(k);
      if(slot===255||(restrict&&!(buf.getUint8(k+1)&1)))continue;
      const i=(k>>6)*192+slot;
      const x=buf.getInt16(k+2)*.25-c[0],y=buf.getInt16(k+4)*.25-c[1],z=buf.getUint16(k+6)*.25-c[2];
      if(closeup&&x*x+y*y+z*z>closeup.radius**2)continue;
      const a=Math.trunc(x0*S+s*(x*u[0]+z*u[2])),b=Math.trunc(y0*S+s*(x*v[0]+y*v[1]+z*v[2]));
      if(a<rad||a>=fw-rad||b<rad||b>=fh-rad)continue;
      const dist=x*w[0]+y*w[1]+z*w[2];
      const h=clamp(Math.round(255*(.51+z/extent)),0,255);
      const color=palette[h*16+(d[i*7+2]>>4)];
      const base=b*fw+a;
      for(let j=0;j<offsets.length;j++){
        const index=base+offsets[j];
        if(dist>=depth[index])continue;
        pix[index]=color;depth[index]=dist;
      }
      count++;
    }
    fg.putImageData(dots,0,0);g.drawImage(layer,0,0,W,H);
    return count;
  }
  function gridAxes(f,n){
    const o=[37,H-37];
    const colors=['#ff9b8d','#76e8bb','#88baff'];
    for(let i=0;i<3;i++){
      const p=[o[0]+24*f.u[i],o[1]+24*f.v[i]];
      line(o,p,colors[i],1.4);glyph(o[0]+32*f.u[i],o[1]+30*f.v[i],axes3[i],colors[i],10);
    }
    dotAt(o,2.5,neutral);
    if(W>410)glyph(121,H-18,'格距 '+n+' mm','#829cb0',11);
  }
  function shapes(f){
    const m=model();
    if(!m)return;
    const poly=m.corners.map(f.project), closed=!!live.box;
    if(live.pose){
      for(const k of [1,2,4])for(let i=0;i<8;i++)if(!(i&k))line(poly[i],poly[i|k],'#ffc65b',1.7);
      return;
    }
    const corners=poly.length, labels=[];
    if(closed){
      const faces=[ [0,2,6,4], [1,3,7,5], [0,1,3,2], [4,5,7,6], [0,1,5,4], [2,3,7,6] ];
      faces.sort((a,b)=>b.reduce((s,i)=>s+poly[i][2],0)-a.reduce((s,i)=>s+poly[i][2],0));
      for(let j=3;j<6;j++){
        g.beginPath();for(const i of faces[j])g.lineTo(poly[i][0],poly[i][1]);
        g.closePath();
        if(f.basis){
          const root=faces[j][0],axis=[1,2,4].find(bit=>!faces[j].includes(root^bit));
          const normal=norm(diff(m.corners[root],m.corners[root^axis]));
          const top=Math.abs(dot(normal,f.basis[1]))>.75;
          const shade=g.createLinearGradient(W*.32,H*.12,W*.60,H*.88);
          const colors=top?['#62daccba','#307e94cb']:Math.abs(dot(normal,f.basis[0]))>.75?
            ['#26659ecf','#163653f2']:['#1e9191cc','#124250ed'];
          shade.addColorStop(0,colors[0]);shade.addColorStop(1,colors[1]);g.fillStyle=shade;
        }else g.fillStyle=['#28899926','#3575bb26','#39ceb32b'][j-3];
        g.fill();
      }
    }
    const center=f.project(m.xyz);
    const edges=closed?[1,2,4]:[1,3];
    const lengths=edges.map(i=>mag(diff(m.corners[i],m.corners[0])));
    const codes=closed?['H',lengths[1]>=lengths[2]?'L':'W',lengths[1]>=lengths[2]?'W':'L']:['A','B'];
    for(const [index,step] of edges.entries()){
      const pairs=closed?Array.from({length:8},(_,i)=>[i,i^step]).filter(([i,j])=>i<j):
                (step===1?[[0,1],[3,2]]:[[0,3],[1,2]]);
      const col=closed?[gold,ink,blue][index]:[ink,blue][index];
      const rank=[];
      for(const [i,j] of pairs){
        const a=poly[i],b=poly[j],mid=mix(a,b,.5);
        const hidden=closed&&[1,2,4].filter(k=>k!==step)
          .every(k=>dot(diff(m.corners[i],m.corners[i^k]),f.w)>=0);
        line(a,b,hidden?'#95b4cd8c':col,hidden?1.05:1.85,hidden?[4,5]:[]);
        const len=Math.hypot(a[0]-b[0],a[1]-b[1]);
        if(len<13||mode==='full'||(hidden&&f.basis))continue;
        const vx=(b[1]-a[1])/len,vy=(a[0]-b[0])/len;
        const v=vx*(mid[0]-center[0])+vy*(mid[1]-center[1]);
        const sign=v>=0?1:-1;
        const off=[vx*sign,vy*sign];
        const room=f.basis&&W>540;
        const proposed=[mid[0]+off[0]*(room?56:26),mid[1]+off[1]*(room?34:22)];
        let score=Math.abs(v)-mid[2]*f.scale*.33;
        if(proposed[0]<54||proposed[0]>W-54||proposed[1]<18||proposed[1]>H-20)score-=120;
        if(proposed[0]<190&&proposed[1]<54)score-=200;
        if(proposed[1]>H-46&&(proposed[0]<180||proposed[0]>W-142))score-=200;
        if(labels.some(p=>Math.abs(p[0]-proposed[0])<99&&Math.abs(p[1]-proposed[1])<30))score-=330;
        rank.push({score,proposed,mid});
      }
      if(rank.length){
        const best=rank.sort((a,b)=>b.score-a.score)[0],pos=best.proposed;
        labels.push([clamp(pos[0],48,W-48),clamp(pos[1],17,H-17),col,
                     codes[index]+' '+lengths[index].toFixed(1),best.mid]);
      }
    }
    for(let i=0;i<corners;i++){
      dotAt(poly[i],3.65,'#08121e');dotAt(poly[i],2.3,neutral);
    }
    for(const [x,y,col,str,mid] of labels){
      line(mid,[x,y],col,1,[2,2]);
      g.fillStyle='#09141ef0';
      if(f.basis&&W>540){
        roundPanel(x-46,y-14,92,28,6);g.strokeStyle=col+'66';g.lineWidth=1;g.stroke();
        glyph(x,y+.5,str,col,15);
      }else{roundPanel(x-39,y-11,78,22,5);glyph(x,y+.5,str,col,W<500?11:13)}
    }
  }
  function chipMark(f){
    const p=live.xyz.surface?.xyz_mm;
    if(!p||(closeup&&mag(diff(p,f.center))>closeup.radius))return;
    const [x,y]=f.project(p);
    if(x<0||x>=W||y<0||y>=H)return;
    const path=[[x-9,y],[x,y-9],[x+9,y],[x,y+9]];
    for(let i=0;i<4;i++)line(path[i],path[(i+1)%4],'#06111c',5);
    for(let i=0;i<4;i++)line(path[i],path[(i+1)%4],'#e7acff',2.5);
    canvas.dataset.mark=String(live.xyz.frame);
  }
  // Two open quadrilaterals only. There are no links between the far edges.
  const facetEdges=[[0,2,ink],[2,3,ink],[3,1,ink],[0,4,blue],[4,5,blue],[5,1,blue],[0,1,gold]];
  let projection=null,facetInk=null;
  function drawFacet(f){
    const poly=live.facet.corners.map(f.project);
    for(const [i,color] of [[2,'#37dabc38'],[4,'#448df94d']]){
      g.beginPath();
      for(const k of [0,i,i+1,1])g.lineTo(poly[k][0],poly[k][1]);
      g.closePath();g.fillStyle=color;g.fill();
    }
    for(const [i,j,color] of facetEdges){
      line(poly[i],poly[j],color,i===0&&j===1?2.6:1.8,[6,4]);
    }
    for(const p of poly)dotAt(p,3,neutral);
    if(poly.every(([x,y])=>x>=0&&x<W&&y>=0&&y<H))facetInk=live.m.frame.id;
  }
  // A grid point, a chip marker and 2-D camera annotations are not proof
  // that a currently supported model was drawn over the native XYZ layer.
  let spatialInk=null,inView=true;
  if(typeof window.IntersectionObserver==='function'){
    inView=false;
    new window.IntersectionObserver(entries=>{
      for(const e of entries){
        inView=e.isIntersecting&&e.intersectionRatio>=.999;
        if(!inView)spatialInk=null;
      }
    },{threshold:[0,.999]}).observe(canvas);
  }
  function sourceFace(c,i,bit){
    const p=c[i],n=diff(p,c[i^bit]);
    // Both source eyes must see the outside of this face.
    const side=dot(p,n);
    return side<0&&side<n[0]*live.m.cam.baseline_mm;
  }
  // Disparity is affine over each planar face in a rectified left image.
  // Build the tests once per pose, not once per sample. The 0.30 px limit
  // mirrors the native residual limit in tracked_fit. No samples are added.
  function supportFaces(obj){
    const p=obj.left,c=obj.corners;
    const faces=live.facet?[[0,2,3,1],[0,4,5,1]]:
      [[0,2,6,4,1],[1,3,7,5,1],[0,1,3,2,4],[4,5,7,6,4],[0,1,5,4,2],[2,3,7,6,2]];
    const tests=[];
    for(const [a,b,h,d,k] of faces){
      if(k&&!sourceFace(c,a,k))continue;
      const [x,y]=p[a],u=p[b][0]-x,v=p[b][1]-y,r=p[d][0]-x,s=p[d][1]-y;
      const det=u*s-v*r;
      if(Math.abs(det)<1e-6)continue;
      const q=x-obj.right[a][0],t=p[b][0]-obj.right[b][0]-q,z=p[d][0]-obj.right[d][0]-q;
      const dx=(t*s-z*v)/det,dy=(u*z-r*t)/det;
      const corners=[p[a],p[b],p[h],p[d]],sign=Math.sign(det);
      const edges=corners.map(([i,j],l)=>{
        const [m,n]=corners[(l+1)%4];
        return [(j-n)*sign,(m-i)*sign,(n*i-m*j)*sign];
      });
      tests.push({dx,dy,q:q-dx*x-dy*y,edges});
    }
    return tests;
  }
  function supported(tests,x,y,q){
    for(let i=0;i<tests.length;i++){
      const t=tests[i];
      if(Math.abs(t.dx*x+t.dy*y+t.q-q)>=.30)continue;
      let j=0;
      for(;j<4;j++){
        const e=t.edges[j];
        if(e[0]*x+e[1]*y+e[2]<0)break;
      }
      if(j===4)return true;
    }
    return false;
  }
  function objectPoints(f,obj){
    const tests=supportFaces(obj);
    if(!tests.length)return 0;
    const x=obj.left.map(p=>p[0]),y=obj.left.map(p=>p[1]);
    const l=Math.min(...x),r=Math.max(...x),t=Math.min(...y),b=Math.max(...y);
    const {center:c,u,v,w,x0,y0}=f,scale=f.scale*S,buf=live.xyz.v,raw=live.raw;
    const fw=layer.width,fh=layer.height,rad=clamp(Math.round(1.6*scale*3.2),1,3);
    const hits=new Set();
    // Slot j selects exactly one of 24 left-image candidates. Restrict the
    // second pass to rows of the model. Use the native XYZ, never Q6-derived
    // coordinates. Count only unoccluded centers, once per backing pixel.
    const first=8*Math.floor(640*Math.ceil(t)/24);
    const end=Math.min(buf.byteLength,8*Math.ceil(640*(Math.floor(b)+1)/24));
    for(let k=first;k<end;k+=8){
      const slot=buf.getUint8(k);
      if(slot===255||!(buf.getUint8(k+1)&1))continue;
      const i=(k>>6)*192+slot,px=i%640,py=Math.floor(i/640);
      if(px<l||px>r||py<t||py>b||!supported(tests,px,py,(raw[7*i+4]+256*raw[7*i+5])/64))continue;
      const X=buf.getInt16(k+2)*.25-c[0],Y=buf.getInt16(k+4)*.25-c[1],Z=buf.getUint16(k+6)*.25-c[2];
      const a=Math.trunc(x0*S+scale*(X*u[0]+Z*u[2])),j=Math.trunc(y0*S+scale*(X*v[0]+Y*v[1]+Z*v[2]));
      if(a<rad||a>=fw-rad||j<rad||j>=fh-rad)continue;
      const index=j*fw+a;
      if(Math.fround(X*w[0]+Y*w[1]+Z*w[2])===depth[index])hits.add(index);
    }
    return hits.size;
  }
  function drawSpatial(f,points){
    const kind=live.spatialKind;
    if(!kind||!points||closeup||!chipAxes.checked||!live.spatialReady(live))return null;
    const obj=live.facet||live.pose||live.box,c=obj.corners,p=c.map(f.project);
    // Reject clipping or a collapsed edge. Keep the original viewport and
    // the entire cloud, including when there is no matching object point.
    for(let i=0;i<p.length;i++){
      const [x,y]=p[i];
      if(!(x>=3&&x<=W-3&&y>=3&&y<=H-3))return null;
      for(let j=0;j<i;j++)if((p[j][0]-x)**2+(p[j][1]-y)**2<1)return null;
    }
    if(live.facet){
      const [dx,dy]=diff(p[1],p[0]);
      for(const i of [2,4]){
        const [u,v]=diff(p[i],p[0]);
        if(Math.abs(dx*v-dy*u)<Math.hypot(dx,dy))return null;
      }
    }
    const onObject=objectPoints(f,obj);
    if(!onObject||onObject>points)return null;
    let strokes=0;
    if(live.facet){
      for(const [i,j,color] of facetEdges){
        line(p[i],p[j],color,i===0&&j===1?2.5:1.8,[6,4]);strokes++;
      }
    }else{
      const bits=[1,2,4];
      for(const bit of bits)for(let i=0;i<8;i++)if(!(i&bit)){
        const visible=bits.some(k=>bit!==k&&sourceFace(c,i,k)&&dot(diff(c[i],c[i^k]),f.w)<0);
        const color=live.pose?gold:bit===1?gold:bit===2?ink:blue;
        line(p[i],p[i^bit],visible?color:color+'b0',visible?1.9:1.25,visible?[]:[4,4]);strokes++;
      }
    }
    for(const q of p){dotAt(q,2.65,'#08121e');dotAt(q,1.6,neutral)}
    const {id,crc,epoch,cal,generation}=live.m.frame;
    return Object.freeze({kind,key:live.m.key,id,crc,epoch,cal,generation,rxGeneration:live.m.rx_generation,
      xyzCRC:live.xyz.crc,corners:p.length,strokes,points,onObject});
  }
  function render(){
    projection=null;facetInk=null;spatialInk=null;
    const hide=!(mode==='xyz'&&live?.xyz);
    if(chipFilter.hidden!==hide)chipFilter.hidden=hide;
    if(chipFocus){
      chipFocus.disabled=hide||(!closeup&&!live?.xyz?.surface);
      const state=String(!!closeup);
      if(chipFocus.getAttribute('aria-pressed')!==state){
        chipFocus.setAttribute('aria-pressed',state);
        chipFocus.textContent=closeup?'退出近景':'以点取景';
      }
    }
    delete canvas.dataset.mark;
    thin=0;
    g.setTransform(S,0,0,S,0,0);g.clearRect(0,0,W,H);
    if(live?.facet&&(mode==='focus'||mode==='shape')){
      const f=fit(live.facet),n=grid(f);
      drawFacet(f);gridAxes(f,n);
      // This overlay supplies neither native cloud samples nor textured faces.
      canvas.dataset.points='0';canvas.dataset.faces='0';
      $('cloudLabel').textContent='双面重建 · 虚线为候选边 · 背面未观测';
      return;
    }
    if(!live||(mode==='xyz'?!live.xyz:!model()&&mode!=='full')){
      $('cloudLabel').textContent=live?'未取得完整几何证据':'暂无三维观测';
      if(live)glyph(W/2,H/2,'可切至全场检查原生点云','#8aaabd',14);
      canvas.dataset.points='0';canvas.dataset.faces='0';
      return;
    }
    const f=fit(),n=grid(f);
    const count=mode==='xyz'?chipLayer(f):mode==='photo'?0:pointLayer(f);
    const painted=mode==='photo'?photo(f):0;
    canvas.dataset.faces=String(painted);
    if(mode!=='xyz')shapes(f);
    gridAxes(f,n);
    const overlay=mode==='xyz'?drawSpatial(f,count):null;
    if(mode==='xyz')chipMark(f);
    canvas.dataset.points=String(count);
    if(mode==='full'||mode==='xyz'){
      projection={id:live.m.frame.id,crc:live.m.frame.crc,mode};
    }
    $('cloudLabel').textContent=live.poorLight?'低光诊断 · 投影 '+count.toLocaleString('en-US')+' 点 · 距离未知':
      live.pose&&mode!=='xyz'?'同帧姿态 · 静止后测量':closeup?
      '片上 XYZ · 半径 '+Math.round(closeup.radius)+' mm · 投影 '+count.toLocaleString('en-US')+' 点':
      overlay?'片上 XYZ · '+({facets:'双面候选 · 不补背面',pose:'姿态跟随 · 尺寸待核',cuboid:'同帧箱体 · 虚线为推断'})[overlay.kind]+
      ' · 目标 '+overlay.onObject+' 点':mode==='xyz'?
      '片上 XYZ · '+(chipAxes.checked?live.xyz.supported.toLocaleString('en-US')+' / ':'')+
      live.xyz.count.toLocaleString('en-US')+' 点 · 0.25 mm 编码':mode==='photo'?
      (painted?'左目贴图 · '+painted+' 个可见面':'该视角无可贴图面')+
      (thin?' · '+thin+' 面采样不足':''):mode==='shape'?(live.box?(f.basis?'三维尺寸图 · mm · 虚线为推断':'正交包围盒 · 背面为推断'):'实测单面 · 不补厚度'):
      ((mode==='full'?'全场采样':mode==='axis'?'双轴点云':'同帧点云')+' · '+count.toLocaleString('en-US')+' 点');
    if(inView&&overlay&&live.spatialReady(live))spatialInk=overlay;
  }
  function resize(){
    const r=canvas.getBoundingClientRect();W=Math.max(1,r.width);H=Math.max(1,r.height);
    S=Math.min(window.devicePixelRatio||1,1.6,1150/W);
    canvas.width=layer.width=Math.max(1,Math.round(W*S));
    canvas.height=layer.height=Math.max(1,Math.round(H*S));
    dots=fg.createImageData(layer.width,layer.height);
    depth=new Float32Array(layer.width*layer.height);
    disks=[null,...[1,2,3].map(r=>diskOffsets(layer.width,r))];
    render();
  }
  function reset(){
    closeup=null;
    const broad=mode==='full'||mode==='xyz';
    yaw=broad?.18:.54;pitch=broad?.12:.31;zoom=1;render();
  }
  canvas.addEventListener('pointerdown',e=>{
    drag=[e.pointerId,e.clientX,e.clientY,yaw,pitch];
    canvas.setPointerCapture(e.pointerId);canvas.classList.add('drag');
  });
  canvas.addEventListener('pointermove',e=>{
    if(!drag||drag[0]!==e.pointerId)return;
    yaw=drag[3]+(e.clientX-drag[1])*.009;
    pitch=clamp(drag[4]+(e.clientY-drag[2])*.009,-1.47,1.47);
    render();
  });
  canvas.addEventListener('lostpointercapture',()=>{drag=null;canvas.classList.remove('drag')});
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();zoom=clamp(zoom*Math.exp(-e.deltaY*.0014),.22,5);render();
  },{passive:false});
  canvas.addEventListener('dblclick', reset);
  $('reset').onclick=reset;
  if(chipFocus)chipFocus.onclick=()=>{
    if(mode!=='xyz'||!live?.xyz)return;
    if(closeup){closeup=null;zoom=1;render();return}
    const p=live.xyz.surface;
    if(!p)return;
    // Lock only the viewport. Its content and mark always come from the new exposure.
    const center=p.xyz_mm.slice(),target=model(),b=live.m.surface.component?.window;
    const r=target?1.1*Math.max(...target.corners.map(c=>mag(diff(c,center)))):
      1.35*Math.hypot(b[2]-b[0],b[3]-b[1])*center[2]/live.m.cam.fx;
    const {epoch,cal,generation}=live.m.frame;
    closeup={center,radius:clamp(r,120,1200),epoch,cal,generation,rx:live.m.rx_generation};
    zoom=1;render();
  };
  chipAxes.onchange=()=>{if(mode==='xyz'&&live?.xyz)render()};
  for(const b of $('spaceButtons').querySelectorAll('button'))b.onclick=()=>{
    mode=b.dataset.scene;
    for(const v of b.parentNode.children)v.classList.toggle('active',v===b);
    reset();
  };
  new ResizeObserver(resize).observe(canvas);
  resize();
  return {show(frame){
    if(closeup&&(!frame?.xyz||frame.m.rx_generation!==closeup.rx||
                 ['epoch','cal','generation'].some(k=>frame.m.frame[k]!==closeup[k]))){
      closeup=null;zoom=1;
    }
    live=frame;
    const axis=document.querySelector('[data-scene="axis"]');
    const hasAxis=[98,99].includes(frame?.m?.frame?.epoch)&&frame?.m?.origin!=='development';
    const xyz=document.querySelector('[data-scene="xyz"]');
    if(xyz)xyz.hidden=!frame?.xyz;
    if(axis)axis.hidden=!hasAxis;
    // A gap invalidates all pixels; it says nothing about capabilities.
    // Keep only the chosen mode and camera controls across a gap. A real
    // packet from an incompatible source (including history) resets it.
    if(frame&&((mode==='axis'&&!hasAxis)||(mode==='xyz'&&!frame.xyz))){
      mode='focus';
      for(const b of $('spaceButtons').querySelectorAll('button'))b.classList.toggle('active',b.dataset.scene===mode);
    }
    render();
  }, facetEdges,facetsFrame(){return facetInk},
  ink3D(frame){
    return spatialInk&&frame===live&&inView&&chipAxes.checked&&live.spatialReady(live)?spatialInk:null;
  },
  revokeInk(){spatialInk=null},
  refreshInk(){if(mode==='xyz'&&live?.spatialKind)render()},
  mode(){return mode}, projection(){return projection}, near(){return !!closeup}, resize, inspect(fraction){
    if(drag||!live||live.m.origin!=='development')return;
    // Camera orbit only, with actual calibrated points or the fitted pose.
    const broad=mode==='full';
    yaw=(broad?.18:.61)*Math.sin((fraction-.12)*Math.PI*2);
    pitch=broad?.12:.21-.14*Math.sin((fraction+.03)*Math.PI*2);
    zoom=1;
    render();
  }};
})();
