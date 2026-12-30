/* Complete recording, including repeated frames. Film and 3D rendering use
   the offline viewer's video, camera model and fitted state without retiming. */
()=>{
 'use strict';
 const {a,d,s,media,stage,rad,clamp,fixed,clock,viewNames,events,$}=Ice;
 const W=1920,H=1080,bw=750,bh=766,top=92;
 const canvas=document.createElement('canvas');
 canvas.width=W;canvas.height=H;
 const g=canvas.getContext('2d',{alpha:false});
 const ink='#09141f',rail='#243b4d',paper='#eef6fd',mint='#78e4c2',dim='#abc2d2';
 const side=['#ff9b78','#64cafe'];
 const text=(x,y,value,size=24,c=paper,weight=500,where='left')=>{
   g.fillStyle=c;g.font=weight+' '+size+'px "Segoe UI","Microsoft YaHei",sans-serif';
   g.textAlign=where;g.fillText(String(value),x,y);
 };
 const box=(x,y,w,h,r=0,c=rail)=>{
   g.beginPath();g.roundRect(x,y,w,h,r);g.fillStyle=c;g.fill();
 };
 const line=(x,y,i,j,c=rail,sz=1.4)=>{
   g.beginPath();g.moveTo(x,y);g.lineTo(i,j);g.strokeStyle=c;g.lineWidth=sz;g.stroke();
 };
 const dot=(x,y,r,c)=>{g.beginPath();g.arc(x,y,r,0,2*Math.PI);g.fillStyle=c;g.fill();};
 const picture=(item,x,label,color)=>{
   g.save();g.beginPath();g.roundRect(x,top,bw,bh,17);g.clip();
   g.drawImage(item,x,top,bw,bh);g.restore();
   const wid=45+label.length*22;
   box(x+18,top+18,wid,42,16,'#0d202fee');
   text(x+18+wid*.5,top+47,label,21,color,600,'center');
 };
 const film=$('compare'),world=stage.el;
 for(const el of [film,world]){
   document.body.appendChild(el);
   el.style.cssText='position:fixed!important;left:0;top:0;display:block!important;pointer-events:none;width:'+bw+'px!important;height:'+bh+'px!important;max-width:none!important;max-height:none!important';
 }
 Object.assign(s,{cam:'follow',mode:'split',crop:'body',sourceBones:true,sourceHands:false,
   sourcePoints:false,sourceRoll:false,sourceOutline:false,sourceShade:.045,opacity:.86,
   path:'short',variant:'off',model:'figure',map:false,grid:true});
 stage.reset(false);
 Object.assign(stage.p,{yaw:rad(62),tilt:rad(11.5),lock:false,zoom:1});
 stage.resize();
 const m=a.ids.length,n=a.frames.length;
 const zoom=new Float32Array(m).fill(1),P=new THREE.Vector3();
 // Keep the virtual observation direction fixed across all elements. Increase
 // range only if an extended limb would leave the virtual field of view.
 const before=[s.f,s.j,s.u],old=a.box.slice();
 for(let j=0;j<m;j++){
   if(!a.valid[j])continue;
   s.j=j;s.u=a.take[j];s.f=a.ids[j];
   stage.p.zoom=1;stage.aim();stage.cam.updateMatrixWorld();
   let bound=.92;
   for(const [arr,count]of [[a.xyz,25],[a.hands,42],[a.steel,10]]){
     let o=j*count*3;
     for(let i=0;i<count;i++,o+=3){
       P.fromArray(arr,o).project(stage.cam);
       bound=Math.max(bound,Math.abs(P.x)/.86,Math.abs(P.y)/.86);
     }
   }
   zoom[j]=clamp(bound,.96,1.5);
 }
 [s.f,s.j,s.u]=before;
 const target=zoom.slice();
 for(let j=0;j<m;j++){
   let z=.955,x=0,y=0,w=0,h=0,N=0;
   for(let l=Math.max(0,j-15);l<=Math.min(j+15,m-1);l++){
     if(a.shot[j]!==a.shot[l]||a.valid[j]!==a.valid[l])continue;
     z=Math.max(z,target[l]-.009*Math.abs(j-l));
     const q=Math.exp(-.5*((l-j)/2.2)**2);
     x+=q*old[4*l];y+=q*old[4*l+1];N+=q;
     w=Math.max(w,old[4*l+2]*(1-.021*Math.abs(j-l)));
     h=Math.max(h,old[4*l+3]*(1-.022*Math.abs(j-l)));
   }
   zoom[j]=z;
   if(!a.valid[j])continue;
   x/=N;y/=N;
   // All measurements and the underlying projection remain in 1920x1080 px.
   w=Math.max(w,old[4*j+2]+2*Math.abs(x-old[4*j]));
   h=Math.max(h,old[4*j+3]+2*Math.abs(y-old[4*j+1]));
   a.box.set([x,y,w*1.025,h*1.059],j*4);
 }
 const X=u=>100+1768*u/Math.max(1,n-1);
 const hi=Math.max(1,Math.ceil(Math.max(...a.speed)));
 const Y=v=>1004-v*93/hi;
 const eventColor={jump:'#ff9e79',hop:'#ffcc66',spin:'#c6a8ff',sequence:'#82cdff'};
 const eventName={jump:'转体跳跃',hop:'短腾空',spin:'持续旋转',sequence:'接续步'};
 const showEvent=u=>events.find(x=>x.u0<=u&&x.u1>=u);
 function rink(x,y,w){
   const h=w*d.dim[1]/d.dim[0],scale=w/d.dim[0];
   const r=d.dim[2]*scale,ux=u=>x+w*.5+scale*a.center[2*u],uy=u=>y+h*.5-scale*a.center[2*u+1];
   box(x,y,w,h,r,'#112f40');
   g.strokeStyle='#526c7a';g.lineWidth=1.5;g.stroke();
   line(x+w/2,y,x+w/2,y+h,'#395265');
   line(x,y+h/2,x+w,y+h/2,'#395265');
   const path=(lo,stop,c,width)=>{
     g.beginPath();let up=true;
     for(let i=lo;i<stop;i++){
       if(!a.good[i]||!a.approx[i]){up=true;continue;}
       if(up)g.moveTo(ux(i),uy(i));else g.lineTo(ux(i),uy(i));
       up=false;
     }
     g.lineWidth=width;g.strokeStyle=c;g.stroke();
   };
   if(a.valid[s.j]){
     path(0,s.u+1,'#547585',1.7);
     path(Math.max(0,s.u-Math.round(3*d.fps)),s.u+1,mint,3.3);
     dot(ux(s.u),uy(s.u),7,'#082935');dot(ux(s.u),uy(s.u),5.5,'#fbca5b');
   }else text(x+w/2,y+h/2+7,'场地定位不可用',20,dim,500,'center');
 }
 function history(){
   const label=(x,y,v)=>text(x,y,v,18,dim,470,'right');
   for(const q of [0,hi*.5,hi]){line(100,Y(q),1868,Y(q));label(78,Y(q)+6,q);}
   text(31,887,'m/s',18,mint,600);
   for(let t=0;t<n/d.fps;t+=30){
     line(X(t*d.fps),911,X(t*d.fps),1005,rail);
     text(X(t*d.fps),1032,clock(t,0).slice(0,5),18,dim,470,'center');
   }
   let last=-200;
   g.font='630 19px "Segoe UI","Microsoft YaHei",sans-serif';
   for(const ev of events){
     const c=eventColor[ev.category]||'#82cdff';
     const label=String(ev.code),half=g.measureText(label).width/2;
     const x0=X(ev.u0),x1=X(ev.u1),cc=Math.max(last+half+17,(x0+x1)*.5);
     box(x0,908,Math.max(x1-x0,3),96,1,c+'0e');
     box(x0,903,Math.max(x1-x0,3),4,1,c);
     if(cc-x0<95&&cc+half<1900){
       text(cc,895,label,19,c,630,'center');last=cc+half;
     }
   }
   g.lineJoin='round';
   g.beginPath();let skip=true;
   for(let i=0;i<n;i++){
     if(!a.good[i]||!a.approx[i]){skip=true;continue;}
     if(skip)g.moveTo(X(i),Y(a.speed[i]));else g.lineTo(X(i),Y(a.speed[i]));
     skip=false;
   }
   g.lineWidth=2.4;g.strokeStyle='#60d6b3';g.stroke();
   const x=X(s.u);
   line(x,901,x,1009,paper,2.3);
   if(a.valid[s.j]){
     dot(x,Y(a.speed[s.u]),6.7,ink);
     dot(x,Y(a.speed[s.u]),5,paper);
   }
 }

 function present(){
   const {f,j,u}=s,ok=!!a.valid[j],ev=showEvent(u);
   stage.p.yaw=rad(ok?62:12);stage.p.tilt=rad(ok?11.5:6);
   stage.p.zoom=ok?zoom[j]:.89;
   stage.render();media.draw();
   g.fillStyle=ink;g.fillRect(0,0,W,H);
   box(30,24,6,44,3,mint);text(52,58,'花样滑冰',32,paper,660);
   text(207,57,'同步回放',25,mint,530);
   line(352,27,352,66,rail,2);
   if(ev){
     text(395,57,ev.code+'    '+ev.label,27,eventColor[ev.category]||paper,630);
   }else text(395,57,!ok?'特写与过渡':a.phase[s.u]===6?'跪滑':'滑行与衔接',27,paper,610);
   for(const [i,x] of [1282,1397].entries()){
     dot(x,48,6.5,side[i]);text(x+16,55,i?'右侧':'左侧',22,side[i],600);
   }
   text(1695,58,clock(a.ts[f],3),28,paper,610,'right');
   text(1888,58,'#'+String(f).padStart(4,'0'),28,dim,510,'right');
   picture(world,28,ok?'三维 · 斜侧跟随':'局部姿态估计',mint);
   if(!ok){
     const grad=g.createLinearGradient(0,643,0,855);
     grad.addColorStop(0,'#09141f00');grad.addColorStop(1,'#102333f0');
     box(28,631,bw,227,17,grad);
     text(403,818,'此处仅显示估计的上身姿态',24,paper,570,'center');
   }
   const shot=viewNames[d.labels[a.shot[j]]]||'转播机位';
   picture(film,794,'原片叠加 · '+shot,paper);
   box(1560,top,332,bh,17,'#112231');
   const left=1582,right=1870;
   text(left,138,'全场轨迹',23,paper,640);text(right,138,d.dim[0].toFixed(0)+' × '+d.dim[1].toFixed(0)+' m',19,dim,500,'right');
   rink(1582,159,288);
   text(left,350,'水平速度',23,dim);
   text(left,414,ok?fixed(a.speed[u],2):'—',55,mint,660);text(right,413,'m/s',25,mint,550,'right');
   const pair=(y,t,v,c=paper)=>{text(left,y,t,22,dim);text(right,y,ok?v:'—',23,c,630,'right');};
   pair(466,'累计路程',fixed(a.dist[u],1)+' m');
   pair(515,'中心高度',fixed(a.root[3*u+2],2)+' m');
   pair(564,'躯干转速',Math.round(a.spin[u])+' rpm');
   line(left,590,right,590,rail,2);
   pair(635,'支撑估计',d.supportNames[a.contact[u]]);
   const foot=i=>{
     const idx=2*u+i;
     if(a.height[idx]>.018&&!a.touch[idx])return '离冰 '+fixed(a.height[idx]*100,1)+' cm';
     if(!a.edge[idx])return '—';
     const uncertain=a.edgeState?.[idx]>0&&a.edgeState[idx]<3;
     return d.edgeNames[a.edge[idx]]+(uncertain?' *':'');
   };
   pair(687,'左刀',foot(0),side[0]);pair(739,'右刀',foot(1),side[1]);
   line(left,765,right,765,rail,2);
   const warn=!ok?'无可靠场地坐标':a.flags[j]&2?'叠化过渡':a.flags[j]&4?'切镜附近':
     Ice.variants.active('clip')?.attention?'片段复算分歧较大':
     Ice.variants.active('automatic')?.attention?'受动作复核影响较大':a.flags[j]&128?'刀端图像证据较弱':
     a.flags[j]&64?'身体图像证据较弱':a.flags[j]&256?'接冰判定较敏感':a.flags[j]&32?'俯拍深度有歧义':a.flags[j]&8?'低机位纵深较敏感':'单目几何估计';
   text(left,821,warn,21,warn==='单目几何估计'?dim:'#ffd38c',570);
   history();
   text(28,1065,'水平速度曲线   /   估计拍摄时钟 '+fixed(d.fps,1)+' Hz　　原片按显示时间戳同步',19,dim);
   text(1892,1065,'场地尺度为假设值　·　* 表示倾向对参数敏感　·　刃口受力未经测量',19,dim,470,'right');
   let B=0;
   if(ok){
     for(const [arr,count] of [[a.xyz,25],[a.hands,42],[a.steel,10]]){
       let o=j*count*3;
       for(let i=0;i<count;i++,o+=3){
         P.fromArray(arr,o).project(stage.cam);
         B=Math.max(B,Math.abs(P.x),Math.abs(P.y));
       }
     }
   }
   return [canvas.toDataURL('image/jpeg',.967).split(',')[1],B];
 }
 window.completeFrame=async f=>{
   const start=performance.now();
   if(s.f!==f||media.lastPresented!==f)media.seek(f,true);
   while(media.waiting!==null||media.lastPresented!==f||media.v.seeking){
     if(performance.now()-start>3800)throw Error('Seek '+f+' '+media.lastPresented);
     await new Promise(resolve=>setTimeout(resolve,4));
   }
   if(Math.abs(media.pts-a.ts[f])>.00011||s.f!==f||media.lastDraw!==s.f)throw Error('PTS mismatch '+f);
   return [...present(),s.f,media.pts,s.u];
 };
}
