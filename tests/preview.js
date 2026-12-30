/* Render a small selection of real source observations and the actual WebGL viewer. */
() => {
  const {stage,media,s,a,d,$,clock,rad,clamp,fixed}=Ice;
  const stageEl=stage.el,film=$('compare');
  const W=1920,H=1080;
  const canvas=document.createElement('canvas');
  canvas.width=W;canvas.height=H;
  const g=canvas.getContext('2d',{alpha:false});
  const colors={ink:'#0a1420',panel:'#112332',line:'#2b4050',pale:'#9bb4c5',ice:'#edf6fc',mint:'#6ce3c1',peach:'#ff9979',blue:'#53cbff'};
  const {ink,panel,line,pale,ice,mint,peach,blue}=colors;
  const pad=String;
  const text=(x,y,txt,size,color=ice,weight=500,align='left')=>{
    g.fillStyle=color;g.font=weight+' '+size+'px "Segoe UI","Microsoft YaHei",sans-serif';
    g.textAlign=align;g.fillText(String(txt),x,y);
  };
  const rect=(x,y,w,h,r,c)=>{
    g.beginPath();g.roundRect(x,y,w,h,r);g.fillStyle=c;g.fill();
  };
  const flush=(item,x,y,w,h,r,opacity=1)=>{
    g.save();g.globalAlpha=opacity;g.beginPath();g.roundRect(x,y,w,h,r);g.clip();
    g.drawImage(item,x,y,w,h);g.restore();
  };
  const pill=(x,y,label,c=ice)=>{
    const w=label.length*23+46;
    rect(x,y,w,46,23,'#0a1a2be6');text(x+w*.5,y+31,label,22,c,600,'center');
  };
  const mini=(x,y,w,h,color,uf,ut,key)=>{
    const values=a[key],min=Math.min(0,...values.subarray(uf,ut+1)),max=Math.max(1,...values.subarray(uf,ut+1));
    const X=u=>x+w*(u-uf)/Math.max(1,ut-uf);
    const Y=v=>y+h-h*(v-min)/Math.max(1,max-min);
    g.beginPath();g.moveTo(x,y+h);g.lineTo(x+w,y+h);g.strokeStyle=line;g.lineWidth=1;g.stroke();
    g.beginPath();
    for(let u=uf;u<=ut;u++){
      if(u===uf)g.moveTo(X(u),Y(values[u]));else g.lineTo(X(u),Y(values[u]));
    }
    g.strokeStyle=color;g.lineWidth=3.2;g.stroke();
    g.beginPath();g.moveTo(X(s.u),y-7);g.lineTo(X(s.u),y+h+7);g.strokeStyle='#e4f8ff6a';g.lineWidth=2.4;g.stroke();
    g.beginPath();g.arc(X(s.u),Y(values[s.u]),7.5,0,Math.PI*2);g.fillStyle=color;g.fill();g.lineWidth=3;g.strokeStyle=ink;g.stroke();
  };
  const position=(el,w,h)=>{
    document.body.appendChild(el);
    el.style.cssText='position:fixed!important;left:0;top:0;display:block!important;pointer-events:none;width:'+w+'px!important;height:'+h+'px!important;max-width:none!important;max-height:none!important;';
  };
  let scene=null;
  const fit=({cam,layout,roll,model,crop,axes,grid,centre,mask,path})=>{
    const split=layout==='split', card=layout==='card', blend=layout==='blend';
    const width=card?1248:split?910:1840;
    const raw=card?574:width;
    position(stageEl,width,788);
    position(film,raw,card?323:788);
    Object.assign(s,{cam,mode:blend?'fusion':'split',crop:crop||'fit',model:model||'figure',sourceBones:!roll&&!blend,
      sourceRoll:!!roll,sourceHands:false,sourceOutline:!!mask,sourceRink:!!grid,sourcePoints:false,
      opacity:blend?.6:.95,sourceShade:0,showCentre:!!centre,showArrows:!!axes,path:path||'short',map:false});
    stage.reset(false);stage.resize();
  };
  const draw=(one,j,total,quality)=>{
    const {cam,layout,title,id,caption,kind,note,from,to,rate,spin,roll}=one;
    const card=layout==='card', split=layout==='split',blend=layout==='blend';
    const p=j/Math.max(1,total-1),t=p*p*(3-2*p);
    const X=40,Y=125,h=788;
    stage.p.yaw=rad(one.yaw[0]+(one.yaw[1]-one.yaw[0])*t);
    stage.p.tilt=rad(one.tilt[0]+(one.tilt[1]-one.tilt[0])*t);
    stage.p.zoom=one.zoom[0]+(one.zoom[1]-one.zoom[0])*t;
    stage.p.lock=false;
    stage.render();
    media.draw();
    g.setTransform(1,0,0,1,0,0);
    g.fillStyle=ink;g.fillRect(0,0,W,H);
    const w=stageEl.width;
    rect(X,27,6,70,3,mint);
    text(66,47,'花样滑冰   /   三维运动分析',22,mint,600);
    text(66,95,title,37,ice,650);
    text(614,92,caption,24,'#b6ccdc',450);
    const tc=clock(a.ts[s.f],3)+'    #'+s.f;
    text(1878,53,tc,30,ice,600,'right');
    text(1878,93,(rate===0?'定格旋转视角':rate+'×  回放')+'     /     '+String(id).padStart(2,'0')+'    '+kind,22,'#b5cadb',500,'right');
    if(blend){
      // The identical source window is applied to the broadcast pixels and
      // the calibrated 3-D camera, including radial distortion.
      let bx=0,by=0,mh=0;
      for(let i=s.j-3;i<=s.j+3;i++){
        bx+=a.box[4*i]/7;by+=a.box[4*i+1]/7;mh=Math.max(mh,a.box[4*i+3]);
      }
      const scale=Math.max(1.36,Math.min(2,1080/(mh*1.39)));
      const dx=w/scale,dy=h/scale,margin=(w-h*16/9)*.5;
      const left=clamp(margin+bx*h/1080-dx*.5,margin,w-margin-dx);
      const top=clamp(by*h/1080-dy*.5,0,h-dy);
      g.save();g.beginPath();g.roundRect(X,Y,w,h,18);g.clip();
      for(const [src,alpha] of [[film,1],[stageEl,.6]]){
        g.globalAlpha=alpha;
        g.drawImage(src,left*src.width/w,top*src.height/h,dx*src.width/w,dy*src.height/h,X,Y,w,h);
      }
      g.restore();
      pill(X+23,Y+24,'原片与三维叠加',mint);
    }else{
      flush(stageEl,X,Y,w,h,18);
      pill(X+23,Y+24,one.view,mint);
    }
    if(card){
      const x=1306;rect(x,Y,574,h,18,panel);
      flush(film,x,Y,574,323,18);
      pill(x+16,Y+16,'原片投影');
      const k=spin?'spin':'speed';
      const value=spin?Math.round(a.spin[s.u]):fixed(a.speed[s.u],2);
      text(x+31,508,spin?'躯干转速':'水平速度',25,pale);
      text(x+31,586,value,68,mint,620);
      text(x+247,581,spin?'rpm':'m/s',29,mint,550);
      let start=Ice.f2u(from),end=Ice.f2u(to);
      if(end-start<50){start=s.u-35;end=s.u+35;}
      mini(x+31,639,509,106,mint,start,end,k);
      text(x+31,806,note[0],26,ice,600);
      text(x+31,858,note[1],23,pale);
    }else if(split){
      flush(film,970,Y,910,h,18);pill(993,Y+24,roll?'原片与假想侧倾':'原片与估计骨架');
      if(roll)pill(993,Y+h-69,[1,2].some(x=>a.edge[2*s.u]===x||a.edge[2*s.u+1]===x)?'黄虚线为反向假设':'此帧无内外刃判断','#ffdc67');
    }else if(cam==='rink'){
      const c=g.createLinearGradient(84,0,298,0);
      c.addColorStop(0,'#2466bc');c.addColorStop(.5,'#08b5a5');c.addColorStop(1,'#ef7941');
      rect(59,826,378,68,11,'#0b1c2aec');rect(82,843,333,6,3,c);
      text(81,880,'0',20,ice);text(414,880,'6.7  m/s',20,ice,600,'right');
    }
    const metric=(x,label,value,unit='',color=ice)=>{
      text(x,959,label,21,pale);
      text(x,1011,value,37,color,640);
      if(unit){const advance=g.measureText(String(value)).width;text(x+advance+12,1009,unit,23,color,520);}
    };
    const u=s.u;
    metric(43,'水平速度',fixed(a.speed[u],2),'m/s',mint);
    metric(332,'累计路程',fixed(a.dist[u],1),'m');
    metric(620,'身体中心高度',fixed(a.root[3*u+2],2),'m');
    metric(910,'躯干转速',Math.round(a.spin[u]),'rpm');
    const side=(i,x)=>{
      const k=2*u+i,lift=a.height[k],edge=d.edgeNames[a.edge[k]];
      const textval=lift>.018&&!a.touch[k]?'离冰 '+fixed(lift*100,1)+' cm':edge;
      metric(x,(i?'右刀':'左刀')+' · 估计状态',textval,'',i?blue:peach);
    };
    side(0,1200);side(1,1558);
    text(43,1057,'单路转播估计    ·    假设冰场 60 × 30 米    ·    用刃表示侧倾趋势，接触与受力未经实测',19,pale,420);
    const n=one.count;
    const dx=432/n;
    for(let b=0;b<n;b++)rect(1448+dx*b,1049,dx-5,5,2,line);
    for(let b=0;b<id;b++)rect(1448+dx*b,1049,(dx-5)*(b===id-1?p:1),5,2,mint);
    return canvas.toDataURL('image/jpeg',quality).split(',')[1];
  };
  window.drawExample=async ([one,f,j,n])=>{
    if(scene!==one.id){fit(one);scene=one.id;}
    const start=performance.now();
    if(s.f!==f||media.lastPresented!==f)media.seek(f,true);
    while(media.waiting!==null||media.lastPresented!==f||media.v.seeking){
      if(performance.now()-start>2500)throw Error('Seek '+f+' '+media.lastPresented);
      await new Promise(resolve=>setTimeout(resolve,4));
    }
    if(Math.abs(media.pts-a.ts[f])>.00011||s.f!==f||media.lastDraw!==s.f)throw Error('PTS mismatch '+f);
    return [draw(one,j,n,.965),s.f,media.pts,s.u];
  };
}
