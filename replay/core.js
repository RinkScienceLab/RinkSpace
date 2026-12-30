/* The local page uses classic scripts so it also works directly from file://. */
(() => {
  'use strict';
  const d = window.ICE_DATA;
  if (!d) throw Error('缺少 data.js，请在解压后的回放目录内打开本页。');
  const a = {};
  const types = {uint8:Uint8Array,int16:Int16Array,int32:Int32Array,float32:Float32Array};
  function unpack(blocks){
    for (const [key,[kind,scale,text]] of Object.entries(blocks)) {
      const s=atob(text), bytes=new Uint8Array(s.length);
      for(let i=0;i<s.length;i++) bytes[i]=s.charCodeAt(i);
      const v=new types[kind](bytes.buffer);
      a[key]=scale===1 ? v : (key==='ts'?Float64Array:Float32Array).from(v, x=>x/scale);
    }
  }
  unpack(d.blocks);
  delete d.blocks;
  const $=id=>document.getElementById(id);
  const clamp=(v,lo,hi)=>Math.max(lo,Math.min(v,hi));
  const mix=(x,y,t)=>x*(1-t)+y*t;
  const rad=x=>x*Math.PI/180;
  const pad=(v,n=2)=>String(v).padStart(n,'0');
  function clock(t,precision=2){
    const scale=10**precision;
    const v=Math.max(0,Math.round(t*scale));
    const tail=precision ? '.'+pad(v%scale,precision) : '';
    return pad(Math.floor(v/scale/60))+':'+pad(Math.floor(v/scale)%60)+tail;
  }
  const fixed=(x,k=1)=>Number.isFinite(x)?(Math.abs(x)<.5*10**-k?0:x).toFixed(k):'—';
  function nearest(t,grid=a.ts) {
    let lo=0,hi=grid.length-1;
    while(lo<hi){const mid=(hi+lo)>>1; if(grid[mid]<t)lo=mid+1;else hi=mid;}
    return lo>0 && t-grid[lo-1] < grid[lo]-t ? lo-1 : lo;
  }
  const f2u=f=>a.take[a.idx[clamp(Math.round(f),0,a.ts.length-1)]];
  const original=(u,step=1)=>{
    u=clamp(Math.round(u),0,a.frames.length-1);
    while(a.frames[u]<0)u+=step;
    return a.frames[u];
  };
  function xyz(data,i){return Array.from(data.subarray(i*3,i*3+3));}
  const edges=[
    [3,4],[3,5],[4,6],[5,6],[5,7],[7,9],[9,23],[6,8],[8,10],[10,24],
    [5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16],
    [15,19],[15,17],[17,19],[16,22],[16,20],[20,22]
  ];
  const fingers=Array.from({length:20},(_,i)=>[i%4===0?0:i,i+1]);
  const viewNames={main:'主机位',wide:'高位全景',low:'低机位',opening:'开场特写',overhead:'俯拍机位'};
  const colors=['#ff8666','#39c8ff'];
  const events=[...d.events.flights,...d.events.spins,d.events.steps.sequence].filter(Boolean).sort((x,y)=>x.start_frame-y.start_frame);
  const steps=d.events.steps.candidates;
  const frameCount=a.ts.length;
  const s={
    f:d.start,j:a.idx[d.start],u:f2u(d.start),n:frameCount,latest:frameCount-1,
    cam:'follow',mode:'inset',model:'figure',path:'short',surface:true,grid:true,limbs:true,showFace:true,
    sourceBones:true,sourcePoints:false,sourceOutline:false,sourceRink:false,sourceHands:false,sourceRoll:false,variant:'off',
    sourceShade:0,opacity:.94,crop:'fit',map:true,showCentre:false,showArrows:false,
    rate:1,playing:false,loop:false,begin:0,end:frameCount-1,metric:'speed',panel:'data',selected:null,
    eventFilter:'main',stepFilter:d.events.steps.sequence?'window':'all',highlight:null,hideUI:false,help:false,
    first:d.report.metrics.first_metric_frame,noise:0,fullScreen:false,
  };
  const current=()=>events.find(x=>s.u>=x.u0&&s.u<=x.u1);
  const edgeName=v=>d.edgeNames[d.edgeCodes.indexOf(v)]||'难判';
  function project(j,x,y,z) {
    const m=a.cameras, i=j*14;
    x-=m[i];y-=m[i+1];z-=m[i+2];
    const den=x*m[i+9]+y*m[i+10]+z*m[i+11];
    if(den<.02)return null;
    const k=m[i+12]/den;
    const u=(x*m[i+3]+y*m[i+4]+z*m[i+5])*k;
    const v=(x*m[i+6]+y*m[i+7]+z*m[i+8])*k;
    const t=2/(1+Math.sqrt(Math.max(.01,1-4*(u*u+v*v)*m[i+13]*1e-6)));
    return [960+u*t,540+v*t];
  }
  const escapeHTML=x=>String(x??'').replace(/[&<>"']/g,z=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[z]));
  function canvas2d(el,quality=2){
    const r=el.getBoundingClientRect(),factor=Math.min(quality,window.devicePixelRatio||1);
    const w=Math.max(1,Math.round(r.width*factor)),h=Math.max(1,Math.round(r.height*factor));
    if(el.width!==w||el.height!==h){el.width=w;el.height=h;}
    const g=el.getContext('2d');
    g.setTransform(factor,0,0,factor,0,0);
    g.clearRect(0,0,w/factor,h/factor);
    return [g,w/factor,h/factor];
  }
  const listeners={};
  function on(name,fn){(listeners[name]??=[]).push(fn);}
  function emit(name,...args){for(const cb of listeners[name]||[])cb(...args);}
  function active(f,source){
    f=clamp(Math.round(f),0,s.latest);
    s.f=f;s.j=a.idx[f];s.u=a.take[s.j];
    emit('frame',source);
  }
  const tokens=(code)=>code.split(/\s+/).filter(Boolean);
  window.Ice={d,a,s,$,clamp,mix,rad,clock,fixed,pad,nearest,f2u,original,xyz,edges,fingers,viewNames,colors,
    events,steps,edgeName,current,project,escapeHTML,canvas2d,on,emit,active,tokens,unpack};
})();
