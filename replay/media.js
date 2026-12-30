/* Video is the master clock. The 3D state follows the presented picture's
   actual PTS. It is never advanced by counting requestAnimationFrame calls. */
(() => {
  'use strict';
  const {a,d,s,$,on,emit,active,nearest,clamp,fixed,clock,project,edges,fingers,colors,viewNames,original}=Ice;
  const film=()=> $('compare');
  const PTS=a.ts;
  const now=()=>performance.now();
  const W=1920,H=1080;
  const line=(g,x,y,u,v)=>{g.moveTo(x,y);g.lineTo(u,v);};
  function rawRect(){
    const k=4*s.j,box=a.box,wide=s.crop==='fit'||s.mode==='fusion'||s.peek;
    if(wide)return [960,540,W,H];
    let x=box[k],y=box[k+1],width=box[k+2],height=box[k+3];
    if(s.crop==='feet'&&a.valid[s.j]){
      const off=8*s.j;
      const x0=a.steeluv[off],x1=a.steeluv[off+2],x2=a.steeluv[off+4],x3=a.steeluv[off+6];
      const p0=a.steeluv[off+1],p1=a.steeluv[off+3],p2=a.steeluv[off+5],p3=a.steeluv[off+7];
      const l=Math.min(x0,x1,x2,x3),r=Math.max(x0,x1,x2,x3);
      const t=Math.min(p0,p1,p2,p3),b=Math.max(p0,p1,p2,p3);
      x=(l+r)/2;y=(t+b)/2-height*.072;
      width=Math.max(r-l+height*.18,height*.39);height=Math.max(height*.36,b-t+height*.25);
    }
    return [x,y,width*1.22,height*1.18];
  }
  function grid(g,j,k){
    const [length,width,r]=d.dim;
    const add=(x,y,begin)=>{
      const point=project(j,x,y,0);
      if(!point||point[0]<-1000||point[0]>2900||point[1]<-680||point[1]>1760)return true;
      if(begin)g.moveTo(...point);else g.lineTo(...point);return false;
    };
    for(const heavy of [false,true]){
      g.beginPath();
      for(let z=0;z<2;z++){
        const w=(z?width:length)/2,h=(z?length:width)/2;
        for(let t=Math.ceil(-w);t<=w;t++){
          if((t%5===0)!==heavy)continue;
          const b=h-r+Math.sqrt(Math.max(0,r*r-Math.max(0,Math.abs(t)-w+r)**2));
          let begin=true;
          for(let i=-b;i<=b+.6;i+=.55)begin=z?add(Math.min(i,b),t,begin):add(t,Math.min(i,b),begin);
        }
      }
      g.lineWidth=(heavy?1.35:.75)/k;
      g.strokeStyle=heavy?'#0044719c':'#1755785e';g.stroke();
    }
  }
  function overlay(g,k){
    const j=s.j,u=s.u,valid=a.valid[j];
    const alpha=s.opacity;
    const scale=Math.min(1.5,Math.max(.73,k*.65));
    const width=scale/k;
    const lr=['#ff643e','#12cbff'];
    const P=a.projected,B=a.steeluv;
    const use=(i)=>valid||a.localBody?.[j]||i<11||i>=23;
    const trace=(p,base,segments,ink,sw,shadow=true)=>{
      g.beginPath();
      for(const [l,r] of segments){
        line(g,p[base+l*2],p[base+l*2+1],p[base+r*2],p[base+r*2+1]);
      }
      if(shadow){g.lineWidth=width*(sw+1.8);g.strokeStyle='#062539c2';g.stroke();}
      g.lineWidth=width*sw;g.strokeStyle=ink;g.stroke();
    };
    g.save();g.lineCap='round';g.lineJoin='round';g.globalAlpha=s.mode==='fusion'?.89:alpha;
    if(s.sourceRink&&valid)grid(g,j,k);
    if(s.sourceOutline&&a.isoline){
      const off=a.isostart[j],end=a.isostart[j+1],m=a.isomap.subarray(3*j,3*j+3);
      g.beginPath();
      for(let i=off;i<end;i++){
        const x=(a.isoline[2*i]-m[1])/m[0],y=(a.isoline[2*i+1]-m[2])/m[0];
        if(i===off)g.moveTo(x,y);else g.lineTo(x,y);
      }
      g.closePath();g.lineWidth=1.35*width;g.strokeStyle='#5ef6b3';g.stroke();
    }
    if(s.sourceBones){
      const seg=[[],[],[]],off=50*j;
      for(const [l,r] of edges)if(use(l)&&use(r))seg[(l===3||l===4||l===5&&r===6||l===11&&r===12)?2:l<17?1-l%2:l<20?0:1].push([l,r]);
      trace(P,off,seg[2],'#d8ffe9',1.72);
      for(let i=0;i<2;i++){
        trace(P,off,seg[i],lr[i],2.35);
        if(valid)trace(B,j*8+i*4,[[0,1]],lr[i],3.22);
      }
      for(let i=3;i<17;i++){
        if(!use(i))continue;
        g.beginPath();g.arc(P[off+i*2],P[off+i*2+1],(i<5?1.54:2.41)*width,0,Math.PI*2);
        g.fillStyle=i<5?'#c1fee0':lr[1-i%2];g.fill();
        g.lineWidth=.8*width;g.strokeStyle='#ffffff';g.stroke();
      }
      const mid=(i,axis)=>(P[off+2*i+axis]+P[off+2*(i+1)+axis])/2;
      if(valid){
        g.beginPath();line(g,mid(5,0),mid(5,1),mid(11,0),mid(11,1));g.strokeStyle='#eefff5';g.lineWidth=1.3*width;g.stroke();
        for(let i=0;i<4;i++){
          g.beginPath();g.arc(B[j*8+i*2],B[j*8+i*2+1],(i%2?2.4:1.7)*width,0,Math.PI*2);
          g.fillStyle='#fffbcb';g.fill();
        }
      }
    }
    if(s.variant!=='off')Ice.variants.film(g,width);
    if(s.sourceHands){
      for(let i=0;i<2;i++)trace(a.handuv,84*j+i*42,fingers,lr[i],1.22,false);
    }
    if(s.sourceRoll&&a.mirrored&&valid){
      for(let i=0;i<2;i++){
        const code=a.edge[2*u+i];
        if(code!==1&&code!==2)continue;
        const off=8*j+4*i,b=4*j+2*i,h=50*j+30+2*i;
        const base=[B[off],B[off+1],B[off+2],B[off+3],a.shoeUV[b],a.shoeUV[b+1],P[h],P[h+1]];
        const shape=(points,start,ink,dashed)=>{
          const point=n=>points[start+n];
          const x=.5*(point(0)+point(2)),y=.5*(point(1)+point(3));
          g.save();
          if(dashed)g.setLineDash([4*width,3.2*width]);
          g.beginPath();line(g,point(0),point(1),point(2),point(3));
          g.moveTo(x,y);g.lineTo(point(4),point(5));g.lineTo(point(6),point(7));
          g.strokeStyle='#081831c0';g.lineWidth=4.3*width;g.stroke();
          g.strokeStyle=ink;g.lineWidth=2.4*width;g.stroke();
          g.setLineDash([]);
          for(const n of [4,6]){
            g.beginPath();g.arc(point(n),point(n+1),width*(n===4?2.8:3.6),0,2*Math.PI);
            g.fillStyle=ink;g.fill();g.strokeStyle='#091a2a';g.lineWidth=1.1*width;g.stroke();
          }
          g.restore();
        };
        shape(base,0,lr[i],false);shape(a.mirrored,j*16+i*8,'#ffe25b',true);
      }
    }
    if(s.sourcePoints){
      g.beginPath();
      const mark=(x,y,r)=>{line(g,x-r,y,x+r,y);line(g,x,y-r,x,y+r);};
      for(let i=0;i<25;i++){
        if(!use(i)||a.weights[25*j+i]<.26)continue;
        mark(a.points[50*j+i*2],a.points[50*j+i*2+1],3.4*width);
      }
      if(valid)for(let i=0;i<4;i++){
        if(a.bladeQ[2*j+(i>>1)]<.27)continue;
        mark(a.blades[j*8+2*i],a.blades[j*8+2*i+1],5*width);
      }
      g.lineWidth=2.65*width;g.strokeStyle='#5b3404';g.stroke();g.lineWidth=1.35*width;g.strokeStyle='#ffde59';g.stroke();
    }
    g.restore();
  }

  class Media {
    constructor(){
      const v=this.v=$('video');
      [this.displayStart,this.displayEnd]=d.display_window?.clip_frames??[0,s.latest];
      this.displayOnly=false;
      this.waiting=null;this.timer=0;this.loaded=false;this.failed=false;
      this.pts=null;this.lastDraw=-1;this.lastPresented=-1;this.serial=0;
      this.rvfc='requestVideoFrameCallback' in v;
      this.slow=false;
      on('resize',()=>this.draw());on('image',()=>this.draw());
      on('frame',()=>this.draw());
      v.addEventListener('error',()=>this.fail());
      v.addEventListener('loadedmetadata',()=>{
        if(Math.abs(v.duration-d.profile.duration)>.22){this.fail('时长与分析记录不一致');return;}
        this.loaded=true;this.failed=false;
        $('sourceError').hidden=true;
        this.seek(s.f,true);
      });
      v.addEventListener('seeked',()=>this.settled());
      v.addEventListener('ended',()=>{
        if(s.loop)this.seek(s.begin);
        else{this.pause(false);this.setFrame(s.latest,'ended');}
      });
      v.addEventListener('volumechange',()=>emit('ui'));
      $('pickButton').onclick=()=>$('pickVideo').click();
      $('pickVideo').onchange=async ev=>{
        const file=ev.target.files[0];if(!file)return;
        if(crypto.subtle&&d.profile.sha256){
          const x=await crypto.subtle.digest('SHA-256',await file.arrayBuffer());
          const hash=Array.from(new Uint8Array(x),b=>b.toString(16).padStart(2,'0')).join('');
          if(hash!==d.profile.sha256){emit('notice','所选文件与分析时的原片不一致');return;}
          emit('notice','原片校验通过');
        }
        this.pause();this.loaded=false;this.failed=false;
        if(this.blob)URL.revokeObjectURL(this.blob);
        this.blob=URL.createObjectURL(file);v.src=this.blob;
      };
      this.live();
      v.src=d.video;
      v.load();
    }
    fail(msg='浏览器无法播放此视频，可重新选择原片'){
      this.loaded=false;this.failed=true;this.waiting=null;
      $('sourceError').hidden=false;$('sourceError').firstElementChild.textContent=msg;
      $('waitFrame').hidden=true;
      this.origin=now();this.originTime=PTS[s.f];this.draw();
    }
    rate(x){
      s.rate=x;
      this.v.playbackRate=x;
      this.origin=now();this.originTime=PTS[s.f];emit('ui');
    }
    seek(f,force=false){
      f=clamp(Math.round(f),0,s.latest);
      if(!Number.isFinite(f))return;
      if(f<this.displayStart||f>this.displayEnd)this.displayOnly=false;
      if(s.loop&&s.playing&&(f<s.begin||f>s.end))f=s.begin;
      const v=this.v;
      if(!this.loaded){
        this.originTime=PTS[f];this.origin=now();
        active(f,'seek');return;
      }
      if(!force&&!s.playing&&this.waiting===null&&f===this.lastDraw&&f===s.f)return;
      const duration=(f<s.latest?PTS[f+1]-PTS[f]:1/d.profile.fps);
      const time=PTS[f]+Math.min(.010,duration*.31);
      this.waiting=f;
      this.lastDraw=-1;
      this.serial++;
      clearTimeout(this.timer);
      const serial=this.serial;
      this.timer=setTimeout(()=>{if(this.waiting!==null&&serial===this.serial)$('waitFrame').hidden=false;},145);
      v.currentTime=Math.min(v.duration-.001,time);
      this.origin=now();this.originTime=PTS[f];
      active(f,'seek');
    }
    settled(){
      const v=this.v;
      if(v.seeking||this.waiting===null)return;
      const f=this.waiting;
      const next=PTS[f+1]??v.duration;
      if(!s.playing&&(v.currentTime+1.e-4<PTS[f]||v.currentTime>next+.001))return;
      this.waiting=null;clearTimeout(this.timer);$('waitFrame').hidden=true;
      this.setFrame(f,'settled');
      if(s.playing&&v.paused)this.startVideo();
    }
    setFrame(f,source){
      if(this.waiting!==null)return;
      this.lastDraw=f;
      if(f!==s.f||source==='ended')active(f,source);
      else if(source==='settled')this.draw();
    }
    finishDisplay(){
      this.pause(false);
      this.seek(this.displayEnd,true);
    }
    live(){
      const v=this.v;
      if(this.rvfc){
        const request=(time,meta)=>{
          v.requestVideoFrameCallback(request);
          this.pts=meta.mediaTime;
          const f=this.lastPresented=nearest(this.pts);
          if(!s.playing||this.waiting!==null||v.seeking)return;
          if(s.loop&&f>s.end){this.seek(s.begin);return;}
          if(this.displayOnly&&!s.loop&&f>this.displayEnd){this.finishDisplay();return;}
          this.setFrame(f,'media');
        };
        v.requestVideoFrameCallback(request);
      }
      const tick=()=>{
        requestAnimationFrame(tick);
        if(!s.playing||this.waiting!==null)return;
        if(this.failed){
          const ts=this.originTime+(now()-this.origin)*.001*s.rate;
          const f=nearest(ts);
          if(s.loop&&f>s.end)this.seek(s.begin);
          else if(this.displayOnly&&!s.loop&&f>this.displayEnd)this.finishDisplay();
          else if(ts>=d.profile.duration){this.seek(s.latest);this.pause();}
          else if(f!==s.f)active(f,'offline');
        }else if(this.loaded&&!v.seeking){
          if(s.loop&&v.currentTime>=(PTS[s.end+1]||v.duration)-.0005){this.seek(s.begin);return;}
          if(this.displayOnly&&!s.loop&&this.displayEnd<s.latest&&v.currentTime>=PTS[this.displayEnd+1]){
            this.finishDisplay();return;
          }
          if(!this.rvfc){
            let f=nearest(v.currentTime);
            if(PTS[f]>v.currentTime+.001)f=Math.max(0,f-1);
            this.setFrame(f,'clock');
          }
        }
      };
      requestAnimationFrame(tick);
    }
    async startVideo(){
      if(this.failed||!this.loaded)return;
      this.v.playbackRate=s.rate;
      try{await this.v.play();}
      catch(err){
        if(err.name!=='AbortError'&&s.playing){this.pause(false);emit('notice','请点击播放重试');}
      }
    }
    play(fullClip=false){
      if(s.playing)return;
      s.playing=true;
      this.displayOnly=!fullClip&&!s.loop&&s.f>=this.displayStart&&s.f<=this.displayEnd;
      if(s.loop&&(s.f<s.begin||s.f>=s.end))this.seek(s.begin);
      else if(this.displayOnly&&s.f===this.displayEnd)this.seek(this.displayStart);
      else if(s.f===s.latest)this.seek(0);
      this.origin=now();this.originTime=PTS[s.f];
      if(this.waiting===null)this.startVideo();
      emit('ui');emit('transport');
    }
    pause(align=true){
      const wasPlaying=s.playing;
      s.playing=false;this.v.pause();
      if(wasPlaying&&align&&this.waiting===null&&this.loaded)this.seek(s.f,true);
      emit('ui');emit('transport');
    }
    toggle(){s.playing?this.pause():this.play();}
    step(delta,invert=false){
      this.pause(false);
      const byTime=($('stepping').value==='motion')!==invert;
      if(!byTime){this.seek(s.f+delta);return;}
      const sign=Math.sign(delta);
      let u=s.u;
      for(let k=0;k<Math.abs(delta);k++){
        do{u=clamp(u+sign,0,a.frames.length-1);}while(a.frames[u]<0);
      }
      this.seek(original(u,sign));
    }
    draw(){
      const canvas=film();
      const v=this.v;
      if(s.mode==='model'||!canvas.clientWidth)return;
      $('cameraLabel').textContent='原片 · '+(viewNames[d.labels[a.shot[s.j]]]||d.labels[a.shot[s.j]]);
      const ratio=Math.min(2.25,Math.max(1.35,devicePixelRatio||1));
      const w=Math.round(canvas.clientWidth*ratio),h=Math.round(canvas.clientHeight*ratio);
      if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
      const g=canvas.getContext('2d',{alpha:false});
      if(this.waiting!==null||!this.loaded||v.readyState<2){
        $('syncState').textContent='';
        if(this.lastDraw<0){
          g.fillStyle='#0a1722';g.fillRect(0,0,w,h);
        }
        return;
      }
      const [x,y,cw,ch]=rawRect();
      const k=Math.max(Math.min(w/W,h/H),Math.min(w/cw,h/ch));
      const ox=clamp(w*.5-k*x,Math.min(0,w-k*W),Math.max(0,(w-k*W)*.5));
      const oy=clamp(h*.5-k*y,Math.min(0,h-k*H),Math.max(0,(h-k*H)*.5));
      g.setTransform(1,0,0,1,0,0);
      g.fillStyle='#060b11';g.fillRect(0,0,w,h);
      g.save();g.translate(ox,oy);g.scale(k,k);
      g.beginPath();g.rect(0,0,W,H);g.clip();
      g.imageSmoothingEnabled=true;
      g.imageSmoothingQuality=s.playing?'medium':'high';
      g.drawImage(v,0,0,W,H);
      if(!s.peek){
        if(s.sourceShade>0){g.fillStyle='rgba(2,12,26,'+s.sourceShade+')';g.fillRect(0,0,W,H);}
        overlay(g,k/ratio);
      }
      g.restore();
      $('syncState').textContent=s.crop==='body'?'人物':s.crop==='feet'?'双刀':'';
    }
  }
  Ice.Media=Media;
})();
