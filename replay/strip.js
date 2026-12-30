/* Motion strip. */
(() => {
  'use strict';
  const {a,d,s,$,on,emit,events,steps,nearest,original,canvas2d,clamp,clock,fixed,colors,escapeHTML:esc}=Ice;
  const badge={jump:'#ff987b',hop:'#f5c678',spin:'#b5a2f9',sequence:'#5ec6fd'};
  const edgeColors=['#465663','#60ceeb','#ff997c','#c2cbdd','#ffc861','#526170','#172a35','#e7a4ff'];
  const tau=Math.PI*2;
  const line=(g,x,y,X,Y)=>{g.beginPath();g.moveTo(x,y);g.lineTo(X,Y);g.stroke();};
  const dot=(g,x,y,r,c)=>{g.fillStyle=c;g.beginPath();g.arc(x,y,r,0,tau);g.fill();};
  const pill=(g,x,y,w,h,r,c)=>{g.fillStyle=c;g.beginPath();g.roundRect(x,y,w,h,r);g.fill();};
  function values(u,j){
    if(!a.good[u])return [];
    switch(s.metric){
      case 'height':return [a.root[3*u+2]];
      case 'spin':return [a.spin[u]];
      case 'knee':return [a.knee[u*2],a.knee[u*2+1]];
      case 'blade':return [a.bspd[u*2],a.bspd[u*2+1]];
      case 'air':return [a.height[u*2],a.height[u*2+1]];
      case 'roll':return [0,1].map(i=>a.touch[u*2+i]?a.roll[u*2+i]:NaN);
      case 'quality':return [a.quality[j*5+1],a.quality[j*5+2]];
      case 'edge':return [a.edge[u*2],a.edge[u*2+1]];
      default:return [a.speed[u]];
    }
  }
  function label(u,j){
    const vals=values(u,j);
    if(!vals.length)return '—';
    const txt=n=>s.metric==='edge'?d.edgeNames[n]:fixed(n,['roll','spin','knee'].includes(s.metric)?1:2);
    if(vals.length>1)return '<span class="left">左 '+txt(vals[0])+'</span>　<span class="right">右 '+txt(vals[1])+'</span>';
    return txt(vals[0]);
  }
  const axes={speed:[0,7],height:[0,1.6],spin:[-240,330],knee:[0,160],blade:[0,13],air:[0,1.8],quality:[0,1],roll:[-80,80],edge:[0,2]};
  class Strip{
    constructor(){
      this.canvas=$('cursor');
      this.t0=0;this.t1=this.duration=d.profile.duration;
      this.pressed=null;this.focus=null;this.follow=false;
      this.controls();this.mapControl();
      this.data=new Map();
      for(const name in axes){
        const prev=s.metric;s.metric=name;
        const q=Array.from(a.ids,(f,j)=>values(a.take[j],j));
        const all=q.flat().filter(Number.isFinite);
        if(name!=='edge'&&all.length){
          const [lo,hi]=axes[name];
          axes[name]=[Math.min(lo,Math.floor(Math.min(...all))),Math.max(hi,Math.ceil(Math.max(...all)))];
        }
        this.data.set(name,q);s.metric=prev;
      }
      on('frame',()=>{this.cursor();this.map();});
      on('resize',()=>{this.paint();this.map();});
      on('chart',()=>this.paint());
      on('focusRange',(start,end)=>{
        const left=a.ts[start],right=a.ts[end];
        this.range((left+right)*.5,Math.min(this.duration,Math.max(3.6,(right-left)*1.42)));
      });
      this.paint();this.map();
    }
    range(mid,span){
      const w=clamp(span,Math.min(.8,this.duration),this.duration);
      const l=clamp(mid-w*.5,0,this.duration-w);
      this.t0=l;this.t1=l+w;this.paint();
    }
    zoom(factor,at){
      const w=this.t1-this.t0;
      if(!Number.isFinite(at))at=a.ts[s.f];
      if(at<this.t0||at>this.t1)at=(this.t0+this.t1)*.5;
      const dst=clamp(w*factor,Math.min(.8,this.duration),this.duration);
      this.range(at+(dst*.5-dst*(at-this.t0)/w),dst);
    }
    x(t){return this.left+(t-this.t0)/(this.t1-this.t0)*this.px;}
    y(v){return this.bottom-(v-this.min)/(this.max-this.min)*(this.bottom-this.top);}
    time(x){return this.t0+clamp((x-this.left)/this.px,0,1)*(this.t1-this.t0);}
    paint(){
      const el=$('graph');
      if(el.clientWidth<1||!this.data.size)return;
      const [g,w,h]=canvas2d(el);
      this.width=w;this.height=h;
      const span=this.t1-this.t0;
      const [min,max]=axes[s.metric];
      Object.assign(this,{left:w<640?25:34,top:h<76?18:25,bottom:h-19,min,max});
      this.px=w-this.left-14;
      const edge=s.metric==='edge';
      const ticks=s.metric==='spin'?[min,0,max]:edge?[.5,1.5]:[min,(max+min)/2,max];
      g.font='11px "Segoe UI",sans-serif';g.textBaseline='middle';g.textAlign='right';
      for(const v of ticks){
        const y=Math.round(this.y(v))+.5;
        g.strokeStyle='#263646';g.lineWidth=1;
        if(!edge)line(g,this.left,y,this.px+this.left,y);
        g.fillStyle=edge?colors[v<1?1:0]:'#8ca1b1';
        if(h>82||v===min||v===max||edge)g.fillText(edge?(v<1?'右':'左'):String(+fixed(v,1)),this.left-8,y);
      }
      const step=[.1,.2,.5,1,2,5,10,15,20,30,45,60,120,180,300,600,900,1800,3600].find(v=>v>=span/(this.px/(span<5?80:73)))||3600;
      g.textAlign='center';
      for(let t=Math.ceil(this.t0/step)*step;t<=this.t1+.0001;t+=step){
        const x=Math.round(this.x(t))+.5;
        g.strokeStyle='#23313d';line(g,x,this.top-2,x,this.bottom);
        g.fillStyle='#90a1b2';g.fillText(clock(t,step<1?1:0),clamp(x,23,w-23),h-6);
      }
      const started=s.begin!==0||s.end!==s.latest;
      if(started){
        const left=clamp(this.x(a.ts[s.begin]),this.left,w),right=clamp(this.x(a.ts[s.end]),this.left,w);
        g.fillStyle=s.loop?'#8df6c810':'#8dabb40d';g.fillRect(left,this.top,right-left,this.bottom-this.top);
        for(const [idx,name] of [[s.begin,'A'],[s.end,'B']]){
          const x=this.x(a.ts[idx]);
          if(x<this.left||x>w)continue;
          g.strokeStyle=s.loop?'#8adabb':'#6b8090';g.lineWidth=1;
          line(g,x,this.top,x,this.bottom);
          g.fillStyle=g.strokeStyle;g.fillText(name,clamp(x+6,this.left+3,w-8),this.top+6);
        }
      }
      this.hits=[];
      const j0=clamp(a.idx[nearest(this.t0)]-1,0,a.ids.length-1);
      const j1=Math.min(a.ids.length,a.idx[nearest(this.t1)]+2);
      const data=this.data.get(s.metric);
      g.save();g.beginPath();g.rect(this.left-.5,this.top-2,this.px+1,this.bottom-this.top+4);g.clip();
      const p2=['roll','blade','edge','knee','air','quality'].includes(s.metric);
      for(let v=0;v<(p2?2:1);v++){
        const tone=p2?colors[v]:'#71dbbd';
        let grad=g.createLinearGradient(0,this.top,0,this.bottom);
        grad.addColorStop(0,tone+(p2?'25':'56'));grad.addColorStop(1,tone+'04');
        let prev=null,begin=null,use=0;
        const finish=()=>{
          if(begin===null)return;
          g.strokeStyle=tone;g.lineWidth=p2?1.25:1.65;g.stroke();
          if(min>=0&&!p2){
            g.lineTo(prev,this.bottom);g.lineTo(begin,this.bottom);g.closePath();g.fillStyle=grad;g.fill();
          }
          begin=null;
        };
        for(let j=j0;j<j1;j++){
          const x=this.x(a.ts[a.ids[j]]),val=data[j][v];
          if(!Number.isFinite(val)){finish();continue;}
          if(edge){
            const r=this.x(a.ts[a.ids[j+1]]??this.duration);
            const height=(this.bottom-this.top)/2;
            g.fillStyle=edgeColors[val];g.fillRect(x,this.top+height*v+1,Math.max(.8,r-x+.2),height-2);
            const test=a.edgeState?.[a.take[j]*2+v];
            if(test>0&&test<3){
              g.fillStyle='#ffdf72';g.fillRect(x,this.top+height*(v+1)-4,Math.max(1,r-x),3);
            }
            continue;
          }
          const y=this.y(val);
          if(begin===null){g.beginPath();g.moveTo(x,y);begin=x;}
          else g.lineTo(x,y);
          prev=x;
        }
        finish();
      }
      g.restore();
      // A separate lane for long events, tiny point indicators for footwork.
      const lane=this.top-6,mid=lane/2+2;
      for(const e of events){
        if(e.end_pts_s<this.t0||e.start_pts_s>this.t1)continue;
        const x=clamp(this.x(e.start_pts_s),this.left,this.left+this.px);
        const y=clamp(this.x(e.end_pts_s),this.left,this.left+this.px);
        const hue=badge[e.category];
        if(y-x>=9)pill(g,x,2,y-x,lane,4,hue+'28');
        g.fillStyle=hue+'64';g.fillRect(x,this.top,Math.max(1,y-x),1.5);
      }
      let previousEnd=-1;
      const hits=[];
      for(const e of events){
        if(e.end_pts_s<this.t0||e.start_pts_s>this.t1)continue;
        const x=clamp(this.x((e.start_pts_s+e.end_pts_s)*.5),this.left,this.left+this.px);
        const color=badge[e.category];
        const name=e.code,tw=g.measureText(name).width+12;
        const l=clamp(x-tw/2,Math.max(this.left-4,previousEnd+3),this.left+this.px-tw);
        const crowd=l<previousEnd+1||l>x+9;
        const left=clamp(this.x(e.start_pts_s),this.left,this.left+this.px);
        const right=clamp(this.x(e.end_pts_s),this.left,this.left+this.px);
        if(!crowd){
          pill(g,l,2,tw,lane,4,'#1b2b38');pill(g,l,2,tw,lane,4,color+'2a');
          g.fillStyle=color;g.font='600 11px "Segoe UI",sans-serif';g.fillText(name,l+tw/2,mid);
          previousEnd=l+tw;
          hits.push({x:l,y:l+tw,e});
        }else{dot(g,x,mid,2.8,color);hits.push({x:x-4,y:x+4,e});}
        this.hits.push({x:left,y:right,e});
      }
      this.hits=[...hits,...this.hits];
      if(span<65){
        for(const k of steps){
          if(k.focus_pts_s<this.t0||k.focus_pts_s>this.t1)continue;
          const x=this.x(k.focus_pts_s);
          dot(g,x,this.top,2.1,k.side==='L'?colors[0]:colors[1]);
          this.hits.unshift({x:x-3,y:x+3,e:k,foot:true});
        }
      }
      $('chartFull').textContent=span>this.duration-.01?'全程':Math.round(this.duration/span)+'×';
      this.cursor(true);
    }
    cursor(fresh=false){
      if(!this.width)return;
      const time=a.ts[s.f];
      if(!fresh&&!this.pressed&&(time>this.t1||time<this.t0)){
        this.range(time,this.t1-this.t0);return;
      }
      const [g,w,h]=canvas2d(this.canvas);
      const x=this.x(time);
      this.canvas.setAttribute('aria-valuenow',s.f);
      this.canvas.setAttribute('aria-valuetext',clock(time,3));
      $('cursorValue').innerHTML=label(s.u,s.j);
      if(this.pressed?.selection){
        const {x0,x1}=this.pressed;
        g.fillStyle='#74dfbf33';g.fillRect(x0,2,x1-x0,this.bottom);
      }
      if(x<this.left-1||x>w)return;
      g.lineWidth=1.34;g.strokeStyle='#e6f9ffdb';line(g,x,0,x,this.bottom+2);
      g.fillStyle='#eefcfd';g.beginPath();g.moveTo(x-4.6,0);g.lineTo(x+4.6,0);g.lineTo(x,6);g.closePath();g.fill();
      if(s.metric==='edge')return;
      const v=values(s.u,s.j);
      for(let i=0;i<v.length;i++)if(Number.isFinite(v[i])){
        dot(g,x,this.y(v[i]),4.2,'#09171f');dot(g,x,this.y(v[i]),3,v.length>1?colors[i]:'#94f5d5');
      }
    }
    hit(x,y){
      return this.hits.find(h=>x>=h.x&&x<=h.y&&(h.foot?Math.abs(this.top-y)<4:y<this.top-1))?.e;
    }
    controls(){
      const p=this.canvas,b=$('bubble');
      p.setAttribute('aria-valuemax',s.latest);
      const relative=ev=>{const r=p.getBoundingClientRect();return [ev.clientX-r.left,ev.clientY-r.top];};
      const seek=x=>Ice.media.seek(nearest(this.time(x)));
      const hide=()=>b.hidden=true;
      p.addEventListener('pointerdown',ev=>{
        const [x,y]=relative(ev),item=this.hit(x,y);
        hide();
        if(item&&!ev.shiftKey){emit('event',item);return;}
        p.setPointerCapture(ev.pointerId);
        this.pressed={x0:x,x1:x,selection:ev.shiftKey};
        Ice.media.pause(false);
        if(!ev.shiftKey)seek(x);
      });
      p.addEventListener('pointermove',ev=>{
        const [x,y]=relative(ev);
        if(this.pressed){
          this.pressed.x1=x;
          if(!this.pressed.selection){
            this.pendingX=x;
            if(!this.defer)this.defer=requestAnimationFrame(()=>{
              this.defer=null;if(this.pressed)seek(this.pendingX);
            });
          }else this.cursor();
          return;
        }
        const f=nearest(this.time(x)),j=a.idx[f],u=a.take[j];
        const item=this.hit(x,y);
        p.style.cursor=item?'pointer':'crosshair';
        b.innerHTML=item?'<b>'+esc(item.code||item.id)+'　'+esc(item.label)+'</b><br>'+clock(item.start_pts_s)+' – '+clock(item.end_pts_s):
          '<b>'+clock(a.ts[f],3)+'</b>　#'+f+'<br>'+label(u,j);
        b.hidden=false;b.style.left=clamp(x-b.offsetWidth*.5,0,this.width-b.offsetWidth)+'px';
      });
      p.addEventListener('pointerup',ev=>{
        if(!this.pressed)return;
        const {x0,selection}=this.pressed;
        const x=relative(ev)[0];this.pressed=null;
        if(selection&&Math.abs(x-x0)>2){
          Ice.setLoop(nearest(this.time(x0)),nearest(this.time(x)),true);
          Ice.media.seek(s.begin);
        }else seek(x);
        this.cursor();
      });
      p.addEventListener('pointercancel',()=>{this.pressed=null;this.cursor();});
      p.addEventListener('pointerleave',hide);
      p.addEventListener('wheel',ev=>{
        ev.preventDefault();hide();
        if(ev.shiftKey)this.range((this.t0+this.t1)*.5+Math.sign(ev.deltaY)*(this.t1-this.t0)*.12,this.t1-this.t0);
        else this.zoom(ev.deltaY>0?1.4:.72,this.time(relative(ev)[0]));
      },{passive:false});
      $('metric').onchange=ev=>{s.metric=ev.target.value;this.paint();};
      $('chartIn').onclick=()=>this.zoom(.46);
      $('chartOut').onclick=()=>this.zoom(2.18);
      $('chartFull').onclick=()=>this.range(.5*this.duration,this.duration);
      on('metric',name=>{s.metric=$('metric').value=name;this.paint();});
    }
    map(){
      const el=$('map');
      if(!el.clientWidth)return;
      const [g,w,h]=canvas2d(el,2);
      const [W,H,R]=d.dim;
      const sx=(w-4)/W,sy=(h-4)/H;
      const x=i=>w*.5+a.center[2*i]*sx,y=i=>h*.5-a.center[2*i+1]*sy;
      g.lineWidth=1;g.strokeStyle='#839eaf8a';g.fillStyle='#101e2b';
      g.beginPath();g.roundRect(2,2,w-4,h-4,Math.min(sx,sy)*R);g.fill();g.stroke();
      g.strokeStyle='#55718057';
      line(g,w/2,2,w/2,h-2);line(g,2,h/2,w-2,h/2);
      const trace=(from,to,color,sw)=>{
        g.lineWidth=sw;g.strokeStyle=color;g.lineJoin='round';g.beginPath();
        let line=false;for(let i=from;i<=to;i++){
          if(!a.good[i]||!a.approx[i]){line=false;continue;}
          if(line)g.lineTo(x(i),y(i));else g.moveTo(x(i),y(i));line=true;
        }
        g.stroke();
      };
      trace(0,a.frames.length-1,'#879bab69',.95);
      trace(0,s.u,'#84c7bd9e',1.03);
      trace(Math.max(0,s.u-Math.round(4*d.fps)),s.u,'#71e8c7',2.05);
      dot(g,x(s.u),y(s.u),6.7,'#76e6c837');dot(g,x(s.u),y(s.u),4,'#071b24');
      dot(g,x(s.u),y(s.u),3.1,'#8effd7');
    }
    mapControl(){
      $('map').onclick=ev=>{
        const el=ev.currentTarget,r=el.getBoundingClientRect();
        const x=(ev.clientX-r.left-r.width*.5)*d.dim[0]/(r.width-4),y=(r.height*.5-ev.clientY+r.top)*d.dim[1]/(r.height-4);
        let best=1.e8,u=s.u;
        for(let i=0;i<a.frames.length;i++){
          if(!a.good[i]||!a.approx[i])continue;
          const diff=Math.hypot(x-a.center[i*2],y-a.center[i*2+1])+.24*Math.min(1,Math.abs(i-s.u)/400);
          if(diff<best){u=i;best=diff;}
        }
        Ice.media.pause(false);Ice.media.seek(original(u));
      };
    }
  }
  Ice.Strip=Strip;
})();
