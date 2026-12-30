/* Canvas 2D fallback for remote desktops and browsers without WebGL. It uses
   the same perspective orbit and 3D data. No surface mesh in this fallback. */
(() => {
  'use strict';
  if(!window.THREE||!Ice.Stage)return;
  const {s,d,a,$,on,emit,canvas2d,project}=Ice;
  const {V,read,sub,lerp}=Ice.model;
  const T=window.THREE;
  class Fallback {
    constructor(){
      this.el=$('backup');this.cam=new T.PerspectiveCamera(33,1,.012,420);
      this.cam.up.set(0,0,1);
      this.body={};
      this.ext=new Float32Array(a.frames.length*2);
      for(let i=0;i<a.frames.length;i++){this.ext[2*i]=.916;this.ext[2*i+1]=2.04;}
      for(const k of ['reset','aim','controls','compass'])this[k]=Ice.Stage.prototype[k];
      this.reset(false);this.controls();
      on('frame',()=>this.render());on('resize',()=>this.resize());on('render',()=>this.render());
      on('camera',type=>{s.cam=type;this.reset();});
      on('reset',()=>this.reset());
      this.resize();
    }
    resize(){this.w=this.el.clientWidth;this.h=this.el.clientHeight;this.render();}
    render(){
      if(!this.w||!this.h||s.mode==='source')return;
      const {j,u}=s,ok=a.valid[j],fusion=s.mode==='fusion';
      const [g,w,h]=canvas2d(this.el);
      const b=this.body;
      const P=b.p=Array.from({length:25},(_,i)=>read(a.xyz,25*j+i));
      b.chest=lerp(P[5],P[6],.5);b.pelvis=lerp(P[11],P[12],.5);b.hd=lerp(P[3],P[4],.5);
      b.fwd=[];b.steel=[];b.shoeUp=[];
      for(let i=0;i<2;i++){
        b.fwd.push(read(a.fwd,2*j+i));b.shoeUp.push(read(a.up,2*j+i));
        b.steel.push(Array.from({length:5},(_,k)=>read(a.steel,10*j+i*5+k)));
      }
      this.aim();this.cam.updateMatrixWorld(true);this.compass();
      this.el.style.opacity=fusion?s.opacity:1;
      const px=world=>{
        if(this.movie){
          const k=Math.min(w/1920,h/1080);
          const uv=project(j,world.x,world.y,world.z);
          return uv?[w*.5+(uv[0]-960)*k,h*.5+(uv[1]-540)*k]:null;
        }
        const p=world.clone().project(this.cam);
        return p.z>=1||p.z< -1?null:[(p.x+1)*.5*w,(1-p.y)*.5*h];
      };
      const line=(p,q,c,width)=>{
        if(!p||!q)return;
        g.beginPath();g.moveTo(...p);g.lineTo(...q);g.strokeStyle=c;g.lineWidth=width;g.stroke();
      };
      const sphere=(p,r,c)=>{
        if(!p)return;g.beginPath();g.fillStyle=c;g.arc(...p,r,0,Math.PI*2);g.fill();
      };
      if(!fusion){
        const grad=g.createLinearGradient(0,0,0,h);
        grad.addColorStop(0,'#a8c6d9');grad.addColorStop(.74,'#eff8fc');grad.addColorStop(1,'#d5e8ef');
        g.fillStyle=grad;g.fillRect(0,0,w,h);
        if(ok||a.visible?.[u]){
          const [W,H,R]=d.dim;
          const path=Ice.rink.perimeter(W,H,R).map(([x,y])=>px(V(x,y,0)));
          for(let i=1;i<path.length;i++)line(path[i-1],path[i],'#739aaa',1.8);
          if(s.grid)for(let axis=0;axis<2;axis++){
            const X=(axis?H:W)/2,Y=(axis?W:H)/2;
            for(let i=Math.ceil(-X);i<=X;i++){
              const r=Y-R+Math.sqrt(Math.max(0,R**2-Math.max(0,Math.abs(i)-X+R)**2));
              let prev=null;
              for(let t=-r;t<=r;t+=.5){
                const xy=px(axis?V(t,i,0):V(i,t,0));
                line(prev,xy,i%5?'#7597b336':'#769bbd73',.9);prev=xy;
              }
            }
          }
          if(s.path!=='off')for(let i=s.cam==='rink'?1:Math.max(1,u-120);i<=u;i++){
            if(!a.good[i-1]||!a.good[i])continue;
            line(px(V(a.center[i*2-2],a.center[i*2-1],0)),px(V(a.center[i*2],a.center[i*2+1],0)),'#008d86',2.5);
          }
        }
      }
      if(fusion&&!ok){Ice.variants.world(this);return;}
      const factor=this.movie?Math.min(w/1920,h/1080)*a.cameras[j*14+12]/this.range:h/this.range/ .593;
      const list=[];
      const part=(x,y,c,r)=>{
        list.push({p:px(x),q:px(y),r:Math.max(1,r*factor),c,dist:this.cam.position.distanceToSquared(lerp(x,y,.5))});
      };
      const full=ok||a.visible?.[u]||a.localBody?.[j];
      const c='#263b50';
      part(b.hd,b.chest,c,.035);
      part(P[5],P[6],c,.024);
      if(full){part(b.pelvis,b.chest,c,.039);part(P[11],P[12],c,.028);}
      part(b.hd,b.hd,c,.122);part(b.hd,P[0],'#8b5143',.025);
      for(const side of [0,1]){
        const col=side===0?'#d8462c':'#006d9c';
        for(const i of (full?[5,7,11,13]:[5,7]))part(P[i+side],P[i+2+side],col,i>9?.031:.022);
        if(full){
          const skate=b.steel[side];
          for(const k of [0,4])part(P[15+side],skate[k],col,.011);
          part(skate[0],skate[4],c,.014);
        }
        for(const [k,t] of Ice.fingers)part(read(a.hands,42*j+side*21+k),read(a.hands,42*j+side*21+t),col,.004);
      }
      g.lineCap='round';
      for(const item of list.sort((l,r)=>r.dist-l.dist)){
        line(item.p,item.q,item.c,item.r);sphere(item.q,item.r*.59,item.c);
      }
      Ice.variants.world(this);
    }
  }
  Ice.Fallback=Fallback;
})();
