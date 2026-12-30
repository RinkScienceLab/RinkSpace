/* Ribbons on the ice are contact hypotheses. A break is a lift or an
   observation gap. The centre path uses a separate, smoothed time series. */
(() => {
  'use strict';
  const T=window.THREE;if(!T)return;
  const {a,d,s,mix,clamp}=Ice;
  const {V,basic,object,read,norm,sub,rodGeo,sphereGeo,Batch}=Ice.model;
  class Ribbon {
    constructor(parent,side){
      this.side=side;
      const h=this.geo=new T.BufferGeometry();
      this.pos=new Float32Array(a.frames.length*2*3);
      this.c=new Float32Array(a.frames.length*2*4);
      h.setAttribute('position',new T.BufferAttribute(this.pos,3).setUsage(T.DynamicDrawUsage));
      h.setAttribute('color',new T.BufferAttribute(this.c,4).setUsage(T.DynamicDrawUsage));
      this.obj=object(parent,h,basic(0xffffff,{vertexColors:true,transparent:true,depthWrite:false,side:T.DoubleSide}));
      this.obj.renderOrder=3;this.obj.frustumCulled=false;
      const indices=[];
      const ok=i=>a.good[i]&&a.approx[i]&&(side<0||a.touch[2*i+side]);
      for(let i=0;i<a.frames.length-1;i++){
        if(ok(i)&&ok(i+1))indices.push(2*i,2*i+1,2*i+2,2*i+2,2*i+1,2*i+3);
      }
      h.setIndex(indices);
      this.all=new Uint32Array(indices);
      this.dirs=new Float32Array(4*a.frames.length);
      for(let i=0;i<a.frames.length;i++){
        const get=n=>{
          const j=clamp(n,0,a.frames.length-1);
          return side>=0?[a.tip[6*j+side*3],a.tip[6*j+side*3+1]]:[a.center[2*j],a.center[2*j+1]];
        };
        const [x,y]=get(i),[x0,y0]=get(i-1),[x1,y1]=get(i+1);
        const dx=x1-x0,dy=y1-y0,l=Math.max(1e-6,Math.hypot(dx,dy));
        this.dirs.set([x,y,-dy/l,dx/l],4*i);
      }
      this.tint=new T.Color(side===0?0xe85b36:0x007bb1);
      this.slow=new T.Color(0x1556a4);
      this.medium=new T.Color(0x00998d);
      this.fast=new T.Color(0xe05e26);
    }
    update(u,mode,far,scale){
      const path=this.side<0,all=mode==='all';
      this.obj.visible=mode!=='off'&&(path?far||all||mode==='centre':mode!=='centre'&&(!far||!all));
      if(!this.obj.visible)return;
      const first=all||far?0:Math.max(0,u-Math.round(d.fps*(path?5.2:3.7)));
      const end=all?a.frames.length-1:u;
      const width=clamp(scale,.6,8)*(path?(far?.029:.015):.0088);
      const fade=Math.max(1,end-first);
      const col=new T.Color();
      for(let i=first;i<=end;i++){
        const k=i*4;
        const x=this.dirs[k],y=this.dirs[k+1],nx=this.dirs[k+2],ny=this.dirs[k+3];
        const alpha=all?(i>u?.24:.69):far?.8:clamp((i-first)/fade*1.65,.0,1)*.92;
        if(path){
          const t=clamp(a.speed[i]/Math.max(.001,d.report.metrics.peak_speed_mps),0,1);
          if(t<.54)col.copy(this.slow).lerp(this.medium,t/.54);
          else col.copy(this.medium).lerp(this.fast,(t-.54)/.46);
        }else col.copy(this.tint);
        for(let q=0;q<2;q++){
          const w=width*(q?1:-1);
          const v=2*i+q;
          this.pos[v*3]=x+nx*w;this.pos[v*3+1]=y+ny*w;this.pos[v*3+2]=.0038+this.side*.0004;
          col.toArray(this.c,v*4);this.c[v*4+3]=alpha;
        }
      }
      let i=0,n=this.all.length;
      while(i<n&&this.all[i]<2*first)i+=6;
      while(n>i&&this.all[n-1]>=2*end+2)n-=6;
      this.geo.setDrawRange(i,Math.max(0,n-i));
      for(const attr of [this.geo.attributes.position,this.geo.attributes.color]){
        attr.clearUpdateRanges?.();
        attr.addUpdateRange?.(2*first*attr.itemSize,2*(end-first+1)*attr.itemSize);
        attr.needsUpdate=true;
      }
    }
  }
  class Trails {
    constructor(scene,foreground){
      this.group=new T.Group();scene.add(this.group);
      this.ribbons=[-1,0,1].map(n=>new Ribbon(this.group,n));
      this.cue=new T.Group();foreground.add(this.cue);
      const m=basic(0xffffff,{transparent:true,depthWrite:false,opacity:.98,depthTest:false});
      // The optional centre marker belongs above the body. An elevated
      // skate, on the other hand, can pass behind the face or the near leg.
      this.centreDots=new Batch(this.cue,sphereGeo,m,3);
      this.centreLinks=new Batch(this.cue,rodGeo,m,80);
      this.centreDots.mesh.renderOrder=58;this.centreLinks.mesh.renderOrder=56;
      this.bladeMaterial=m.clone();
      this.dots=new Batch(this.cue,sphereGeo,this.bladeMaterial,12);
      this.links=new Batch(this.cue,rodGeo,this.bladeMaterial,16);
      this.dots.mesh.renderOrder=57;this.links.mesh.renderOrder=55;
      this.mark=new T.Group();this.group.add(this.mark);
      for(const [radius,col] of [[.695,0xf4ffff],[.49,0x084354],[.309,0x34e7c0]]){
        const o=object(this.mark,new T.CircleGeometry(radius,40),basic(col,{transparent:true,depthTest:false,depthWrite:false}));
        o.renderOrder=65-Math.round(radius*10);
      }
    }
    update(body,range){
      const {j,u}=s;
      this.group.visible=this.cue.visible=!!a.valid[j];
      if(!this.group.visible)return;
      const far=range>14;
      for(const track of this.ribbons)track.update(u,s.path,far,range/3.9);
      this.mark.visible=far;
      if(far){
        this.mark.position.copy(body.pelvis);
        this.mark.position.z=.025;
        this.mark.scale.setScalar(clamp(range/58,.27,2.4));
      }
      const boot=s.cam==='left'||s.cam==='right'||s.cam==='feet';
      this.bladeMaterial.depthTest=s.model==='figure'&&s.cam!=='left'&&s.cam!=='right';
      const showSkates=s.limbs||boot;
      const dots=this.dots,links=this.links;
      dots.start();links.start();
      const legColors=[0xe95435,0x007bb0];
      if(showSkates&&!far){
        for(let side=0;side<2;side++){
          if((s.cam==='left'&&side===1)||(s.cam==='right'&&side===0))continue;
          const r=body.steel[side],c=legColors[side];
          const size=boot?.0036:.0052;
          for(let k=1;k<r.length;k++)links.link(r[k-1],r[k],size,c);
          dots.ball(r[0],size*1.6,c);dots.ball(r[4],size*2.25,c);
          if(boot||s.showArrows){
            const g=r[2],v=body.fwd[side],up=body.shoeUp[side];
            const tip=g.clone().addScaledVector(v,.205);
            links.link(g,tip,.0024,c);dots.ball(tip,.004,c);
            const lateral=V().crossVectors(up,v);
            for(const sign of [-1,1]){
              const x=tip.clone().addScaledVector(v,-.028).addScaledVector(lateral,.011*sign);
              links.link(tip,x,.0027,c);
            }
            links.link(g,g.clone().addScaledVector(up,.201),.00146,c);
            if(a.touch[2*u+side]){
              let low=r[0];for(const q of r)if(q.z<low.z)low=q;
              dots.ball(low,.0056,0xffca38);
            }
          }
        }
      }
      dots.done();links.done();
      this.centreDots.mesh.visible=this.centreLinks.mesh.visible=s.showCentre&&!far;
      if(s.showCentre&&!far){
        const dots=this.centreDots,links=this.centreLinks;
        dots.start();links.start();
        const g=read(a.root,u);
        dots.ball(g,.024,0x082339);dots.ball(g,.017,0xffd26e);
        for(let z=.008;z<g.z;z+=.046)links.link(V(g.x,g.y,z),V(g.x,g.y,z+.024),.0031,0x204969);
        const v=V(a.velocity[2*u],a.velocity[2*u+1],0),k=V(g.x,g.y,.014);
        links.link(k,k.clone().addScaledVector(v,.115),.0058,0x106b66);
        dots.ball(k,.014,0x106b66);
        dots.done();links.done();
      }
    }
  }
  Ice.Trails=Trails;
})();
