/* Orbit, pan, rink overview, calibrated broadcast match and the transparent
 * mesh overlay. The source camera includes the same radial model as Python. */
(() => {
  'use strict';
  const T=window.THREE;if(!T)return;
  const {a,d,s,$,on,emit,clamp,rad,canvas2d}=Ice;
  const {Body,V,read,norm,cross,sub}=Ice.model;
  const PI=Math.PI;
  // Track the vertical extent over a short time window. The camera can move
  // with the centroid without amplifying every fingertip displacement.
  function framing(){
    const n=a.frames.length,v=new Float32Array(n*2);
    for(let u=0;u<n;u++){
      const f=a.frames[u];if(f<0){v.set(v.subarray((u-1)*2,u*2),u*2);continue;}
      const j=a.idx[f];let lo=4,hi=-4;
      const include=(array,begin,count,r)=>{
        for(let k=begin;k<begin+count;k++){
          const z=array[k*3+2];lo=Math.min(lo,z-r);hi=Math.max(hi,z+r);
        }
      };
      include(a.xyz,j*25,5,.12);include(a.xyz,j*25+5,12,.053);
      include(a.steel,j*10,10,.001);include(a.hands,j*42,42,.014);
      v[u*2]=Math.max(0,lo);v[u*2+1]=hi;
    }
    const ext=new Float32Array(n*2),span=Math.max(1,Math.round(.44*d.fps));
    for(let u=0;u<n;u++){
      let h=0,l=5;
      for(let i=Math.max(0,u-span);i<=Math.min(n-1,u+span);i++){
        if(!(a.visible?.[i]??a.good[i]))continue;
        const t=(u-i)/d.fps;
        h=Math.max(h,v[2*i+1]-.97*t*t);
        l=Math.min(l,v[2*i]+1.22*t*t);
      }
      ext[u*2]=clamp((l+h)*.5,.64,1.24);
      ext[u*2+1]=clamp(h-l,1.36,2.04);
    }
    return ext;
  }
  class Stage {
    constructor(){
      this.el=$('stage');
      this.gfx=new T.WebGLRenderer({canvas:this.el,alpha:true,antialias:true,powerPreference:'high-performance'});
      this.gfx.autoClear=false;
      this.scene=new T.Scene();this.figure=new T.Scene();
      this.cam=new T.PerspectiveCamera(33,1,.012,175);this.cam.up.set(0,0,1);
      this.body=new Body(this.figure);
      this.rink=new Ice.rink.Rink(this.scene,this.figure);
      this.trails=new Ice.Trails(this.scene,this.figure);
      this.ext=framing();this.smooth=V();
      this.reset(false);this.radial();this.controls();
      on('render',()=>this.render());
      on('frame',()=>this.render());
      on('camera',type=>{s.cam=type;this.reset();});
      on('reset',()=>this.reset());
      on('resize',()=>this.resize());
      this.el.addEventListener('webglcontextlost',e=>{e.preventDefault();emit('notice','图形设备暂时不可用，等待恢复');});
      this.el.addEventListener('webglcontextrestored',()=>this.resize());
      this.resize();
    }
    resize(){
      const w=this.el.clientWidth,h=this.el.clientHeight;
      if(!w||!h)return;
      this.w=w;this.h=h;
      const ratio=Math.min(2,devicePixelRatio||1,Math.sqrt(3200000/(w*h)));
      const W=Math.round(w*ratio),H=Math.round(h*ratio);
      if(this.el.width!==W||this.el.height!==H)this.gfx.setSize(W,H,false);
      this.render();
    }
    reset(paint=true){
      this.p={yaw:rad(25),tilt:rad(14),zoom:1,offset:V(),lock:true};
      if(s.cam==='rink')Object.assign(this.p,{yaw:0,tilt:rad(71)});
      if(s.cam==='top')Object.assign(this.p,{yaw:0,tilt:PI/2-.0001});
      if(s.cam==='left'||s.cam==='right')Object.assign(this.p,{yaw:rad(s.cam==='left'?-67:67),tilt:rad(8)});
      if(s.cam==='feet')Object.assign(this.p,{yaw:.33,tilt:.32});
      if(s.cam==='side')Object.assign(this.p,{yaw:PI/2,tilt:rad(6)});
      if(paint)this.render();
    }
    aim(){
      const {p,cam,body,w,h}=this;
      const {u,j}=s;
      const ok=!!a.valid[j],aspect=w/h;
      const matched=s.mode==='fusion'||s.cam==='broadcast';
      this.movie=matched&&ok;
      cam.clearViewOffset();cam.fov=33;cam.aspect=aspect;cam.near=.012;
      if(this.movie){
        const i=14*j,m=a.cameras;
        cam.position.fromArray(m,i);
        const x=V().fromArray(m,i+3),y=V().fromArray(m,i+6).negate(),z=V().fromArray(m,i+9).negate();
        cam.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(x,y,z));
        cam.fov=2*Math.atan(540/m[i+12])*180/PI;
        cam.aspect=16/9;cam.updateProjectionMatrix();
        this.range=cam.position.distanceTo(body.pelvis);this.scale=4;
        return;
      }
      let target=read(a.follow,u),dist=3.87;
      target.z=this.ext[2*u];
      const height=this.ext[2*u+1];
      let yaw=p.yaw,tilt=p.tilt;
      let offsetX=s.mode==='inset'&&aspect>1.18?.079:0;
      const pad=1.36;
      const ht=height*pad;
      const fit=2*Math.tan(rad(cam.fov*.5));
      dist=Math.max(ht/fit,1.94/aspect/fit);
      if(!a.visible?.[u]&&!ok&&a.localBody?.[j]){
        target=body.pelvis.clone().lerp(body.chest,.36);
        dist=Math.max(1.86/fit,2.08/aspect/fit);
      }else if(!ok&&!a.visible?.[u]){
        target=body.chest.clone().lerp(body.hd,.37);
        dist=Math.max(1.18/fit,1.70/aspect/fit);
      }else if(s.cam==='rink'){
        target=V(0,0,0);
        const inset=s.mode==='inset'&&w>580;
        const horizontal=(Math.abs(Math.cos(yaw))*d.dim[0]+Math.abs(Math.sin(yaw))*d.dim[1])/aspect/(inset?.73:1);
        const vertical=(Math.abs(Math.sin(yaw))*d.dim[0]+Math.abs(Math.cos(yaw))*d.dim[1])*Math.sin(tilt);
        dist=(Math.max(horizontal,vertical)/fit*1.07)+Math.cos(tilt)*16;
        cam.near=.2;cam.far=420;
        offsetX=inset?.127:0;
      }else if(s.cam==='top'){
        dist=8.4;
        target.z=.22;
      }else if(s.cam==='feet'){
        const L=body.steel[0][2],R=body.steel[1][2];
        target=L.clone().lerp(R,.5);target.z+=.147;
        dist=Math.max(1.17,1.35*L.distanceTo(R)/Math.min(1.25,aspect)+.49);
        dist/=fit;
      }else if(s.cam==='left'||s.cam==='right'){
        const side=s.cam==='left'?0:1;
        const f=body.fwd[side];
        target=body.steel[side][2].clone().addScaledVector(body.shoeUp[side],.102);
        dist=Math.max(.72,.69/aspect);
        if(p.lock)yaw+=Math.atan2(f.x,-f.y);
      }
      const range=dist*p.zoom;
      target.add(p.offset);
      const flat=range*Math.cos(tilt);
      cam.position.set(Math.sin(yaw)*flat,-Math.cos(yaw)*flat,Math.sin(tilt)*range);
      cam.position.add(target);
      cam.position.z=Math.max(.035,cam.position.z);
      cam.lookAt(target);
      // Positive view offset moves the athlete clear of the inset video.
      cam.setViewOffset(w,h,w*offsetX,h*(s.cam==='rink'?-.007:-.026),w,h);
      cam.updateProjectionMatrix();
      this.range=range;this.scale=range;
    }
    radial(){
      const pass=this.output=new T.Scene();
      this.flatCam=new T.OrthographicCamera(-1,1,1,-1,0,1);
      this.temp=new T.WebGLRenderTarget(1280,720,{samples:2});
      const vals=this.vals={image:{value:this.temp.texture},k:{value:0},fit:{value:new T.Vector2()}};
      const shade=new T.ShaderMaterial({uniforms:vals,depthTest:false,depthWrite:false,transparent:true,
        vertexShader:'varying vec2 st; void main(){st=uv;gl_Position=vec4(position.xy,0.,1.);}',
        fragmentShader:[
          'uniform sampler2D image; uniform float k; uniform vec2 fit; varying vec2 st;',
          'void main(){vec2 u=(st-.5)*fit; if(max(abs(u.x),abs(u.y))>.5)discard;',
          'vec2 px=u*vec2(1920.,1080.);vec2 v=u/(1.+k*1.e-6*dot(px,px));',
          'if(max(abs(v.x),abs(v.y))>.5)discard;',
          'gl_FragColor=texture2D(image,v+.5);',
          '#include <colorspace_fragment>',
          '}'].join('\n')});
      pass.add(new T.Mesh(new T.PlaneGeometry(2,2),shade));
    }
    renderMatch(){
      const {gfx:r,temp,cam}=this;
      const alpha=s.mode==='fusion';
      if(!this.movie){
        r.setRenderTarget(null);r.setClearColor(0,0);r.clear();return;
      }
      const w=clamp(Math.round(Math.min(this.el.width,this.el.height*16/9)),640,2000);
      temp.setSize(w,Math.round(w*9/16));
      r.setRenderTarget(temp);r.setClearColor(0,0);r.clear();
      if(!alpha)r.render(this.scene,cam);
      r.render(this.figure,cam);
      r.setRenderTarget(null);r.setClearColor(0x09151f,alpha?0:1);r.clear();
      const aspect=this.w/this.h/(16/9);
      this.vals.fit.value.set(Math.max(1,aspect),Math.max(1,1/aspect));
      this.vals.k.value=a.cameras[s.j*14+13];
      r.render(this.output,this.flatCam);
    }
    render(){
      if(!(this.w>0)||s.mode==='source'||!this.el.clientWidth)return;
      const {body,rink}=this;
      body.update(s.j);
      this.aim();
      rink.update(body,s.cam,s.j,s.u);
      this.trails.update(body,this.movie?4:this.range);
      const cue=this.trails.cue;
      if(s.mode==='fusion')cue.visible=false;
      this.el.style.opacity=s.mode==='fusion'?s.opacity:1;
      if(this.movie||s.mode==='fusion')this.renderMatch();
      else rink.draw(this.gfx,this.cam,this.body);
      Ice.variants.world(this);
      this.compass();
    }
    compass(){
      if(!$('compass')||!$('compass').clientWidth)return;
      const [g,w,h]=canvas2d($('compass'));
      const inv=this.cam.quaternion.clone().invert();
      const arms=[['X',V(1,0,0),'#fd977b'],['Y',V(0,1,0),'#75e6c4'],['Z',V(0,0,1),'#75bfff']];
      g.translate(w/2,h/2);g.lineWidth=1.65;g.textAlign='center';g.textBaseline='middle';g.font='bold 10px Segoe UI, sans-serif';
      for(const z of arms)z[1].applyQuaternion(inv);
      arms.sort((x,y)=>x[1].z-y[1].z);
      for(const [letter,p,color] of arms){
        const x=p.x*w*.274,y=-p.y*h*.274;
        g.beginPath();g.moveTo(0,0);g.lineTo(x,y);g.strokeStyle=color;g.stroke();
        g.fillStyle=color;g.fillText(letter,x*1.38,y*1.38);
      }
    }
    controls(){
      const el=this.el;
      const pointers=new Map();
      const blocked=()=>s.mode==='fusion'||s.mode==='source';
      const beginFree=()=>{
        if(s.cam==='broadcast'){
          const q=this.cam.getWorldDirection(V());
          s.cam='follow';this.reset(false);
          this.p.yaw=Math.atan2(-q.x,q.y);this.p.tilt=Math.asin(clamp(-q.z,-.15,1));emit('ui');
        }
      };
      const zoom=factor=>{
        if(blocked())return;
        beginFree();
        this.p.zoom=clamp(this.p.zoom*factor,.132,s.cam==='rink'?1.65:16);
        this.render();
      };
      const gap=()=>{
        const [p,q]=[...pointers.values()];return Math.hypot(p.x-q.x,p.y-q.y);
      };
      el.addEventListener('contextmenu',ev=>ev.preventDefault());
      el.addEventListener('pointerdown',ev=>{
        if(blocked())return;
        beginFree();el.setPointerCapture(ev.pointerId);
        pointers.set(ev.pointerId,{x:ev.clientX,y:ev.clientY});
        el.classList.add('drag');
      });
      el.addEventListener('pointermove',ev=>{
        const q=pointers.get(ev.pointerId);
        if(!q||blocked())return;
        const prev=pointers.size===2?gap():0;
        const dx=ev.clientX-q.x,dy=ev.clientY-q.y;
        q.x=ev.clientX;q.y=ev.clientY;
        if(prev>0){zoom(prev/Math.max(2,gap()));return;}
        if(ev.shiftKey||ev.buttons>1){
          const v=this.range*2*Math.tan(this.cam.fov*PI/360)/this.h;
          const shift=V(-dx*v,dy*v,0).applyQuaternion(this.cam.quaternion);
          this.p.offset.add(shift);
        }else{
          this.p.yaw-=dx*.0075;
          this.p.tilt=clamp(this.p.tilt+dy*.007,-1.2,PI/2-.0001);
        }
        this.render();
      });
      const up=ev=>{pointers.delete(ev.pointerId);if(!pointers.size)el.classList.remove('drag');};
      for(const name of ['pointerup','pointercancel','lostpointercapture'])el.addEventListener(name,up);
      el.addEventListener('wheel',ev=>{
        if(blocked())return;
        ev.preventDefault();zoom(Math.exp(clamp(ev.deltaY,-300,300)*.00116));
      },{passive:false});
      el.addEventListener('dblclick',()=>this.reset());
      on('zoom',zoom);
      on('turnView',(angle,pitch)=>{this.p.yaw=angle;this.p.tilt=pitch;this.render();});
    }
  }
  Ice.Stage=Stage;
})();
