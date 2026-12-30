/* Metric rink mesh, original floor registration and a soft reflected figure. */
(() => {
  'use strict';
  const T=window.THREE;if(!T)return;
  const {a,d,s,emit,clamp}=Ice;
  const {V,object,read,material,basic,seeded}=Ice.model;
  const [W,H,R]=d.dim;
  const tau=2*Math.PI;
  function texture(w,h,paint,repeat=false){
    const c=document.createElement('canvas');c.width=w;c.height=h;
    paint(c.getContext('2d'),w,h);
    const t=new T.CanvasTexture(c);
    t.colorSpace=T.SRGBColorSpace;t.anisotropy=8;
    if(repeat)t.wrapS=t.wrapT=T.RepeatWrapping;
    return t;
  }
  // Floor decal mask is derived solely from the camera-rectified regions supplied
  // by player.py. Bright ice and the margins of a partial chart are discarded.
  function charts(callback){
    const text=texture(4096,2048,(g,w,h)=>{
      for(const [rect,url] of d.charts){
        const im=new Image();
        im.onload=()=>{
          const [l,t,r,b]=rect,k=document.createElement('canvas');
          k.width=im.width;k.height=im.height;
          const q=k.getContext('2d');
          q.drawImage(im,0,0);
          const raw=q.getImageData(0,0,k.width,k.height),pix=raw.data;
          for(let i=0;i<pix.length;i+=4){
            const x=(i/4%im.width)/im.width,y=Math.floor(i/4/im.width)/im.height;
            const edge=clamp(Math.min(x,1-x,y,1-y)*11-.18,0,1);
            const lum=.29*pix[i]+.57*pix[i+1]+.14*pix[i+2];
            let weight=clamp((204-lum)/82,0,1)*clamp((lum-35)/65,0,1);
            if(Math.abs(l)<8&&y<.56)weight*=clamp((.289-Math.abs(x-.501))*21,0,1);
            if(Math.abs(l)>8)weight*=clamp((.43-Math.abs(x-.50))*16,0,1);
            pix[i+3]=Math.round(242*weight*edge);
          }
          q.putImageData(raw,0,0);
          g.drawImage(k,(l/W+.5)*w,(.5-t/H)*h,(r-l)/W*w,(t-b)/H*h);
          text.needsUpdate=true;callback();
        };
        im.src=url;
      }
    });
    return text;
  }
  function grain(){
    return texture(1024,1024,(g,w,h)=>{
      const pixels=g.createImageData(w,h);
      let seed=64583;
      for(let i=0;i<pixels.data.length;i+=4){
        seed=(Math.imul(1664525,seed)+1013904223)>>>0;
        const value=170+42*seed/4294967296;
        pixels.data[i]=pixels.data[i+1]=pixels.data[i+2]=value;
        pixels.data[i+3]=255;
      }
      g.putImageData(pixels,0,0);
      for(let j=0;j<1050;j++){
        const x=w*seeded(j),y=h*seeded(1000+j);
        const angle=tau*seeded(j+234);
        const radius=105+4050*seeded(j+28);
        const k=(54+1000*seeded(j+5000))/radius;
        g.strokeStyle=j%4?'rgba(255,255,255,.37)':'rgba(108,137,142,.24)';
        g.lineWidth=.23+1.16*seeded(j+7120);
        const xc=x-radius*Math.cos(angle),yc=y-radius*Math.sin(angle);
        for(let dx=-w;dx<=w;dx+=w)for(let dy=-h;dy<=h;dy+=h){
          g.beginPath();g.arc(xc+dx,yc+dy,radius,angle,angle+k);g.stroke();
        }
      }
    },true);
  }
  function wallTexture(){
    return texture(2048,256,(g,w,h)=>{
      const grad=g.createLinearGradient(0,0,0,h);
      for(const [v,c] of [[0,'#294c69'],[.028,'#2f5575'],[.032,'#f9fcff'],[.18,'#f8fbff'],[.76,'#d2e0ea'],[.847,'#c1d5e2'],[.85,'#287abc'],[.97,'#165587'],[1,'#182d50']])grad.addColorStop(v,c);
      g.fillStyle=grad;g.fillRect(0,0,w,h);
      for(let i=0;i<8;i++){
        const x=i*w/8;
        g.fillStyle='rgba(73,101,128,.24)';g.fillRect(x,10,2,244);
        g.fillStyle='rgba(255,255,255,.42)';g.fillRect(x+2,9,2,244);
        for(const o of [24,199]){
          g.fillStyle='#9cb0bc';g.beginPath();g.arc(x+12,o,2,0,tau);g.fill();
        }
      }
      for(let i=0;i<2;i++){
        const x=w/2*i+135;
        g.fillStyle='#97b1c4';g.font='600 37px "Segoe UI", sans-serif';
        g.textBaseline='middle';g.textAlign='center';
        g.fillText(i?'SKATING    /    MOTION':'ICE    •    ANALYSIS',x+365,118);
        g.fillStyle='#8bafc1';
        for(let k=0;k<2;k++){
          g.save();g.translate(x+(k?70:26),118);g.rotate(-.68);
          g.beginPath();g.ellipse(0,0,39,17,0,0,tau);g.lineWidth=4;g.strokeStyle=k?'#6285b0':'#68adbb';g.stroke();
          g.restore();
        }
      }
    },true);
  }
  // Orbiting outside the rink culls the inside face. A translucent reverse
  // face keeps a hand on the rim legible without covering the skates.
  function nearWall(){
    const map=texture(256,256,(g,w,h)=>{
      const fill=g.createLinearGradient(0,8,0,h);
      fill.addColorStop(0,'rgba(216,232,243,.65)');
      fill.addColorStop(.04,'rgba(177,202,222,.45)');
      fill.addColorStop(.20,'rgba(180,205,223,.35)');
      fill.addColorStop(.80,'rgba(180,205,223,.22)');
      fill.addColorStop(1,'rgba(127,168,198,.30)');
      g.fillStyle=fill;g.fillRect(0,0,w,h);
      g.fillStyle='rgba(28,73,104,.70)';g.fillRect(0,0,w,7);
      g.fillStyle='rgba(231,247,255,.85)';g.fillRect(0,1,w,1);
      g.fillStyle='rgba(14,60,93,.60)';g.fillRect(0,7,w,1);
      g.fillStyle='rgba(255,255,255,.90)';g.fillRect(0,8,w,4);
      g.fillStyle='rgba(50,98,155,.22)';g.fillRect(0,235,w,21);
      g.fillStyle='rgba(75,120,143,.20)';g.fillRect(0,12,2,223);
      g.fillStyle='rgba(246,251,255,.70)';g.fillRect(2,12,2,223);
      g.fillStyle='rgba(98,125,145,.27)';
      for(const y of [27,219]){
        g.beginPath();g.arc(14,y,2,0,tau);g.fill();
      }
    },true);
    map.repeat.x=8;
    return basic(0xffffff,{map,side:T.BackSide,transparent:true,depthWrite:false});
  }
  function perimeter(w,h,r){
    const points=[];
    for(let i=0;i<4;i++){
      const cx= (i===0||i===3?1:-1)*(w/2-r),cy=(i<2?1:-1)*(h/2-r);
      for(let n=0;n<=32;n++){
        const theta=Math.PI/2*(i+n/32);
        points.push([cx+r*Math.cos(theta),cy+r*Math.sin(theta)]);
      }
    }
    points.push(points[0]);return points;
  }
  function rails(parent,curve,bottom,height,mat,repeats){
    let len=0;const uv=[],verts=[],idx=[],distances=[0];
    for(let i=1;i<curve.length;i++){
      len+=Math.hypot(curve[i][0]-curve[i-1][0],curve[i][1]-curve[i-1][1]);
      distances.push(len);
    }
    for(let i=0;i<curve.length;i++){
      const [x,y]=curve[i],j=2*i;
      verts.push(x,y,bottom,x,y,bottom+height);
      const u=repeats*(1-distances[i]/len);
      uv.push(u,0,u,1);
      if(i)idx.push(j-2,j-1,j,j,j-1,j+1);
    }
    const h=new T.BufferGeometry();
    h.setAttribute('position',new T.Float32BufferAttribute(verts,3));
    h.setAttribute('uv',new T.Float32BufferAttribute(uv,2));
    h.setIndex(idx);h.computeVertexNormals();
    return object(parent,h,mat);
  }
  function gallery(){
    return texture(2048,1024,(g,w,h)=>{
      const bg=g.createLinearGradient(0,0,0,h);
      for(const [v,c] of [[0,'#263f57'],[.24,'#1e354b'],[.34,'#19314a'],[.71,'#375776'],[.79,'#4e6b88'],[.8,'#263f5a'],[1,'#334d68']])bg.addColorStop(v,c);
      g.fillStyle=bg;g.fillRect(0,0,w,h);
      for(let i=0;i<12;i++){
        const x=w*i/12;
        g.fillStyle='rgba(16,33,50,.42)';g.fillRect(x,0,7,h);
        g.fillStyle='rgba(255,255,255,.18)';g.fillRect(x+7,0,3,h);
        g.fillStyle='#c6dfea';g.shadowColor='#bcf1ff';g.shadowBlur=34;
        g.fillRect(x+26,165,w/12-52,11);g.fillRect(x+28,189,w/12-56,4);
        g.shadowBlur=0;
      }
      for(let i=0;i<15;i++){
        const y=h-i*40;
        g.fillStyle='rgba(8,24,45,.26)';g.fillRect(0,y,w,18);
        for(let j=0;j<54;j++){
          const alpha=seeded(i*54+j)*.27;
          g.fillStyle='rgba(142,181,193,'+alpha+')';g.fillRect(j*w/54+3,y-14,31,22);
        }
      }
      for(const y of [325,765,974]){
        g.fillStyle='#1f3b58';g.fillRect(0,y,w,17);
        g.fillStyle='#70c6cc';g.fillRect(0,y,w,3);
      }
    },true);
  }
  const vs='varying vec3 vP; varying vec2 vUv; varying vec4 clipPos; void main(){vP=position;vUv=uv;clipPos=projectionMatrix*modelViewMatrix*vec4(position,1.);gl_Position=clipPos;}';
  const fs=[
    'uniform vec3 size; uniform sampler2D salt; uniform sampler2D graphic; uniform sampler2D bounce;',
    'uniform float grid; uniform float printed; uniform float mirror; uniform vec2 tap;',
    'varying vec3 vP; varying vec2 vUv; varying vec4 clipPos;',
    'float stripe(vec2 p,float unit,float w){vec2 st=p/unit;vec2 edge=fwidth(st);',
    'vec2 line=abs(fract(st+.5)-.5)/(edge+vec2(.000001));',
    'return (1.-smoothstep(w,w+1.,min(line.x,line.y)))*(1.-smoothstep(.11,.26,max(edge.x,edge.y)));}',
    'void main(){',
    'vec2 px=vP.xy;vec2 q=abs(px)-size.xy*.5+vec2(size.z);',
    'float sd=length(max(q,0.))+min(max(q.x,q.y),0.)-size.z;',
    'if(sd>0.)discard;',
    'float grain=texture2D(salt,px*.145).r;',
    'float scrape=texture2D(salt,px*.39).g;',
    'vec2 uv=vUv*2.-1.;',
    'vec3 base=mix(vec3(.792,.884,.949),vec3(.551,.713,.831),clamp(dot(uv,uv)*.36,0.,1.));',
    'base+=vec3((grain-.52)*.164+(scrape-.52)*.071);',
    'float band=.057*cos(px.x*.96+px.y*.095)+.032*sin(px.y*1.94);',
    'base+=vec3(band*.47);',
    'vec4 decal=texture2D(graphic,vUv);',
    'base=mix(base,decal.rgb,printed*decal.a*.63);',
    'float thin=stripe(px,1.,.10);float heavy=stripe(px,5.,.18);',
    'base=mix(base,vec3(.106,.344,.494),grid*(thin*.104+heavy*.16));',
    'base*=1.-.23*exp(4.7*sd);',
    'vec2 screen=clipPos.xy/clipPos.w*.5+.5;',
    'vec2 d=tap*(1.22+grain*2.25);',
    'vec4 refl=texture2D(bounce,screen)*.24;',
    'refl+=(texture2D(bounce,screen+d)+texture2D(bounce,screen-d)+texture2D(bounce,screen+d*vec2(-1.,1.))+texture2D(bounce,screen+d*vec2(1.,-1.)))*.19;',
    'float amount=mirror*(.115+grain*.146);',
    'base=base*(1.-refl.a*amount)+refl.rgb*amount;',
    'gl_FragColor=vec4(base,1.);',
    '#include <tonemapping_fragment>',
    '#include <colorspace_fragment>',
    '}'
  ].join('\n');
  function lights(scene){
    scene.add(new T.HemisphereLight(0xfff9f2,0xc6d6ee,1.79));
    const lamp=(x,y,z,color,intensity)=>{
      const sun=new T.DirectionalLight(color,intensity);
      sun.position.set(x,y,z);scene.add(sun);
    };
    lamp(4,-5,8,0xffeee1,1.94);
    lamp(-4,5,6,0xd9edff,1.32);
    lamp(-3,-4,1,0xdbf2ff,.59);
  }
  class Rink {
    constructor(scene,figureScene){
      this.scene=scene;this.figureScene=figureScene;
      scene.background=new T.Color(0x405975);
      scene.fog=new T.FogExp2(0xb5cbd8,.011);
      const ice=this.ice=new T.Group();
      scene.add(ice);
      const target=this.target=new T.WebGLRenderTarget(640,360,{depthBuffer:true,minFilter:T.LinearFilter,magFilter:T.LinearFilter});
      const u=this.uniforms={
        size:{value:V(W,H,R)},salt:{value:grain()},graphic:{value:charts(()=>emit('render'))},
        bounce:{value:target.texture},grid:{value:1},printed:{value:1},mirror:{value:1},
        tap:{value:new T.Vector2(.0018,.003)}
      };
      const surface=new T.ShaderMaterial({uniforms:u,vertexShader:vs,fragmentShader:fs});
      this.floor=object(ice,new T.PlaneGeometry(W,H),surface);
      const outer=perimeter(W,H,R);
      const bottom=-.02, top=d.report?.wall_top_m??1.17;
      this.boards=rails(ice,outer,bottom,top-bottom,basic(0xffffff,{map:wallTexture()}),16);
      if(d.display_window)this.reverse=object(ice,this.boards.geometry,nearWall());
      const hall=this.hall=rails(ice,perimeter(W+13,H+13,R+6.5),-.1,11,basic(0xffffff,{map:gallery()}),8);
      const base=this.base=object(ice,new T.PlaneGeometry(160,130),basic(0x39556c));base.position.z=-.038;
      // Transparent contact shadows, attenuated with the true fitted height.
      const t=texture(128,128,(g,w,h)=>{
        const grad=g.createRadialGradient(64,64,1,64,64,64);
        grad.addColorStop(0,'rgba(22,49,66,.95)');grad.addColorStop(.38,'rgba(31,58,72,.55)');
        grad.addColorStop(.75,'rgba(49,81,106,.13)');grad.addColorStop(1,'rgba(43,75,102,0)');
        g.fillStyle=grad;g.fillRect(0,0,w,h);
      });
      this.shadows=Array.from({length:6},()=>{
        const x=object(ice,new T.PlaneGeometry(1,1),basic(0xffffff,{transparent:true,depthWrite:false,map:t}));
        x.renderOrder=1;return x;
      });
      lights(figureScene);
    }
    update(body,view,j,u){
      const ok=!!a.valid[j]||!!a.visible?.[u];
      this.ice.visible=ok;
      this.scene.background.set(ok?0x485f75:0xc7dae4);
      if(!ok)return;
      if(this.reverse){
        const q=read(a.follow,u);
        const gap=R-Math.hypot(Math.max(0,Math.abs(q.x)-W/2+R),Math.max(0,Math.abs(q.y)-H/2+R));
        const v=clamp((2.2-gap)/1.2,0,1);
        this.reverse.visible=view==='follow'&&v>0;
        this.reverse.material.opacity=v*v*(3-2*v);
      }
      const wide=view==='rink';
      this.hall.visible=!wide&&view!=='top';
      this.hall.material.fog=true;
      const m=this.uniforms;
      m.grid.value=s.grid?1:0;m.printed.value=s.surface?1:0;
      m.mirror.value=wide||view==='top'||s.model==='bones'?0:1;
      const shadow=(n,c,theta,w,h,amount)=>{
        const x=this.shadows[n];
        x.position.set(c.x,c.y,.0011+n*.00009);
        x.scale.set(w,h,1);x.rotation.z=theta;x.material.opacity=amount;
      };
      shadow(0,body.pelvis,.37,1.64,1.12,.19);
      shadow(1,body.chest,-.37,2.12,1.48,.102);
      for(let i=0;i<2;i++){
        const skating=body.steel[i],f=body.fwd[i];
        const t=Math.atan2(f.y,f.x),h=a.height[2*u+i],weight=1/(1+50*h);
        shadow(2+i,skating[2],t,.55+h,.244+1.24*h,.48*weight);
        shadow(4+i,skating[2],t,.336,.041+h*.53,.76*weight);
      }
    }
    draw(renderer,camera,body){
      const m=this.uniforms,t=this.target;
      renderer.autoClear=false;
      if(m.mirror.value&&this.ice.visible){
        const width=Math.max(220,Math.round(renderer.domElement.width*.42));
        const height=Math.max(144,Math.round(renderer.domElement.height*.42));
        if(t.width!==width||t.height!==height){t.setSize(width,height);m.tap.value.set(1/width,1/height);}
        renderer.setRenderTarget(t);renderer.setClearColor(0x000000,0);renderer.clear();
        const visible=body.nodes.visible;
        body.nodes.visible=false;
        body.g.scale.z=-1;
        renderer.render(this.figureScene,camera);
        body.g.scale.z=1;
        body.nodes.visible=visible;
        renderer.setRenderTarget(null);
      }
      renderer.clear();renderer.render(this.scene,camera);
      renderer.render(this.figureScene,camera);
    }
  }
  Ice.rink={Rink,texture,perimeter};
})();
