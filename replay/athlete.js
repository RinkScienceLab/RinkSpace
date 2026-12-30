/* A self-contained, articulated display mesh. Dimensions are in metres. The
 * garment, hair and face are illustration geometry, never used for metrics. */
(() => {
  'use strict';
  const T=window.THREE;
  if(!T)return;
  const {a,d,s,mix,clamp,rad,colors}=Ice;
  const V=(x=0,y=0,z=0)=>new T.Vector3(x,y,z);
  const add=(p,u,k=1)=>p.clone().addScaledVector(u,k);
  const sub=(p,q)=>p.clone().sub(q);
  const norm=u=>u.clone().normalize();
  const cross=(a,b)=>V().crossVectors(a,b);
  const lerp=(a,b,t)=>a.clone().lerp(b,t);
  const read=(data,i)=>V().fromArray(data,i*3);
  const axis=(x,y,z)=>new T.Matrix4().makeBasis(x,y,z);
  const pos=(b,x,y,z)=>b.o.clone().addScaledVector(b.x,x).addScaledVector(b.y,y).addScaledVector(b.z,z);
  const frame=(o,x,z)=>{
    z=norm(z);
    if(Math.abs(z.dot(norm(x)))>.998)x=Math.abs(z.x)<.85?V(1,0,0):V(0,1,0);
    const y=cross(z,x).normalize();
    return {o,x:cross(y,z).normalize(),y,z};
  };
  const point=(origin,towards,ref=V(1,0,0))=>frame(origin,ref,sub(towards,origin));
  const tau=Math.PI*2;
  function orient(m,b,sc=1){
    m.position.copy(b.o);
    m.quaternion.setFromRotationMatrix(axis(b.x,b.y,b.z));
    m.scale.setScalar(sc);
  }

  const material=(color,roughness=.7,metalness=.01,extra={})=>new T.MeshStandardMaterial({color,roughness,metalness,...extra});
  const basic=(color,props)=>new T.MeshBasicMaterial({color,...props});
  const loftGeom=new Map();
  class Surface {
    constructor(parent,mat,n,h,smooth=true){
      this.n=n;this.h=h;
      const geom=this.geom=new T.BufferGeometry();
      const p=this.xyz=new Float32Array(n*h*3);
      geom.setAttribute('position',new T.BufferAttribute(p,3).setUsage(T.DynamicDrawUsage));
      const key=n+'_'+h;
      if(!loftGeom.has(key)){
        const idx=[];
        for(let j=0;j<h-1;j++)for(let i=0;i<n;i++){
          const a=n*j+i,b=n*j+(i+1)%n;
          idx.push(a,b,a+n,b,b+n,a+n);
        }
        loftGeom.set(key,new T.Uint16BufferAttribute(idx,1));
      }
      geom.setIndex(loftGeom.get(key));
      this.mesh=new T.Mesh(geom,mat);this.mesh.frustumCulled=false;
      parent.add(this.mesh);
    }
    set(j,i,p){p.toArray(this.xyz,3*(j*this.n+i));}
    ring(j,b,rx,ry,cx=0,cy=0,z=0){
      for(let i=0;i<this.n;i++){
        const q=tau*i/this.n,x=cx+Math.cos(q)*rx,y=cy+Math.sin(q)*ry;
        const k=3*(j*this.n+i);
        this.xyz[k]=b.o.x+b.x.x*x+b.y.x*y+b.z.x*z;
        this.xyz[k+1]=b.o.y+b.x.y*x+b.y.y*y+b.z.y*z;
        this.xyz[k+2]=b.o.z+b.x.z*x+b.y.z*y+b.z.z*z;
      }
    }
    done(){this.geom.attributes.position.needsUpdate=true;this.geom.computeVertexNormals();}
  }
  const sphereGeo=new T.SphereGeometry(1,28,18);
  const rodGeo=new T.CylinderGeometry(1,1,1,10);
  const diamond=new T.OctahedronGeometry(1,0);
  const tmp=new T.Object3D();
  const up=V(0,1,0);
  function alignRod(m,a,b,r,extra=0,r2){
    m.position.copy(a).lerp(b,.5);
    const v=sub(b,a);
    m.scale.set(r,v.length()+extra,r2??r);
    if(v.lengthSq()>1e-12)m.quaternion.setFromUnitVectors(up,v.normalize());
  }
  class Batch {
    constructor(parent,geometry,mat,n){
      this.mesh=new T.InstancedMesh(geometry,mat,n);
      this.mesh.frustumCulled=false;this.mesh.instanceMatrix.setUsage(T.DynamicDrawUsage);
      this.limit=n;parent.add(this.mesh);this.start();
    }
    start(){this.mesh.count=0;}
    put(color){
      const i=this.mesh.count++;
      if(i>=this.limit)throw Error('Display instance capacity '+this.limit);
      tmp.updateMatrix();
      this.mesh.setMatrixAt(i,tmp.matrix);
      this.mesh.setColorAt(i,new T.Color(color));
    }
    blob(c,x,y,z,color,b){
      tmp.position.copy(c);tmp.scale.set(x,y,z);
      b?tmp.quaternion.setFromRotationMatrix(axis(b.x,b.y,b.z)):tmp.quaternion.identity();
      this.put(color);
    }
    ball(c,r,color){this.blob(c,r,r,r,color);}
    link(a,b,r,col,extra=0){alignRod(tmp,a,b,r,extra);this.put(col);}
    done(){
      this.mesh.instanceMatrix.needsUpdate=true;
      if(this.mesh.instanceColor)this.mesh.instanceColor.needsUpdate=true;
    }
  }
  function object(group,geometry,mat){
    const o=new T.Mesh(geometry,mat);group.add(o);return o;
  }
  function ell(group,mat,x,y,z,rx,ry,rz,angles){
    const o=object(group,sphereGeo,mat);o.position.set(x,y,z);o.scale.set(rx,ry,rz);
    if(angles)o.rotation.set(...angles);
    return o;
  }
  function tube(g,m,path,r,sides=8){
    const line=new T.CatmullRomCurve3(path);
    return object(g,new T.TubeGeometry(line,Math.max(8,path.length*3),r,sides,false),m);
  }
  function shape(group,m,profile,n=36){
    const skin=new Surface(group,m,n,profile.length);
    const base={o:V(),x:V(1,0,0),y:V(0,1,0),z:V(0,0,1)};
    for(let j=0;j<profile.length;j++){
      const [z,rx,ry,y=0,x=0]=profile[j];
      skin.ring(j,base,rx,ry,x,y,z);
    }
    skin.done();return skin.mesh;
  }
  const costume={};
  const ink={
    skin:0xe8b195,hand:0xe2a786,leg:0xc88a66,arm:0xcf8b68,
    copper:0xb86846,skirt:0xdf8456,chest:0xc47550,seam:0x7b3a23,
    gold:0xffcf79,crystal:0xfff5dd,hair:0x221a21, lash:0x422525,sole:0x50586a,
    left:0xf26140,right:0x007aae
  };
  function seeded(x){const k=Math.sin(x*389.378+41.8)*45352.423;return k-Math.floor(k);}
  function head(group,mat){
    const g=new T.Group();group.add(g);
    const profile=[
      [-.078,.002,.004,.051],[-.074,.025,.021,.050],[-.069,.036,.035,.043],
      [-.060,.046,.048,.032],[-.044,.055,.060,.024],[-.025,.063,.071,.016],
      [-.008,.066,.078,.010],[.007,.069,.083,.005],[.021,.069,.082,.003],
      [.036,.068,.085,.002],[.059,.067,.083,0],[.080,.061,.076,-.002],
      [.098,.050,.061,-.004],[.109,.035,.047,-.004],[.118,.015,.025,-.006],[.120,.0005,.002,-.007]
    ];
    // The nose, cheeks and eye sockets are part of one smooth surface.
    const face=new Surface(g,mat.face,88,62);
    function measure(t){
      let i=0;while(i<profile.length-2&&profile[i+1][0]<t)i++;
      const row=profile[i],next=profile[i+1];
      return row.map((x,k)=>mix(x,next[k],clamp((t-row[0])/(next[0]-row[0]),0,1)));
    }
    function facePoint(t,q){
      const [,rx,ry,ctr]=measure(t),x=Math.cos(q)*rx;
      let y=Math.sin(q)*ry+ctr;
      const bell=(val,scale)=>Math.exp(-((val/scale)**2));
      if(Math.sin(q)>0)y+=
        (.008*bell(t-.008,.026)+.0095*bell(t+.006,.0105))*bell(x,.0093)+
        .0042*bell(t+.009,.005)*bell(Math.abs(x)-.009,.0053)+
        .0027*bell(t+.001,.024)*bell(Math.abs(x)-.038,.016)-
        .0025*bell(t-.018,.011)*bell(Math.abs(x)-.029,.015)+
        .003*bell(t+.031,.013)*bell(x,.023);
      return V(x,y,t);
    }
    for(let h=0;h<62;h++)for(let k=0;k<88;k++){
      face.set(h,k,facePoint(mix(-.078,.120,h/61),k*tau/88));
    }
    face.done();
    const lip=material(0xb66059,.75),lid=material(0x8a5042);
    tube(g,lip,[V(-.018,.084,-.030),V(-.007,.089,-.029),V(0,.089,-.030),V(.007,.089,-.029),V(.018,.084,-.030)],.00185);
    ell(g,lip,0,.087,-.033,.014,.0028,.0022);
    for(const side of [-1,1]){
      ell(g,mat.face,side*.067,-.003,-.006,.010,.012,.019);
      ell(g,mat.gem,side*.073,.003,-.022,.004,.004,.005);
      const x=side*.029;
      const local=new T.Group();g.add(local);
      local.position.set(x,.0773,.020);
      local.rotation.z=-side*.47;
      ell(local,mat.eyewhite,0,0,0,.013,.0031,.0047,[0,-side*.09,0]);
      ell(local,mat.iris,-side*.0009,.0021,.0001,.0049,.002,.0046);
      ell(local,mat.eye,-side*.0006,.0034,.0007,.0024,.001,.0034);
      ell(local,mat.eyewhite,-.001,.0043,.0017,.001,.0007,.001);
      tube(local,mat.dark,[V(-.012*side,.0012,-.0005),V(-.004*side,.003,.004),V(.004*side,.003,.0045),V(.012*side,0,.002),V(.016*side,-.002,.003)],.0014);
      tube(local,lid,[V(-.011*side,0,.007),V(0,.0015,.0085),V(.011*side,0,.006)],.00072);
      tube(local,mat.brow,[V(-.014*side,.002,.015),V(-.008*side,.003,.017),V(.004*side,.003,.019),V(.019*side,-.003,.014)],.0021);
    }
    // Swept hair cap, with seam and low bun.
    const count=48,levels=14;
    const cap=new Surface(g,mat.hair,count,levels);
    function hairAt(t,h,lift=0){
      const front=Math.sin(t),f=Math.max(front,0);
      const limit=.006+.068*Math.sqrt(f)+.058*Math.min(0,front)
         -.007*Math.exp(-((Math.cos(t)/.24)**2))*f;
      const z=mix(limit,.120,Math.sin(h*Math.PI/2));
      const [zz,rx,ry,cy]=measure(z),q=1-h;
      const extra=.004+.008*Math.sin(Math.PI*h)+.006*Math.max(-front,0);
      return V((rx+extra+lift)*Math.cos(t)*Math.min(1,q*12),
               (ry+extra+lift)*Math.sin(t)*Math.min(1,q*12)+cy,
               z+.010*h);
    }
    for(let y=0;y<levels;y++)for(let x=0;x<count;x++)cap.set(y,x,hairAt(tau*x/count,y/(levels-1)));
    cap.done();
    const edging=new Surface(g,mat.hair,count,2);
    for(let i=0;i<count;i++){
      const p=hairAt(tau*i/count,0);
      edging.set(0,i,V(p.x*.80,p.y*.80,p.z));edging.set(1,i,p);
    }
    edging.done();
    ell(g,mat.hair,0,-.06,.020,.066,.046,.078,[-.08,0,0]);
    ell(g,mat.hair,0,-.099,-.014,.046,.044,.045);
    const strandMat=material(0x382632,.46,.05);
    for(const side of [-1,1]){
      for(let i=0;i<7;i++){
        const angle=Math.PI/2-side*(.13+i*.199);
        const line=[];
        for(let j=0;j<13;j++){
          const t=j/12;
          line.push(hairAt(mix(angle,Math.PI/2-side*3.03,t),(.45-i*.052)*Math.sin(t*Math.PI)+.02,.00055));
        }
        tube(g,strandMat,line,.00084,5);
      }
    }
    for(let i=0;i<10;i++){
      const t=i*Math.PI/9;
      ell(g,mat.gem,.044*Math.cos(t),-.110,.041*Math.sin(t)-.014,.0021,.0021,.0021);
    }
    return g;
  }
  function prepareShaft(part,m){
    // The lower shell is a convex set of support points in the shoe frame.
    // Fit the illustration to it once in the rest pose, including the heel.
    const {origin:o,ankle:a,planes,radius}=d.bootShell;
    const {position,normal}=part.geometry.attributes;
    const p=position.array, movable=[];
    const leather=part.material===m.boot;
    const r0=radius*(leather ? .66 : .86);
    const taper=(x,lo,hi)=>x<=lo?x:hi-(hi-lo)*Math.exp((lo-x)/(hi-lo));
    for(let k=0;k<p.length;k+=3){
      const x=p[k],y=p[k+1],z=p[k+2],dx=x-o[0],dy=y-o[1],dz=z-o[2];
      const t=clamp((z-.109)/.051,0,1),w=t*t*(3-2*t);
      if(w<1){
        let rho=0;
        for(const n of planes)rho=Math.max(rho,n[0]*dx+n[1]*dy+n[2]*dz);
        const reach=leather?taper(rho,.845,.98):Math.min(1,rho);
        const c=rho>0?reach/rho:1;
        p[k]=o[0]+c*dx;p[k+1]=o[1]+c*dy;p[k+2]=o[2]+c*dz;
      }
      if(w===0)continue;
      // Points below the ankle stay in the joint ball. Above it a short
      // circular cuff follows the shank. Keep the laces outside the leather.
      const u=x-a[0],v=y-a[1],h=z-a[2],r=Math.hypot(u,v,Math.min(h,0));
      const c=r>0?taper(r,r0,radius)/r:1;
      movable.push(k,w,c*u,c*v,h<0?c*h:Math.min(h,d.bootShell.height));
    }
    if(movable.length){
      part.userData.cuff=new Float32Array(movable);
      part.userData.normals=normal.array.slice();
      position.setUsage(T.DynamicDrawUsage);normal.setUsage(T.DynamicDrawUsage);
    }
  }
  function flexShaft(boot,shoe,sh){
    const axis=V(sh.dot(shoe.x),sh.dot(shoe.y),sh.dot(shoe.z)).normalize();
    const q=new T.Quaternion().setFromUnitVectors(V(0,0,1),axis);
    const v=V(),a=d.bootShell.ankle;
    for(const part of boot.children){
      const {cuff,rest,normals}=part.userData;
      if(!cuff)continue;
      const {position,normal}=part.geometry.attributes;
      for(let i=0;i<cuff.length;i+=5){
        const k=cuff[i],w=cuff[i+1];
        v.fromArray(cuff,i+2).applyQuaternion(q);
        position.setXYZ(k/3,mix(rest[k],a[0]+v.x,w),mix(rest[k+1],a[1]+v.y,w),mix(rest[k+2],a[2]+v.z,w));
        v.fromArray(normals,k).applyQuaternion(q);
        normal.setXYZ(k/3,mix(normals[k],v.x,w),mix(normals[k+1],v.y,w),mix(normals[k+2],v.z,w));
      }
      position.needsUpdate=true;normal.needsUpdate=true;
    }
  }
  function skate(parent,m,side) {
    // Local Y runs along the rail, +X to the wearer's right, +Z to the boot.
    const g=new T.Group();parent.add(g);
    const outline=(pts,w,mat,bevel=.00026)=>{
      const s=new T.Shape();
      s.moveTo(...pts[0]);
      for(const p of pts.slice(1))s.lineTo(...p);
      s.closePath();
      const h=new T.ExtrudeGeometry(s,{depth:w,bevelEnabled:bevel>0,bevelThickness:bevel,bevelSize:bevel,bevelSegments:2});
      h.applyMatrix4(axis(V(0,1,0),V(0,0,1),V(1,0,0))).translate(-w/2,0,0);
      return object(g,h,mat);
    };
    const lower=[[-.1185,.005],[-.094,.0021],[-.068,.001],[0,0],[.065,.001],[.093,.0025],[.105,.005]];
    const pick=[[.112,.008],[.1185,.006],[.115,.011],[.120,.012],[.116,.016],[.121,.017],[.117,.021],
        [.121,.022],[.116,.025],[.119,.028],[.112,.030],[.107,.025],[.098,.020],[.073,.0155],[.052,.0140],
        [.020,.0131],[-.042,.0139],[-.087,.015],[-.113,.0165],[-.1185,.016]];
    if(d.bootShell){
      const {vertices,faces}=d.bootShell;
      const rail=new T.BufferGeometry();
      rail.setAttribute('position',new T.Float32BufferAttribute(vertices.flat(),3));
      rail.setIndex(faces.flat());rail.computeVertexNormals();
      object(g,rail,m.rail);
      outline([...lower.map(([x,z])=>[x,z+.0028]),...pick],.0036,m.steel);
    }else{
      outline([...lower,...pick],.0036,m.steel);
      const darkLine=lower.map(([x,z])=>[x,z+.0023]).reverse();
      outline([...lower,...darkLine],.00391,m.rail,.00005);
    }
    outline([[-.083,.013],[-.076,.017],[-.066,.026],[-.065,.052],[-.043,.052],[-.043,.025],[-.037,.018],[-.024,.013]],.006,m.steel);
    outline([[.005,.012],[.021,.018],[.029,.038],[.042,.038],[.046,.019],[.057,.014]],.006,m.steel);
    outline([[.054,.014],[.071,.019],[.079,.039],[.096,.041],[.098,.020],[.103,.018]],.006,m.steel);
    shape(g,m.steel,[[.049,.021,.023,-.055],[.051,.027,.030,-.055],[.054,.025,.027,-.055]]);
    shape(g,m.steel,[[.035,.018,.032,.060],[.037,.029,.048,.060],[.041,.029,.048,.060]]);
    shape(g,m.rubber,[[.051,.018,.020,-.052],[.052,.026,.028,-.052],[.059,.028,.028,-.053],
                         [.074,.033,.037,-.050],[.081,.033,.039,-.05],[.082,.001,.001,-.05]]);
    outline([[-.086,.077],[-.045,.074],[-.015,.057],[.007,.043],[.027,.039],[.095,.039],[.115,.045],
              [.119,.050],[.108,.053],[.030,.048],[.004,.057],[-.031,.081],[-.082,.085]],.049,m.sole,.0012);
    shape(g,m.boot,[[.040,.006,.012,.061],[.042,.031,.053,.060],[.048,.038,.067,.052],[.057,.040,.078,.043],
                   [.066,.041,.091,.028],[.074,.041,.100,.014],[.081,.042,.099,.011],[.092,.042,.085,-.004],
                   [.101,.041,.065,-.020],[.115,.040,.050,-.031],[.128,.039,.044,-.035],[.151,.037,.041,-.036],
                   [.177,.039,.044,-.036],[.195,.040,.044,-.035],[.200,.038,.042,-.035],[.199,.033,.037,-.035],
                   [.185,.034,.035,-.035],[.179,.026,.029,-.035],[.178,.0005,.0005,-.035]]);
    ell(g,m.boot,0,-.045,.096,.039,.039,.028);
    ell(g,m.boot,0,.002,.157,.025,.012,.049,[-.05,0,0]);
    const tongue=t=>[.066*Math.pow(1-t,2.6)+.008,.095+t*.095];
    for(const sign of [-1,1]){
      let points=[];
      const eyelets=[];
      for(let j=0;j<9;j++){
        const t=j/8,[y,z]=tongue(t);
        const x=.015+.005*Math.sin(t*Math.PI);
        points.push(V(x*sign,y-.003,z));
        const y1=j<1?y-.005:y;
        eyelets.push(V(x*sign,y1,z));
        ell(g,m.steel,x*sign,y1-.001,z,.0028,.0029,.0027);
      }
      tube(g,m.stitch,points,.00145);
      for(let k=0;k<8;k++){
        const a=eyelets[k].clone(),b=eyelets[k+1].clone();b.x*=-1;
        const mid=lerp(a,b,.5);mid.y+=.006;
        tube(g,m.lace,[a,mid,b],.00163,6);
      }
      tube(g,m.stitch,[V(.033*sign,-.058,.087),V(.041*sign,-.031,.111),V(.038*sign,-.029,.145),V(.039*sign,-.035,.18)],.00078);
      tube(g,m.stitch,[V(.031*sign,.076,.059),V(.043*sign,.020,.069),V(.041*sign,-.012,.086),V(.039*sign,-.036,.112)],.00094);
    }
    const ring=[];
    for(let i=0;i<=30;i++)ring.push(V(.039*Math.cos(tau*i/30),-.035+.043*Math.sin(tau*i/30),.195));
    tube(g,m.lace,ring,.00168,6);
    const tint=material(side?ink.right:ink.left,.34,.18);
    const badge=ell(g,tint,(side?1:-1)*.039,-.039,.128,.0016,.0064,.0064);
    return g;
  }

  // Shared caps and streams keep the number of draw calls modest.
  const profiles={
    thigh:[[-.19,.004],[-.155,.042],[-.10,.062],[0,.076],[.13,.079],[.18,.078],[.194,.078],[.27,.074],[.43,.067],[.62,.056],[.78,.049],[.89,.046],[.97,.046],[1.04,.041],[1.092,.027],[1.123,.003]],
    calf:[[-.121,.002],[-.095,.026],[-.05,.042],[.05,.043],[.16,.043],[.28,.0465],[.39,.045],[.52,.039],[.68,.030],[.82,.025],[.97,.025],[1.03,.021],[1.06,.004]],
    upper:[[-.165,.003],[-.14,.021],[-.092,.036],[-.025,.044],[.08,.045],[.20,.042],[.33,.038],[.48,.035],[.66,.033],[.82,.028],[.95,.027],[1.045,.025],[1.085,.017],[1.105,.003]],
    fore:[[-.103,.003],[-.084,.016],[-.01,.027],[.14,.0305],[.29,.031],[.43,.029],[.60,.025],[.73,.021],[.86,.018],[1,.017],[1.048,.012],[1.07,.003]],
    neck:[[-.25,.002],[-.1,.051],[0,.057],[.18,.047],[.48,.039],[.84,.040],[1,.041],[1.19,.029],[1.24,.003]]
  };
  class Segment {
    constructor(g,m,key){
      this.key=key;
      this.skin=new Surface(g,m,20,profiles[key].length);
      if(key==='thigh'){
        // A continuous fabric lining at both hip joints also covers the
        // proximal caps when a short skirt opens in a spin or a knee slide.
        const fabric=new T.Color(ink.chest),leg=new T.Color(ink.leg);
        const colours=new Float32Array(this.skin.xyz.length);
        profiles.thigh.forEach(([t],row)=>{
          const tint=t<=.18?fabric:leg;
          for(let i=0;i<this.skin.n;i++)tint.toArray(colours,3*(row*this.skin.n+i));
        });
        this.skin.geom.setAttribute('color',new T.BufferAttribute(colours,3));
      }
    }
    apply(from,to,right,size){
      const b=this.frame=point(from,to,right),len=this.len=from.distanceTo(to);
      profiles[this.key].forEach(([q,r],j)=>{
        // The offset in a leg follows the flexion plane. Calves are fuller posteriorly.
        let cy=0;
        if(this.key==='calf')cy=.0095*Math.exp(-((q-.32)**2)/.055);
        if(this.key==='thigh')cy=-.005*Math.sin(Math.PI*q);
        this.skin.ring(j,b,size*r*.964,size*r*1.02,0,cy*size,q*len);
      });
      this.skin.done();
    }
  }
  function bake(root){
    // Merge the rigid parts of the boots and head, preserving material models.
    root.updateMatrixWorld(true);
    const parts=new Map();
    root.traverse(o=>{
      if(!o.isMesh)return;
      if(!parts.has(o.material))parts.set(o.material,[]);
      parts.get(o.material).push(o);
    });
    const inv=root.matrixWorld.clone().invert();
    const v=V(),m=new T.Matrix4(),n=new T.Matrix3();
    root.clear();
    for(const [mat,group] of parts){
      const vertices=[],normals=[],indices=[];
      for(const o of group){
        m.multiplyMatrices(inv,o.matrixWorld);n.getNormalMatrix(m);
        const geometry=o.geometry,attrs=geometry.attributes;
        const offset=vertices.length/3;
        for(let i=0;i<attrs.position.count;i++){
          v.fromBufferAttribute(attrs.position,i).applyMatrix4(m);
          vertices.push(v.x,v.y,v.z);
          v.fromBufferAttribute(attrs.normal,i).applyNormalMatrix(n);
          normals.push(v.x,v.y,v.z);
        }
        if(geometry.index)for(let k of geometry.index.array)indices.push(k+offset);
        else for(let j=0;j<attrs.position.count;j++)indices.push(j+offset);
      }
      const h=new T.BufferGeometry();
      h.setAttribute('position',new T.Float32BufferAttribute(vertices,3));
      h.setAttribute('normal',new T.Float32BufferAttribute(normals,3));
      h.setIndex(indices);
      object(root,h,mat);
    }
    return root;
  }
  const bodyShape=[
    [-.209,.050,.037,-.006],[-.164,.103,.063,-.011],[-.093,.134,.086,-.016],
    [-.004,.144,.096,-.013],[.105,.141,.097,-.010],[.182,.131,.091,-.008],
    [.286,.113,.081,0],[.370,.104,.076,.002],[.460,.107,.077,.004],
    [.580,.119,.081,.005],[.697,.130,.090,.007],[.760,.134,.093,.009],
    [.830,.134,.088,.006],[.900,.145,.081,.003],[.958,.163,.070,.000],
    [1.00,.158,.066,-.002],[1.04,.134,.060,-.004],[1.066,.092,.052,-.003],
    [1.094,.059,.045,-.003],[1.098,.018,.018,-.004]
  ];
  const pearl=[0xfdc887,0xffedde,0xffce70,0xf9f7ea,0xf7b372];
  class Body {
    constructor(root){
      const g=this.g=new T.Group();root.add(g);
      const coat=this.coat=new T.Group(),legs=this.legs=new T.Group();
      g.add(coat,legs);
      const white=0xffffff;
      const m=this.m={
        face:material(ink.skin,.73),leg:material(ink.leg,.69),arm:material(ink.arm,.58),
        thigh:material(white,.69,.01,{vertexColors:true}),
        bodice:material(ink.chest,.53,.1),skirt:material(ink.skirt,.63,.06,{side:T.DoubleSide}),
        trim:material(0xe4996b,.69,.02,{side:T.DoubleSide}),
        dark:material(ink.lash),iris:material(0x37232a),eyewhite:material(0xf1decc),
        eye:material(0x150e14),hair:material(ink.hair,.405,.03),brow:material(0x563331,.68),
        gem:material(0xffecc7,.24,.32),
        boot:material(0xf8f6ea,.51,.05),stitch:material(0xb9c0c4,.66,.02),lace:material(0xfffffa,.82),
        rubber:material(0x413a39,.75),sole:material(0x8a6552,.65,.12),
        steel:material(0x9aafbf,.27,.4,{side:T.DoubleSide}),rail:material(0x375065,.27,.49),
      };
      this.head=bake(head(coat,m));
      this.boot=[0,1].map(i=>bake(skate(legs,m,i)));
      for(const boot of this.boot)for(const mesh of boot.children){
        const attr=mesh.geometry.attributes.position;
        if(d.bootShell)prepareShaft(mesh,m);
        mesh.userData.rest=attr.array.slice();
        mesh.frustumCulled=false;
      }
      this.dress=new Surface(coat,m.bodice,48,bodyShape.length);
      this.skirt=new Surface(legs,m.skirt,84,8);
      this.frill=new Surface(legs,m.trim,84,6);
      if(costume.hem!==undefined){
        // The colour follows the cloth as it folds. Keep the underlayer opaque.
        for(const cloth of [this.skirt,this.frill]){
          const tint=new Float32Array(cloth.xyz.length);
          for(let row=0;row<cloth.h;row++){
            const t=row/(cloth.h-1)*(cloth===this.frill?.76:1);
            const shade=new T.Color(ink.chest).lerp(new T.Color(ink.skirt),clamp((t-.10)*1.7,0,1));
            shade.lerp(new T.Color(costume.hem),clamp((t-.57)*2.32,0,1));
            for(let i=0;i<cloth.n;i++)shade.toArray(tint,3*(row*cloth.n+i));
          }
          cloth.geom.setAttribute('color',new T.BufferAttribute(tint,3));
          cloth.mesh.material.vertexColors=true;
          cloth.mesh.material.color.set(0xffffff);
        }
      }
      this.neck=new Segment(coat,m.face,'neck');
      this.segments=[0,1].map(i=>({
        thigh:new Segment(legs,m.thigh,'thigh'),calf:new Segment(legs,m.leg,'calf'),
        upper:new Segment(coat,m.arm,'upper'),fore:new Segment(coat,m.arm,'fore'),
        palm:new Surface(coat,material(ink.hand),16,7)
      }));
      this.soft=new Batch(coat,new T.SphereGeometry(1,14,10),material(white,.69),90);
      this.fingers=new Batch(coat,new T.CylinderGeometry(.82,1,1,8),material(white,.62),72);
      this.gems=new Batch(coat,diamond,material(white,.24,.36,{flatShading:true}),790);
      this.line=new Batch(coat,rodGeo,material(white,.36,.18),640);
      this.skirtLine=new Batch(legs,rodGeo,material(white,.41,.15),300);
      this.nodes=new T.Group();root.add(this.nodes);
      const jmat=basic(white,{depthTest:false,depthWrite:false,transparent:true,opacity:.94});
      this.bones=new Batch(this.nodes,rodGeo,jmat,135);
      this.joints=new Batch(this.nodes,new T.SphereGeometry(1,14,10),jmat,100);
      this.bones.mesh.renderOrder=50;this.joints.mesh.renderOrder=51;
      this.index=-1;
    }
    pose(j){
      const size=d.scale,u=a.take[j];
      const P=this.p=Array.from({length:25},(_,i)=>read(a.xyz,j*25+i));
      const pelvis=this.pelvis=lerp(P[11],P[12],.5);
      const chest=this.chest=lerp(P[5],P[6],.5);
      const hd=this.hd=lerp(P[3],P[4],.5);
      const skullRight=norm(sub(P[4],P[3]));
      const skullUp=norm(cross(skullRight,sub(P[0],hd)));
      const skull=frame(hd,skullRight,skullUp);
      orient(this.head,skull,size);
      const spine=norm(sub(chest,pelvis));
      const rHip=norm(sub(P[12],P[11])),rRib=norm(sub(P[6],P[5]));
      const b0=frame(pelvis,rHip,spine);
      const b1=frame(chest,rRib,spine);
      this.neck.apply(add(chest,spine,.016),pos(skull,0,-.007,-.023),skullRight,size);
      const trunkLen=chest.distanceTo(pelvis);
      const poseAt=t=>{
        const angle=clamp((t-.08)/.83,0,1),w=angle*angle*(3-2*angle);
        const right=lerp(rHip,rRib,w);
        if(right.lengthSq()<.08)right.copy(w<.5?rHip:rRib);
        const b=frame(lerp(pelvis,chest,t),right,spine);
        const amp=Math.sin(Math.PI*clamp(t,0,1));
        b.o.addScaledVector(b.y,-.009*amp*size);
        return b;
      };
      const curve=bodyShape.map(([t,rx,ry,offset],i)=>{
        const b=poseAt(t);
        this.dress.ring(i,b,rx*size,ry*size,0,offset*size);
        return {b,t,rx:rx*size,ry:ry*size,offset:offset*size};
      });
      this.dress.done();
      const outer=(t,az,dr=.0022)=>{
        let i=0;while(i<curve.length-2&&curve[i+1].t<t)i++;
        const l=curve[i],r=curve[i+1],v=clamp((t-l.t)/(r.t-l.t),0,1);
        return lerp(pos(l.b,(l.rx+dr)*Math.cos(az),(l.ry+dr)*Math.sin(az)+l.offset,0),
                    pos(r.b,(r.rx+dr)*Math.cos(az),(r.ry+dr)*Math.sin(az)+r.offset,0),v);
      };
      const {soft,fingers,gems,line,skirtLine}=this;
      for(const b of [soft,fingers,gems,line,skirtLine])b.start();
      // Curved seams and crystal sprays. The seams use the same interpolated
      // sections as the animated bodice, including chest-to-pelvis torsion.
      for(let back=0;back<2;back++){
        for(let k=0;k<8;k++){
          let prev;
          const l=k/7;
          for(let h=0;h<=21;h++){
            const t=h/21;
            const angle=(back?1.5:.5)*Math.PI+(l-.48)*(1.0+1.36*t)+.39*Math.sin(5*t+l*.6)-.04;
            const p=outer(.048+t*(.793+.166*Math.abs(2*l-1)),angle);
            if(prev)line.link(prev,p,k%3?.00137:.0022,k%3?0xefad66:ink.seam,.00035);
            if((h+k)%2===1)gems.ball(p,(k%3?.0027:.0042)*size,pearl[(h+k*2)%pearl.length]);
            prev=p;
          }
        }
        for(let q=0;q<85;q++){
          const t=.09+.89*seeded(q+31*back);
          const p=outer(t,(back?1.5:.5)*Math.PI+2.65*(seeded(q+243+back*16)-.5));
          gems.ball(p,size*(.00155+.00285*seeded(q*3)),pearl[q%5]);
        }
      }
      for(let r=0;r<2;r++){
        let prev;
        for(let i=0;i<=57;i++){
          const ang=tau*i/57;
          const z=r?.988+.077*Math.abs(Math.cos(ang)):.141+.068*Math.cos(ang+.41);
          const p=outer(z,ang);
          if(prev)line.link(prev,p,.0027,r?ink.gold:ink.seam,.0004);
          if(!(i%2))gems.ball(p,.0034,pearl[i%5]);
          prev=p;
        }
      }
      if(costume.flower!==undefined){
        // Palette-driven appliqué on one shoulder and a diagonal seam.
        for(const [z,angle,r] of [[.915,2.35,.009],[.785,2.05,.014],[.67,2.25,.009],
            [.52,1.87,.012],[.40,1.64,.016],[.31,1.96,.008],[.23,1.33,.012],[.145,1.41,.008]]){
          for(let k=0;k<6;k++){
            const t=tau*k/6+z;
            const p=outer(z+2.6*r*Math.sin(t),angle+9*r*Math.cos(t),.004);
            gems.ball(p,r*.75*size,k%2?costume.flower:ink.seam);
          }
          gems.ball(outer(z,angle,.006),.006*size,ink.gold);
          for(let k of [-1,1]){
            const p=outer(z+.03*k,angle-.17*k,.005);
            gems.ball(p,.0065*size,costume.leaf??ink.seam);
          }
        }
      }
      // The torso axis alone pitches a skirt through the forward thigh
      // in a sit spin. Estimate the pelvic pitch from both femurs about
      // the hip axis, fading out an end-on or fully folded femur.
      let pitch=0;
      for(let side=0;side<2;side++){
        const leg=norm(sub(P[13+side],P[11+side]));
        const y=leg.dot(b0.y),z=leg.dot(b0.z);
        pitch+=.285*Math.atan2(y,-z)*Math.abs(y)/Math.hypot(y,.22);
      }
      const waist=frame(pelvis,b0.x,b0.z.clone().applyAxisAngle(b0.x,clamp(pitch,-1.25,1.25)));
      const lining=pos(waist,0,-.008*size,.006*size);
      soft.blob(lining,.155*size,.113*size,.109*size,ink.chest,waist);
      this.fabric(waist,u,size);
      this.fwd=[];this.steel=[];this.shoeUp=[];this.handPoints=[];
      for(let leg=0;leg<2;leg++){
        const limb=this.segments[leg];
        const ankle=P[15+leg],knee=P[13+leg];
        const f=norm(read(a.fwd,j*2+leg));
        const upShoe=norm(read(a.up,j*2+leg));
        const shoeOrigin=read(a.steel,j*10+leg*5+2);
        const shoe=frame(shoeOrigin,cross(f,upShoe),upShoe);
        orient(this.boot[leg],shoe,size);
        // A compliant upper shaft around the shin. Rail, sole and foot axes stay rigid.
        const sh=norm(sub(knee,ankle));
        if(d.bootShell)flexShaft(this.boot[leg],shoe,sh);
        else for(const part of this.boot[leg].children){
          const sx=sh.dot(shoe.x)*.84,sy=sh.dot(shoe.y)*.84;
          const attr=part.geometry.attributes.position,x=part.userData.rest;
          for(let k=0;k<x.length;k+=3){
            if(x[k+2]<.118)continue;
            const dz=x[k+2]-.118;
            attr.array[k]=x[k]+sx*dz;attr.array[k+1]=x[k+1]+sy*dz;
          }
          attr.needsUpdate=true;
        }
        this.fwd.push(f);this.shoeUp.push(upShoe);
        this.steel.push(Array.from({length:5},(_,i)=>read(a.steel,j*10+leg*5+i)));
        limb.thigh.apply(P[11+leg],knee,rHip,size);
        limb.calf.apply(knee,ankle,shoe.x,size);
        limb.upper.apply(P[5+leg],P[7+leg],b1.y,size);
        limb.fore.apply(P[7+leg],P[9+leg],b1.y,size);
        const hand=Array.from({length:21},(_,k)=>read(a.hands,j*42+leg*21+k));
        this.handPoints.push(hand);
        this.hand(hand,leg,size);
        for(const seg of [limb.upper,limb.fore]){
          const cfg=profiles[seg.key];
          for(let j=2;j<cfg.length-2;j++){
            const [h,r]=cfg[j];
            for(let c=0;c<6;c++){
              const z=tau*(c/6+h*.46);
              const p=pos(seg.frame,(r+.001)*size*Math.cos(z),(r+.001)*size*Math.sin(z),h*seg.len);
              if((j+c)%3)gems.ball(p,size*(.0021+.0014*seeded(c+j)),pearl[(c+j)%5]);
            }
          }
        }
      }
      for(const b of [soft,fingers,gems,line,skirtLine])b.done();
      this.index=j;
    }

    hemLift(base,size){
      // For each meridian, project the upper legs as overlapping spheres.
      // Lift the cloth along the outer tangent in that vertical section.
      // This is stateless, so a seek and uninterrupted playback agree.
      const spheres=[];
      for(let leg=0;leg<2;leg++){
        for(const [t,r] of [[.14,.083],[.29,.081],[.45,.075],[.62,.062]]){
          const v=lerp(this.p[11+leg],this.p[13+leg],t).sub(base.o).multiplyScalar(1/size);
          spheres.push([v.dot(base.x),v.dot(base.y),v.dot(base.z),r]);
        }
      }
      const n=this.skirt.n,angles=new Float32Array(n),lift=new Float32Array(n);
      const ease=x=>{const t=clamp(x,0,1);return t*t*(3-2*t);};
      for(let i=0;i<n;i++){
        const az=i*tau/n+.09,c=Math.cos(az),s=Math.sin(az);
        for(const [x,y,z,r] of spheres){
          const dx=x-.142*c,dy=y-.102*s+.010,dz=z-.056-.012*Math.cos(az+.42);
          const cross=Math.abs(dx*s-dy*c),out=dx*c+dy*s;
          if(cross>=r||out<=-.045)continue;
          const radius=Math.sqrt(r*r-cross*cross),dist=Math.hypot(out,dz);
          const near=ease(((costume.drop??.158)+.034-dist+radius)/.07)*ease((r-cross)/.032)*ease((out+.045)/.053);
          const angle=Math.atan2(Math.max(.002,out),-dz)+Math.asin(Math.min(.98,radius/Math.max(.001,dist)));
          angles[i]=Math.max(angles[i],near*Math.min(angle,2.06));
        }
      }
      for(let i=0;i<n;i++){
        let peak=0;
        for(let k=-7;k<=7;k++)peak=Math.max(peak,angles[(i+k+n)%n]-.031*k*k);
        lift[i]=peak;
      }
      return lift;
    }
    fabric(base,u,size){
      const v=V(a.velocity[u*2],a.velocity[u*2+1],0);
      const lift=this.hemLift(base,size);
      const turn=Math.min(1,Math.abs(a.spin[u])/140);
      const yaw=a.yaw[u];const force=clamp(v.length()/6,0,1);
      v.multiplyScalar(-.007);
      v.addScaledVector(base.z,-v.dot(base.z));
      for(const layer of [0,1]){
        const skirt=layer?this.frill:this.skirt;
        const rows=skirt.h;
        let prev;
        for(let i=0;i<=skirt.n;i++){
          const az=i*tau/skirt.n;
          const gust=.56+Math.sin(az*2+yaw*.99)*.22+.18*Math.cos(az*3-yaw*2.03);
          const drop=costume.drop??.158;
          const length=(drop+(costume.asymmetry??.025)*Math.sin(az+1.79)+.022*Math.cos(3*az-.38))*(layer?.76:1);
          const open=Math.max(.30+.64*turn+.18*force*gust,lift[i%skirt.n])+layer*.075;
          for(let j=0;j<rows;j++){
            const t=j/(rows-1),z=t*t;
            const theta=az+.105*t+.047*turn*t;
            const pleat=.009*Math.cos(12*az+.22*layer)+.004*Math.sin(22*az+t+layer);
            const width=t*length*Math.sin(open)+(.003+pleat*z)+layer*.004-.018*(1-t)**4;
            const down=t*length*Math.cos(open);
            const point=pos(base,(.139+width)*Math.cos(theta)*size,(.099+width)*Math.sin(theta)*size-.010,
                                (.056+.012*Math.cos(az+.42)-down+.007*z*Math.sin(11*az+.42*layer)+.003*layer)*size);
            point.addScaledVector(v,z*.62).z-=z*.010*(1-turn);
            if((a.visible?.[u]||a.good[u])&&point.z<.012)point.z=.012;
            if(i<skirt.n)skirt.set(j,i,point);
            if(j===rows-1){
              if(prev)this.skirtLine.link(prev,point,.00126,layer?0xffbf88:0xb75d3b,.0004);
              prev=point;
            }
          }
        }
        skirt.done();
      }
    }
    hand(p,side,size){
      const palm=this.segments[side].palm;
      const b=point(p[0],p[9],sub(p[5],p[17]));
      const L=p[0].distanceTo(p[9]);
      const profile=[[-.15,.012,.011],[-.04,.017,.015],[.19,.024,.016],[.55,.032,.0155],
                     [.83,.033,.0135],[1,.027,.010],[1.08,.014,.003]];
      profile.forEach(([f,w,h],i)=>palm.ring(i,b,w*size,h*size,0,0,f*L));
      palm.done();
      const c=ink.hand;
      for(let k=0;k<5;k++){
        const r=[.0087,.0079,.0083,.0075,.0066][k]*size;
        let prev=lerp(p[0],p[k*4+1],k?.63:.18);
        for(let j=0;j<4;j++){
          const q=p[k*4+j+1],t=r*(1.-j*.105);
          this.fingers.link(prev,q,t,c,t*.35);
          this.soft.ball(q,t*.88,c);
          prev=q;
        }
      }
    }
    wire(j,only){
      const {bones,joints,p,hd,handPoints,steel}=this;
      const sw=only?1:.73;
      bones.start();joints.start();
      const cMid=0x0c3854;
      const link=(p,q,c,r=.0085)=>bones.link(p,q,r*sw,c);
      const key=(p,c,r=.019)=>joints.ball(p,r*sw,c);
      const complete=!!a.visible?.[a.take[j]]||!!a.valid[j]||!!a.localBody?.[j];
      link(hd,this.chest,cMid,.013);
      link(p[5],p[6],cMid,.012);
      if(complete){link(this.chest,this.pelvis,cMid,.012);link(p[11],p[12],cMid,.013);}
      link(hd,p[0],cMid,.008);
      if(only)joints.blob(hd,.059,.059,.069,0x8299ad);
      for(let i=0;i<2;i++){
        const c=i?ink.right:ink.left;
        for(const k of (complete?[5,7,9,11,13,15]:[5,7,9]))key(p[i+k],c);
        for(const k of (complete?[5,7,11,13]:[5,7]))link(p[i+k],p[i+k+2],c,.011);
        if(complete){
          const [tail,,mid,,pick]=steel[i];
          link(p[15+i],tail,c,.006);link(p[15+i],pick,c,.006);link(tail,pick,cMid,.007);
          key(pick,c,.011);key(tail,c,.011);
        }
        for(const [k,q] of Ice.fingers)link(handPoints[i][k],handPoints[i][q],c,.0029);
      }
      bones.done();joints.done();
    }
    update(j,model=s.model){
      const hide=!a.visible?.[a.take[j]]&&!a.valid[j]&&!a.localBody?.[j];
      if(this.index!==j)this.pose(j);
      const side=s.cam==='left'?0:s.cam==='right'?1:-1;
      const isolated=side>=0 && !hide && s.mode!=='fusion';
      this.coat.visible=!isolated;
      this.skirt.mesh.visible=this.frill.mesh.visible=this.skirtLine.mesh.visible=!isolated;
      for(let i=0;i<2;i++){
        this.segments[i].thigh.skin.mesh.visible=!isolated;
        this.boot[i].visible=this.segments[i].calf.skin.mesh.visible=!isolated||i===side;
      }
      this.g.visible=model!=='bones';
      this.legs.visible=!hide;
      this.nodes.visible=model!=='figure';
      if(this.nodes.visible)this.wire(j,model==='bones');
    }
  }
  Ice.model={Body,V,add,sub,norm,cross,lerp,read,axis,frame,pos,point,material,basic,orient,object,ell,tube,seeded,Batch,rodGeo,sphereGeo};
})();

