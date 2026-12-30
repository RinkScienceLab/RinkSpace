/* Alternate reconstructions are separate, synchronized metric states.
   Apply the current camera to both states to isolate geometry differences. */
(()=>{
  'use strict';
  const {a,d,s,$,project,edges,fixed,canvas2d,emit}=Ice;
  const sets=d.checks.variants||{};
  const has=k=>Object.hasOwn(sets,k);
  const extra=[[15,25],[15,26],[16,27],[16,28],[25,26],[27,28]];
  const links=edges.concat(extra);
  // Large parameter tests are loaded on demand, including from file://.
  const waiting=new Set(),failed=new Set();
  function refresh(){
    label();emit('render');emit('image');emit('panel');
  }
  function receive({key,source,arrays}){
    if(!waiting.has(key)||!sets[key]?.refit||source!==d.profile.sha256)return;
    if(!['Idx','Stats','XYZ','Alert','Paired'].every(t=>arrays[key+t]))return;
    Ice.unpack(arrays);
    waiting.delete(key);
    if(s.variant===key)refresh();
  }
  function request(key){
    if(!sets[key]?.refit||a[key+'Idx']||waiting.has(key))return;
    waiting.add(key);failed.delete(key);
    const module=document.createElement('script');
    module.src='refits/'+key+'.js';
    module.onload=module.onerror=()=>{
      module.remove();
      if(waiting.delete(key)){
        failed.add(key);
        if(s.variant===key)refresh();
      }
    };
    document.head.appendChild(module);
  }
  function status(k=s.variant){
    return waiting.has(k)?'正在读取对照':failed.has(k)?'对照文件缺失或不匹配':'';
  }
  const active=(name=s.variant,u=s.u)=>{
    if(!has(name)||!a.valid[s.j])return null;
    if(name==='trial'){
      const {event:t,row:r,label}=sets.trial;
      if(u<t.first_u||u>t.last_u||!a.trialIdx[u])return null;
      const i=a.trialIdx[u]-1+d.checks.boundary.n*r.case,q=i*5,v=a.trialStats;
      return {i,values:a.trialXYZ,base:i*87,label,shift:v[q],relative:v[q+1],speed:null,
        kneeL:v[q+2],kneeR:v[q+3],support:Math.round(v[q+4]),attention:false};
    }
    if(!a[name+'Idx'])return null;
    const i=a[name+'Idx'][u]-1;
    if(i<0)return null;
    const q=a[name+'Stats'],z=i*6;
    return {i,values:a[name+'XYZ'],base:i*87,label:sets[name].label,
      shift:q[z],relative:q[z+1],speed:q[z+2],kneeL:q[z+3],kneeR:q[z+4],
      support:Math.round(q[z+5]),attention:!!a[name+'Alert'][i],
      refit:sets[name].refit,description:sets[name].description,
      paired:a[name+'Paired']?.subarray(i*5,i*5+5)};
  };
  function paint(g,count,t,fn){
    const points=[];
    for(let i=0;i<29;i++){
      const j=t.base+i*3,p=t.values;
      points.push(fn(p[j],p[j+1],p[j+2]));
    }
    g.save();g.lineCap='round';g.lineJoin='round';
    g.setLineDash([5*count,4.5*count]);
    g.beginPath();
    for(const [k,n]of links){
      const left=points[k],right=points[n];
      if(!left||!right)continue;
      g.moveTo(...left);g.lineTo(...right);
    }
    g.strokeStyle='#391449e6';g.lineWidth=3.8*count;g.stroke();
    g.strokeStyle='#f7a5ff';g.lineWidth=2.1*count;g.stroke();
    g.setLineDash([]);
    for(const i of [5,6,7,8,9,10,11,12,13,14,15,16,25,26,27,28]){
      const r=points[i];if(!r)continue;
      g.beginPath();g.arc(...r,(i<25?2.3:2.)*count,0,Math.PI*2);
      g.fillStyle='#fdd1ff';g.fill();g.strokeStyle='#651473';g.lineWidth=count;g.stroke();
    }
    g.restore();
  }
  function film(g,width){
    const t=active();if(t)paint(g,width,t,(x,y,z)=>project(s.j,x,y,z));
  }
  function world(stage){
    const layer=$('altLayer');
    const t=active();
    layer.hidden=!t||s.mode==='source'||s.mode==='fusion';
    if(layer.hidden)return;
    const [g,w,h]=canvas2d(layer);
    const p=new THREE.Vector3();
    stage.cam.updateMatrixWorld();
    const match=stage.movie;
    const scale=Math.min(w/1920,h/1080);
    paint(g,w<440?.81:1,t,(x,y,z)=>{
      if(match){
        const q=project(s.j,x,y,z);
        return q?[w*.5+(q[0]-960)*scale,h*.5+(q[1]-540)*scale]:null;
      }
      p.set(x,y,z).project(stage.cam);
      return p.z>1||p.z< -1?null:[(p.x+1)*w*.5,(1-p.y)*h*.5];
    });
  }
  function label(){
    const el=$('variantLabel');
    el.hidden=!has(s.variant);
    if(el.hidden)return;
    const t=active();
    const next=sets[s.variant].label+(t?'　中心差 '+fixed(t.shift,1)+' cm':'　'+(status()||'此处无对照'));
    $('variantText').textContent=next;
    $('variantJump').hidden=!!t||!!status();
    el.classList.toggle('outside',!t);
  }
  function choose(key){
    s.variant=has(key)?key:'off';
    $('variant').value=s.variant;
    request(s.variant);refresh();
    Ice.timing?.mark();
  }
  function trial(event,row){
    const label=row.code+' · #'+row.takeoff_f+' → #'+row.landing_f;
    sets.trial={label,event,row,worst:row.takeoff_f};
    let opt=$('variant').querySelector('[value="trial"]');
    if(!opt){
      opt=document.createElement('option');
      opt.value='trial';$('variant').appendChild(opt);
    }
    opt.textContent='起落 · '+row.code;
    $('variant').parentNode.hidden=false;
    choose('trial');
  }
  function setup(query){
    const el=$('variant');
    if(!Object.keys(sets).length)el.parentNode.hidden=true;
    const group=document.createElement('optgroup');
    group.label='固定支撑和时序 · 参数扰动';
    for(const [key,x]of Object.entries(sets)){
      const o=document.createElement('option');o.value=key;o.textContent=x.label;
      (x.refit?group:el).appendChild(o);
    }
    if(group.children.length)el.appendChild(group);
    const selected=query.get('audit');
    if(has(selected)){
      s.variant=selected;
      s.sourceBones=true;s.crop='body';
      el.value=selected;
      request(selected);
    }
    el.onchange=()=>choose(el.value);
    $('variantClose').onclick=()=>choose('off');
    $('variantJump').onclick=()=>{
      if(!has(s.variant))return;
      Ice.media.pause(false);
      if(s.loop)Ice.setLoop(0,s.latest,false);
      Ice.media.seek(sets[s.variant].worst);
    };
    Ice.on('frame',label);label();
  }
  Ice.variants={sets,has,active,film,world,choose,setup,trial,receive,status};
})();
