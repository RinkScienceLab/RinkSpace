(() => {
'use strict';
const $=id=>document.getElementById(id);
const rows=D.records.map(rr=>Object.fromEntries(D.names.map((key,i)=>[key,rr[i]])));
const K=D.stats,h=K.half_widths_samples[1],index=new Map(rows.map(x=>[x.u+x.side,x]));
const ink={agree:'#65ebcc',disagree:'#ffa3b4',unclassified:'#a9b8fc',sensitive:'#526f80',unavailable:'#384c59'};
const label={agree:'方向相符',disagree:'方向分歧，请回看',sensitive:'对筛选条件敏感',unavailable:'缺少连续观测',unclassified:'缺少内外刃结论'};
const edges={outside:'外刃倾向',inside:'内刃倾向',near_flat:'近平刃',toe:'刀齿',heel:'刀尾',unclear:'难判'};
const support=['接冰难判','左刀接冰','右刀接冰','双刀接冰','腾空','左膝接冰','右膝接冰','双膝接冰'];
const fitLabel={outside:'向外侧弯',inside:'向内侧弯',unclear:'方向难判'};
const name=s=>s==='L'?'左刀':'右刀';
const sum=x=>Number(x).toLocaleString('en-US');
const fmt=(x,d=1,units='')=>x==null||!Number.isFinite(x)?'—':x.toFixed(d)+units;
const sign=(x,d=1)=>x==null?'—':(x>0?'+':'')+fmt(x,d);
const cm=x=>x==null?'—':sign(x*100);
const cell=(k,v,c='')=>'<div><small>'+k+'</small><b class="'+c+'">'+v+'</b></div>';
const clock=x=>String(Math.floor(x/60)).padStart(2,'0')+':'+(x%60).toFixed(3).padStart(6,'0');
const choice=new URLSearchParams(location.search);
const active=document.documentElement.dataset;
let selected=[],i=-1,r=null,raw=true,basis=true,overlay=true;
const cases=K.counts;
$('totals').innerHTML=[['接冰样本',K.contacts],['可拟合弧线',K.fits[1]],['可比较方向',K.compared],['相符',cases.agree,'ok'],['分歧',cases.disagree,'rose']].map(x=>'<div><span>'+x[0]+'</span><b class="'+(x[2]||'')+'">'+sum(x[1])+'</b></div>').join('');
$('method').textContent='每侧取 '+h+' 个采样。每幅画面使用相应的机位。把刀端中点高度暂设为 '+fmt(1000*K.height_m,1,' mm')+'。中点检测值先去除畸变影响，标定缺失、跨镜头、跨缺口、重叠时刻、离冰、跳跃、跪滑与持续旋转区间均不能作为连续滑行窗口。';
$('caveat').textContent='在 '+sum(K.classified)+' 个判作内刃或外刃倾向的接冰样本中，有 '+sum(K.compared)+' 个可与弧线比较。下列数字是原片帧号。相邻帧可能来自同一动作。';
const test=K.heldout_marks_omitted_px,full=K.heldout_marks_full_px,check=K.holdout_detector_px;
$('blind').textContent=(check.n?'与 '+sum(check.n)+' 个被抽去的刀端中点检测值相比，误差中位数为 '+fmt(check.median,2)+' 像素。':'暂无足够连续的刀端观测。')+
 (test.n?'在有留出图像标记的 '+test.n+' 处，抽帧预测与标记的误差中位数为 '+fmt(test.median,2)+' 像素。使用全部画面的三维解在这些点上为 '+fmt(full.median,2)+' 像素。':'')+' 误差按 1920 × 1080 画幅计算。';
const disagreements=rows.filter(x=>x.comparison==='disagree');
for(const x of disagreements){
 const btn=document.createElement('button');
 btn.textContent='#'+x.frame+' '+name(x.side);
 btn.onclick=()=>pickOne(x,'disagree');
 btn.dataset.key=x.u+x.side;
 $('examples').append(btn);
}
if(!disagreements.length)$('examples').textContent='当前没有可列出的分歧。';
function closest(arr,f){let result=0;for(let k=1;k<arr.length;k++)if(Math.abs(arr[k].frame-f)<Math.abs(arr[result].frame-f))result=k;return result;}
function filtered(){
 const group=$('group').value,side=$('side').value,bias=$('bias').value;
 return rows.filter(x=>(!side||x.side===side)&&(!bias||(bias==='weak'?(x.fit&&!x.pixel6_ok):x[bias]))&&
  (group==='all'||group==='fit'&&x.fit||group==='compared'&&['agree','disagree'].includes(x.comparison)||group===x.comparison));
}
function apply(f,s){
 selected=filtered();
 let j=selected.findIndex(x=>x.frame===f&&x.side===s);
 if(j<0&&selected.length)j=closest(selected,f);
 select(j);
}
function pickOne(x,group='all'){
 $('group').value=group;
 $('side').value='';
 $('bias').value='';
 apply(x.frame,x.side);
}
function updateCases(){
 const cell=(a,b)=>cm(a)+' / '+cm(b),ok=x=>x?'是':'否';
 if(!r||!r.fit){
  $('window').textContent='当前没有可以拟合的连续窗口。';
  $('cases').innerHTML='<tr><td colspan="3">可换一个时刻，或在范围中选择「可以比较」。</td></tr>';
  return;
 }
 $('window').textContent='原片 #'+r.window_begin_f+'–'+r.window_end_f+'，共 '+fmt(h*2*D.step,2)+' 秒。'+r.used_points+' / '+(2*h+1)+' 个刀端中点参与拟合。';
 $('cases').innerHTML=[
  ['基准弧线',cm(r.bend_left_m),'—'],
  ['短窗 / 长窗',cell(r.short_bend_m,r.long_bend_m),r.short_bend_m==null||r.long_bend_m==null?'缺失':ok(r.window_ok)],
  ['逐幅移除的范围',cm(r.omission_min_bend_m)+' 至 '+cm(r.omission_max_bend_m),ok(r.omission_ok)],
  ['中间 / 两端抬高',cell(r.high_mid_bend_m,r.high_ends_bend_m),ok(r.heights_ok)],
  ['偏移 ±3 px',cell(r.minus3_bend_m,r.plus3_bend_m),ok(r.pixel3_ok)],
  ['偏移 ±6 px',cell(r.minus6_bend_m,r.plus6_bend_m),ok(r.pixel6_ok)]
 ].map(a=>'<tr><td>'+a[0]+'</td><td>'+a[1]+'</td><td class="'+(a[2]==='是'?'ok':a[2]==='否'?'rose':'muted')+'">'+a[2]+'</td></tr>').join('');
}
function select(num){
 i=selected.length?(num+selected.length)%selected.length:-1;
 r=selected[i]||null;
 for(const id of ['back','next'])$(id).disabled=selected.length<2;
 $('position').textContent=(i+1)+' / '+selected.length;
 $('watch').hidden=!r;
 for(const btn of $('examples').children)btn.classList.toggle('on',!!r&&r.u+r.side===btn.dataset.key);
 active.frame=r?r.frame:'';
 active.side=r?r.side:'';
 updateCases();
 if(!r){
  $('current').textContent='没有符合筛选条件的时刻';
  $('note').textContent='可放宽范围或清除偏移试验筛选。';
  for(const key of ['status','facts','message','quality','direction'])$(key).textContent='';
 }else{
  $('current').textContent=name(r.side)+'　#'+r.frame;
  $('note').textContent=clock(r.pts_s)+'　'+support[r.support]+'　'+({main:'主机位',low:'低机位',wide:'高位全景',overhead:'俯拍'}[r.camera]||r.camera);
  $('status').textContent=label[r.comparison];
  $('status').className=r.comparison==='disagree'?'rose':r.comparison==='agree'?'ok':'sun';
  $('f').value=r.frame;
  let url='../replay/index.html?f='+r.frame+'&mode=split&cam='+(r.side==='L'?'left':'right')+'&panel=quality';
  if(r.fit)url+='&a='+r.window_begin_f+'&b='+r.window_end_f;
  if(['inside','outside'].includes(r.edge))url+='&audit=roll';
  $('watch').href=url;
  $('facts').innerHTML=cell('三维鞋刀',edges[r.edge]||'无结论','ok')+cell('局部弧线',r.screened?fitLabel[r.bend_side]:'暂不判断','sun')+
   cell('向外侧倾为正',sign(r.roll_deg)+'°')+cell('弯曲量 · 向左为正',r.screened?cm(r.bend_left_m)+' cm':'—')+
   cell('弧线瞬时速度',r.screened?fmt(r.curve_scale_mps,2,' m/s'):'—')+cell('局部曲率半径',fmt(r.radius_m,2,' m'))+
   cell('可见弯曲',fmt(r.apparent_bend_px,1,' px'))+cell('抽帧预测偏差',fmt(r.central_test_error_px,1,' px'));
  const reason=r.fit?[['steady','形状、速度或画面支持不足'],['window_ok','跨窗口未通过'],['omission_ok','逐幅移除后方向改变'],['heights_ok','抬高中点后方向改变']].filter(x=>!r[x[0]]).map(x=>x[1]).join('。'):'';
  const way=r.screened?(r.travel==='forward'?'向前滑':'向后滑')+'，'+(r.bend_left_m>0?'向行进方向左侧弯':'向行进方向右侧弯')+'。':'';
  $('message').textContent=(!r.fit?'接冰长度、镜头连续性、动作阶段或刀端观测未满足要求。':reason?reason+'。':way+(r.pixel6_ok?'±6 像素试验仍保持方向。':'±6 像素试验会改变方向。'))+(r.raw?'':' 这一幅的检测点未采用。');
  $('quality').textContent='机位灵敏度约 '+fmt(100*r.row_sensitivity_m,1)+' 厘米/像素，取身体中心在冰面上的投影，沿图像纵向扰动。';
 }
 paint();seek();
}
for(const k of ['group','side','bias'])$(k).onchange=()=>apply(r?.frame??0,r?.side);
$('back').onclick=()=>select(i-1);
$('next').onclick=()=>select(i+1);
$('locate').onclick=()=>{
 const f=$('f').valueAsNumber;if(!Number.isFinite(f)||!rows.length)return;
 if(!selected.length){$('group').value='all';$('side').value='';$('bias').value='';}
 apply(f,r?.side);
};
document.addEventListener('keydown',e=>{
 if(e.target===$('f')&&e.key==='Enter'){$('locate').click();return;}
 if(e.target.matches('input,select')||e.ctrlKey||e.metaKey||e.altKey)return;
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();select(i+(e.key==='ArrowRight'?1:-1));}
});
function toggle(id,value,text){
 $(id).setAttribute('aria-pressed',String(value));$(id).textContent=text;paint();
}
$('raw').onclick=()=>{raw=!raw;toggle('raw',raw,raw?'隐藏检测点':'显示检测点');};
$('basis').onclick=()=>{basis=!basis;toggle('basis',basis,basis?'切换至场地方向':'沿滑行方向');};
$('overlay').onclick=()=>{overlay=!overlay;toggle('overlay',overlay,overlay?'隐藏标记':'显示标记');};

const mint='#65ebcc',gold='#ffbb67',muted='#acc9d8';
function surface(id){
 const c=$(id),w=c.clientWidth,z=c.clientHeight,d=Math.min(2.5,Math.max(1.4,devicePixelRatio));
 const W=Math.round(w*d),H=Math.round(z*d);
 if(c.width!==W)c.width=W;if(c.height!==H)c.height=H;
 const g=c.getContext('2d');g.setTransform(d,0,0,d,0,0);
 g.clearRect(0,0,w,z);g.lineCap='round';g.lineJoin='round';g.font='12px "Segoe UI","Microsoft YaHei",sans-serif';
 return [g,w,z];
}
function path(g,p,c,width=1,dash=[]){
 if(!p.length)return;
 g.strokeStyle=c;g.lineWidth=width;g.setLineDash(dash);g.beginPath();g.moveTo(...p[0]);for(const q of p.slice(1))g.lineTo(...q);g.stroke();g.setLineDash([]);
}
function dot(g,p,c,d=3,inner=null){
 g.fillStyle=c;g.beginPath();g.arc(...p,d,0,Math.PI*2);g.fill();if(inner)dot(g,p,inner,d*.55);
}
function arrow(g,p,q,c){
 const t=Math.atan2(q[1]-p[1],q[0]-p[0]);
 const wings=[-.55,.55].map(z=>[q[0]-10*Math.cos(t+z),q[1]-10*Math.sin(t+z)]);
 path(g,[wings[0],q,wings[1]],c,2);
}
function ribbon(){
 const [g,w,b]=surface('ribbon'),span=w-42,px=t=>30+t/D.duration*span;
 for(const [k,side]of ['L','R'].entries()){
  const y=4+k*24;
  g.fillStyle=muted;g.fillText(name(side),0,y+13);g.fillStyle='#071720';g.fillRect(30,y,span,16);
  for(const cat of ['unavailable','sensitive','unclassified','agree','disagree']){
   g.fillStyle=ink[cat];
   for(const o of rows)if(o.comparison===cat&&o.side===side){
    const lo=px(o.pts_s),delta=Math.max(cat==='disagree'?2.8:1,span*D.step/D.duration+.1);
    g.fillRect(lo,y,delta,16);
   }
  }
 }
 const segments=w<470?3:w<850?6:10;
 for(let k=0;k<=segments;k++){
  const t=k*D.duration/segments;
  g.fillStyle=muted;g.textAlign=k===segments?'right':k===0?'left':'center';g.fillText(clock(t).slice(0,5),px(t),65);
 }
 if(r){
  const x=px(r.pts_s);
  path(g,[[x,1],[x,48]],'#fff',1.5);dot(g,[x,r.side==='L'?12:36],'white',4,'#041322');
 }
}
$('ribbon').onclick=e=>{
 const rect=e.currentTarget.getBoundingClientRect(),side=e.clientY-rect.top<24?'L':'R';
 const target=(e.clientX-rect.left-30)/(rect.width-42)*D.duration;
 const set=rows.filter(x=>x.side===side);
 if(!set.length)return;
 const x=set.reduce((a,b)=>Math.abs(a.pts_s-target)<=Math.abs(b.pts_s-target)?a:b);
 pickOne(x);
};
function segment(){
 if(!r)return [];
 const match=k=>{let y=index.get((r.u+k)+r.side);return y&&y.shot===r.shot&&y.j-r.j===k?y:null;};
 const left=[],right=[];
 for(let k=1;k<=h;k++){const x=match(-k);if(!x)break;left.unshift(x);}
 for(let k=1;k<=h;k++){const x=match(k);if(!x)break;right.push(x);}
 return [...left,r,...right];
}
function curve(){
 const [g,w,height]=surface('curve');if(!r||w<112||height<92)return;
 const obs=segment(),fitted=[],joint=obs.map(x=>x.location),projected=obs.filter(x=>x.plane);
 let origin=r.location,theta=0,dropped=0;
 if(r.fit){
  origin=[r.centre_x_m,r.centre_y_m];
  if(basis)theta=Math.atan2(r.vy_mps,r.vx_mps);
  for(let k=-24;k<=24;k++){
   const t=k/24*h*D.step;
   fitted.push([origin[0]+r.vx_mps*t+.5*r.ax_mps2*t*t,origin[1]+r.vy_mps*t+.5*r.ay_mps2*t*t]);
  }
 }
 const cos=Math.cos(theta),sin=Math.sin(theta);
 const rotate=p=>[(p[0]-origin[0])*cos+(p[1]-origin[1])*sin,(p[1]-origin[1])*cos-(p[0]-origin[0])*sin];
 const points=[...fitted,...joint].map(rotate);
 const shown=projected.filter(a=>Math.hypot(a.location[0]-a.plane[0],a.location[1]-a.plane[1])<2.5);
 if(raw){points.push(...shown.map(a=>rotate(a.plane)));dropped=projected.length-shown.length;}
 const low=k=>Math.min(...points.map(p=>p[k])),high=k=>Math.max(...points.map(p=>p[k]));
 const cx=(high(0)+low(0))/2,cy=(high(1)+low(1))/2;
 const scale=Math.min((w-54)/Math.max(high(0)-low(0),.65),(height-76)/Math.max(high(1)-low(1),.45));
 const pos=q=>[w/2+(q[0]-cx)*scale,(height-4)/2-(q[1]-cy)*scale];
 const map=p=>pos(rotate(p));
 let step=[.05,.1,.2,.25,.5,1,2,5,10,20,50].find(k=>scale*k>=32)||100;
 const centre=pos([0,0]),spacing=Math.max(1,step*scale);
 for(let x=centre[0]%spacing;x<w;x+=spacing)path(g,[[x,0],[x,height]],'#1c3546',.8);
 for(let y=centre[1]%spacing;y<height;y+=spacing)path(g,[[0,y],[w,y]],'#1c3546',.8);
 if(fitted.length){
  const a=fitted.map(map);
  path(g,[a[0],a.at(-1)],'#7394a5',1,[4,5]);
  const end=a.at(-1),dv=[end[0]-a[0][0],end[1]-a[0][1]];
  const ratio=((a[24][0]-a[0][0])*dv[0]+(a[24][1]-a[0][1])*dv[1])/Math.max(1.e-8,dv[0]**2+dv[1]**2);
  path(g,[a[24],[a[0][0]+ratio*dv[0],a[0][1]+ratio*dv[1]]],'#fbebc7',1.2,[2,3]);
  path(g,a,gold,2.4);arrow(g,a.at(-4),a.at(-1),gold);dot(g,a[24],gold,6,'#08161f');
 }
 const track=joint.map(map);
 path(g,track,mint,2.5,[5,4]);dot(g,map(r.location),mint,5,'#08161f');
 if(!r.fit&&track.length>=2)arrow(g,track.at(-2),track.at(-1),mint);
 if(raw)for(const x of shown)dot(g,map(x.plane),gold,x===r?4:2.7);
 g.fillStyle=muted;g.fillText(basis&&r.fit?'↑ 行进左侧　　→ 行进方向':'↑ +Y　　→ +X',13,20);
 const xy=height-17;
 const L=Math.min(w-86,spacing);
 path(g,[[14,xy],[14,xy-4],[14,xy+4],[14,xy],[14+L,xy],[14+L,xy-4],[14+L,xy+4]],muted,1.5);
 g.fillText(L/scale>=1?fmt(L/scale,1)+' m':Math.round(L*100/scale)+' cm',24+L,xy+4);
 $('direction').textContent=(dropped?dropped+' 个远点未画':r.fit?'箭头指向后续时刻':'仅看相邻接冰点');
}
const movie=$('film');
let settled=-1,failed=false,requested=null,timer=null;
function caption(x){
 $('loading').hidden=!x;
 if(x)$('loading').textContent=x;
}
function photo(){
 const [g,w,b]=surface('photo');
 if(!r){caption('没有对应画面');return;}
 if(failed){caption('原片未加载，请保持 input.mp4 的相对位置。');return;}
 if(settled!==r.frame||movie.seeking||movie.readyState<2){caption('定位原片…');return;}
 caption('');
 const J=r.joint,cx=.5*(J[0]+J[2]),cy=.5*(J[1]+J[3])-.17*r.span;
 const k=Math.min(w/(r.span*1.11),b/(r.span*.91));
 const dx=Math.min(0,Math.max(w-1920*k,w/2-k*cx)),dy=Math.min(0,Math.max(b-1080*k,b/2-k*cy));
 g.drawImage(movie,dx,dy,k*1920,k*1080);
 if(!overlay)return;
 const q=p=>[dx+k*p[0],dy+k*p[1]];
 function marks(points,c,dash){
  if(!points)return;
  const a=q(points),b=q(points.slice(2));
  path(g,[a,b],'#08161fcc',4.1,dash);path(g,[a,b],c,2,dash);
  for(const P of [a,b])dot(g,P,'#051621',5,c);
 }
 marks(r.joint,mint,[]);marks(r.raw,gold,[5,4]);
 if(r.fit){
  const [x,y]=q([r.central_test_x_px,r.central_test_y_px]);
  for(const [c,s]of [['#08161f',5],['#ff97c5',2.3]]){
   path(g,[[x-7,y],[x+7,y]],c,s);path(g,[[x,y-7],[x,y+7]],c,s);
  }
 }
}
function seek(){
 clearTimeout(timer);active.still='';
 if(!r||failed||movie.readyState<1)return;
 const wanted=r;requested=wanted;
 if(settled===wanted.frame&&!movie.seeking){active.still=settled;photo();return;}
 settled=-1;caption('定位原片…');
 movie.currentTime=r.pts_s+Math.min(.01,.35*r.dt);
 timer=setTimeout(()=>{
  if(settled!==wanted.frame&&r===wanted&&!movie.seeking&&movie.readyState>=2){
   movie.currentTime=r.pts_s+Math.min(.015,.6*r.dt);
  }
 },1200);
}
function mark(pts){
 if(r&&r===requested&&Math.abs(pts-r.pts_s)<.00025){
  settled=r.frame;active.still=settled;active.pts=pts;photo();
 }
}
movie.addEventListener('loadedmetadata',seek);
movie.addEventListener('seeked',()=>{
 if(!movie.requestVideoFrameCallback&&r&&Math.abs(movie.currentTime-r.pts_s)<r.dt)mark(r.pts_s);
 photo();
});
if(movie.requestVideoFrameCallback){
 const loop=(t,m)=>{movie.requestVideoFrameCallback(loop);mark(m.mediaTime);};
 movie.requestVideoFrameCallback(loop);
}
movie.addEventListener('error',()=>{failed=true;photo();});
function paint(){photo();ribbon();curve();}
window.addEventListener('resize',paint);
new ResizeObserver(paint).observe($('curve').parentElement);
if(rows.length){
 const sample=rows.find(x=>x.comparison==='agree'&&x.pixel6_ok&&x.raw&&Math.abs(x.bend_left_m)>.11&&x.support!==3)||disagreements[0]||rows[0];
 const side=choice.get('side');
 if(choice.has('f'))apply(Number(choice.get('f')),side);
 else pickOne(sample,sample.comparison==='agree'?'compared':'all');
}else select(-1);
active.ready='true';
})();
