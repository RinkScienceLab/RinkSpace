const $=key=>document.getElementById(key), tau=2*Math.PI, colours=['#32c6ff','#ff913c','#39eeb0'],
      links=[[3,4],[29,5],[29,6],[5,6],[5,7],[7,9],[9,23],[6,8],[8,10],[10,24],[5,11],[6,12],[11,12],
        [11,13],[13,15],[15,25],[15,26],[25,26],[12,14],[14,16],[16,27],[16,28],[27,28]],
      fmt=(v,n=1)=>Number(v).toFixed(n),cm=n=>fmt(100*n)+' cm',px=n=>fmt(n)+' px',
      dot=(v,u)=>v.reduce((a,x,i)=>a+u[i]*x,0),sub=(v,u)=>v.map((x,i)=>x-u[i]),
      pos=(p,u,t)=>p.map((x,i)=>x+t*u[i]),unit=v=>v.map(x=>x/Math.hypot(...v)),
      mid=(l,h)=>l.map((v,i)=>(v+h[i])*.5),
      clamp=(v,a,b)=>Math.min(b,Math.max(a,v)),
      pretty=s=>s==='head'?'头部':(s[0]==='L'?'左':'右')+({knee:'膝',ankle:'踝',tail:'刀尾',pick:'刀齿',shoulder:'肩',wrist:'腕',elbow:'肘'}[s.slice(2)]||s.slice(2));
const params=new URL(location.href).searchParams;
let index=0,at=0,yaw=0,tilt=0,pointer=null;
const chosen=()=>data.pairs[index],mark=()=>chosen().marks[at];
function active(id){return $(id).getAttribute('aria-pressed')==='true'}
function press(id,val){$(id).setAttribute('aria-pressed',val?'true':'false')}
function layers(){return ['before','after','both'].map(active)}
const line=(a,b,c,w,extra='')=>'<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+c+'" stroke-width="'+w+'" stroke-linecap="round" '+extra+'/>',
      circle=(p,r,c,s='none',w=0,extra='')=>'<circle cx="'+p[0]+'" cy="'+p[1]+'" r="'+r+'" fill="'+c+'" stroke="'+s+'" stroke-width="'+w+'" '+extra+'/>',
      diamond=(p,r,c)=>'<path d="M'+p[0]+','+(p[1]-r)+' l'+r+','+r+' -'+r+','+r+' -'+r+',-'+r+'Z" fill="'+c+'" stroke="#071624" stroke-width="1.8"/>';
function bones(list,scheme,w,opacity,highlight=false){
 const col=colours[scheme],nd=mark().k;
 let body='',border='',dots='';
 for(const [a,b] of links){
   const width=a>=25&&b>=25?w*1.75:w;
   border+=line(list[a],list[b],'#04121d',width+1.9);
   body+=line(list[a],list[b],col,width);
 }
 for(const k of [5,6,9,10,11,12,13,14,15,16,25,26,27,28,29])dots+=circle(list[k],w*.92,col,'#092334',1);
 if(highlight)dots+=circle(list[nd],6,col,'#052337',2);
 return '<g opacity="'+opacity+'">'+border+body+dots+'</g>';
}
function view(i){
 const p=chosen(),m=mark(),photo=p.photos[i],local=active('zoom'),bare=active('bare');
 const [l,t,w,h]=photo.rect,focus=m.observed[i];
 const z=local?2.25:1,sw=w/z,sh=h/z,ox=clamp(focus[0]-sw/2,l,l+w-sw),oy=clamp(focus[1]-sh/2,t,t+h-sh),
       sc=480/sw,trans=xy=>[(xy[0]-ox)*sc,(xy[1]-oy)*sc];
 let out='<svg viewBox="0 0 480 600" role="img" aria-label="原片第 '+p.frames[i]+' 帧及投影">'+
         '<image width="'+w*sc+'" height="'+h*sc+'" x="'+(l-ox)*sc+'" y="'+(t-oy)*sc+'" href="data:image/png;base64,'+photo.image+'"/>';
 if(!bare){
   const dots=[];
   [i,1-i,2].forEach(s=>{
     const show=layers()[s];
     if(!show)return;
     const pts=p.uv[s][i].map(trans),candidate=pts[m.k];
     out+=bones(pts,s,2.9,s===i ? .56 : .89);
     dots.push(line(trans(focus),candidate,'#112537',4)+line(trans(focus),candidate,colours[s],2.3)
       +circle(candidate,7,colours[s],'#061929',2));
   });
   out+=dots.join('');
   p.marks.forEach((q,k)=>{
     const now=k===at,o=trans(q.observed[i]),[x,y]=o;
     if(now)for(const d of [[1,0],[-1,0],[0,-1],[0,1]]){
       out+=line(pos(o,d,9),pos(o,d,18),'#071725',4)+line(pos(o,d,9),pos(o,d,18),'#fff',2);
     }
     out+='<g class="obs" data-pt="'+k+'"><title>'+pretty(q.name)+'</title>'+
        circle(o,now?9:5,'none','#102535',now?5:4)+circle(o,now?9:5,'none','#fff',now?2.6:2)+
        circle([x,y],now?11:9,'transparent')+'</g>';
   });
 }
 $('img'+i).innerHTML=out+'</svg>';
}
function orbit(){
 const p=chosen(),m=mark(),x=p.xyz,flag=layers();
 const h=Math.cos(yaw),s=Math.sin(yaw),ct=Math.cos(tilt),st=Math.sin(tilt);
 const local=active('zoom');
 const vertices=x.flat();
 const avg=[0,1,2].map(i=>{const a=vertices.map(v=>v[i]);return (Math.max(...a)+Math.min(...a))*.5});
 const ref=local?m.tri:avg;
 const axes=[[h,s,0],[-s*st,h*st,ct]];
 const raw=v=>axes.map(u=>dot(sub(v,ref),u));
 const far=vertices.concat([m.tri]).reduce((a,v)=>{const [x,y]=raw(v);return Math.max(a,Math.abs(x)/232,Math.abs(y)/270)},1/285);
 const z=local?560:1/far,screen=v=>{const [x,y]=raw(v);return [268+z*x,301-z*y]};
 let out='<svg viewBox="0 0 536 600" role="presentation">';
 for(let i=-7;i<=7;i++){
    const at=i*.25,x=avg[0],y=avg[1];
    const stroke=i===0?'#3a5a6a':'#234252';
    out+=line(screen([x+at,y-1.75,0]),screen([x+at,y+1.75,0]),stroke,1.2);
    out+=line(screen([x-1.75,y+at,0]),screen([x+1.75,y+at,0]),stroke,1.2);
 }
 if(active('rays')){
    const ray=m.rays;
    for(let i=0;i<2;i++){
      const u=ray[i],start=pos(m.hits[i],u,local?-.53:-1.48),end=pos(m.hits[i],u,local ? .56 : 1.45);
      out+=line(screen(start),screen(end),colours[i],2.4,'stroke-dasharray="9,6" opacity=".78"');
      out+=circle(screen(m.hits[i]),4,colours[i]);
    }
    out+=line(screen(m.hits[0]),screen(m.hits[1]),'#fff',2);
 }
 flag.forEach((enabled,s)=>{if(enabled)out+=bones(x[s].map(screen),s,4.25,.95,true)});
 if(flag[0]&&flag[1])out+=line(screen(x[0][m.k]),screen(x[1][m.k]),'#ffd683',2.6,'stroke-dasharray="4,4"');
 if(!active('bare'))out+=diamond(screen(m.tri),8,'#fff');
 out+='<g fill="#d2eaf2" font-size="17" font-family="Segoe UI,sans-serif">'+
      '<text x="20" y="31">'+fmt(yaw*360/tau,0)+'°  /  '+fmt(tilt*360/tau,0)+'°</text>'+
       line([25,563],[25+.25*z,563],'#b3cdda',2.3)+line([25,558],[25,568],'#b3cdda',2.3)+
       line([25+.25*z,558],[25+.25*z,568],'#b3cdda',2.3)+
       '<text x="'+(36+.25*z)+'" y="568">25 cm</text></g>';
 $('space').innerHTML=out+'</svg>';
}

function draw(){
 view(0);view(1);orbit();
 const p=chosen(),m=mark();
 $('err0').textContent=px(m.errors[1][0]);
 $('err1').textContent=px(m.errors[0][1]);
 $('gap').textContent=cm(m.gap);
 $('detail').textContent=pretty(m.name)+'　·　视线夹角 '+fmt(m.angle)+'°，最短间距 '+cm(m.skew)+'。单独解与视线中点相距 '+cm(m.distances[0])+'（切前）、'+cm(m.distances[1])+'（切后）。全片解相距 '+cm(m.distances[2])+'。';
 $('landmark').value=String(at);
 $('records').querySelectorAll('tr').forEach((row,i)=>row.classList.toggle('chosen',i===at));
 document.body.dataset.pair=index;
 document.body.dataset.marker=m.name;
}
function choose(i,k=0){
 index=clamp(i,0,data.pairs.length-1);
 const p=chosen();
 at=clamp(k,0,p.marks.length-1);
 [...$('moments').children].forEach((el,j)=>el.setAttribute('aria-pressed',j===index?'true':'false'));
 for(let j=0;j<2;j++){
    const el=$('go'+j);
    el.href='../replay/index.html?f='+p.frames[j]+'&mode=split&cam=side&panel=quality';
    el.textContent='#'+p.frames[j]+' 回放 ↗';
 }
 $('second').textContent=p.view_id[1]==='wide'?'切镜后 · 高位全景':'切镜后 · 俯拍机位';
 $('landmark').innerHTML=p.marks.map((q,v)=>'<option value="'+v+'">'+pretty(q.name)+'</option>').join('');
 $('records').innerHTML=p.marks.map((q,k)=>'<tr data-pt="'+k+'"><td><button>'+pretty(q.name)+'</button></td><td>'+
    fmt(q.errors[1][0])+'</td><td>'+fmt(q.errors[0][1])+'</td><td>'+fmt(q.gap*100)+'</td><td>'+fmt(q.skew*100)+'</td></tr>').join('');
 draw();
}
function restore(){
 yaw=-.57;tilt=.22;press('zoom',false);
 ['before','after','both','bare','rays'].forEach((k,i)=>press(k,[1,1,0,0,1][i]));draw();
}
$('moments').innerHTML=data.pairs.map((p,i)=>'<button><span>'+(i<2?'滑行':'旋转')+' · '+(1+i%2)+'</span><b>#'+p.frames[0]+' ⇄ #'+p.frames[1]+'</b></button>').join('');
[...$('moments').children].forEach((el,i)=>el.onclick=()=>{
 const name=mark().name;
 choose(i,Math.max(0,data.pairs[i].marks.findIndex(m=>m.name===name)));
});
['before','after','both','bare','zoom','rays'].forEach(id=>$(id).onclick=()=>{
 press(id,!active(id));
 if(['before','after','both'].includes(id)){
    press('bare',false);
    if(!layers().some(Boolean))press(id,true);
 }
 draw();
});
['records','img0','img1'].forEach(id=>$(id).onclick=ev=>{
 const row=ev.target.closest('[data-pt]');
 if(row){at=Number(row.dataset.pt);draw()}
});
$('landmark').onchange=()=>{at=Number($('landmark').value);draw()};
const space=$('space');
space.onpointerdown=e=>{
 if(!e.isPrimary)return;
 space.setPointerCapture(e.pointerId);
 pointer=[e.pointerId,e.clientX,e.clientY,yaw,tilt];
};
space.onpointermove=e=>{
 if(!pointer||pointer[0]!==e.pointerId)return;
 yaw=(pointer[3]+(e.clientX-pointer[1])*.012)%tau;
 tilt=clamp(pointer[4]+(e.clientY-pointer[2])*.009,-1.55,1.55);orbit();
};
space.onlostpointercapture=space.onpointercancel=space.onpointerup=()=>{pointer=null};
space.onkeydown=e=>{
 if(!e.key.startsWith('Arrow'))return;
 e.preventDefault();
 yaw=(yaw+((e.key==='ArrowRight')-(e.key==='ArrowLeft'))*.1)%tau;
 tilt=clamp(tilt+((e.key==='ArrowUp')-(e.key==='ArrowDown'))*.1,-1.55,1.55);
 orbit();
};
space.ondblclick=$('reset').onclick=restore;
const a=data.summary.all;
$('summary').innerHTML=[['换机位预测','held_error_px'],['错开 40 毫秒','swapped_error_px'],['同机位投影','own_error_px'],['全片联合解投影','joint_error_px']].map(([text,k])=>'<div><dt>'+text+'</dt><dd>'+fmt(a[k].median,2)+' <span>px</span></dd></div>').join('');
$('offset').textContent='按推定时刻配对，'+a.lower_error_than_swapped+' / 56 次预测比错开时更接近图像标记。换机位预测的 90 分位差为 '+px(a.held_error_px.p90)+'。';
$('method').textContent='每个片段各有 120 幅去重图像，共 4.8 秒。每一幅的分析图像都与全片缓存逐字节比对过。单机位求解只读取对应片段、该机位逐帧标定、通用模型、外观提示和共用的刀端模型。已排除四段画面及边界外约一秒的 '+data.excluded+' 个刀靴训练局部，用其余 '+data.train+' 个局部重新训练三套刀端网络。四次求解均未加入原片的动作、支撑、身体标记或另一侧的姿态。';
const requested=Math.max(0,data.pairs.findIndex(p=>p.frames.includes(Number(params.get('frame')))));
yaw=-.57;tilt=.22;
choose(requested,Math.max(0,data.pairs[requested].marks.findIndex(q=>q.name===params.get('point'))));
document.documentElement.dataset.ready='true';
